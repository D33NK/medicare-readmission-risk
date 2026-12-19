"""Offline stand-in data with the same schema as the BigQuery outputs.

    python -m medrisk.demo_data

For smoke-testing the pipeline and dashboard without a GCP account. Every number it
produces is fake; the dashboard shows a banner while data/SOURCE says 'synthetic-demo'.
Run `python -m medrisk.pipeline all` to replace it with real outputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from .config import DATA_DIR

DX = ["chf", "diabetes", "copd", "ckd", "ihd", "stroke", "htn", "afib",
      "cancer", "depression", "dementia", "sepsis"]
DX_PREV = [.22, .30, .18, .12, .28, .08, .55, .14, .10, .09, .07, .05]


def model_table(n_patients: int = 40_000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stays_per = rng.geometric(0.65, n_patients)
    pid = np.repeat(np.arange(1, n_patients + 1), stays_per)
    n = len(pid)
    frailty = np.repeat(rng.normal(0, 1, n_patients), stays_per)   # shared within patient
    d = pd.DataFrame({"person_id": pid})
    d["stay_id"] = d["person_id"].astype(str) + "-" + d.groupby("person_id").cumcount().add(1).astype(str)
    d["dis_year"] = rng.choice([2008, 2009, 2010], n, p=[.40, .37, .23])
    d["los_days"] = rng.poisson(np.exp(1.4 + 0.15 * frailty).clip(1, 30))
    d["n_claims_index_stay"] = 1 + rng.poisson(0.15, n)
    d["age"] = np.clip(rng.normal(74, 11, n).round(), 25, 100).astype(int)
    d["female"] = rng.binomial(1, 0.56, n)
    d["race_concept"] = rng.choice(["8527", "8516", "0", "8657"], n, p=[.83, .10, .04, .03])
    d["prior_ip_claims"] = rng.poisson(np.exp(-0.9 + 0.5 * frailty))
    d["prior_op_visits"] = rng.poisson(np.exp(1.2 + 0.3 * frailty))
    d["prior_carrier_visits"] = rng.poisson(np.exp(2.3 + 0.3 * frailty))
    d["days_since_last_ip"] = np.where(d["prior_ip_claims"] > 0, rng.integers(2, 180, n), np.nan)
    for name, prev in zip(DX, DX_PREV):
        d[f"dx_{name}"] = rng.binomial(1, expit(np.log(prev / (1 - prev)) + 0.4 * frailty))
    d["n_distinct_dx"] = rng.poisson(np.exp(2.2 + 0.25 * frailty))
    d["n_dx_index_stay"] = rng.poisson(np.exp(1.6 + 0.2 * frailty))
    d["n_rx_fills"] = rng.poisson(np.exp(2.0 + 0.3 * frailty))
    d["n_distinct_drugs"] = rng.poisson(np.exp(1.5 + 0.25 * frailty))
    d["n_procedures_index_stay"] = rng.poisson(np.exp(1.0 + 0.2 * frailty))

    year_shift = d["dis_year"].map({2008: 0.35, 2009: -0.25, 2010: -0.85})   # mimics SynPUF's falling rate
    lin = (-2.55 + year_shift + 0.30 * np.log1p(d["prior_ip_claims"]) + 0.18 * np.log1p(d["los_days"])
           + 0.25 * d["dx_chf"] + 0.20 * d["dx_ckd"] + 0.15 * d["dx_copd"]
           + 0.008 * (d["age"] - 74) + 0.12 * np.log1p(d["n_distinct_drugs"])
           + 0.25 * (d["prior_ip_claims"] > 2) * (d["dx_chf"] == 1) + 0.25 * frailty)
    d["readmit_30d"] = rng.binomial(1, expit(lin))
    bucket = (pd.util.hash_array(d["person_id"].astype(str).to_numpy()) % 10).astype(int)
    d["split"] = np.select([bucket < 6, bucket < 8], ["train", "valid"], "test")
    return d


def analytics_tables(seed: int = 3) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    drgs = ["470 - MAJOR JOINT REPLACEMENT W/O MCC", "871 - SEPTICEMIA W/O MV >96 HOURS W MCC",
            "292 - HEART FAILURE & SHOCK W CC", "190 - COPD W MCC", "690 - KIDNEY & UTI W/O MCC",
            "392 - ESOPHAGITIS & MISC DIGEST DISORDERS W/O MCC", "194 - SIMPLE PNEUMONIA W CC",
            "603 - CELLULITIS W/O MCC", "312 - SYNCOPE & COLLAPSE", "065 - INTRACRANIAL HEMORRHAGE W CC",
            "247 - PERC CARDIOVASC PROC W DRUG-ELUTING STENT W/O MCC", "460 - SPINAL FUSION W/O MCC",
            "683 - RENAL FAILURE W CC", "378 - G.I. HEMORRHAGE W CC", "641 - NUTRITIONAL & METABOLIC DISORDERS W/O MCC"]
    mean = rng.uniform(5000, 30000, len(drgs))
    ratio = rng.uniform(1.6, 2.6, len(drgs))
    drg = pd.DataFrame({"drg_definition": drgs, "n_hospitals": rng.integers(300, 3000, len(drgs)),
                        "weighted_mean_payment": mean, "p10_payment": mean / np.sqrt(ratio),
                        "p90_payment": mean * np.sqrt(ratio), "p90_p10_ratio": ratio})
    drg["p50_payment"] = drg["weighted_mean_payment"] * 0.97
    drg["spread_rank"] = drg["p90_p10_ratio"].rank(ascending=False).astype(int)
    cats = ["No different", "Worse on more measures", "Better on more measures", "Not available"]
    k = 2500
    hosp = pd.DataFrame({
        "provider_id": [f"{i:06d}" for i in range(k)],
        "state": rng.choice(["CA", "TX", "NY", "FL", "PA", "OH", "IL", "MD", "AK"], k),
        "discharges": rng.integers(200, 20000, k),
        "readmission_national_comparison": rng.choice(cats, k, p=[.55, .2, .15, .1]),
    })
    hosp["payment_index"] = np.exp(rng.normal(0, 0.18, k)) + \
        np.where(hosp["readmission_national_comparison"] == "Above the national average", 0.04, 0)
    q = hosp.groupby("readmission_national_comparison")["payment_index"]
    summary = pd.DataFrame({"hospitals": q.size(), "p05": q.quantile(.05), "q1": q.quantile(.25),
                            "median": q.median(), "q3": q.quantile(.75), "p95": q.quantile(.95),
                            "pooled_index": q.mean()}).reset_index() \
        .rename(columns={"readmission_national_comparison": "category"})
    return {"drg_price_variation": drg, "hospital_index_summary": summary}


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    mt = model_table()
    mt.to_parquet(DATA_DIR / "model_table.parquet", index=False)
    for name, t in analytics_tables().items():
        t.to_parquet(DATA_DIR / f"{name}.parquet", index=False)
    (DATA_DIR / "SOURCE").write_text("synthetic-demo\n")
    print(f"wrote demo data: {len(mt):,} stays, base rate {mt.readmit_30d.mean():.3f} (fake numbers)")


if __name__ == "__main__":
    main()

"""Turn the in-warehouse evaluation tables into the artifacts the dashboard reads.

    python -m medrisk.bq_artifacts                    # reads data/bq_results.json
    python -m medrisk.bq_artifacts --fetch            # pulls the eval_* tables from BigQuery first

bq_results.json holds the small eval_* tables (a few hundred numbers), so the 1M-row model
table never has to leave BigQuery. Output format matches medrisk.train, so the dashboard
works the same with either path.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .config import ARTIFACT_DIR, DATA_DIR, load_config

TABLES = ["eval_params", "eval_summary", "eval_deciles", "eval_capture", "eval_roc",
          "eval_subgroups", "eval_out_of_time", "eval_auc", "eval_bootstrap", "eval_importance",
          "cohort_profile"]


def fetch(cfg) -> dict:
    from google.cloud import bigquery
    client = bigquery.Client(project=cfg["gcp_project"], location=cfg["location"])
    work = f'{cfg["gcp_project"]}.{cfg["work_dataset"]}'
    out = {}
    for t in TABLES:
        out[t] = client.query(f"SELECT * FROM `{work}.{t}`").to_dataframe().to_dict(orient="records")
    return out


def wilson(obs, n, z=1.96):
    centre = (obs + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(obs * (1 - obs) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def summary_block(row: dict, slope: float, intercept: float) -> dict:
    keys = ["n", "events", "base_rate", "mean_pred", "o_to_e", "auc", "auprc", "brier",
            "brier_skill", "ece"]
    out = {k: float(row[k]) for k in keys}
    out["n"], out["events"] = int(row["n"]), int(row["events"])
    out["cal_slope"], out["cal_intercept"] = float(slope), float(intercept)
    return out


def build(res: dict) -> dict:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    params = res["eval_params"][0]
    chosen = params["chosen_model"]
    summ = {r["variant"]: r for r in res["eval_summary"]}
    auc = {(r["split"], r["model"]): r["auc"] for r in res["eval_auc"]}
    boot = {r["model"]: r for r in res["eval_bootstrap"]}
    other = "logistic" if chosen == "gbm" else "gbm"

    def boot_entry(model):
        return {"auc": float(auc[("test", model)]), "ci_lo": float(boot[model]["ci_lo"]),
                "ci_hi": float(boot[model]["ci_hi"])}

    models = sorted({m for (_, m) in auc})
    report = {
        "data_source": "bigquery",
        "pipeline": "in-warehouse (BigQuery ML + SQL evaluation)",
        "chosen_model": chosen,
        "models_compared": models,
        "gbm_status": res.get("gbm_status", "trained and compared"),
        "calibration_method": "platt (pre-specified), fitted on validation by Newton-Raphson in SQL",
        "importance_method": res.get("importance_method", "global explanation"),
        "split_sizes": {r["split"]: int(r["n"]) for r in res.get("split_sizes", [])},
        "valid_auc": {m: float(auc[("valid", m)]) for m in models},
        "test": {
            "chosen_uncalibrated": summary_block(summ["raw"], params["cal_slope_raw"],
                                                 params["cal_intercept_raw"]),
            "chosen_platt": summary_block(summ["platt"], params["cal_slope_platt"],
                                          params["cal_intercept_platt"]),
        },
        "bootstrap_auc": {m: boot_entry(m) for m in models if m in boot},
        "bootstrap_method": f"Poisson bootstrap over patients, {int(boot[chosen]['reps'])} replicates, in SQL",
        "platt_params": {"a": params["platt_a"], "b": params["platt_b"]},
    }
    if "gbm_minus_logistic" in boot and len(models) == 2:
        d = boot["gbm_minus_logistic"]
        report["bootstrap_auc"]["difference"] = {
            "pair": "gbm - logistic",
            "estimate": float(auc[("test", "gbm")] - auc[("test", "logistic")]),
            "ci_lo": float(d["ci_lo"]), "ci_hi": float(d["ci_hi"])}

    o = res["eval_out_of_time"][0]
    report["out_of_time"] = {
        "train_years": "<=2009", "test_year": 2010, "model": "logistic",
        "before_update": {"auc": o["auc"], "n": int(o["n"]), "base_rate": o["base_rate"],
                          "mean_pred": o["mean_pred_before"], "o_to_e": o["o_to_e_before"],
                          "brier": o["brier_before"]},
        "after_intercept_update": {"auc": o["auc"], "n": int(o["n"]), "base_rate": o["base_rate"],
                                   "mean_pred": o["mean_pred_after"], "o_to_e": o["o_to_e_after"],
                                   "brier": o["brier_after"]},
        "logit_shift": o["logit_shift"],
    }
    report["subgroups"] = [
        {"group": r["grp"], "level": r["level"], "n": int(r["n"]), "base_rate": r["base_rate"],
         "auc": r["auc"], "o_to_e": r["o_to_e"]} for r in res["eval_subgroups"]]
    report["cohort_profile"] = res.get("cohort_profile", [])

    dec = pd.DataFrame(res["eval_deciles"]).sort_values("bin")
    for variant, col in [("platt", "mean_pred_platt"), ("raw", "mean_pred_raw")]:
        t = pd.DataFrame({"bin": dec["bin"], "n": dec["n"], "mean_pred": dec[col],
                          "observed": dec["observed"]})
        t["obs_lo"], t["obs_hi"] = wilson(t["observed"], t["n"])
        t.to_csv(ARTIFACT_DIR / f"calibration_{variant}.csv", index=False)

    roc = pd.DataFrame(res["eval_roc"]).sort_values("q")[["fpr", "tpr"]]
    pd.concat([pd.DataFrame({"fpr": [0.0], "tpr": [0.0]}), roc]).to_csv(ARTIFACT_DIR / "roc.csv", index=False)
    pd.DataFrame(res["eval_capture"]).sort_values("top_frac").to_csv(ARTIFACT_DIR / "capture_curve.csv", index=False)
    imp = pd.DataFrame(res["eval_importance"])
    if "std" not in imp:
        imp["std"] = 0.0
    imp.sort_values("importance", ascending=False).to_csv(ARTIFACT_DIR / "feature_importance.csv", index=False)

    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    path = DATA_DIR / "bq_results.json"
    if args.fetch:
        path.write_text(json.dumps(fetch(load_config()), default=str, indent=1))
    rep = build(json.loads(path.read_text()))
    t, b = rep["test"]["chosen_platt"], rep["bootstrap_auc"][rep["chosen_model"]]
    print(f"{rep['chosen_model']}: test AUC {b['auc']:.3f} [{b['ci_lo']:.3f}, {b['ci_hi']:.3f}]  "
          f"Brier {t['brier']:.4f}  slope {t['cal_slope']:.2f}  O/E {t['o_to_e']:.2f}")


if __name__ == "__main__":
    main()

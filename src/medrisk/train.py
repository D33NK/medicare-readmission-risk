"""Train, calibrate, and evaluate 30-day readmission models.

    python -m medrisk.train                  # uses data/model_table.parquet

Protocol (fixed before looking at test results):
  * train split  -> fit models
  * valid split  -> choose model by AUC, fit Platt recalibration (primary) and isotonic (sensitivity)
  * test split   -> report once: AUC with patient-clustered bootstrap CI, Brier, calibration
  * out-of-time  -> refit on <=2009, score 2010 test patients, then update the intercept on 2010 valid
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import metrics as M
from .config import ARTIFACT_DIR, DATA_DIR, load_config

META = ["stay_id", "person_id", "dis_year", "split", "readmit_30d"]
LABEL = "readmit_30d"
CATEGORICAL = ["race_concept"]


# ---------------------------------------------------------------- features
def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    df["race_concept"] = df["race_concept"].astype(str)
    dummies = pd.get_dummies(df[CATEGORICAL], prefix=CATEGORICAL, drop_first=True, dtype=float)
    feats = [c for c in df.columns if c not in META + CATEGORICAL]
    X = pd.concat([df[feats].astype(float), dummies], axis=1)
    return X, feats + list(dummies.columns)


def count_columns(cols: list[str]) -> list[str]:
    return [c for c in cols if c.startswith(("prior_", "n_")) or c in ("los_days", "days_since_last_ip")]


def _log_counts(X, idx):
    X = np.array(X, dtype=float, copy=True)
    X[:, idx] = np.log1p(np.clip(X[:, idx], 0, None))
    return X


def make_logreg(cols: list[str]) -> Pipeline:
    idx = [cols.index(c) for c in count_columns(cols)]
    return Pipeline([
        ("log", FunctionTransformer(_log_counts, kw_args={"idx": idx})),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=5000)),
    ])


def make_gbm(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=600, max_leaf_nodes=31, min_samples_leaf=100,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
        n_iter_no_change=30, random_state=seed)


# ---------------------------------------------------------------- calibration
@dataclass
class Platt:
    a: float = 0.0
    b: float = 1.0

    def fit(self, p, y):
        lp = M._logit(p)
        self.a, self.b = M._fit_logistic(lp, np.asarray(y, float))
        return self

    def __call__(self, p):
        return expit(self.a + self.b * M._logit(p))


def intercept_update(p, y) -> float:
    """Recalibration-in-the-large: shift the logit so mean prediction matches the new base rate."""
    return M.calibration_intercept_slope(y, p)["cal_intercept"]


# ---------------------------------------------------------------- main
def main() -> None:
    cfg = load_config()
    seed, n_boot = cfg["model"]["random_state"], cfg["model"]["n_bootstrap"]
    ARTIFACT_DIR.mkdir(exist_ok=True)
    source = (DATA_DIR / "SOURCE").read_text().strip() if (DATA_DIR / "SOURCE").exists() else "unknown"

    df = pd.read_parquet(DATA_DIR / "model_table.parquet")
    X, cols = prepare(df)
    y = df[LABEL].to_numpy()
    sp = df["split"].to_numpy()
    tr, va, te = sp == "train", sp == "valid", sp == "test"
    print(f"stays: train {tr.sum():,}  valid {va.sum():,}  test {te.sum():,}  | base rate {y.mean():.3f}")

    # 1) fit candidates on train, compare on valid
    models = {"logistic": make_logreg(cols), "gbm": make_gbm(seed)}
    p_valid, p_test = {}, {}
    for name, m in models.items():
        m.fit(X[tr].to_numpy(), y[tr])
        p_valid[name] = m.predict_proba(X[va].to_numpy())[:, 1]
        p_test[name] = m.predict_proba(X[te].to_numpy())[:, 1]
        print(f"  {name:9s} valid AUC {roc_auc_score(y[va], p_valid[name]):.4f}")
    chosen = max(models, key=lambda k: roc_auc_score(y[va], p_valid[k]))
    print(f"chosen on valid: {chosen}")

    # 2) recalibrate on valid (Platt primary, isotonic as a sensitivity check)
    platt = Platt().fit(p_valid[chosen], y[va])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=M.EPS, y_max=1 - M.EPS).fit(p_valid[chosen], y[va])
    p_raw = p_test[chosen]
    p_cal = platt(p_raw)
    p_iso = iso.predict(p_raw)

    # 3) test-set report
    yt = y[te]
    boot = M.cluster_bootstrap_auc(yt, {"gbm": p_test["gbm"], "logistic": p_test["logistic"]},
                                   df.loc[te, "person_id"], n_boot=n_boot, seed=seed)
    report = {
        "data_source": source,
        "chosen_model": chosen,
        "calibration_method": "platt (pre-specified); isotonic reported as sensitivity",
        "split_sizes": {"train": int(tr.sum()), "valid": int(va.sum()), "test": int(te.sum())},
        "test": {
            "chosen_uncalibrated": M.summary(yt, p_raw),
            "chosen_platt": M.summary(yt, p_cal),
            "chosen_isotonic": M.summary(yt, p_iso),
            "logistic_uncalibrated": M.summary(yt, p_test["logistic"]),
        },
        "bootstrap_auc": boot,
        "platt_params": {"a": platt.a, "b": platt.b},
        "importance_method": "permutation importance on the validation split (drop in AUC)",
    }

    # 4) out-of-time: train on <=2009, test on 2010 patients never seen in training
    oot = {}
    tr_old, va_old = tr & (df["dis_year"] <= 2009).to_numpy(), va & (df["dis_year"] <= 2009).to_numpy()
    te_new, va_new = te & (df["dis_year"] == 2010).to_numpy(), va & (df["dis_year"] == 2010).to_numpy()
    if te_new.sum() > 200 and tr_old.sum() > 1000:
        m_old = make_gbm(seed) if chosen == "gbm" else make_logreg(cols)
        m_old.fit(X[tr_old].to_numpy(), y[tr_old])
        pl_old = Platt().fit(m_old.predict_proba(X[va_old].to_numpy())[:, 1], y[va_old])
        p_new = pl_old(m_old.predict_proba(X[te_new].to_numpy())[:, 1])
        shift = intercept_update(pl_old(m_old.predict_proba(X[va_new].to_numpy())[:, 1]), y[va_new])
        p_new_upd = expit(M._logit(p_new) + shift)
        oot = {"train_years": "<=2009", "test_year": 2010,
               "before_update": M.summary(y[te_new], p_new),
               "after_intercept_update": M.summary(y[te_new], p_new_upd),
               "logit_shift": float(shift)}
        print(f"out-of-time AUC {oot['before_update']['auc']:.4f}  O/E {oot['before_update']['o_to_e']:.2f}"
              f" -> after update O/E {oot['after_intercept_update']['o_to_e']:.2f}")
    report["out_of_time"] = oot

    # 5) subgroups (test, calibrated)
    test_df = df.loc[te, ["stay_id", "person_id", "dis_year", "age", "female", LABEL]].copy()
    test_df["p_raw"], test_df["p"] = p_raw, p_cal
    test_df["age_band"] = pd.cut(test_df["age"], [0, 64, 74, 84, 200],
                                 labels=["<65", "65-74", "75-84", "85+"]).astype(str)
    test_df["sex"] = np.where(test_df["female"] == 1, "female", "male")
    sub = []
    for col in ["age_band", "sex", "dis_year"]:
        for lvl, g in test_df.groupby(col):
            if g[LABEL].nunique() < 2 or len(g) < 200:
                continue
            s = M.summary(g[LABEL], g["p"])
            sub.append({"group": col, "level": str(lvl), "n": s["n"], "base_rate": s["base_rate"],
                        "auc": s["auc"], "o_to_e": s["o_to_e"]})
    report["subgroups"] = sub

    # 6) explanation: permutation importance on valid (never test), plus logistic coefficients
    imp = permutation_importance(models[chosen], X[va].to_numpy(), y[va], scoring="roc_auc",
                                 n_repeats=3, random_state=seed, n_jobs=-1)
    importance = (pd.DataFrame({"feature": cols, "importance": imp.importances_mean,
                                "std": imp.importances_std})
                  .sort_values("importance", ascending=False))
    lr = models["logistic"]
    names = list(cols) + [f"missing_{cols[i]}" for i in lr.named_steps["impute"].indicator_.features_]
    coefs = pd.DataFrame({"feature": names, "coef_per_sd": lr.named_steps["clf"].coef_[0]}) \
        .sort_values("coef_per_sd", key=np.abs, ascending=False)

    # 7) write artifacts
    fpr, tpr, _ = roc_curve(yt, p_cal)
    step = max(1, len(fpr) // 400)
    pd.DataFrame({"fpr": fpr[::step], "tpr": tpr[::step]}).to_csv(ARTIFACT_DIR / "roc.csv", index=False)
    M.reliability_table(yt, p_cal).to_csv(ARTIFACT_DIR / "calibration_platt.csv", index=False)
    M.reliability_table(yt, p_raw).to_csv(ARTIFACT_DIR / "calibration_raw.csv", index=False)
    M.capture_at_k(yt, p_cal, fracs=np.round(np.arange(0.01, 0.51, 0.01), 2)) \
        .to_csv(ARTIFACT_DIR / "capture_curve.csv", index=False)
    importance.to_csv(ARTIFACT_DIR / "feature_importance.csv", index=False)
    coefs.to_csv(ARTIFACT_DIR / "logistic_coefficients.csv", index=False)
    test_df.to_parquet(ARTIFACT_DIR / "test_predictions.parquet", index=False)
    joblib.dump({"model": models[chosen], "platt": platt, "columns": cols}, ARTIFACT_DIR / "model.joblib")
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(report, indent=2))

    t = report["test"]["chosen_platt"]
    b = boot[chosen]
    print(f"\nTEST ({chosen}, Platt): AUC {b['auc']:.3f} [{b['ci_lo']:.3f}, {b['ci_hi']:.3f}]  "
          f"Brier {t['brier']:.4f}  slope {t['cal_slope']:.2f}  intercept {t['cal_intercept']:+.2f}  "
          f"O/E {t['o_to_e']:.2f}")
    d = boot["difference"]
    print(f"AUC difference {d['pair']}: {d['estimate']:+.4f} [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}]")
    print(f"artifacts written to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()

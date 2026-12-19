"""Discrimination and calibration metrics, plus a patient-clustered bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

EPS = 1e-6


def _logit(p):
    return logit(np.clip(p, EPS, 1 - EPS))


def _fit_logistic(x: np.ndarray, y: np.ndarray, offset: np.ndarray | None = None,
                  fit_slope: bool = True, iters: int = 50) -> np.ndarray:
    """Newton-Raphson for y ~ a + b*x (+ offset). Returns [a, b]; b fixed at 0 if not fit_slope."""
    X = np.column_stack([np.ones_like(x), x]) if fit_slope else np.ones((len(x), 1))
    off = np.zeros_like(x) if offset is None else offset
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = expit(X @ beta + off)
        w = mu * (1 - mu) + 1e-12
        step = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta if fit_slope else np.array([beta[0], 0.0])


def calibration_intercept_slope(y, p) -> dict:
    """Calibration-in-the-large (intercept with slope fixed at 1) and calibration slope.
    Perfect calibration: intercept 0, slope 1. Slope < 1 means predictions are too extreme."""
    y, lp = np.asarray(y, float), _logit(np.asarray(p, float))
    citl = _fit_logistic(lp, y, offset=lp, fit_slope=False)[0]
    _, slope = _fit_logistic(lp, y)
    return {"cal_intercept": float(citl), "cal_slope": float(slope)}


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Quantile bins of predicted risk with observed rate and a Wilson 95% interval."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False) + 1
    g = df.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"))
    z = 1.96
    n, ph = g["n"], g["observed"]
    centre = (ph + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    g["obs_lo"], g["obs_hi"] = centre - half, centre + half
    return g.reset_index()


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    t = reliability_table(y, p, n_bins)
    return float(np.sum(t["n"] * np.abs(t["observed"] - t["mean_pred"])) / t["n"].sum())


def capture_at_k(y, p, fracs=(0.05, 0.10, 0.20, 0.30)) -> pd.DataFrame:
    """If you can intervene on the top k% by predicted risk: precision, share of all events caught, lift."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(-p, kind="stable")
    base = y.mean()
    rows = []
    for f in fracs:
        k = max(1, int(round(f * len(y))))
        hit = y[order[:k]]
        rows.append({"top_frac": f, "n_flagged": k, "precision": hit.mean(),
                     "recall": hit.sum() / max(y.sum(), 1), "lift": hit.mean() / base})
    return pd.DataFrame(rows)


def summary(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    base = y.mean()
    brier = brier_score_loss(y, p)
    out = {
        "n": int(len(y)), "events": int(y.sum()), "base_rate": float(base),
        "mean_pred": float(p.mean()), "o_to_e": float(y.sum() / p.sum()),
        "auc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
        "brier": float(brier),
        "brier_skill": float(1 - brier / (base * (1 - base))),   # vs predicting the base rate
        "ece": expected_calibration_error(y, p),
    }
    out.update(calibration_intercept_slope(y, p))
    return out


def cluster_bootstrap_auc(y, preds: dict[str, np.ndarray], groups, n_boot: int = 500,
                          seed: int = 0) -> dict:
    """Bootstrap that resamples patients, not rows: patients with several stays are correlated.
    Implemented as integer weights per patient (equivalent to resampling, much faster)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    codes, uniq = pd.factorize(np.asarray(groups))
    n_g = len(uniq)
    names = list(preds)
    draws = {k: [] for k in names}
    for _ in range(n_boot):
        w_g = rng.multinomial(n_g, np.full(n_g, 1 / n_g))
        w = w_g[codes]
        keep = w > 0
        for k in names:
            draws[k].append(roc_auc_score(y[keep], preds[k][keep], sample_weight=w[keep]))
    res = {}
    for k in names:
        a = np.array(draws[k])
        res[k] = {"auc": float(roc_auc_score(y, preds[k])),
                  "ci_lo": float(np.percentile(a, 2.5)), "ci_hi": float(np.percentile(a, 97.5))}
    if len(names) == 2:
        d = np.array(draws[names[0]]) - np.array(draws[names[1]])
        res["difference"] = {"pair": f"{names[0]} - {names[1]}",
                             "estimate": res[names[0]]["auc"] - res[names[1]]["auc"],
                             "ci_lo": float(np.percentile(d, 2.5)),
                             "ci_hi": float(np.percentile(d, 97.5))}
    return res

#!/usr/bin/env python3
"""Multi-Model Pure No-Prior Ensemble & RPS-Optimized Calibration.

Model families (ALL 100% zero bookmaker odds):
  1. Analytical Dixon-Coles (temperature-scaled on Val)
  2. Ordinal Cumulative Logistic Regression (proportional odds, tailored to RPS)
  3. Multi-Seed Regularized CatBoost (oblivious trees, 5-seed bag)
  4. Regularized HistGradientBoostingClassifier (asymmetric histogram trees)

Strictly temporal splits:
  - TRAIN: Date < 2023-08-01
  - VAL:   2023-08-01 <= Date < 2025-08-01  (hyperparams, weights, calibration, Kelly tuning)
  - TEST:  Date >= 2025-08-01               (untouched final evaluation, refit on < 2025-08-01)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from experiments import apply_dirichlet_calibration, fit_dirichlet_calibration  # noqa: E402

SEEDS_CB = [42, 101, 202, 303, 404]


# ─────────────────────────────────────────────────────────────────────────────
# Proper Scoring Rules & Calibration Metrics
# ─────────────────────────────────────────────────────────────────────────────
def rps_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    onehot = np.eye(3)[y]
    cum_p = np.cumsum(p, axis=1)[:, :2]
    cum_y = np.cumsum(onehot, axis=1)[:, :2]
    return float(np.mean(np.mean((cum_p - cum_y) ** 2, axis=1)))


def log_loss_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def ece_score(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Class-averaged Expected Calibration Error (lower is better)."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    class_eces = []
    for c in range(3):
        pc = p[:, c]
        yc = (y == c).astype(float)
        ece_c = 0.0
        for b in range(n_bins):
            lo, hi = bins[b], bins[b + 1]
            mask = (pc >= lo) & (pc < hi if b < n_bins - 1 else pc <= hi)
            if mask.any():
                ece_c += (mask.sum() / len(y)) * abs(float(yc[mask].mean()) - float(pc[mask].mean()))
        class_eces.append(ece_c)
    return float(np.mean(class_eces))


def apply_temp_scaling(probs: np.ndarray, temp: float) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    log_p = np.log(p) / max(float(temp), 0.1)
    log_p -= log_p.max(axis=1, keepdims=True)
    e = np.exp(log_p)
    return e / e.sum(axis=1, keepdims=True)


def fit_temp_scaling(y_true: np.ndarray, probs: np.ndarray) -> float:
    def obj(t_arr):
        return rps_score(y_true, apply_temp_scaling(probs, float(t_arr[0])))
    res = minimize(obj, x0=[1.0], bounds=[(0.4, 3.0)], method="L-BFGS-B")
    return float(res.x[0])


# ─────────────────────────────────────────────────────────────────────────────
# Model 1: Analytical Dixon-Coles
# ─────────────────────────────────────────────────────────────────────────────
def extract_dc_probs(X: pd.DataFrame, prefer_prefix: list[str] | None = None) -> tuple[np.ndarray, str]:
    cands = prefer_prefix or ["dc_xg", "dc_sxg", "dc"]
    for pref in cands:
        cols = [f"{pref}_pH", f"{pref}_pD", f"{pref}_pA"]
        if all(c in X.columns for c in cols):
            arr = X[cols].to_numpy(dtype=float)
            arr = np.clip(np.nan_to_num(arr, nan=1.0 / 3.0), 1e-6, 1.0)
            arr = arr / arr.sum(axis=1, keepdims=True)
            return arr, pref
    raise ValueError("No analytical Dixon-Coles probability columns found.")


# ─────────────────────────────────────────────────────────────────────────────
# Model 2: Ordinal Cumulative Logistic Regression (Proportional Odds)
# ─────────────────────────────────────────────────────────────────────────────
def _build_ordinal_features(X: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=X.index)
    for pref in ["dc", "dc_sxg", "dc_xg"]:
        cols = [f"{pref}_pH", f"{pref}_pD", f"{pref}_pA"]
        if all(c in X.columns for c in cols):
            ph = np.clip(X[cols[0]].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
            pa = np.clip(X[cols[2]].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
            out[f"{pref}_logit_h"] = np.log(ph / (1.0 - ph))
            out[f"{pref}_logit_a"] = np.log(pa / (1.0 - pa))
            out[f"{pref}_att_diff"] = X[f"{pref}_att_diff"].to_numpy(dtype=float)
            out[f"{pref}_def_diff"] = X[f"{pref}_def_diff"].to_numpy(dtype=float)
    keep_direct = [
        "opi_diff", "opi_home_mom5", "opi_away_mom5",
        "elo_slow_diff", "elo_fast_diff", "elo_mom_diff",
        "pts_e15_diff", "gd_e15_diff", "st_f_e15_diff", "st_a_e15_diff",
        "sh_ratio_e15_diff", "ht_gd_e15_diff", "excess_pts_e15_diff",
        "season_ppg_diff", "season_gd_pg_diff", "rest_days_diff",
        "home_prev_red", "away_prev_red", "home_promoted", "away_promoted",
        "log_mv_ratio", "log_mv_weighted_ratio",
        "all_comp_rest_diff", "matches_14d_diff", "europe_fatigue_diff",
        "us_npxgd_diff_15", "us_xpts_diff_15", "us_finishing_luck_diff_10",
    ]
    for c in keep_direct:
        if c in X.columns:
            out[c] = X[c].to_numpy(dtype=float)
    return out


class OrdinalLogReg:
    def __init__(self, C: float = 0.03):
        self.C = C
        self.pipe1 = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=C, max_iter=500)),
        ])
        self.pipe2 = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=C, max_iter=500)),
        ])

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        y1 = (y >= 1).astype(int)  # Draw or Away
        y2 = (y >= 2).astype(int)  # Away
        self.pipe1.fit(X, y1)
        self.pipe2.fit(X, y2)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p_ge1 = self.pipe1.predict_proba(X)[:, 1]
        p_ge2 = self.pipe2.predict_proba(X)[:, 1]
        p_ge2 = np.minimum(p_ge2, p_ge1)
        p_h = np.clip(1.0 - p_ge1, 1e-4, 1.0)
        p_d = np.clip(p_ge1 - p_ge2, 1e-4, 1.0)
        p_a = np.clip(p_ge2, 1e-4, 1.0)
        p = np.column_stack([p_h, p_d, p_a])
        return p / p.sum(axis=1, keepdims=True)


def tune_and_fit_ordinal(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray):
    Xo_tr = _build_ordinal_features(X_tr)
    Xo_va = _build_ordinal_features(X_va)
    best_c, best_rps, best_p = 0.03, 99.0, None
    for c in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        m = OrdinalLogReg(C=c).fit(Xo_tr, y_tr)
        pv = m.predict_proba(Xo_va)
        r = rps_score(y_va, pv)
        if r < best_rps:
            best_rps, best_c, best_p = r, c, pv
    return best_c, best_p, best_rps


# ─────────────────────────────────────────────────────────────────────────────
# Model 3: Multi-Seed Regularized CatBoost
# ─────────────────────────────────────────────────────────────────────────────
def tune_catboost_single(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray):
    best_cfg = None
    best_rps = 99.0
    best_iter = 150
    for depth in [3, 4]:
        for l2 in [15, 30, 60]:
            for lr in [0.02, 0.03]:
                m = CatBoostClassifier(
                    iterations=600,
                    learning_rate=lr,
                    depth=depth,
                    l2_leaf_reg=l2,
                    loss_function="MultiClass",
                    eval_metric="MultiClass",
                    random_seed=42,
                    verbose=0,
                    allow_writing_files=False,
                )
                m.fit(Pool(X_tr, y_tr), eval_set=Pool(X_va, y_va), early_stopping_rounds=45, verbose=False)
                pv = m.predict_proba(X_va)
                r = rps_score(y_va, pv)
                if r < best_rps:
                    best_rps = r
                    best_cfg = {"depth": depth, "l2_leaf_reg": l2, "learning_rate": lr}
                    best_iter = max(int(m.get_best_iteration() or 120), 40)
    return best_cfg, best_iter, best_rps


def fit_catboost_bag(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_pred: pd.DataFrame,
    cfg: dict,
    iterations: int,
    seeds: list[int] = SEEDS_CB,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mean_probs, seed_stack [S, N, 3], feature_importance)."""
    stack = []
    imps = []
    for sd in seeds:
        m = CatBoostClassifier(
            iterations=iterations,
            learning_rate=cfg["learning_rate"],
            depth=cfg["depth"],
            l2_leaf_reg=cfg["l2_leaf_reg"],
            loss_function="MultiClass",
            random_seed=sd,
            verbose=0,
            allow_writing_files=False,
        )
        m.fit(X_tr, y_tr)
        stack.append(m.predict_proba(X_pred))
        imps.append(m.get_feature_importance())
    stack_arr = np.stack(stack, axis=0)
    mean_p = stack_arr.mean(axis=0)
    mean_imp = np.mean(imps, axis=0)
    return mean_p, stack_arr, mean_imp


# ─────────────────────────────────────────────────────────────────────────────
# Model 4: Regularized HistGradientBoostingClassifier (Asymmetric Trees)
# ─────────────────────────────────────────────────────────────────────────────
def tune_hgb(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray):
    best_cfg, best_rps, best_p = None, 99.0, None
    for depth in [3, 4]:
        for min_leaf in [30, 50, 80]:
            for l2 in [10.0, 30.0, 60.0]:
                for max_iter in [80, 140, 220]:
                    m = HistGradientBoostingClassifier(
                        max_iter=max_iter,
                        learning_rate=0.02,
                        max_depth=depth,
                        min_samples_leaf=min_leaf,
                        l2_regularization=l2,
                        random_state=42,
                        early_stopping=False,
                    )
                    m.fit(X_tr, y_tr)
                    pv = m.predict_proba(X_va)
                    r = rps_score(y_va, pv)
                    if r < best_rps:
                        best_rps = r
                        best_p = pv
                        best_cfg = {
                            "max_depth": depth,
                            "min_samples_leaf": min_leaf,
                            "l2_regularization": l2,
                            "max_iter": max_iter,
                        }
    return best_cfg, best_p, best_rps


def fit_hgb(X_tr: pd.DataFrame, y_tr: np.ndarray, X_pred: pd.DataFrame, cfg: dict) -> np.ndarray:
    m = HistGradientBoostingClassifier(
        max_iter=cfg["max_iter"],
        learning_rate=0.02,
        max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"],
        l2_regularization=cfg["l2_regularization"],
        random_state=42,
        early_stopping=False,
    )
    m.fit(X_tr, y_tr)
    return m.predict_proba(X_pred)


# ─────────────────────────────────────────────────────────────────────────────
# RPS-Optimal Convex Ensemble + Calibration + Epistemic Uncertainty
# ─────────────────────────────────────────────────────────────────────────────
def optimize_ensemble_weights(y_va: np.ndarray, probs_list: list[np.ndarray], l2_div: float = 0.0005) -> np.ndarray:
    k = len(probs_list)
    stack = np.stack(probs_list, axis=0)  # [K, N, 3]

    def obj(w):
        w_n = np.maximum(w, 0.0)
        s = w_n.sum()
        if s <= 0:
            return 1.0
        w_n = w_n / s
        blend = np.tensordot(w_n, stack, axes=(0, 0))
        return rps_score(y_va, blend) + l2_div * float(np.sum(w_n ** 2))

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * k
    res = minimize(obj, x0=np.ones(k) / k, method="SLSQP", bounds=bounds, constraints=cons)
    w_opt = np.maximum(res.x, 0.0)
    return w_opt / w_opt.sum()


def compute_epistemic_sigma(
    probs_list: list[np.ndarray],
    weights: np.ndarray,
    cb_seed_stack: np.ndarray | None = None,
    cb_idx: int = 2,
) -> np.ndarray:
    """Weighted std across diverse model families + CatBoost multi-seed variance."""
    stack = np.stack(probs_list, axis=0)  # [K, N, 3]
    mean_p = np.tensordot(weights, stack, axes=(0, 0))  # [N, 3]
    var_models = np.tensordot(weights, (stack - mean_p[None, :, :]) ** 2, axes=(0, 0))
    if cb_seed_stack is not None and cb_idx < len(weights):
        var_seeds = cb_seed_stack.var(axis=0) * float(weights[cb_idx])
        var_tot = var_models + var_seeds
    else:
        var_tot = var_models
    return np.sqrt(np.maximum(var_tot, 1e-8))


def fit_eval_ensemble(
    X_full: pd.DataFrame,
    y_full: np.ndarray,
    feat_cols: list[str],
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    te_mask: np.ndarray,
    allow_dirichlet: bool = False,
    locked_params: dict | None = None,
) -> dict:
    """Full zero-leakage train/val selection -> refit on (train+val) -> test evaluation."""
    X_tr = X_full.loc[tr_mask, feat_cols].reset_index(drop=True)
    y_tr = y_full[tr_mask]
    X_va = X_full.loc[va_mask, feat_cols].reset_index(drop=True)
    y_va = y_full[va_mask]

    trva_mask = tr_mask | va_mask
    X_trva = X_full.loc[trva_mask, feat_cols].reset_index(drop=True)
    y_trva = y_full[trva_mask]
    X_te = X_full.loc[te_mask, feat_cols].reset_index(drop=True)
    y_te = y_full[te_mask]

    # 1. Analytical Dixon-Coles
    dc_va_raw, dc_pref = extract_dc_probs(X_va)
    dc_te_raw, _ = extract_dc_probs(X_te, prefer_prefix=[dc_pref])
    dc_temp = fit_temp_scaling(y_va, dc_va_raw)
    dc_va = apply_temp_scaling(dc_va_raw, dc_temp)
    dc_te = apply_temp_scaling(dc_te_raw, dc_temp)

    # 2. Ordinal Cumulative Logistic Regression
    if locked_params and "ord_C" in locked_params:
        ord_c = float(locked_params["ord_C"])
        ord_va = OrdinalLogReg(C=ord_c).fit(_build_ordinal_features(X_tr), y_tr).predict_proba(_build_ordinal_features(X_va))
    else:
        ord_c, ord_va, _ = tune_and_fit_ordinal(X_tr, y_tr, X_va, y_va)
    ord_refit = OrdinalLogReg(C=ord_c).fit(_build_ordinal_features(X_trva), y_trva)
    ord_te = ord_refit.predict_proba(_build_ordinal_features(X_te))

    # 3. Multi-Seed CatBoost
    if locked_params and "cb_cfg" in locked_params:
        cb_raw = dict(locked_params["cb_cfg"])
        cb_iter = int(cb_raw.pop("iterations"))
        cb_cfg = cb_raw
    else:
        cb_cfg, cb_iter, _ = tune_catboost_single(X_tr, y_tr, X_va, y_va)
    cb_va, cb_va_seeds, _ = fit_catboost_bag(X_tr, y_tr, X_va, cb_cfg, cb_iter)
    cb_te, cb_te_seeds, cb_imp = fit_catboost_bag(X_trva, y_trva, X_te, cb_cfg, cb_iter)

    # 4. HistGradientBoostingClassifier
    if locked_params and "hgb_cfg" in locked_params:
        hgb_cfg = dict(locked_params["hgb_cfg"])
        hgb_va = fit_hgb(X_tr, y_tr, X_va, hgb_cfg)
    else:
        hgb_cfg, hgb_va, _ = tune_hgb(X_tr, y_tr, X_va, y_va)
    hgb_te = fit_hgb(X_trva, y_trva, X_te, hgb_cfg)

    names = [f"dixon_coles_{dc_pref}", "ordinal_logreg", "catboost_5seed", "hist_gbm"]
    va_list = [dc_va, ord_va, cb_va, hgb_va]
    te_list = [dc_te, ord_te, cb_te, hgb_te]

    weights = optimize_ensemble_weights(y_va, va_list, l2_div=0.0005)
    ens_va_raw = np.tensordot(weights, np.stack(va_list, axis=0), axes=(0, 0))
    ens_te_raw = np.tensordot(weights, np.stack(te_list, axis=0), axes=(0, 0))

    # Temperature vs optional Dirichlet calibration evaluated strictly on Val
    rps_va_raw = rps_score(y_va, ens_va_raw)
    t_ens = fit_temp_scaling(y_va, ens_va_raw)
    ens_va_t = apply_temp_scaling(ens_va_raw, t_ens)
    rps_va_t = rps_score(y_va, ens_va_t)

    cal_mode = "none"
    ens_va = ens_va_raw
    ens_te = ens_te_raw
    if allow_dirichlet:
        d_alpha, d_w = fit_dirichlet_calibration(y_va, ens_va_raw, l2=1e-2)
        ens_va_d = apply_dirichlet_calibration(ens_va_raw, d_alpha, d_w)
        rps_va_d = rps_score(y_va, ens_va_d)
        if rps_va_t < rps_va_raw - 1e-5 and rps_va_t <= rps_va_d:
            cal_mode = f"temperature(T={t_ens:.3f})"
            ens_va = ens_va_t
            ens_te = apply_temp_scaling(ens_te_raw, t_ens)
        elif rps_va_d < rps_va_raw - 1e-5:
            cal_mode = f"dirichlet(w={d_w:.3f})"
            ens_va = ens_va_d
            ens_te = apply_dirichlet_calibration(ens_te_raw, d_alpha, d_w)
    else:
        if rps_va_t < rps_va_raw - 1e-5:
            cal_mode = f"temperature(T={t_ens:.3f})"
            ens_va = ens_va_t
            ens_te = apply_temp_scaling(ens_te_raw, t_ens)

    sigma_va = compute_epistemic_sigma(va_list, weights, cb_seed_stack=cb_va_seeds, cb_idx=2)
    sigma_te = compute_epistemic_sigma(te_list, weights, cb_seed_stack=cb_te_seeds, cb_idx=2)

    # Feature importance top 15 from CatBoost bag on full <2025-08-01
    imp_df = sorted(
        [(feat_cols[i], round(float(cb_imp[i]), 4)) for i in range(len(feat_cols))],
        key=lambda x: x[1],
        reverse=True,
    )

    return {
        "names": names,
        "weights": {names[i]: round(float(weights[i]), 4) for i in range(len(names))},
        "cal_mode": cal_mode,
        "dc_prefix": dc_pref,
        "dc_temp": round(dc_temp, 4),
        "ord_C": ord_c,
        "cb_cfg": {**cb_cfg, "iterations": cb_iter},
        "hgb_cfg": hgb_cfg,
        "val_models": {names[i]: va_list[i] for i in range(len(names))},
        "test_models": {names[i]: te_list[i] for i in range(len(names))},
        "ens_va_raw": ens_va_raw,
        "ens_te_raw": ens_te_raw,
        "ens_va": ens_va,
        "ens_te": ens_te,
        "sigma_va": sigma_va,
        "sigma_te": sigma_te,
        "cb_imp_top15": imp_df[:15],
    }

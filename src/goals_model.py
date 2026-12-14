#!/usr/bin/env python3
"""Poisson Goal-Prediction Models & Calibrated Dixon-Coles Scoreline Matrix.

Estimates expected goals (lam_h, lam_a) directly via Poisson regression instead
of classifying 1X2 directly:
  - GoalModel A: CatBoostRegressor(loss='Poisson') (+ HistGBM Poisson blend) on (FTHG, FTAG)
  - GoalModel B: Hybrid denoised xG target (0.55*npxG + 0.45*Goals / 0.50*sXG + 0.50*Goals)
  - GoalModel C: Decomposed Open-Play + Set-Piece + empirical Penalty rate

Converts (lam_h, lam_a) via a vectorized 0..9 x 0..9 Dixon-Coles matrix into:
  - 1X2 probabilities (pH, pD, pA) calibrated with (rho, temp) strictly on Validation
  - Over 2.5 probability (p_over25)
  - BTTS probability (p_btts)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from scipy.optimize import minimize
from scipy.special import gammaln
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from no_prior_models import ece_score, log_loss_score, rps_score  # noqa: E402

SEEDS_GOALS = [42, 101, 202]


def scoreline_matrix_to_probs(
    lam_h: np.ndarray,
    lam_a: np.ndarray,
    rho: float = -0.05,
    temp: float = 1.0,
    max_goals: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Dixon-Coles 0..max_goals x 0..max_goals matrix -> (p_1x2, p_over25, p_btts)."""
    lh = np.clip(np.asarray(lam_h, dtype=float), 0.05, 6.0)
    la = np.clip(np.asarray(lam_a, dtype=float), 0.05, 6.0)
    k = np.arange(max_goals + 1, dtype=float)
    lg = gammaln(k + 1.0)

    # [N, K]
    ph_k = np.exp(-lh[:, None] + k[None, :] * np.log(lh[:, None]) - lg[None, :])
    pa_k = np.exp(-la[:, None] + k[None, :] * np.log(la[:, None]) - lg[None, :])
    # [N, K, K]
    mat = ph_k[:, :, None] * pa_k[:, None, :]

    r = float(rho)
    if r != 0.0:
        mat[:, 0, 0] *= np.maximum(1.0 - lh * la * r, 1e-6)
        mat[:, 0, 1] *= np.maximum(1.0 + lh * r, 1e-6)
        mat[:, 1, 0] *= np.maximum(1.0 + la * r, 1e-6)
        mat[:, 1, 1] *= np.maximum(1.0 - r, 1e-6)

    mat_sum = np.maximum(mat.sum(axis=(1, 2), keepdims=True), 1e-12)
    mat = mat / mat_sum

    grid_h, grid_a = np.meshgrid(np.arange(max_goals + 1), np.arange(max_goals + 1), indexing="ij")
    mask_h = grid_h > grid_a
    mask_d = grid_h == grid_a
    mask_a = grid_h < grid_a
    mask_o25 = (grid_h + grid_a) >= 3
    mask_btts = (grid_h >= 1) & (grid_a >= 1)

    p_h = mat[:, mask_h].sum(axis=1)
    p_d = mat[:, mask_d].sum(axis=1)
    p_a = mat[:, mask_a].sum(axis=1)
    p_1x2 = np.clip(np.column_stack([p_h, p_d, p_a]), 1e-8, 1.0)
    p_1x2 /= p_1x2.sum(axis=1, keepdims=True)

    # Temperature scaling on 1X2 logits to correct overdispersion (e.g. Eredivisie)
    t = float(temp)
    if abs(t - 1.0) > 1e-4:
        lp = np.log(p_1x2) / max(t, 0.25)
        lp -= lp.max(axis=1, keepdims=True)
        e = np.exp(lp)
        p_1x2 = e / e.sum(axis=1, keepdims=True)

    p_over25 = np.clip(mat[:, mask_o25].sum(axis=1), 1e-6, 1.0 - 1e-6)
    p_btts = np.clip(mat[:, mask_btts].sum(axis=1), 1e-6, 1.0 - 1e-6)
    return p_1x2, p_over25, p_btts


def fit_matrix_calibrator(y_1x2_va: np.ndarray, lam_h_va: np.ndarray, lam_a_va: np.ndarray) -> tuple[float, float]:
    """Fit Dixon-Coles (rho, temp) strictly on Validation minimizing 1X2 RPS."""
    def obj(params):
        rho, temp = float(params[0]), float(params[1])
        p_1x2, _, _ = scoreline_matrix_to_probs(lam_h_va, lam_a_va, rho=rho, temp=temp)
        return rps_score(y_1x2_va, p_1x2)

    res = minimize(
        obj,
        x0=[-0.04, 1.0],
        bounds=[(-0.18, 0.18), (0.60, 1.80)],
        method="L-BFGS-B",
    )
    return float(res.x[0]), float(res.x[1])


def tune_poisson_cb(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray) -> tuple[dict, int]:
    best_cfg = {"depth": 3, "l2_leaf_reg": 30, "learning_rate": 0.02}
    best_iter = 180
    best_loss = 1e18
    for depth in [3, 4]:
        for l2 in [15, 30, 60]:
            m = CatBoostRegressor(
                iterations=600,
                learning_rate=0.02,
                depth=depth,
                l2_leaf_reg=l2,
                loss_function="Poisson",
                eval_metric="Poisson",
                random_seed=42,
                verbose=0,
                allow_writing_files=False,
            )
            m.fit(Pool(X_tr, y_tr), eval_set=Pool(X_va, y_va), early_stopping_rounds=45, verbose=False)
            pred = np.clip(m.predict(X_va), 0.02, 8.0)
            # Poisson deviance (ignoring constant)
            dev = float(np.mean(pred - y_va * np.log(pred + 1e-12)))
            if dev < best_loss:
                best_loss = dev
                best_cfg = {"depth": depth, "l2_leaf_reg": l2, "learning_rate": 0.02}
                best_iter = max(int(m.get_best_iteration() or 120), 40)
    return best_cfg, best_iter


def fit_poisson_cb_bag(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_pred: pd.DataFrame,
    cfg: dict,
    iterations: int,
    seeds: list[int] = SEEDS_GOALS,
) -> np.ndarray:
    y_safe = np.clip(np.asarray(y_tr, dtype=float), 0.0, 12.0)
    preds = []
    for sd in seeds:
        m = CatBoostRegressor(
            iterations=iterations,
            learning_rate=cfg["learning_rate"],
            depth=cfg["depth"],
            l2_leaf_reg=cfg["l2_leaf_reg"],
            loss_function="Poisson",
            random_seed=sd,
            verbose=0,
            allow_writing_files=False,
        )
        m.fit(X_tr, y_safe)
        preds.append(np.clip(m.predict(X_pred), 0.02, 8.0))
    return np.mean(preds, axis=0)


def fit_poisson_hgb(X_tr: pd.DataFrame, y_tr: np.ndarray, X_pred: pd.DataFrame, max_iter: int = 120) -> np.ndarray:
    y_safe = np.clip(np.asarray(y_tr, dtype=float), 0.0, 12.0)
    m = HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=max_iter,
        learning_rate=0.025,
        max_depth=3,
        min_samples_leaf=45,
        l2_regularization=25.0,
        random_state=42,
        early_stopping=False,
    )
    m.fit(X_tr, y_safe)
    return np.clip(m.predict(X_pred), 0.02, 8.0)


def evaluate_goal_model(
    y_1x2: np.ndarray,
    hg_true: np.ndarray,
    ag_true: np.ndarray,
    lam_h: np.ndarray,
    lam_a: np.ndarray,
    rho: float,
    temp: float,
) -> dict:
    p_1x2, p_o25, p_btts = scoreline_matrix_to_probs(lam_h, lam_a, rho=rho, temp=temp)
    preds = np.argmax(p_1x2, axis=1)
    tot_true = hg_true + ag_true
    tot_pred = lam_h + lam_a
    y_o25 = (tot_true >= 3).astype(float)
    y_btts = ((hg_true >= 1) & (ag_true >= 1)).astype(float)
    draw_mask = (y_1x2 == 1)
    draw_rec = float((preds[draw_mask] == 1).mean() * 100.0) if draw_mask.any() else 0.0

    # Poisson deviance per team
    lh_c = np.clip(lam_h, 0.05, 8.0)
    la_c = np.clip(lam_a, 0.05, 8.0)
    p_dev = float(np.mean((lh_c - hg_true * np.log(lh_c)) + (la_c - ag_true * np.log(la_c))))

    return {
        "n": int(len(y_1x2)),
        "rps": round(rps_score(y_1x2, p_1x2), 5),
        "log_loss": round(log_loss_score(y_1x2, p_1x2), 5),
        "accuracy_pct": round(float((preds == y_1x2).mean() * 100.0), 2),
        "ece": round(ece_score(y_1x2, p_1x2), 5),
        "draw_recall_pct": round(draw_rec, 2),
        "mae_total_goals": round(float(np.mean(np.abs(tot_true - tot_pred))), 4),
        "rmse_total_goals": round(float(np.sqrt(np.mean((tot_true - tot_pred) ** 2))), 4),
        "poisson_dev": round(p_dev, 4),
        "over25_acc_pct": round(float(((p_o25 >= 0.5) == (y_o25 >= 0.5)).mean() * 100.0), 2),
        "over25_brier": round(float(np.mean((p_o25 - y_o25) ** 2)), 5),
        "btts_acc_pct": round(float(((p_btts >= 0.5) == (y_btts >= 0.5)).mean() * 100.0), 2),
        "btts_brier": round(float(np.mean((p_btts - y_btts) ** 2)), 5),
        "rho": round(float(rho), 4),
        "temp": round(float(temp), 4),
    }


def fit_eval_goal_models(
    X: pd.DataFrame,
    y_1x2: np.ndarray,
    hg: np.ndarray,
    ag: np.ndarray,
    goal_targets: pd.DataFrame,
    feat_cols: list[str],
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    te_mask: np.ndarray,
) -> dict:
    """Train and evaluate GoalModel A (Poisson CB & Blend), B (Hybrid xG), C (Decomposed OP+SP)."""
    trva_mask = tr_mask | va_mask
    X_tr = X.loc[tr_mask, feat_cols]
    X_va = X.loc[va_mask, feat_cols]
    X_trva = X.loc[trva_mask, feat_cols]
    X_te = X.loc[te_mask, feat_cols]

    results = {}

    # ── GoalModel A: Poisson CatBoost on raw (FTHG, FTAG) ───────────────────
    cfg_h, it_h = tune_poisson_cb(X_tr, hg[tr_mask], X_va, hg[va_mask])
    cfg_a, it_a = tune_poisson_cb(X_tr, ag[tr_mask], X_va, ag[va_mask])
    lam_h_va_cb = fit_poisson_cb_bag(X_tr, hg[tr_mask], X_va, cfg_h, it_h)
    lam_a_va_cb = fit_poisson_cb_bag(X_tr, ag[tr_mask], X_va, cfg_a, it_a)
    lam_h_te_cb = fit_poisson_cb_bag(X_trva, hg[trva_mask], X_te, cfg_h, it_h)
    lam_a_te_cb = fit_poisson_cb_bag(X_trva, ag[trva_mask], X_te, cfg_a, it_a)

    rho_a, tmp_a = fit_matrix_calibrator(y_1x2[va_mask], lam_h_va_cb, lam_a_va_cb)
    p_va_a, _, _ = scoreline_matrix_to_probs(lam_h_va_cb, lam_a_va_cb, rho_a, tmp_a)
    p_te_a, _, _ = scoreline_matrix_to_probs(lam_h_te_cb, lam_a_te_cb, rho_a, tmp_a)
    results["GoalA_Poisson_CB"] = {
        "val": evaluate_goal_model(y_1x2[va_mask], hg[va_mask], ag[va_mask], lam_h_va_cb, lam_a_va_cb, rho_a, tmp_a),
        "test_2526": evaluate_goal_model(y_1x2[te_mask], hg[te_mask], ag[te_mask], lam_h_te_cb, lam_a_te_cb, rho_a, tmp_a),
        "p_va": p_va_a,
        "p_te": p_te_a,
        "lam_va": (lam_h_va_cb, lam_a_va_cb),
        "lam_te": (lam_h_te_cb, lam_a_te_cb),
    }

    # ── GoalModel A2: Blend (50% CatBoost Poisson + 50% HistGBM Poisson) ────
    lam_h_va_hg = fit_poisson_hgb(X_tr, hg[tr_mask], X_va)
    lam_a_va_hg = fit_poisson_hgb(X_tr, ag[tr_mask], X_va)
    lam_h_te_hg = fit_poisson_hgb(X_trva, hg[trva_mask], X_te)
    lam_a_te_hg = fit_poisson_hgb(X_trva, ag[trva_mask], X_te)

    lh_va_bl = 0.55 * lam_h_va_cb + 0.45 * lam_h_va_hg
    la_va_bl = 0.55 * lam_a_va_cb + 0.45 * lam_a_va_hg
    lh_te_bl = 0.55 * lam_h_te_cb + 0.45 * lam_h_te_hg
    la_te_bl = 0.55 * lam_a_te_cb + 0.45 * lam_a_te_hg
    rho_bl, tmp_bl = fit_matrix_calibrator(y_1x2[va_mask], lh_va_bl, la_va_bl)
    p_va_bl, _, _ = scoreline_matrix_to_probs(lh_va_bl, la_va_bl, rho_bl, tmp_bl)
    p_te_bl, _, _ = scoreline_matrix_to_probs(lh_te_bl, la_te_bl, rho_bl, tmp_bl)
    results["GoalA_Poisson_Blend"] = {
        "val": evaluate_goal_model(y_1x2[va_mask], hg[va_mask], ag[va_mask], lh_va_bl, la_va_bl, rho_bl, tmp_bl),
        "test_2526": evaluate_goal_model(y_1x2[te_mask], hg[te_mask], ag[te_mask], lh_te_bl, la_te_bl, rho_bl, tmp_bl),
        "p_va": p_va_bl,
        "p_te": p_te_bl,
        "lam_va": (lh_va_bl, la_va_bl),
        "lam_te": (lh_te_bl, la_te_bl),
    }

    # ── GoalModel B: Hybrid Denoised xG + Goals Target ──────────────────────
    eff_hg = goal_targets["eff_hg"].fillna(pd.Series(hg, index=goal_targets.index)).to_numpy(dtype=float)
    eff_ag = goal_targets["eff_ag"].fillna(pd.Series(ag, index=goal_targets.index)).to_numpy(dtype=float)
    cfg_xh, it_xh = tune_poisson_cb(X_tr, eff_hg[tr_mask], X_va, eff_hg[va_mask])
    cfg_xa, it_xa = tune_poisson_cb(X_tr, eff_ag[tr_mask], X_va, eff_ag[va_mask])
    lh_va_x = fit_poisson_cb_bag(X_tr, eff_hg[tr_mask], X_va, cfg_xh, it_xh)
    la_va_x = fit_poisson_cb_bag(X_tr, eff_ag[tr_mask], X_va, cfg_xa, it_xa)
    lh_te_x = fit_poisson_cb_bag(X_trva, eff_hg[trva_mask], X_te, cfg_xh, it_xh)
    la_te_x = fit_poisson_cb_bag(X_trva, eff_ag[trva_mask], X_te, cfg_xa, it_xa)
    rho_x, tmp_x = fit_matrix_calibrator(y_1x2[va_mask], lh_va_x, la_va_x)
    p_va_x, _, _ = scoreline_matrix_to_probs(lh_va_x, la_va_x, rho_x, tmp_x)
    p_te_x, _, _ = scoreline_matrix_to_probs(lh_te_x, la_te_x, rho_x, tmp_x)
    results["GoalB_Hybrid_XG"] = {
        "val": evaluate_goal_model(y_1x2[va_mask], hg[va_mask], ag[va_mask], lh_va_x, la_va_x, rho_x, tmp_x),
        "test_2526": evaluate_goal_model(y_1x2[te_mask], hg[te_mask], ag[te_mask], lh_te_x, la_te_x, rho_x, tmp_x),
        "p_va": p_va_x,
        "p_te": p_te_x,
        "lam_va": (lh_va_x, la_va_x),
        "lam_te": (lh_te_x, la_te_x),
    }

    # ── GoalModel C: Decomposed Open-Play + Set-Piece + Empirical Penalty ───
    ok_tr = tr_mask & goal_targets[["home_op_g", "away_op_g", "home_sp_g", "away_sp_g"]].notna().all(axis=1).to_numpy()
    ok_va = va_mask & goal_targets[["home_op_g", "away_op_g", "home_sp_g", "away_sp_g"]].notna().all(axis=1).to_numpy()
    ok_trva = trva_mask & goal_targets[["home_op_g", "away_op_g", "home_sp_g", "away_sp_g"]].notna().all(axis=1).to_numpy()

    h_op_y = goal_targets["home_op_g"].to_numpy(dtype=float)
    a_op_y = goal_targets["away_op_g"].to_numpy(dtype=float)
    h_sp_y = goal_targets["home_sp_g"].to_numpy(dtype=float)
    a_sp_y = goal_targets["away_sp_g"].to_numpy(dtype=float)
    h_pen_mean_tr = float(goal_targets.loc[ok_tr, "home_pen_g"].mean())
    a_pen_mean_tr = float(goal_targets.loc[ok_tr, "away_pen_g"].mean())
    h_pen_mean_trva = float(goal_targets.loc[ok_trva, "home_pen_g"].mean())
    a_pen_mean_trva = float(goal_targets.loc[ok_trva, "away_pen_g"].mean())

    c_ho, i_ho = tune_poisson_cb(X.loc[ok_tr, feat_cols], h_op_y[ok_tr], X.loc[ok_va, feat_cols], h_op_y[ok_va])
    c_ao, i_ao = tune_poisson_cb(X.loc[ok_tr, feat_cols], a_op_y[ok_tr], X.loc[ok_va, feat_cols], a_op_y[ok_va])
    c_hs, i_hs = tune_poisson_cb(X.loc[ok_tr, feat_cols], h_sp_y[ok_tr], X.loc[ok_va, feat_cols], h_sp_y[ok_va])
    c_as, i_as = tune_poisson_cb(X.loc[ok_tr, feat_cols], a_sp_y[ok_tr], X.loc[ok_va, feat_cols], a_sp_y[ok_va])

    lh_va_c = (
        fit_poisson_cb_bag(X.loc[ok_tr, feat_cols], h_op_y[ok_tr], X_va, c_ho, i_ho)
        + fit_poisson_cb_bag(X.loc[ok_tr, feat_cols], h_sp_y[ok_tr], X_va, c_hs, i_hs)
        + h_pen_mean_tr
    )
    la_va_c = (
        fit_poisson_cb_bag(X.loc[ok_tr, feat_cols], a_op_y[ok_tr], X_va, c_ao, i_ao)
        + fit_poisson_cb_bag(X.loc[ok_tr, feat_cols], a_sp_y[ok_tr], X_va, c_as, i_as)
        + a_pen_mean_tr
    )
    lh_te_c = (
        fit_poisson_cb_bag(X.loc[ok_trva, feat_cols], h_op_y[ok_trva], X_te, c_ho, i_ho)
        + fit_poisson_cb_bag(X.loc[ok_trva, feat_cols], h_sp_y[ok_trva], X_te, c_hs, i_hs)
        + h_pen_mean_trva
    )
    la_te_c = (
        fit_poisson_cb_bag(X.loc[ok_trva, feat_cols], a_op_y[ok_trva], X_te, c_ao, i_ao)
        + fit_poisson_cb_bag(X.loc[ok_trva, feat_cols], a_sp_y[ok_trva], X_te, c_as, i_as)
        + a_pen_mean_trva
    )
    rho_c, tmp_c = fit_matrix_calibrator(y_1x2[va_mask], lh_va_c, la_va_c)
    p_va_c, _, _ = scoreline_matrix_to_probs(lh_va_c, la_va_c, rho_c, tmp_c)
    p_te_c, _, _ = scoreline_matrix_to_probs(lh_te_c, la_te_c, rho_c, tmp_c)
    results["GoalC_Decomposed_OP_SP"] = {
        "val": evaluate_goal_model(y_1x2[va_mask], hg[va_mask], ag[va_mask], lh_va_c, la_va_c, rho_c, tmp_c),
        "test_2526": evaluate_goal_model(y_1x2[te_mask], hg[te_mask], ag[te_mask], lh_te_c, la_te_c, rho_c, tmp_c),
        "p_va": p_va_c,
        "p_te": p_te_c,
        "lam_va": (lh_va_c, la_va_c),
        "lam_te": (lh_te_c, la_te_c),
    }

    return results

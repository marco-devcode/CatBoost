#!/usr/bin/env python3
"""Production Dual-Model Pure No-Prior Engine + Consensus Kelly v2.

Combines two independent, strictly causal, zero-odds model families:
  1. Model 1 (1X2_Ensemble_4Fam):
       Dixon-Coles + Ordinal LogReg + 5-seed CatBoost + HistGBM
       (allow_dirichlet=False; Serie A: G2 + ab3_missing_mv, Eredivisie: G3_AB;
        graceful fallback to G2 when Transfermarkt lineup CSV is absent)
  2. Model 2 (XGB_4_Pure_Blend):
       Pure XGBoost Poisson goals engine (Separate Home/Away + Unified 2x Poisson
       + Unified 2x HybridXG -> Poisson-DC calibrated scoreline matrix)

Betting layer (Consensus Kelly v2):
  - Consensus_B_BothEV: bet outcome c only when BOTH models report positive EV > min_ev
  - Conservative probability: p_use = min(p_1x2[c], p_goals[c])
  - Epistemic uncertainty: sigma = max(|p_1x2[c] - p_goals[c]| / 2, 0.015)
  - Sizing: s3_soft_bl if Val yielded >= 10 bets with positive yield, else s1_baker_mchale
  - Pre-match turnover brake (when lineup alert flags missing_min >= 25% or xi_mv_vs_avg <= 0.85)
  - Per-round 3-day cluster exposure normalization capped at 6% of bankroll
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
EXT_DIR = ROOT / "data" / "external"

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evaluate_market import load_odds_by_key  # noqa: E402
from implied import DE_VIG_METHODS  # noqa: E402
from kelly_v2 import _baker_mchale_stake  # noqa: E402
from leagues import League, get_league  # noqa: E402
from no_prior_engine import (  # noqa: E402
    AB_GROUPS,
    _norm_key_team,
    build_no_prior_dataset,
)
from no_prior_models import (  # noqa: E402
    SEEDS_CB,
    OrdinalLogReg,
    _build_ordinal_features,
    apply_temp_scaling,
    compute_epistemic_sigma,
    extract_dc_probs,
    fit_eval_ensemble,
    fit_temp_scaling,
    log_loss_score,
    rps_score,
    tune_and_fit_ordinal,
    tune_catboost_single,
    tune_hgb,
)
from xgb_goals_model import (  # noqa: E402
    SEEDS_XGB,
    build_goals_feature_frames,
    fit_scoreline_calibrator,
    fit_xgb_bag,
    negbin_dc_matrix_to_probs,
    tune_xgb_poisson,
)

VAL_START = pd.Timestamp("2023-08-01")
TEST_START = pd.Timestamp("2025-08-01")
TEST_2526_END = pd.Timestamp("2026-07-06")

OUTCOME_CODES = ("H", "D", "A")
OUTCOME_LABELS = ("1", "X", "2")


def dual_model_path(league: League | str) -> Path:
    key = league.key if isinstance(league, League) else str(league)
    return MODELS_DIR / f"dual_{key}.pkl"


def load_dual_bundle(league: League | str) -> dict[str, Any] | None:
    p = dual_model_path(league)
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def _align_b365_odds(meta_df: pd.DataFrame, raw_path: Path):
    odds_by_key = load_odds_by_key(raw_path)
    norm_lookup = {
        (str(d_str)[:10], _norm_key_team(h), _norm_key_team(a)): val
        for (d_str, h, a), val in odds_by_key.items()
    }
    odds_rows: list[tuple[float, float, float] | None] = []
    bm_probs: list[list[float] | None] = []
    for row in meta_df.itertuples(index=False):
        d_str = pd.Timestamp(row.Date).strftime("%Y-%m-%d")
        entry = odds_by_key.get((d_str, str(row.HomeTeam), str(row.AwayTeam)))
        if entry is None:
            entry = norm_lookup.get((d_str, _norm_key_team(row.HomeTeam), _norm_key_team(row.AwayTeam)))
        o = entry.get("b365_open") if entry else None
        if o and all(v is not None and float(v) > 1.0 for v in o):
            tup = (float(o[0]), float(o[1]), float(o[2]))
            p_bm = DE_VIG_METHODS["additive"](tup)
            if p_bm is not None:
                odds_rows.append(tup)
                bm_probs.append(p_bm)
                continue
        odds_rows.append(None)
        bm_probs.append(None)
    return odds_rows, bm_probs


# ─────────────────────────────────────────────────────────────────────────────
# Consensus Kelly v2 Helpers (used by evaluate.py & predict_fixtures.py)
# ─────────────────────────────────────────────────────────────────────────────
def select_consensus_kelly_pick(
    p_1x2: list[float] | np.ndarray,
    p_goals: list[float] | np.ndarray,
    bm_odds: tuple[float, float, float] | list[float],
    bm_prob: tuple[float, float, float] | list[float],
    kelly_cfg: dict[str, Any],
    turnover_home: bool = False,
    turnover_away: bool = False,
) -> dict[str, Any]:
    """Evaluate Consensus_B_BothEV + Turnover Brake for a single match.

    Returns dict with keys:
      pick_idx (int | None), pick (str | None), stake_frac (float),
      capped (bool), braked (bool), ev_1x2 (float), ev_goals (float),
      model_p_1x2 (float), model_p_goals (float), consensus_agree (bool)
    """
    params = kelly_cfg.get("params", {})
    sizing = str(kelly_cfg.get("sizing", "s1_baker_mchale"))
    use_brake = bool(kelly_cfg.get("use_brake", True))
    min_ev = float(params.get("min_ev", 0.01))

    p1 = [float(x) for x in p_1x2]
    p2 = [float(x) for x in p_goals]
    odds = [float(x) for x in bm_odds]
    pb = [float(x) for x in bm_prob]

    agree = int(np.argmax(p1)) == int(np.argmax(p2))

    best_k = 0.0
    best_c: int | None = None
    best_cap = False
    for c in range(3):
        ev1 = p1[c] * odds[c] - 1.0
        ev2 = p2[c] * odds[c] - 1.0
        if ev1 <= min_ev or ev2 <= min_ev:
            continue
        p_use = min(p1[c], p2[c])
        sg = max(abs(p1[c] - p2[c]) / 2.0, 0.015)

        if sizing == "s3_soft_bl":
            delta = float(params.get("delta", 0.06))
            sig0 = float(params.get("sigma0", 0.03))
            gap = p_use - pb[c]
            tau = 1.0 / (1.0 + (gap / delta) ** 2 + (sg / sig0) ** 2)
            p_size = pb[c] + tau * (p_use - pb[c])
            k, cap = _baker_mchale_stake(
                p_size,
                sg * (1.0 - 0.5 * tau),
                odds[c],
                z=float(params.get("z", 0.25)),
                lam=float(params.get("lam", 0.22)),
                kappa=float(params.get("kappa", 0.75)),
                min_ev=float(params.get("min_ev", 0.008)),
                odds_min=float(params.get("odds_min", 1.35)),
                odds_max=float(params.get("odds_max", 4.50)),
                max_single=float(params.get("max_single", 0.025)),
            )
        else:
            k, cap = _baker_mchale_stake(
                p_use,
                sg,
                odds[c],
                z=float(params.get("z", 0.50)),
                lam=float(params.get("lam", 0.18)),
                kappa=float(params.get("kappa", 1.00)),
                min_ev=min_ev,
                odds_min=float(params.get("odds_min", 1.35)),
                odds_max=float(params.get("odds_max", 4.50)),
                max_single=float(params.get("max_single", 0.025)),
            )

        if k > 0.0 and k > best_k:
            best_k = float(k)
            best_c = c
            best_cap = bool(cap)

    if best_c is None:
        return {
            "pick_idx": None,
            "pick": None,
            "stake_frac": 0.0,
            "capped": False,
            "braked": False,
            "ev_1x2": 0.0,
            "ev_goals": 0.0,
            "model_p_1x2": 0.0,
            "model_p_goals": 0.0,
            "consensus_agree": agree,
        }

    braked = False
    if use_brake:
        if best_c == 0 and turnover_home:
            braked = True
        elif best_c == 2 and turnover_away:
            braked = True

    if braked:
        return {
            "pick_idx": None,
            "pick": None,
            "stake_frac": 0.0,
            "capped": False,
            "braked": True,
            "ev_1x2": round(p1[best_c] * odds[best_c] - 1.0, 5),
            "ev_goals": round(p2[best_c] * odds[best_c] - 1.0, 5),
            "model_p_1x2": round(p1[best_c], 4),
            "model_p_goals": round(p2[best_c], 4),
            "consensus_agree": agree,
        }

    return {
        "pick_idx": best_c,
        "pick": OUTCOME_CODES[best_c],
        "stake_frac": round(best_k, 6),
        "capped": best_cap,
        "braked": False,
        "ev_1x2": round(p1[best_c] * odds[best_c] - 1.0, 5),
        "ev_goals": round(p2[best_c] * odds[best_c] - 1.0, 5),
        "model_p_1x2": round(p1[best_c], 4),
        "model_p_goals": round(p2[best_c], 4),
        "consensus_agree": agree,
    }


def normalize_round_stakes(
    bets_list: list[dict[str, Any]],
    date_key: str = "date",
    stake_key: str = "stake_frac",
    max_round_exposure: float = 0.06,
) -> list[dict[str, Any]]:
    """Scale stakes proportionally inside 3-day round clusters if total > max_round_exposure."""
    if not bets_list:
        return bets_list
    ordered = sorted(range(len(bets_list)), key=lambda i: pd.Timestamp(bets_list[i][date_key]))
    clusters: list[list[int]] = []
    cur: list[int] = []
    c_start: pd.Timestamp | None = None
    for idx in ordered:
        dt = pd.Timestamp(bets_list[idx][date_key])
        if c_start is None or (dt - c_start).days <= 3:
            if c_start is None:
                c_start = dt
            cur.append(idx)
        else:
            clusters.append(cur)
            cur = [idx]
            c_start = dt
    if cur:
        clusters.append(cur)

    for cl in clusters:
        tot = sum(float(bets_list[i][stake_key]) for i in cl)
        if tot > max_round_exposure and tot > 0.0:
            scale = max_round_exposure / tot
            for i in cl:
                bets_list[i][stake_key] = float(bets_list[i][stake_key]) * scale
    return bets_list


def simulate_consensus_portfolio(
    p1: np.ndarray,
    p2: np.ndarray,
    y_true: np.ndarray,
    odds_rows: list[tuple[float, float, float] | None],
    bm_probs: list[list[float] | None],
    dates: np.ndarray,
    kelly_cfg: dict[str, Any],
    X_lu: pd.DataFrame | None = None,
    initial_bankroll: float = 1000.0,
) -> dict[str, Any]:
    """Run chronological Consensus Kelly v2 simulation returning full metrics + bet log."""
    n = len(y_true)
    if X_lu is not None and len(X_lu) == n:
        h_miss = pd.to_numeric(X_lu["home_missing_min_share"], errors="coerce").to_numpy(dtype=float) if "home_missing_min_share" in X_lu.columns else np.full(n, np.nan)
        a_miss = pd.to_numeric(X_lu["away_missing_min_share"], errors="coerce").to_numpy(dtype=float) if "away_missing_min_share" in X_lu.columns else np.full(n, np.nan)
        h_mv = pd.to_numeric(X_lu["home_xi_mv_vs_avg"], errors="coerce").to_numpy(dtype=float) if "home_xi_mv_vs_avg" in X_lu.columns else np.full(n, np.nan)
        a_mv = pd.to_numeric(X_lu["away_xi_mv_vs_avg"], errors="coerce").to_numpy(dtype=float) if "away_xi_mv_vs_avg" in X_lu.columns else np.full(n, np.nan)
    else:
        h_miss = a_miss = h_mv = a_mv = np.full(n, np.nan)

    candidates: list[dict[str, Any]] = []
    braked_count = 0
    for i in range(n):
        o = odds_rows[i]
        pb = bm_probs[i]
        if o is None or pb is None:
            continue
        to_h = bool((np.isfinite(h_miss[i]) and h_miss[i] >= 0.25) or (np.isfinite(h_mv[i]) and h_mv[i] <= 0.85))
        to_a = bool((np.isfinite(a_miss[i]) and a_miss[i] >= 0.25) or (np.isfinite(a_mv[i]) and a_mv[i] <= 0.85))
        res = select_consensus_kelly_pick(
            p1[i], p2[i], o, pb, kelly_cfg,
            turnover_home=to_h, turnover_away=to_a,
        )
        if res["braked"]:
            braked_count += 1
            continue
        if res["pick_idx"] is None:
            continue
        candidates.append({
            "idx": i,
            "date": pd.Timestamp(dates[i]),
            "pick_idx": int(res["pick_idx"]),
            "pick": str(res["pick"]),
            "odds": float(o[int(res["pick_idx"])]),
            "stake_frac": float(res["stake_frac"]),
            "capped": bool(res["capped"]),
            "win": bool(int(y_true[i]) == int(res["pick_idx"])),
            "ev_1x2": float(res["ev_1x2"]),
            "ev_goals": float(res["ev_goals"]),
            "model_p_1x2": float(res["model_p_1x2"]),
            "model_p_goals": float(res["model_p_goals"]),
            "consensus_agree": bool(res["consensus_agree"]),
        })

    max_round = float(kelly_cfg.get("params", {}).get("max_round_exposure", 0.06))
    normalize_round_stakes(candidates, date_key="date", stake_key="stake_frac", max_round_exposure=max_round)

    bank = float(initial_bankroll)
    peak = bank
    max_dd = 0.0
    total_staked = 0.0
    wins = 0
    capped_cnt = 0
    bets_log = []
    for c in candidates:
        stake_eur = bank * c["stake_frac"]
        total_staked += stake_eur
        if c["win"]:
            pnl = stake_eur * (c["odds"] - 1.0)
            wins += 1
        else:
            pnl = -stake_eur
        if c["capped"]:
            capped_cnt += 1
        bank += pnl
        peak = max(peak, bank)
        dd = (peak - bank) / peak if peak > 0 else 0.0
        max_dd = max(max_dd, dd)
        bets_log.append({
            **c,
            "stake_eur": round(stake_eur, 2),
            "pnl_eur": round(pnl, 2),
            "bank_after": round(bank, 2),
        })

    n_bets = len(candidates)
    roi_pct = ((bank - initial_bankroll) / initial_bankroll) * 100.0
    yield_pct = ((bank - initial_bankroll) / total_staked) * 100.0 if total_staked > 0 else 0.0
    return {
        "n_bets": int(n_bets),
        "wins": int(wins),
        "win_rate_pct": round((wins / n_bets * 100.0), 2) if n_bets else 0.0,
        "initial_bankroll": round(initial_bankroll, 2),
        "final_bankroll": round(bank, 2),
        "profit_eur": round(bank - initial_bankroll, 2),
        "total_staked_eur": round(total_staked, 2),
        "roi_pct": round(roi_pct, 2),
        "yield_pct": round(yield_pct, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "capped_bets": int(capped_cnt),
        "capped_pct": round((capped_cnt / n_bets * 100.0), 1) if n_bets else 0.0,
        "braked_count": int(braked_count),
        "bets": bets_log,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Fitting & Inference Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _tune_xgb_blend_weights(y_va: np.ndarray, lam_h_list: list[np.ndarray], lam_a_list: list[np.ndarray]) -> np.ndarray:
    k = len(lam_h_list)
    def obj(w):
        w = np.maximum(w, 0.0)
        s = w.sum()
        if s <= 0:
            return 1.0
        w = w / s
        lh = sum(w[j] * lam_h_list[j] for j in range(k))
        la = sum(w[j] * lam_a_list[j] for j in range(k))
        p1, _, _ = negbin_dc_matrix_to_probs(lh, la, alpha=0.0, rho=-0.05, temp=1.0)
        return rps_score(y_va, p1)
    res = minimize(
        obj,
        x0=np.ones(k) / k,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_opt = np.maximum(res.x, 0.0)
    return w_opt / w_opt.sum()


def _fit_xgb_bag_models(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    cfg: dict[str, Any],
    n_estimators: int,
    seeds: list[int] = SEEDS_XGB,
) -> list[xgb.XGBRegressor]:
    models = []
    for sd in seeds:
        m = xgb.XGBRegressor(
            objective="count:poisson",
            n_estimators=n_estimators,
            tree_method="hist",
            random_state=sd,
            n_jobs=-1,
            **cfg,
        )
        m.fit(X_tr, y_tr, verbose=False)
        models.append(m)
    return models


def _predict_xgb_bag_models(models: list[xgb.XGBRegressor], X: pd.DataFrame) -> np.ndarray:
    preds = [np.clip(m.predict(X), 0.05, 7.0) for m in models]
    return np.mean(preds, axis=0)


def _fit_1x2_live_models(X_tr: pd.DataFrame, y_tr: np.ndarray, ens_params: dict[str, Any]) -> dict[str, Any]:
    ord_c = float(ens_params["ord_C"])
    ord_model = OrdinalLogReg(C=ord_c).fit(_build_ordinal_features(X_tr), y_tr)

    cb_cfg = dict(ens_params["cb_cfg"])
    cb_iter = int(cb_cfg.pop("iterations"))
    cb_models = []
    for sd in SEEDS_CB:
        m = CatBoostClassifier(
            iterations=cb_iter,
            learning_rate=cb_cfg["learning_rate"],
            depth=cb_cfg["depth"],
            l2_leaf_reg=cb_cfg["l2_leaf_reg"],
            loss_function="MultiClass",
            random_seed=sd,
            verbose=0,
            allow_writing_files=False,
        )
        m.fit(X_tr, y_tr)
        cb_models.append(m)

    hgb_cfg = dict(ens_params["hgb_cfg"])
    hgb_model = HistGradientBoostingClassifier(
        max_iter=hgb_cfg["max_iter"],
        learning_rate=0.02,
        max_depth=hgb_cfg["max_depth"],
        min_samples_leaf=hgb_cfg["min_samples_leaf"],
        l2_regularization=hgb_cfg["l2_regularization"],
        random_state=42,
        early_stopping=False,
    )
    hgb_model.fit(X_tr, y_tr)

    return {
        "ord_model": ord_model,
        "cb_models": cb_models,
        "hgb_model": hgb_model,
    }


def _select_kelly_cfg_on_val(
    p1_va: np.ndarray,
    p2_va: np.ndarray,
    y_va: np.ndarray,
    odds_va: list,
    bm_va: list,
    dates_va: np.ndarray,
    X_lu_va: pd.DataFrame | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg_s3 = {
        "rule": "Consensus_B_BothEV",
        "sizing": "s3_soft_bl",
        "use_brake": True,
        "params": {
            "z": 0.25, "lam": 0.22, "kappa": 0.75,
            "min_ev": 0.008, "max_single": 0.025,
            "delta": 0.06, "sigma0": 0.03,
            "max_round_exposure": 0.06,
        },
    }
    cfg_s1 = {
        "rule": "Consensus_B_BothEV",
        "sizing": "s1_baker_mchale",
        "use_brake": True,
        "params": {
            "z": 0.50, "lam": 0.18, "kappa": 1.00,
            "min_ev": 0.015, "max_single": 0.025,
            "max_round_exposure": 0.06,
        },
    }
    sim_s3 = simulate_consensus_portfolio(p1_va, p2_va, y_va, odds_va, bm_va, dates_va, cfg_s3, X_lu=X_lu_va)
    sim_s1 = simulate_consensus_portfolio(p1_va, p2_va, y_va, odds_va, bm_va, dates_va, cfg_s1, X_lu=X_lu_va)
    if sim_s3["n_bets"] >= 10 and sim_s3["yield_pct"] > 0.0:
        return cfg_s3, sim_s3
    return cfg_s1, sim_s1


def train_and_save_dual_model(league_key: str) -> dict[str, Any]:
    """Train, honestly validate/test, fit live models, and save models/dual_<league>.pkl."""
    lg = get_league(league_key)
    lu_exists = (EXT_DIR / f"tm_lineup_features_{league_key}.csv").exists()
    print(f"\n[dual_model] === {lg.name} ({league_key}) | lineups_csv={lu_exists} ===")

    # 1. Build 1X2 features (zero odds)
    ds1 = build_no_prior_dataset(league_key, include_lineups=lu_exists, include_op_sp=False)
    meta1 = ds1["meta"]
    X1 = ds1["X"]
    y1 = ds1["y"]
    if lu_exists:
        if league_key == "seriea":
            feat_1x2 = list(ds1["G2"]) + list(AB_GROUPS["ab3_missing_mv"])
            feat_tag = "G2+ab3_missing_mv"
        else:
            feat_1x2 = list(ds1["G3_AB"])
            feat_tag = "G3_AB"
    else:
        feat_1x2 = list(ds1["G2"])
        feat_tag = "G2"

    dates1 = pd.to_datetime(meta1["Date"])
    tr_m = (dates1 < VAL_START).to_numpy()
    va_m = ((dates1 >= VAL_START) & (dates1 < TEST_START)).to_numpy()
    te_m = ((dates1 >= TEST_START) & (dates1 <= TEST_2526_END)).to_numpy()
    all_played_m = (y1 >= 0)

    print(f"[dual_model] 1X2 features={len(feat_1x2)} ({feat_tag}) | train={tr_m.sum()} val={va_m.sum()} test2526={te_m.sum()}")

    # 2. Tune/eval 1X2 Ensemble strictly on TRAIN->VAL, refit on TRAIN+VAL->TEST_2526
    res1 = fit_eval_ensemble(
        X1, y1, feat_1x2, tr_m, va_m, te_m, allow_dirichlet=False,
    )
    p1_va, s1_va = res1["ens_va"], res1["sigma_va"]
    p1_te, s1_te = res1["ens_te"], res1["sigma_te"]
    print(
        f"[dual_model] 1X2_Ensemble_4Fam | VAL RPS={rps_score(y1[va_m], p1_va):.5f} | "
        f"TEST2526 RPS={rps_score(y1[te_m], p1_te):.5f} | cal={res1['cal_mode']}"
    )

    # 3. Build pure XGBoost Goals features & verify row alignment
    ds2 = build_goals_feature_frames(league_key)
    meta2 = ds2["meta"]
    assert len(meta1) == len(meta2), f"Row mismatch: {len(meta1)} vs {len(meta2)}"
    assert (meta1["HomeTeam"].to_numpy() == meta2["HomeTeam"].to_numpy()).all(), "HomeTeam misaligned"
    assert (meta1["AwayTeam"].to_numpy() == meta2["AwayTeam"].to_numpy()).all(), "AwayTeam misaligned"

    Xh, Xa = ds2["X_home"], ds2["X_away"]
    hg, ag = ds2["hg"], ds2["ag"]
    eff_hg, eff_ag = ds2["eff_hg"], ds2["eff_ag"]
    feat_g = ds2["features"]
    trva_m = tr_m | va_m

    # Unified 2x frames
    X_uni_tr = pd.concat([Xh.loc[tr_m], Xa.loc[tr_m]], ignore_index=True)
    y_uni_tr = np.concatenate([hg[tr_m], ag[tr_m]])
    y_hyb_tr = np.concatenate([eff_hg[tr_m], eff_ag[tr_m]])
    X_uni_va = pd.concat([Xh.loc[va_m], Xa.loc[va_m]], ignore_index=True)
    y_uni_va = np.concatenate([hg[va_m], ag[va_m]])
    y_hyb_va = np.concatenate([eff_hg[va_m], eff_ag[va_m]])

    X_uni_trva = pd.concat([Xh.loc[trva_m], Xa.loc[trva_m]], ignore_index=True)
    y_uni_trva = np.concatenate([hg[trva_m], ag[trva_m]])
    y_hyb_trva = np.concatenate([eff_hg[trva_m], eff_ag[trva_m]])

    cfg_h, it_h = tune_xgb_poisson(Xh.loc[tr_m], hg[tr_m], Xh.loc[va_m], hg[va_m])
    cfg_a, it_a = tune_xgb_poisson(Xa.loc[tr_m], ag[tr_m], Xa.loc[va_m], ag[va_m])
    cfg_u, it_u = tune_xgb_poisson(X_uni_tr, y_uni_tr, X_uni_va, y_uni_va)
    cfg_y, it_y = tune_xgb_poisson(X_uni_tr, y_hyb_tr, X_uni_va, y_hyb_va)

    [lh1_va, lh1_te], _, _ = fit_xgb_bag(Xh.loc[tr_m], hg[tr_m], [Xh.loc[va_m], Xh.loc[te_m]], cfg_h, it_h)
    [la1_va, la1_te], _, _ = fit_xgb_bag(Xa.loc[tr_m], ag[tr_m], [Xa.loc[va_m], Xa.loc[te_m]], cfg_a, it_a)
    # Honest refit for TEST_2526 on TRAIN+VAL
    [lh1_te], _, _ = fit_xgb_bag(Xh.loc[trva_m], hg[trva_m], [Xh.loc[te_m]], cfg_h, it_h)
    [la1_te], _, _ = fit_xgb_bag(Xa.loc[trva_m], ag[trva_m], [Xa.loc[te_m]], cfg_a, it_a)

    [lh2_va], _, _ = fit_xgb_bag(X_uni_tr, y_uni_tr, [Xh.loc[va_m]], cfg_u, it_u)
    [la2_va], _, _ = fit_xgb_bag(X_uni_tr, y_uni_tr, [Xa.loc[va_m]], cfg_u, it_u)
    [lh2_te, la2_te], _, _ = fit_xgb_bag(X_uni_trva, y_uni_trva, [Xh.loc[te_m], Xa.loc[te_m]], cfg_u, it_u)

    [lh3_va], _, _ = fit_xgb_bag(X_uni_tr, y_hyb_tr, [Xh.loc[va_m]], cfg_y, it_y)
    [la3_va], _, _ = fit_xgb_bag(X_uni_tr, y_hyb_tr, [Xa.loc[va_m]], cfg_y, it_y)
    [lh3_te, la3_te], _, _ = fit_xgb_bag(X_uni_trva, y_hyb_trva, [Xh.loc[te_m], Xa.loc[te_m]], cfg_y, it_y)

    w_xgb = _tune_xgb_blend_weights(y1[va_m], [lh1_va, lh2_va, lh3_va], [la1_va, la2_va, la3_va])
    lh_va = w_xgb[0] * lh1_va + w_xgb[1] * lh2_va + w_xgb[2] * lh3_va
    la_va = w_xgb[0] * la1_va + w_xgb[1] * la2_va + w_xgb[2] * la3_va
    lh_te = w_xgb[0] * lh1_te + w_xgb[1] * lh2_te + w_xgb[2] * lh3_te
    la_te = w_xgb[0] * la1_te + w_xgb[1] * la2_te + w_xgb[2] * la3_te

    alpha, rho, temp = fit_scoreline_calibrator(y1[va_m], lh_va, la_va, use_negbin=False)
    p2_va, o25_va, btts_va = negbin_dc_matrix_to_probs(lh_va, la_va, alpha=alpha, rho=rho, temp=temp)
    p2_te, o25_te, btts_te = negbin_dc_matrix_to_probs(lh_te, la_te, alpha=alpha, rho=rho, temp=temp)
    print(
        f"[dual_model] XGB_4_Pure_Blend  | VAL RPS={rps_score(y1[va_m], p2_va):.5f} | "
        f"TEST2526 RPS={rps_score(y1[te_m], p2_te):.5f} | rho={rho:.3f} temp={temp:.3f}"
    )

    # 4. Select Consensus Kelly v2 config strictly on Validation
    odds_all, bm_all = _align_b365_odds(meta1, Path(lg.raw_path))
    va_idx = np.where(va_m)[0]
    te_idx = np.where(te_m)[0]
    odds_va = [odds_all[i] for i in va_idx]
    bm_va = [bm_all[i] for i in va_idx]
    odds_te = [odds_all[i] for i in te_idx]
    bm_te = [bm_all[i] for i in te_idx]
    lu_cols = [c for c in ("home_missing_min_share", "away_missing_min_share", "home_xi_mv_vs_avg", "away_xi_mv_vs_avg") if c in X1.columns]
    X_lu_va = X1.loc[va_m, lu_cols].reset_index(drop=True) if lu_cols else None
    X_lu_te = X1.loc[te_m, lu_cols].reset_index(drop=True) if lu_cols else None

    kelly_cfg, sim_val = _select_kelly_cfg_on_val(
        p1_va, p2_va, y1[va_m], odds_va, bm_va, dates1.to_numpy()[va_m], X_lu_va
    )
    sim_test = simulate_consensus_portfolio(
        p1_te, p2_te, y1[te_m], odds_te, bm_te, dates1.to_numpy()[te_m], kelly_cfg, X_lu=X_lu_te
    )
    print(
        f"[dual_model] Kelly={kelly_cfg['rule']}+{kelly_cfg['sizing']} | "
        f"VAL ROI={sim_val['roi_pct']:+.2f}% (n={sim_val['n_bets']}) | "
        f"TEST2526 ROI={sim_test['roi_pct']:+.2f}% Yield={sim_test['yield_pct']:+.2f}% "
        f"DD={sim_test['max_drawdown_pct']:.2f}% (n={sim_test['n_bets']}, cap={sim_test['capped_bets']}, braked={sim_test['braked_count']})"
    )

    # 5. Honest TEST_2526 snapshot metrics
    from sklearn.metrics import f1_score, precision_score, recall_score
    p_blend_te = 0.5 * (p1_te + p2_te)
    pred_blend_te = np.argmax(p_blend_te, axis=1)
    agree_te = np.argmax(p1_te, axis=1) == np.argmax(p2_te, axis=1)
    y_te = y1[te_m]
    f1_macro_te = float(f1_score(y_te, pred_blend_te, average="macro", zero_division=0))
    f1_weighted_te = float(f1_score(y_te, pred_blend_te, average="weighted", zero_division=0))
    f1_cls_te = f1_score(y_te, pred_blend_te, average=None, labels=[0, 1, 2], zero_division=0)
    prec_cls_te = precision_score(y_te, pred_blend_te, average=None, labels=[0, 1, 2], zero_division=0)
    rec_cls_te = recall_score(y_te, pred_blend_te, average=None, labels=[0, 1, 2], zero_division=0)
    tot_t_te = hg[te_m] + ag[te_m]
    y_o25_te = (tot_t_te >= 3).astype(float)
    y_btts_te = ((hg[te_m] >= 1) & (ag[te_m] >= 1)).astype(float)
    valid_bm_te = [i for i, b in enumerate(bm_te) if b is not None]
    bm_rps_te = rps_score(y_te[valid_bm_te], np.array([bm_te[i] for i in valid_bm_te])) if valid_bm_te else None
    bm_acc_te = float((np.argmax(np.array([bm_te[i] for i in valid_bm_te]), axis=1) == y_te[valid_bm_te]).mean() * 100.0) if valid_bm_te else None

    eval_snapshot = {
        "n_train": int(tr_m.sum()),
        "n_val": int(va_m.sum()),
        "n_test_2526": int(te_m.sum()),
        "test_2526": {
            "rps_1x2": round(rps_score(y_te, p1_te), 5),
            "rps_xgb_goals": round(rps_score(y_te, p2_te), 5),
            "rps_blend": round(rps_score(y_te, p_blend_te), 5),
            "rps_blend_repo_scale": round(rps_score(y_te, p_blend_te) * (2.0 / 3.0), 5),
            "logloss_blend": round(log_loss_score(y_te, p_blend_te), 5),
            "acc_blend_pct": round(float((pred_blend_te == y_te).mean() * 100.0), 2),
            "acc_1x2_pct": round(float((np.argmax(p1_te, axis=1) == y_te).mean() * 100.0), 2),
            "acc_xgb_pct": round(float((np.argmax(p2_te, axis=1) == y_te).mean() * 100.0), 2),
            "f1_macro": round(f1_macro_te, 4),
            "f1_weighted": round(f1_weighted_te, 4),
            "f1_per_class": {"H": round(float(f1_cls_te[0]), 4), "D": round(float(f1_cls_te[1]), 4), "A": round(float(f1_cls_te[2]), 4)},
            "precision_per_class": {"H": round(float(prec_cls_te[0]), 4), "D": round(float(prec_cls_te[1]), 4), "A": round(float(prec_cls_te[2]), 4)},
            "recall_per_class": {"H": round(float(rec_cls_te[0]), 4), "D": round(float(rec_cls_te[1]), 4), "A": round(float(rec_cls_te[2]), 4)},
            "agree_pct": round(float(agree_te.mean() * 100.0), 2),
            "acc_agree_pct": round(float((np.argmax(p1_te[agree_te], axis=1) == y_te[agree_te]).mean() * 100.0), 2) if agree_te.any() else 0.0,
            "mae_total_goals": round(float(np.mean(np.abs((lh_te + la_te) - tot_t_te))), 4),
            "acc_over25_pct": round(float(((o25_te >= 0.5).astype(float) == y_o25_te).mean() * 100.0), 2),
            "acc_btts_pct": round(float(((btts_te >= 0.5).astype(float) == y_btts_te).mean() * 100.0), 2),
            "rps_bet365": round(bm_rps_te, 5) if bm_rps_te is not None else None,
            "rps_bet365_repo_scale": round(bm_rps_te * (2.0 / 3.0), 5) if bm_rps_te is not None else None,
            "acc_bet365_pct": round(bm_acc_te, 2) if bm_acc_te is not None else None,
        },
        "kelly_val": {k: v for k, v in sim_val.items() if k != "bets"},
        "kelly_test_2526": {k: v for k, v in sim_test.items() if k != "bets"},
    }

    # 6. Fit final LIVE production models strictly on history BEFORE 2026-08-01
    #    so the entire 26/27 season in predictions_<league>.json stays 100% out-of-sample.
    live_train_m = (dates1 < pd.Timestamp("2026-08-01")).to_numpy() & all_played_m
    print(f"[dual_model] Fitting live production models on {live_train_m.sum()} played matches (< 2026-08-01)...")
    live_1x2 = _fit_1x2_live_models(X1.loc[live_train_m, feat_1x2].reset_index(drop=True), y1[live_train_m], res1)

    X_uni_all = pd.concat([Xh.loc[live_train_m], Xa.loc[live_train_m]], ignore_index=True)
    y_uni_all = np.concatenate([hg[live_train_m], ag[live_train_m]])
    y_hyb_all = np.concatenate([eff_hg[live_train_m], eff_ag[live_train_m]])

    models_sep_h = _fit_xgb_bag_models(Xh.loc[live_train_m], hg[live_train_m], cfg_h, it_h)
    models_sep_a = _fit_xgb_bag_models(Xa.loc[live_train_m], ag[live_train_m], cfg_a, it_a)
    models_uni = _fit_xgb_bag_models(X_uni_all, y_uni_all, cfg_u, it_u)
    models_hyb = _fit_xgb_bag_models(X_uni_all, y_hyb_all, cfg_y, it_y)

    # Ensemble calibration temperature (fit on Val raw -> cal)
    ens_va_raw = res1["ens_va_raw"]
    ens_temp = fit_temp_scaling(y1[va_m], ens_va_raw) if res1["cal_mode"].startswith("temperature") else 1.0

    bundle = {
        "league_key": league_key,
        "architecture": "Dual-Model Pure No-Prior (1X2 Ensemble + XGBoost Goals) + Consensus Kelly v2",
        "feat_tag": feat_tag,
        "include_lineups": lu_exists,
        "ens_1x2": {
            "features": feat_1x2,
            "names": res1["names"],
            "weights": res1["weights"],
            "dc_prefix": res1["dc_prefix"],
            "dc_temp": float(res1["dc_temp"]),
            "cal_mode": res1["cal_mode"],
            "ens_temp": float(ens_temp),
            "cb_imp_top15": res1["cb_imp_top15"],
            "ord_C": res1["ord_C"],
            "cb_cfg": res1["cb_cfg"],
            "hgb_cfg": res1["hgb_cfg"],
            **live_1x2,
        },
        "xgb_goals": {
            "features": feat_g,
            "blend_weights": [float(x) for x in w_xgb],
            "calibrator": {"alpha": float(alpha), "rho": float(rho), "temp": float(temp)},
            "models_sep_h": models_sep_h,
            "models_sep_a": models_sep_a,
            "models_uni": models_uni,
            "models_hyb": models_hyb,
            "cfgs": {"h": cfg_h, "it_h": it_h, "a": cfg_a, "it_a": it_a, "u": cfg_u, "it_u": it_u, "y": cfg_y, "it_y": it_y},
        },
        "kelly_cfg": kelly_cfg,
        "eval_snapshot": eval_snapshot,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = dual_model_path(league_key)
    with open(out_p, "wb") as f:
        pickle.dump(bundle, f, protocol=5)
    print(f"[dual_model] Saved -> {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)")
    return bundle


def predict_dual_on_frames(
    bundle: dict[str, Any],
    X1_df: pd.DataFrame,
    X2_home_df: pd.DataFrame,
    X2_away_df: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Run both saved models on aligned feature DataFrames."""
    e = bundle["ens_1x2"]
    feat_1x2 = e["features"]
    X1_use = X1_df[feat_1x2].reset_index(drop=True)

    dc_raw, _ = extract_dc_probs(X1_use, prefer_prefix=[e["dc_prefix"]])
    dc_p = apply_temp_scaling(dc_raw, float(e["dc_temp"]))
    ord_p = e["ord_model"].predict_proba(_build_ordinal_features(X1_use))
    cb_stack = np.stack([m.predict_proba(X1_use) for m in e["cb_models"]], axis=0)
    cb_p = cb_stack.mean(axis=0)
    hgb_p = e["hgb_model"].predict_proba(X1_use)

    w_arr = np.array([float(e["weights"][nm]) for nm in e["names"]], dtype=float)
    w_arr = w_arr / w_arr.sum()
    p1_list = [dc_p, ord_p, cb_p, hgb_p]
    p1_raw = np.tensordot(w_arr, np.stack(p1_list, axis=0), axes=(0, 0))
    if e["cal_mode"].startswith("temperature"):
        p_1x2 = apply_temp_scaling(p1_raw, float(e["ens_temp"]))
    else:
        p_1x2 = p1_raw / np.maximum(p1_raw.sum(axis=1, keepdims=True), 1e-12)
    sigma_1x2 = compute_epistemic_sigma(p1_list, w_arr, cb_seed_stack=cb_stack, cb_idx=2)

    g = bundle["xgb_goals"]
    feat_g = g["features"]
    Xh = X2_home_df[feat_g].reset_index(drop=True)
    Xa = X2_away_df[feat_g].reset_index(drop=True)
    wg = g["blend_weights"]

    lh1 = _predict_xgb_bag_models(g["models_sep_h"], Xh)
    la1 = _predict_xgb_bag_models(g["models_sep_a"], Xa)
    lh2 = _predict_xgb_bag_models(g["models_uni"], Xh)
    la2 = _predict_xgb_bag_models(g["models_uni"], Xa)
    lh3 = _predict_xgb_bag_models(g["models_hyb"], Xh)
    la3 = _predict_xgb_bag_models(g["models_hyb"], Xa)

    lam_h = wg[0] * lh1 + wg[1] * lh2 + wg[2] * lh3
    lam_a = wg[0] * la1 + wg[1] * la2 + wg[2] * la3
    cal = g["calibrator"]
    p_goals, p_o25, p_btts = negbin_dc_matrix_to_probs(
        lam_h, lam_a,
        alpha=float(cal["alpha"]),
        rho=float(cal["rho"]),
        temp=float(cal["temp"]),
    )
    sigma_goals = np.maximum(np.abs(p_1x2 - p_goals) / 2.0, 0.015)
    p_blend = 0.5 * (p_1x2 + p_goals)
    p_blend = p_blend / np.maximum(p_blend.sum(axis=1, keepdims=True), 1e-12)

    return {
        "prob_blend": p_blend,
        "prob_1x2": p_1x2,
        "prob_goals": p_goals,
        "sigma_1x2": sigma_1x2,
        "sigma_goals": sigma_goals,
        "lam_h": lam_h,
        "lam_a": lam_a,
        "over25": p_o25,
        "btts": p_btts,
    }


def predict_fixtures_dual(
    league_key: str,
    fx_df: pd.DataFrame,
    bundle: dict[str, Any] | None = None,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Predict upcoming unplayed fixtures using saved dual bundle + causal feature pipeline."""
    if bundle is None:
        bundle = load_dual_bundle(league_key)
    if bundle is None or fx_df is None or len(fx_df) == 0:
        return {}

    fx_in = pd.DataFrame({
        "Date": pd.to_datetime(fx_df["Date"], errors="coerce"),
        "HomeTeam": fx_df["HomeTeam"].astype(str),
        "AwayTeam": fx_df["AwayTeam"].astype(str),
    })
    if "season" in fx_df.columns:
        fx_in["season"] = fx_df["season"].astype(str)
    fx_in = fx_in.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).reset_index(drop=True)

    ds1 = build_no_prior_dataset(
        league_key,
        include_lineups=bool(bundle.get("include_lineups", False)),
        include_op_sp=False,
        extra_future_df=fx_in,
    )
    ds2 = build_goals_feature_frames(league_key, extra_future_df=fx_in)

    m1_fut = ds1["is_future"]
    m2_fut = ds2["is_future"]
    req_keys = set(
        zip(
            pd.to_datetime(fx_in["Date"]).dt.strftime("%Y-%m-%d"),
            fx_in["HomeTeam"].astype(str),
            fx_in["AwayTeam"].astype(str),
        )
    )
    k1_all = list(
        zip(
            pd.to_datetime(ds1["meta"]["Date"]).dt.strftime("%Y-%m-%d"),
            ds1["meta"]["HomeTeam"].astype(str),
            ds1["meta"]["AwayTeam"].astype(str),
        )
    )
    k2_all = list(
        zip(
            pd.to_datetime(ds2["meta"]["Date"]).dt.strftime("%Y-%m-%d"),
            ds2["meta"]["HomeTeam"].astype(str),
            ds2["meta"]["AwayTeam"].astype(str),
        )
    )
    sel1 = np.array([bool(m1_fut[j] or (k1_all[j] in req_keys)) for j in range(len(k1_all))], dtype=bool)
    sel2 = np.array([bool(m2_fut[j] or (k2_all[j] in req_keys)) for j in range(len(k2_all))], dtype=bool)
    meta1_f = ds1["meta"].loc[sel1].reset_index(drop=True)
    meta2_f = ds2["meta"].loc[sel2].reset_index(drop=True)
    if len(meta1_f) == 0:
        return {}

    X1_f = ds1["X"].loc[sel1].reset_index(drop=True)
    X2h_f = ds2["X_home"].loc[sel2].reset_index(drop=True)
    X2a_f = ds2["X_away"].loc[sel2].reset_index(drop=True)
    assert len(meta1_f) == len(meta2_f), f"Future row mismatch: {len(meta1_f)} vs {len(meta2_f)}"

    preds = predict_dual_on_frames(bundle, X1_f, X2h_f, X2a_f)

    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for i in range(len(meta1_f)):
        d_str = pd.Timestamp(meta1_f.loc[i, "Date"]).strftime("%Y-%m-%d")
        home = str(meta1_f.loc[i, "HomeTeam"])
        away = str(meta1_f.loc[i, "AwayTeam"])

        p1 = [round(float(x), 4) for x in preds["prob_1x2"][i]]
        p2 = [round(float(x), 4) for x in preds["prob_goals"][i]]
        pb = [round(float(x), 4) for x in preds["prob_blend"][i]]
        pred_1x2 = OUTCOME_LABELS[int(np.argmax(preds["prob_1x2"][i]))]
        pred_goals = OUTCOME_LABELS[int(np.argmax(preds["prob_goals"][i]))]

        to_h = False
        to_a = False
        if "home_missing_min_share" in X1_f.columns:
            v = X1_f.loc[i, "home_missing_min_share"]
            if np.isfinite(v) and float(v) >= 0.25:
                to_h = True
        if "home_xi_mv_vs_avg" in X1_f.columns:
            v = X1_f.loc[i, "home_xi_mv_vs_avg"]
            if np.isfinite(v) and float(v) <= 0.85:
                to_h = True
        if "away_missing_min_share" in X1_f.columns:
            v = X1_f.loc[i, "away_missing_min_share"]
            if np.isfinite(v) and float(v) >= 0.25:
                to_a = True
        if "away_xi_mv_vs_avg" in X1_f.columns:
            v = X1_f.loc[i, "away_xi_mv_vs_avg"]
            if np.isfinite(v) and float(v) <= 0.85:
                to_a = True

        out[(d_str, home, away)] = {
            "prob_blend": pb,
            "prob_1x2": p1,
            "prob_goals": p2,
            "sigma_1x2": [round(float(x), 4) for x in preds["sigma_1x2"][i]],
            "sigma_goals": [round(float(x), 4) for x in preds["sigma_goals"][i]],
            "goals": {
                "lam_h": round(float(preds["lam_h"][i]), 2),
                "lam_a": round(float(preds["lam_a"][i]), 2),
                "over25": round(float(preds["over25"][i]), 4),
                "btts": round(float(preds["btts"][i]), 4),
            },
            "consensus": {
                "argmax_agree": bool(pred_1x2 == pred_goals),
                "pred_1x2": pred_1x2,
                "pred_goals": pred_goals,
            },
            "turnover_home": to_h,
            "turnover_away": to_a,
        }
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", default="seriea")
    args = ap.parse_args()
    train_and_save_dual_model(args.league)

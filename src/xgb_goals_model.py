#!/usr/bin/env python3
"""Pure XGBoost Goal-Prediction Engine from scratch (zero bookmaker odds, zero Solution C).

Predicts expected goals (lam_h, lam_a) directly using dedicated ASYMMETRIC
attack-vs-defense features (never collapsed into home-away diffs alone!):
  - XGB_1_Separate_Poisson:    2 separate XGBRegressor(count:poisson) for Home & Away
  - XGB_2_Unified_2x_Poisson:  1 unified XGBRegressor(count:poisson) on 2*N team-match rows
  - XGB_3_Unified_2x_HybridXG: 1 unified XGBRegressor(count:poisson) on denoised (npxG/sXG + Goals)
  - XGB_4_Pure_Blend:          convex lambda blend of the 3 pure XGBoost models

Scoreline matrix conversion:
  - Compares Poisson-DC (alpha=0, rho in [-0.30, 0.30], temp in [0.60, 1.80])
    vs Negative Binomial-DC (alpha in [0.0, 0.35], rho, temp) tuned strictly on VAL.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EXT_DIR = DATA_DIR / "external"

sys.path.insert(0, str(ROOT / "src"))
from no_prior_engine import (  # noqa: E402
    FORBIDDEN_ODDS_PREFIXES,
    GOAL_TARGET_COLS,
    _add_synthetic_xg_dc,
    _merge_raw_non_odds_stats,
    _norm_key_team,
    compute_causal_dixon_coles,
    compute_multi_elo,
    compute_online_pi_ratings,
    compute_understat_seriea_features,
)
from no_prior_models import ece_score, log_loss_score, rps_score  # noqa: E402

SEEDS_XGB = [42, 101, 202, 303, 404]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Negative Binomial + Dixon-Coles Scoreline Matrix Converter
# ─────────────────────────────────────────────────────────────────────────────
def negbin_dc_matrix_to_probs(
    lam_h: np.ndarray,
    lam_a: np.ndarray,
    alpha: float = 0.0,
    rho: float = -0.05,
    temp: float = 1.0,
    max_goals: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 0..10 x 0..10 NegBin/Poisson + Dixon-Coles matrix -> (1X2, O2.5, BTTS)."""
    lh = np.clip(np.asarray(lam_h, dtype=float), 0.05, 6.5)
    la = np.clip(np.asarray(lam_a, dtype=float), 0.05, 6.5)
    k = np.arange(max_goals + 1, dtype=float)
    a = max(float(alpha), 0.0)

    if a < 1e-5:
        lg = gammaln(k + 1.0)
        ph_k = np.exp(-lh[:, None] + k[None, :] * np.log(lh[:, None]) - lg[None, :])
        pa_k = np.exp(-la[:, None] + k[None, :] * np.log(la[:, None]) - lg[None, :])
    else:
        r = 1.0 / a
        lg_r = gammaln(r)
        lg_k1 = gammaln(k + 1.0)
        lg_kr = gammaln(k + r)

        p_h = r / (r + lh)
        p_a = r / (r + la)
        ph_k = np.exp(
            lg_kr[None, :] - lg_r - lg_k1[None, :]
            + r * np.log(np.clip(p_h[:, None], 1e-12, 1.0))
            + k[None, :] * np.log(np.clip(1.0 - p_h[:, None], 1e-12, 1.0))
        )
        pa_k = np.exp(
            lg_kr[None, :] - lg_r - lg_k1[None, :]
            + r * np.log(np.clip(p_a[:, None], 1e-12, 1.0))
            + k[None, :] * np.log(np.clip(1.0 - p_a[:, None], 1e-12, 1.0))
        )

    mat = ph_k[:, :, None] * pa_k[:, None, :]

    r_dc = float(rho)
    if r_dc != 0.0:
        mat[:, 0, 0] *= np.maximum(1.0 - lh * la * r_dc, 1e-6)
        mat[:, 0, 1] *= np.maximum(1.0 + lh * r_dc, 1e-6)
        mat[:, 1, 0] *= np.maximum(1.0 + la * r_dc, 1e-6)
        mat[:, 1, 1] *= np.maximum(1.0 - r_dc, 1e-6)

    mat /= np.maximum(mat.sum(axis=(1, 2), keepdims=True), 1e-12)
    gh, ga = np.meshgrid(np.arange(max_goals + 1), np.arange(max_goals + 1), indexing="ij")

    p_1x2 = np.column_stack([
        mat[:, gh > ga].sum(axis=1),
        mat[:, gh == ga].sum(axis=1),
        mat[:, gh < ga].sum(axis=1),
    ])
    p_1x2 = np.clip(p_1x2, 1e-8, 1.0)
    p_1x2 /= p_1x2.sum(axis=1, keepdims=True)

    t = float(temp)
    if abs(t - 1.0) > 1e-4:
        lp = np.log(p_1x2) / max(t, 0.25)
        lp -= lp.max(axis=1, keepdims=True)
        e = np.exp(lp)
        p_1x2 = e / e.sum(axis=1, keepdims=True)

    p_o25 = np.clip(mat[:, (gh + ga) >= 3].sum(axis=1), 1e-6, 1.0 - 1e-6)
    p_btts = np.clip(mat[:, (gh >= 1) & (ga >= 1)].sum(axis=1), 1e-6, 1.0 - 1e-6)
    return p_1x2, p_o25, p_btts


def fit_scoreline_calibrator(
    y_1x2_va: np.ndarray,
    lam_h_va: np.ndarray,
    lam_a_va: np.ndarray,
    use_negbin: bool = False,
) -> tuple[float, float, float]:
    """Fit (alpha, rho, temp) strictly on Validation minimizing 1X2 RPS."""
    if not use_negbin:
        def obj(p):
            rho, temp = float(p[0]), float(p[1])
            p1, _, _ = negbin_dc_matrix_to_probs(lam_h_va, lam_a_va, alpha=0.0, rho=rho, temp=temp)
            return rps_score(y_1x2_va, p1)
        res = minimize(obj, x0=[-0.05, 1.0], bounds=[(-0.30, 0.30), (0.60, 1.80)], method="L-BFGS-B")
        return 0.0, float(res.x[0]), float(res.x[1])

    def obj_nb(p):
        alpha, rho, temp = float(p[0]), float(p[1]), float(p[2])
        p1, _, _ = negbin_dc_matrix_to_probs(lam_h_va, lam_a_va, alpha=alpha, rho=rho, temp=temp)
        return rps_score(y_1x2_va, p1)
    res = minimize(
        obj_nb,
        x0=[0.05, -0.05, 1.0],
        bounds=[(0.0, 0.35), (-0.30, 0.30), (0.60, 1.80)],
        method="L-BFGS-B",
    )
    return float(res.x[0]), float(res.x[1]), float(res.x[2])


# ─────────────────────────────────────────────────────────────────────────────
# 2. Asymmetric Attack-vs-Defense Feature Builder (Home/Away + 2x Unified)
# ─────────────────────────────────────────────────────────────────────────────
def build_goals_feature_frames(league_key: str, extra_future_df: pd.DataFrame | None = None) -> dict:
    from leagues import get_league

    lg = get_league(league_key)
    clean_df = pd.read_csv(lg.clean_path, parse_dates=["Date"]).sort_values("Date", kind="mergesort").reset_index(drop=True)
    clean_df = _merge_raw_non_odds_stats(clean_df, Path(lg.raw_path))
    clean_df["_is_future"] = False

    if extra_future_df is not None and len(extra_future_df) > 0:
        fx = extra_future_df.copy()
        fx["Date"] = pd.to_datetime(fx["Date"], errors="coerce")
        fx = fx.dropna(subset=["Date", "HomeTeam", "AwayTeam"])
        fx["HomeTeam"] = fx["HomeTeam"].astype(str)
        fx["AwayTeam"] = fx["AwayTeam"].astype(str)
        if "season" not in fx.columns:
            fx["season"] = str(clean_df["season"].iloc[-1])
        fx["FTHG"] = np.nan
        fx["FTAG"] = np.nan
        fx["FTR"] = np.nan
        for c in ("HTHG", "HTAG", "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR"):
            if c in clean_df.columns:
                fx[c] = np.nan
        fx["_is_future"] = True
        keep_cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "season", "_is_future"] + [
            c for c in ("HTHG", "HTAG", "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR")
            if c in clean_df.columns
        ]
        ck_clean = set(
            pd.to_datetime(clean_df["Date"]).dt.strftime("%Y-%m-%d")
            + "|" + clean_df["HomeTeam"].astype(str)
            + "|" + clean_df["AwayTeam"].astype(str)
        )
        fx_k = (
            fx["Date"].dt.strftime("%Y-%m-%d")
            + "|" + fx["HomeTeam"].astype(str)
            + "|" + fx["AwayTeam"].astype(str)
        )
        fx = fx[~fx_k.isin(ck_clean)]
        if len(fx) > 0:
            clean_df = pd.concat(
                [clean_df[keep_cols], fx[keep_cols]],
                ignore_index=True,
            ).sort_values(["Date", "_is_future"], kind="mergesort").reset_index(drop=True)

    is_future = clean_df["_is_future"].to_numpy(dtype=bool)
    clean_df = clean_df.drop(columns=["_is_future"])
    n = len(clean_df)
    dates = pd.to_datetime(clean_df["Date"])
    total_rounds = 38 if league_key == "seriea" else 34

    print(f"  [1/4] Causal monthly Dixon-Coles ({n} rows)...")
    dc_df = compute_causal_dixon_coles(clean_df, half_life_years=1.5, goal_cols=("FTHG", "FTAG"), prefix="dc", l2_reg=0.08, burn_in=100, use_tau=True)
    dc_sxg_df = _add_synthetic_xg_dc(clean_df, train_cutoff="2023-08-01")

    print("  [2/4] Online Pi-Ratings + Multi-Speed MoV Elo...")
    opi_df = compute_online_pi_ratings(clean_df)
    elo_df = compute_multi_elo(clean_df)
    elo_slow_h = elo_df["elo_slow_exp_h"].to_numpy()
    # Recover slow Elo values individually for asymmetric features
    slow_diff = elo_df["elo_slow_diff"].to_numpy()
    elo_h_val = 1500.0 + 0.5 * slow_diff
    elo_a_val = 1500.0 - 0.5 * slow_diff

    print("  [3/4] Un-differenced attack/defense EWMAs (overall + venue-specific)...")
    fthg = clean_df["FTHG"].to_numpy(dtype=float)
    ftag = clean_df["FTAG"].to_numpy(dtype=float)
    hs = clean_df["HS"].to_numpy(dtype=float)
    as_ = clean_df["AS"].to_numpy(dtype=float)
    hst = clean_df["HST"].to_numpy(dtype=float)
    ast = clean_df["AST"].to_numpy(dtype=float)
    hc = clean_df["HC"].to_numpy(dtype=float)
    ac = clean_df["AC"].to_numpy(dtype=float)
    hthg = clean_df["HTHG"].to_numpy(dtype=float)
    htag = clean_df["HTAG"].to_numpy(dtype=float)
    hr = clean_df["HR"].to_numpy(dtype=float)
    ar = clean_df["AR"].to_numpy(dtype=float)

    # Strictly causal expanding league average goals per team-game (shift(1))
    all_g = 0.5 * (fthg + ftag)
    exp_league_g = pd.Series(all_g).shift(1).expanding(min_periods=10).mean().fillna(1.30).to_numpy(dtype=float)

    # Load Open-Play / Set-Piece targets (STRICTLY shift(1) for features, separate for HybridXG!)
    op_path = EXT_DIR / f"tm_op_sp_{league_key}.csv"
    op_df = pd.read_csv(op_path, parse_dates=["Date"]).drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"], keep="first") if op_path.exists() else pd.DataFrame()
    base_keys = pd.DataFrame({"Date": dates, "HomeTeam": clean_df["HomeTeam"].astype(str), "AwayTeam": clean_df["AwayTeam"].astype(str)})
    if len(op_df):
        op_m = base_keys.merge(
            op_df[["Date", "HomeTeam", "AwayTeam", "home_op_g", "away_op_g", "home_sp_g", "away_sp_g", "eff_hg", "eff_ag"]],
            on=["Date", "HomeTeam", "AwayTeam"], how="left",
        )
        h_op_raw = pd.to_numeric(op_m["home_op_g"], errors="coerce").to_numpy()
        a_op_raw = pd.to_numeric(op_m["away_op_g"], errors="coerce").to_numpy()
        h_sp_raw = pd.to_numeric(op_m["home_sp_g"], errors="coerce").to_numpy()
        a_sp_raw = pd.to_numeric(op_m["away_sp_g"], errors="coerce").to_numpy()
        eff_hg = pd.to_numeric(op_m["eff_hg"], errors="coerce").fillna(pd.Series(fthg)).to_numpy(dtype=float)
        eff_ag = pd.to_numeric(op_m["eff_ag"], errors="coerce").fillna(pd.Series(ftag)).to_numpy(dtype=float)
    else:
        h_op_raw = a_op_raw = h_sp_raw = a_sp_raw = np.full(n, np.nan)
        eff_hg, eff_ag = fthg.copy(), ftag.copy()

    # Build chronological per-team timeline
    h_t = pd.DataFrame({
        "row_idx": np.arange(n), "Date": dates, "season": clean_df["season"].astype(str),
        "team": clean_df["HomeTeam"].astype(str), "is_home": 1,
        "gf": fthg, "ga": ftag, "sh_f": hs, "sh_a": as_, "st_f": hst, "st_a": ast,
        "cor_f": hc, "cor_a": ac, "ht_gf": hthg, "ht_ga": htag, "red": hr,
        "op_gf": h_op_raw, "op_ga": a_op_raw, "sp_gf": h_sp_raw, "sp_ga": a_sp_raw,
        "sot_acc": np.where(hs > 0, hst / np.maximum(hs, 1.0), np.nan),
    })
    a_t = pd.DataFrame({
        "row_idx": np.arange(n), "Date": dates, "season": clean_df["season"].astype(str),
        "team": clean_df["AwayTeam"].astype(str), "is_home": 0,
        "gf": ftag, "ga": fthg, "sh_f": as_, "sh_a": hs, "st_f": ast, "st_a": hst,
        "cor_f": ac, "cor_a": hc, "ht_gf": htag, "ht_ga": hthg, "red": ar,
        "op_gf": a_op_raw, "op_ga": h_op_raw, "sp_gf": a_sp_raw, "sp_ga": h_sp_raw,
        "sot_acc": np.where(as_ > 0, ast / np.maximum(as_, 1.0), np.nan),
    })
    apps = pd.concat([h_t, a_t], ignore_index=True).sort_values(["team", "Date", "row_idx"], kind="mergesort").reset_index(drop=True)
    g = apps.groupby("team", sort=False)

    for col, spans in [
        ("gf", (5, 15)), ("ga", (5, 15)),
        ("sh_f", (5, 15)), ("sh_a", (5, 15)),
        ("st_f", (5, 15)), ("st_a", (5, 15)),
        ("cor_f", (5, 15)), ("cor_a", (10,)),
        ("ht_gf", (10,)), ("ht_ga", (10,)),
        ("sot_acc", (10,)),
        ("op_gf", (10,)), ("op_ga", (10,)),
        ("sp_gf", (20,)), ("sp_ga", (20,)),
    ]:
        sh = g[col].shift(1)
        for sp in spans:
            apps[f"{col}_e{sp}"] = sh.groupby(apps["team"], sort=False).transform(lambda s: s.ewm(span=sp, min_periods=1).mean())

    # Venue-specific rolling gf/ga (home games only for home, away only for away)
    gv = apps.groupby(["team", "is_home"], sort=False)
    for col in ("gf", "ga"):
        shv = gv[col].shift(1)
        apps[f"{col}_venue_e5"] = shv.groupby([apps["team"], apps["is_home"]], sort=False).transform(
            lambda s: s.ewm(span=5, min_periods=1).mean()
        )

    apps["prev_red"] = g["red"].shift(1).fillna(0.0)
    apps["rest_days"] = g["Date"].diff().dt.days.clip(lower=0, upper=14)
    apps["_played"] = apps["gf"].notna().astype(float)
    apps["s_played"] = apps.groupby(["team", "season"], sort=False)["_played"].cumsum() - apps["_played"]

    seasons_sorted = sorted(clean_df["season"].astype(str).unique())
    season_teams = {
        s: set(clean_df.loc[clean_df["season"].astype(str) == s, "HomeTeam"])
        | set(clean_df.loc[clean_df["season"].astype(str) == s, "AwayTeam"])
        for s in seasons_sorted
    }
    prev_s = {seasons_sorted[i]: seasons_sorted[i - 1] for i in range(1, len(seasons_sorted))}
    apps["promoted"] = [
        0.0 if (prev_s.get(s) is None or t in season_teams[prev_s[s]]) else 1.0
        for t, s in zip(apps["team"], apps["season"])
    ]

    hh = apps[apps["is_home"] == 1].set_index("row_idx").reindex(np.arange(n))
    aa = apps[apps["is_home"] == 0].set_index("row_idx").reindex(np.arange(n))

    print("  [4/4] External data (Transfermarkt MV/fatigue/lineups + Understat Serie A)...")
    # Transfermarkt squad MV & fatigue
    mv_path = EXT_DIR / f"tm_squad_values_{league_key}.csv"
    fat_path = EXT_DIR / f"tm_fatigue_{league_key}.csv"
    lu_path = EXT_DIR / f"tm_lineup_features_{league_key}.csv"

    h_log_mv = np.full(n, np.nan)
    a_log_mv = np.full(n, np.nan)
    if mv_path.exists():
        mv = pd.read_csv(mv_path, parse_dates=["date"]).dropna(subset=["date", "team"]).sort_values("date")
        rhs = mv[["team", "date", "squad_mv_top18"]].sort_values("date")

        def _join_mv_g(team_col: str) -> np.ndarray:
            lhs = pd.DataFrame({
                "date": dates.values,
                "team": clean_df[team_col].astype(str).values,
                "_orig_idx": np.arange(n),
            }).sort_values("date")
            merged = pd.merge_asof(
                lhs, rhs, on="date", by="team",
                direction="backward", tolerance=pd.Timedelta("365 days"),
                allow_exact_matches=True,
            ).sort_values("_orig_idx").reset_index(drop=True)
            vals = merged["squad_mv_top18"].to_numpy(float)
            return np.where(np.isfinite(vals), np.log(np.maximum(vals, 1e5)), np.nan)

        h_log_mv = _join_mv_g("HomeTeam")
        a_log_mv = _join_mv_g("AwayTeam")

    h_ac_rest = a_ac_rest = h_eu = a_eu = np.full(n, np.nan)
    if fat_path.exists():
        fat = pd.read_csv(fat_path, parse_dates=["date"])
        f_df = base_keys.merge(
            fat[["team", "date", "all_comp_rest_days", "played_europe_last_7d"]].rename(
                columns={"team": "HomeTeam", "date": "Date", "all_comp_rest_days": "h_r", "played_europe_last_7d": "h_e"}
            ), on=["HomeTeam", "Date"], how="left",
        ).merge(
            fat[["team", "date", "all_comp_rest_days", "played_europe_last_7d"]].rename(
                columns={"team": "AwayTeam", "date": "Date", "all_comp_rest_days": "a_r", "played_europe_last_7d": "a_e"}
            ), on=["AwayTeam", "Date"], how="left",
        )
        h_ac_rest = f_df["h_r"].to_numpy(float)
        a_ac_rest = f_df["a_r"].to_numpy(float)
        h_eu = f_df["h_e"].to_numpy(float)
        a_eu = f_df["a_e"].to_numpy(float)

    xi_log_diff = miss_mv_diff = h_miss_mv = a_miss_mv = h_miss_ga = a_miss_ga = h_miss_min = a_miss_min = np.full(n, np.nan)
    if lu_path.exists():
        lu = pd.read_csv(lu_path, parse_dates=["Date"]).drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"], keep="first")
        l_df = base_keys.merge(lu, on=["Date", "HomeTeam", "AwayTeam"], how="left")
        xi_log_diff = pd.to_numeric(l_df["xi_log_mv_diff"], errors="coerce").to_numpy()
        miss_mv_diff = pd.to_numeric(l_df["missing_mv_share_diff"], errors="coerce").to_numpy()
        h_miss_ga = pd.to_numeric(l_df["home_missing_ga_share"], errors="coerce").to_numpy()
        a_miss_ga = pd.to_numeric(l_df["away_missing_ga_share"], errors="coerce").to_numpy()
        h_miss_min = pd.to_numeric(l_df["home_missing_min_share"], errors="coerce").to_numpy()
        a_miss_min = pd.to_numeric(l_df["away_missing_min_share"], errors="coerce").to_numpy()

    # Optional Understat Serie A side-specific causal EWMAs + dc_xg_lam
    us_side: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    dc_xg_lh = dc_xg_la = None
    if league_key == "seriea":
        _, dc_xg_df = compute_understat_seriea_features(clean_df)
        if len(dc_xg_df):
            dc_xg_lh = dc_xg_df["dc_xg_lam_h"].to_numpy(float)
            dc_xg_la = dc_xg_df["dc_xg_lam_a"].to_numpy(float)

        uh_path = DATA_DIR / "understat_history_seriea.csv"
        if uh_path.exists():
            uh = pd.read_csv(uh_path)
            uh["date"] = pd.to_datetime(uh["date"], errors="coerce")
            uh = uh.dropna(subset=["date", "team"]).sort_values(["team", "date"])
            uh["team_norm"] = uh["team"].map(_norm_key_team)
            uh["fin_luck"] = pd.to_numeric(uh["scored"], errors="coerce") - pd.to_numeric(uh["xG"], errors="coerce")
            uh["ppda"] = pd.to_numeric(uh["ppda_att"], errors="coerce") / np.maximum(pd.to_numeric(uh["ppda_def"], errors="coerce"), 1.0)
            uh["ppda_all"] = pd.to_numeric(uh["ppda_allowed_att"], errors="coerce") / np.maximum(pd.to_numeric(uh["ppda_allowed_def"], errors="coerce"), 1.0)
            for col, sp_list in [
                ("npxG", (5, 15)), ("npxGA", (5, 15)),
                ("deep", (10,)), ("deep_allowed", (10,)),
                ("ppda", (10,)), ("ppda_all", (10,)), ("fin_luck", (10,)),
            ]:
                sh = pd.to_numeric(uh[col], errors="coerce").groupby(uh["team_norm"], sort=False).shift(1)
                for sp in sp_list:
                    uh[f"{col}_e{sp}"] = sh.groupby(uh["team_norm"], sort=False).transform(lambda s: s.ewm(span=sp, min_periods=1).mean())

            keep_u = ["date", "team_norm", "npxG_e5", "npxG_e15", "npxGA_e5", "npxGA_e15", "deep_e10", "deep_allowed_e10", "ppda_e10", "ppda_all_e10", "fin_luck_e10"]
            uh_sub = uh[keep_u].sort_values("date")

            def _join_u(team_ser):
                lhs = pd.DataFrame({"date": dates.values, "team_norm": team_ser.map(_norm_key_team).values, "_i": np.arange(n)}).sort_values("date")
                return pd.merge_asof(lhs, uh_sub, on="date", by="team_norm", direction="backward", tolerance=pd.Timedelta("30 days"), allow_exact_matches=True).sort_values("_i").reset_index(drop=True)

            hu = _join_u(clean_df["HomeTeam"])
            au = _join_u(clean_df["AwayTeam"])
            for col in ("npxG_e5", "npxG_e15", "npxGA_e5", "npxGA_e15", "deep_e10", "deep_allowed_e10", "ppda_e10", "ppda_all_e10", "fin_luck_e10"):
                us_side[col] = (hu[col].to_numpy(float), au[col].to_numpy(float))

    def _build_side_df(side: str) -> pd.DataFrame:
        is_h = (side == "home")
        tm = hh if is_h else aa
        op = aa if is_h else hh
        d = {
            "is_home": np.ones(n) if is_h else np.zeros(n),
            "dc_lam_team": dc_df["dc_lam_h" if is_h else "dc_lam_a"].to_numpy(float),
            "dc_lam_opp": dc_df["dc_lam_a" if is_h else "dc_lam_h"].to_numpy(float),
            "dc_sxg_lam_team": dc_sxg_df["dc_sxg_lam_h" if is_h else "dc_sxg_lam_a"].to_numpy(float),
            "dc_sxg_lam_opp": dc_sxg_df["dc_sxg_lam_a" if is_h else "dc_sxg_lam_h"].to_numpy(float),
            "dc_att_diff": (dc_df["dc_att_diff"].to_numpy(float)) * (1.0 if is_h else -1.0),
            "dc_def_diff": (dc_df["dc_def_diff"].to_numpy(float)) * (1.0 if is_h else -1.0),
            "opi_team": opi_df["opi_home_H" if is_h else "opi_away_A"].to_numpy(float),
            "opi_opp": opi_df["opi_away_A" if is_h else "opi_home_H"].to_numpy(float),
            "opi_diff": opi_df["opi_diff"].to_numpy(float) * (1.0 if is_h else -1.0),
            "opi_team_mom5": opi_df["opi_home_mom5" if is_h else "opi_away_mom5"].to_numpy(float),
            "elo_team_slow": elo_h_val if is_h else elo_a_val,
            "elo_opp_slow": elo_a_val if is_h else elo_h_val,
            "elo_slow_diff": slow_diff * (1.0 if is_h else -1.0),
            "elo_fast_diff": elo_df["elo_fast_diff"].to_numpy(float) * (1.0 if is_h else -1.0),
            "elo_exp_team": elo_slow_h if is_h else (1.0 - elo_slow_h),
            # Attacking output of team
            "team_gf_e5": tm["gf_e5"].to_numpy(float),
            "team_gf_e15": tm["gf_e15"].to_numpy(float),
            "team_gf_venue_e5": tm["gf_venue_e5"].to_numpy(float),
            "team_sh_f_e5": tm["sh_f_e5"].to_numpy(float),
            "team_sh_f_e15": tm["sh_f_e15"].to_numpy(float),
            "team_st_f_e5": tm["st_f_e5"].to_numpy(float),
            "team_st_f_e15": tm["st_f_e15"].to_numpy(float),
            "team_sot_acc_e10": tm["sot_acc_e10"].to_numpy(float),
            "team_cor_f_e5": tm["cor_f_e5"].to_numpy(float),
            "team_cor_f_e15": tm["cor_f_e15"].to_numpy(float),
            "team_ht_gf_e10": tm["ht_gf_e10"].to_numpy(float),
            "team_op_gf_e10": tm["op_gf_e10"].to_numpy(float),
            "team_sp_gf_e20": tm["sp_gf_e20"].to_numpy(float),
            # Defensive vulnerability of opponent (critical for predicting team's goals!)
            "opp_ga_e5": op["ga_e5"].to_numpy(float),
            "opp_ga_e15": op["ga_e15"].to_numpy(float),
            "opp_ga_venue_e5": op["ga_venue_e5"].to_numpy(float),
            "opp_sh_a_e5": op["sh_a_e5"].to_numpy(float),
            "opp_sh_a_e15": op["sh_a_e15"].to_numpy(float),
            "opp_st_a_e5": op["st_a_e5"].to_numpy(float),
            "opp_st_a_e15": op["st_a_e15"].to_numpy(float),
            "opp_cor_a_e10": op["cor_a_e10"].to_numpy(float),
            "opp_ht_ga_e10": op["ht_ga_e10"].to_numpy(float),
            "opp_op_ga_e10": op["op_ga_e10"].to_numpy(float),
            "opp_sp_ga_e20": op["sp_ga_e20"].to_numpy(float),
            # Symmetric context of team defense & opp attack (for match tempo!)
            "team_ga_e15": tm["ga_e15"].to_numpy(float),
            "opp_gf_e15": op["gf_e15"].to_numpy(float),
            # Direct multiplicative attack x opp-defense interactions
            "att_x_opp_def_g": tm["gf_e15"].to_numpy(float) * op["ga_e15"].to_numpy(float),
            "att_x_opp_def_sot": tm["st_f_e15"].to_numpy(float) * op["st_a_e15"].to_numpy(float),
            "att_x_opp_def_sp": tm["sp_gf_e20"].to_numpy(float) * op["sp_ga_e20"].to_numpy(float),
            # Squad Value, Lineups (A/B), Discipline & Context
            "log_mv_team": h_log_mv if is_h else a_log_mv,
            "log_mv_opp": a_log_mv if is_h else h_log_mv,
            "log_mv_diff": (h_log_mv - a_log_mv) * (1.0 if is_h else -1.0),
            "xi_log_mv_diff": xi_log_diff * (1.0 if is_h else -1.0),
            "missing_mv_share_diff": miss_mv_diff * (1.0 if is_h else -1.0),
            "team_missing_ga_share": h_miss_ga if is_h else a_miss_ga,
            "opp_missing_min_share": a_miss_min if is_h else h_miss_min,
            "team_prev_red": tm["prev_red"].to_numpy(float),
            "opp_prev_red": op["prev_red"].to_numpy(float),
            "team_rest_days": tm["rest_days"].to_numpy(float),
            "opp_rest_days": op["rest_days"].to_numpy(float),
            "all_comp_rest_diff": (h_ac_rest - a_ac_rest) * (1.0 if is_h else -1.0),
            "europe_fatigue_diff": (h_eu - a_eu) * (1.0 if is_h else -1.0),
            "team_promoted": tm["promoted"].to_numpy(float),
            "opp_promoted": op["promoted"].to_numpy(float),
            "matchday_progress": (0.5 * (hh["s_played"].to_numpy(float) + aa["s_played"].to_numpy(float))) / float(total_rounds),
            "expanding_league_g_avg": exp_league_g,
        }
        if dc_xg_lh is not None and dc_xg_la is not None:
            d["dc_xg_lam_team"] = dc_xg_lh if is_h else dc_xg_la
            d["dc_xg_lam_opp"] = dc_xg_la if is_h else dc_xg_lh
        if us_side:
            ti, oi = (0, 1) if is_h else (1, 0)
            d["team_npxg_e5"] = us_side["npxG_e5"][ti]
            d["team_npxg_e15"] = us_side["npxG_e15"][ti]
            d["opp_npxga_e5"] = us_side["npxGA_e5"][oi]
            d["opp_npxga_e15"] = us_side["npxGA_e15"][oi]
            d["team_deep_e10"] = us_side["deep_e10"][ti]
            d["opp_deep_allowed_e10"] = us_side["deep_allowed_e10"][oi]
            d["team_ppda_e10"] = us_side["ppda_e10"][ti]
            d["opp_ppda_all_e10"] = us_side["ppda_all_e10"][oi]
            d["team_fin_luck_e10"] = us_side["fin_luck_e10"][ti]
            d["att_x_opp_def_npxg"] = us_side["npxG_e15"][ti] * us_side["npxGA_e15"][oi]

        df_out = pd.DataFrame(d)
        for c in df_out.columns:
            assert not c.startswith(FORBIDDEN_ODDS_PREFIXES), f"FORBIDDEN ODDS: {c}"
            assert c not in GOAL_TARGET_COLS, f"LEAKED TARGET: {c}"
            assert c not in ("days_to_next_europe", "league_stakes", "match_stakes"), f"FORBIDDEN C: {c}"
        return df_out

    X_home = _build_side_df("home")
    X_away = _build_side_df("away")

    return {
        "league": lg,
        "meta": clean_df[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "season"]].copy(),
        "y_1x2": clean_df["FTR"].map({"H": 0, "D": 1, "A": 2}).fillna(-1).to_numpy(dtype=int),
        "is_future": is_future,
        "hg": np.clip(fthg, 0.0, 12.0),
        "ag": np.clip(ftag, 0.0, 12.0),
        "eff_hg": np.clip(eff_hg, 0.0, 12.0),
        "eff_ag": np.clip(eff_ag, 0.0, 12.0),
        "X_home": X_home,
        "X_away": X_away,
        "features": list(X_home.columns),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Pure XGBoost Poisson Training & Tuning
# ─────────────────────────────────────────────────────────────────────────────
def tune_xgb_poisson(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
) -> tuple[dict, int]:
    best_cfg = {"max_depth": 3, "min_child_weight": 20, "reg_lambda": 25.0, "subsample": 0.8, "colsample_bytree": 0.7, "learning_rate": 0.02}
    best_iter = 150
    best_loss = 1e18

    for depth in [2, 3]:
        for mcw in [15, 35]:
            for reg_l2 in [15.0, 40.0]:
                m = xgb.XGBRegressor(
                    objective="count:poisson",
                    eval_metric="poisson-nloglik",
                    n_estimators=700,
                    learning_rate=0.02,
                    max_depth=depth,
                    min_child_weight=mcw,
                    reg_lambda=reg_l2,
                    reg_alpha=1.0,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    early_stopping_rounds=40,
                    tree_method="hist",
                    random_state=42,
                    n_jobs=-1,
                )
                m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
                score = float(m.best_score)
                if score < best_loss:
                    best_loss = score
                    best_iter = max(int(m.best_iteration) + 1, 35)
                    best_cfg = {
                        "max_depth": depth,
                        "min_child_weight": mcw,
                        "reg_lambda": reg_l2,
                        "reg_alpha": 1.0,
                        "subsample": 0.8,
                        "colsample_bytree": 0.7,
                        "learning_rate": 0.02,
                    }
    return best_cfg, best_iter


def fit_xgb_bag(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_preds: list[pd.DataFrame],
    cfg: dict,
    n_estimators: int,
    seeds: list[int] = SEEDS_XGB,
) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
    """Train multi-seed XGBoost Poisson bag. Returns (mean_preds_list, gain_imp, per_seed_preds_for_first)."""
    acc = [[] for _ in X_preds]
    imps = []
    cols = list(X_tr.columns)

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
        for j, Xp in enumerate(X_preds):
            acc[j].append(np.clip(m.predict(Xp), 0.05, 7.0))
        b_scores = m.get_booster().get_score(importance_type="gain")
        imps.append(np.array([float(b_scores.get(c, 0.0)) for c in cols]))

    means = [np.mean(lst, axis=0) for lst in acc]
    mean_imp = np.mean(imps, axis=0)
    return means, mean_imp, acc[0]


def evaluate_lambdas(
    y_1x2: np.ndarray,
    hg: np.ndarray,
    ag: np.ndarray,
    lam_h: np.ndarray,
    lam_a: np.ndarray,
    alpha: float,
    rho: float,
    temp: float,
) -> dict:
    p_1x2, p_o25, p_btts = negbin_dc_matrix_to_probs(lam_h, lam_a, alpha=alpha, rho=rho, temp=temp)
    preds = np.argmax(p_1x2, axis=1)
    tot_t = hg + ag
    tot_p = lam_h + lam_a
    y_o25 = (tot_t >= 3).astype(float)
    y_btts = ((hg >= 1) & (ag >= 1)).astype(float)
    d_mask = (y_1x2 == 1)
    d_rec = float((preds[d_mask] == 1).mean() * 100.0) if d_mask.any() else 0.0
    lh_c = np.clip(lam_h, 0.05, 7.0)
    la_c = np.clip(lam_a, 0.05, 7.0)
    p_dev = float(np.mean((lh_c - hg * np.log(lh_c)) + (la_c - ag * np.log(la_c))))
    rps_std = rps_score(y_1x2, p_1x2)
    return {
        "n": int(len(y_1x2)),
        "rps": round(rps_std, 5),
        "rps_repo_scale": round(rps_std * (2.0 / 3.0), 5),
        "log_loss": round(log_loss_score(y_1x2, p_1x2), 5),
        "accuracy_pct": round(float((preds == y_1x2).mean() * 100.0), 2),
        "ece": round(ece_score(y_1x2, p_1x2), 5),
        "draw_recall_pct": round(d_rec, 2),
        "mae_total_goals": round(float(np.mean(np.abs(tot_t - tot_p))), 4),
        "rmse_total_goals": round(float(np.sqrt(np.mean((tot_t - tot_p) ** 2))), 4),
        "poisson_dev": round(p_dev, 4),
        "over25_acc_pct": round(float(((p_o25 >= 0.5) == (y_o25 >= 0.5)).mean() * 100.0), 2),
        "over25_brier": round(float(np.mean((p_o25 - y_o25) ** 2)), 5),
        "btts_acc_pct": round(float(((p_btts >= 0.5) == (y_btts >= 0.5)).mean() * 100.0), 2),
        "btts_brier": round(float(np.mean((p_btts - y_btts) ** 2)), 5),
        "alpha": round(float(alpha), 4),
        "rho": round(float(rho), 4),
        "temp": round(float(temp), 4),
    }


def run_pure_xgb_goals(ds: dict, tr_mask: np.ndarray, va_mask: np.ndarray, te_mask: np.ndarray) -> dict:
    trva_mask = tr_mask | va_mask
    Xh, Xa = ds["X_home"], ds["X_away"]
    hg, ag = ds["hg"], ds["ag"]
    ehg, eag = ds["eff_hg"], ds["eff_ag"]
    y = ds["y_1x2"]
    cols = ds["features"]

    # ── Model 1: Separate Home & Away XGBoost Poisson ───────────────────────
    cfg_h, it_h = tune_xgb_poisson(Xh.loc[tr_mask], hg[tr_mask], Xh.loc[va_mask], hg[va_mask])
    cfg_a, it_a = tune_xgb_poisson(Xa.loc[tr_mask], ag[tr_mask], Xa.loc[va_mask], ag[va_mask])
    (lh1_va, lh1_te), imp_h, _ = fit_xgb_bag(Xh.loc[tr_mask], hg[tr_mask], [Xh.loc[va_mask], Xh.loc[te_mask]], cfg_h, it_h)
    (lh1_te_refit,), imp_h_refit, _ = fit_xgb_bag(Xh.loc[trva_mask], hg[trva_mask], [Xh.loc[te_mask]], cfg_h, it_h)
    (la1_va, _), _, _ = fit_xgb_bag(Xa.loc[tr_mask], ag[tr_mask], [Xa.loc[va_mask], Xa.loc[te_mask]], cfg_a, it_a)
    (la1_te_refit,), imp_a_refit, _ = fit_xgb_bag(Xa.loc[trva_mask], ag[trva_mask], [Xa.loc[te_mask]], cfg_a, it_a)
    lh1_te, la1_te = lh1_te_refit, la1_te_refit

    # ── Model 2: Unified 2x Team-Match XGBoost Poisson (raw goals) ──────────
    Xu_tr = pd.concat([Xh.loc[tr_mask], Xa.loc[tr_mask]], ignore_index=True)
    yu_tr = np.concatenate([hg[tr_mask], ag[tr_mask]])
    Xu_va = pd.concat([Xh.loc[va_mask], Xa.loc[va_mask]], ignore_index=True)
    yu_va = np.concatenate([hg[va_mask], ag[va_mask]])
    Xu_trva = pd.concat([Xh.loc[trva_mask], Xa.loc[trva_mask]], ignore_index=True)
    yu_trva = np.concatenate([hg[trva_mask], ag[trva_mask]])

    cfg_u, it_u = tune_xgb_poisson(Xu_tr, yu_tr, Xu_va, yu_va)
    (lh2_va, la2_va), _, _ = fit_xgb_bag(Xu_tr, yu_tr, [Xh.loc[va_mask], Xa.loc[va_mask]], cfg_u, it_u)
    (lh2_te, la2_te), imp_u_refit, _ = fit_xgb_bag(Xu_trva, yu_trva, [Xh.loc[te_mask], Xa.loc[te_mask]], cfg_u, it_u)

    # ── Model 3: Unified 2x Team-Match XGBoost Poisson (Hybrid npxG/sXG) ────
    yeu_tr = np.concatenate([ehg[tr_mask], eag[tr_mask]])
    yeu_va = np.concatenate([ehg[va_mask], eag[va_mask]])
    yeu_trva = np.concatenate([ehg[trva_mask], eag[trva_mask]])

    cfg_x, it_x = tune_xgb_poisson(Xu_tr, yeu_tr, Xu_va, yeu_va)
    (lh3_va, la3_va), _, _ = fit_xgb_bag(Xu_tr, yeu_tr, [Xh.loc[va_mask], Xa.loc[va_mask]], cfg_x, it_x)
    (lh3_te, la3_te), imp_x_refit, _ = fit_xgb_bag(Xu_trva, yeu_trva, [Xh.loc[te_mask], Xa.loc[te_mask]], cfg_x, it_x)

    # Evaluate each model with both Poisson-DC and NegBin-DC
    models_raw = {
        "XGB_1_Separate_Poisson": ((lh1_va, la1_va), (lh1_te, la1_te), {"cfg_h": {**cfg_h, "n_estimators": it_h}, "cfg_a": {**cfg_a, "n_estimators": it_a}}),
        "XGB_2_Unified_2x_Poisson": ((lh2_va, la2_va), (lh2_te, la2_te), {"cfg": {**cfg_u, "n_estimators": it_u}}),
        "XGB_3_Unified_2x_HybridXG": ((lh3_va, la3_va), (lh3_te, la3_te), {"cfg": {**cfg_x, "n_estimators": it_x}}),
    }
    summary = {}
    best_probs_va, best_probs_te = [], []
    for name, ((l_hv, l_av), (l_ht, l_at), meta_cfg) in models_raw.items():
        ap, rp, tp = fit_scoreline_calibrator(y[va_mask], l_hv, l_av, use_negbin=False)
        an, rn, tn = fit_scoreline_calibrator(y[va_mask], l_hv, l_av, use_negbin=True)
        mp_va = evaluate_lambdas(y[va_mask], hg[va_mask], ag[va_mask], l_hv, l_av, ap, rp, tp)
        mp_te = evaluate_lambdas(y[te_mask], hg[te_mask], ag[te_mask], l_ht, l_at, ap, rp, tp)
        mn_va = evaluate_lambdas(y[va_mask], hg[va_mask], ag[va_mask], l_hv, l_av, an, rn, tn)
        mn_te = evaluate_lambdas(y[te_mask], hg[te_mask], ag[te_mask], l_ht, l_at, an, rn, tn)
        pick_nb = mn_va["rps"] < mp_va["rps"] - 1e-5
        a_u, r_u, t_u = (an, rn, tn) if pick_nb else (ap, rp, tp)
        p_va_u, _, _ = negbin_dc_matrix_to_probs(l_hv, l_av, a_u, r_u, t_u)
        p_te_u, _, _ = negbin_dc_matrix_to_probs(l_ht, l_at, a_u, r_u, t_u)
        best_probs_va.append(p_va_u)
        best_probs_te.append(p_te_u)
        summary[name] = {
            "meta_cfg": meta_cfg,
            "poisson_dc": {"val": mp_va, "test": mp_te},
            "negbin_dc": {"val": mn_va, "test": mn_te},
            "selected_matrix": "negbin_dc" if pick_nb else "poisson_dc",
        }

    # ── Model 4: Pure XGBoost Lambda Blend (weights tuned strictly on VAL) ──
    lam_h_va_stack = np.stack([lh1_va, lh2_va, lh3_va], axis=0)
    lam_a_va_stack = np.stack([la1_va, la2_va, la3_va], axis=0)
    lam_h_te_stack = np.stack([lh1_te, lh2_te, lh3_te], axis=0)
    lam_a_te_stack = np.stack([la1_te, la2_te, la3_te], axis=0)

    def blend_obj(w):
        wn = np.maximum(w, 0.0)
        wn = wn / max(wn.sum(), 1e-12)
        bh = np.tensordot(wn, lam_h_va_stack, axes=(0, 0))
        ba = np.tensordot(wn, lam_a_va_stack, axes=(0, 0))
        p1, _, _ = negbin_dc_matrix_to_probs(bh, ba, alpha=0.0, rho=-0.05, temp=1.0)
        return rps_score(y[va_mask], p1) + 0.0005 * float(np.sum(wn ** 2))

    res_w = minimize(
        blend_obj, x0=np.ones(3) / 3.0, bounds=[(0.0, 1.0)] * 3,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, method="SLSQP",
    )
    w_opt = np.maximum(res_w.x, 0.0)
    w_opt /= w_opt.sum()

    bh_va = np.tensordot(w_opt, lam_h_va_stack, axes=(0, 0))
    ba_va = np.tensordot(w_opt, lam_a_va_stack, axes=(0, 0))
    bh_te = np.tensordot(w_opt, lam_h_te_stack, axes=(0, 0))
    ba_te = np.tensordot(w_opt, lam_a_te_stack, axes=(0, 0))

    ab, rb, tb = fit_scoreline_calibrator(y[va_mask], bh_va, ba_va, use_negbin=True)
    apb, rpb, tpb = fit_scoreline_calibrator(y[va_mask], bh_va, ba_va, use_negbin=False)
    mpb_va = evaluate_lambdas(y[va_mask], hg[va_mask], ag[va_mask], bh_va, ba_va, apb, rpb, tpb)
    mnb_va = evaluate_lambdas(y[va_mask], hg[va_mask], ag[va_mask], bh_va, ba_va, ab, rb, tb)
    use_nb = mnb_va["rps"] < mpb_va["rps"] - 1e-5
    af, rf, tf = (ab, rb, tb) if use_nb else (apb, rpb, tpb)

    p_va_blend, _, _ = negbin_dc_matrix_to_probs(bh_va, ba_va, af, rf, tf)
    p_te_blend, _, _ = negbin_dc_matrix_to_probs(bh_te, ba_te, af, rf, tf)
    sig_va = np.std(np.stack(best_probs_va, axis=0), axis=0)
    sig_te = np.std(np.stack(best_probs_te, axis=0), axis=0)

    summary["XGB_4_Pure_Blend"] = {
        "weights": {
            "XGB_1_Separate_Poisson": round(float(w_opt[0]), 4),
            "XGB_2_Unified_2x_Poisson": round(float(w_opt[1]), 4),
            "XGB_3_Unified_2x_HybridXG": round(float(w_opt[2]), 4),
        },
        "selected_matrix": "negbin_dc" if use_nb else "poisson_dc",
        "val": evaluate_lambdas(y[va_mask], hg[va_mask], ag[va_mask], bh_va, ba_va, af, rf, tf),
        "test": evaluate_lambdas(y[te_mask], hg[te_mask], ag[te_mask], bh_te, ba_te, af, rf, tf),
    }

    # Top-15 gain importances averaged across unified raw + hybrid models
    imp_avg = 0.5 * (imp_u_refit + imp_x_refit)
    tot_imp = float(np.sum(imp_avg)) or 1.0
    top15 = sorted(
        [(cols[i], round(float(imp_avg[i] / tot_imp * 100.0), 2)) for i in range(len(cols))],
        key=lambda x: x[1], reverse=True,
    )[:15]

    return {
        "models": summary,
        "top15_features_gain_pct": top15,
        "blend_p_va": p_va_blend,
        "blend_p_te": p_te_blend,
        "blend_sig_va": np.maximum(sig_va, 0.008),
        "blend_sig_te": np.maximum(sig_te, 0.008),
    }

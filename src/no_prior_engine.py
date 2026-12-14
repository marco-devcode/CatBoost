#!/usr/bin/env python3
"""Pure No-Prior Rating & Feature Engine (100% zero bookmaker odds, strictly causal).

Fixes the 15-year static pre-cutoff Dixon-Coles leakage bug in src/ratings.py and
adds:
  - Block 1: Causal monthly walk-forward Dixon-Coles (goals, synth-xG, Understat npxG)
             with analytical 0..8 x 0..8 1X2 probabilities + L2 regularization.
  - Block 2: Online Constantinou & Fenton (2013) Pi-Ratings + Multi-speed MoV Elo.
  - Block 3: Rich non-odds rolling/EWMA performance, SoS-adjusted form, red-card
             suspension proxy, half-time dominance, season-to-date context.
  - Block 4: External non-odds data (Transfermarkt squad market values & all-comp
             European fatigue; Understat Serie A npxG/xPTS/PPDA/deep/finishing luck).

Does NOT touch any production files or models.
"""
from __future__ import annotations

import math
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EXT_DIR = DATA_DIR / "external"

NON_ODDS_RAW_STATS = [
    "HTHG", "HTAG", "HS", "AS", "HST", "AST",
    "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR",
]
FORBIDDEN_ODDS_PREFIXES = ("mkt_", "B365", "PS", "Avg", "BW", "WH", "IW", "LB", "VC", "SB", "GB", "Max")


# ─────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────────────────────────────────────
def _norm_key_team(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9 ]", " ", s).lower()
    return re.sub(r"\s+", " ", s).strip()


def _dc_1x2_probs(lam_h: float, lam_a: float, rho: float, max_goals: int = 8) -> tuple[float, float, float]:
    """Analytical Dixon-Coles 1X2 probability matrix over 0..max_goals."""
    k = np.arange(max_goals + 1, dtype=float)
    lh = max(min(float(lam_h), 6.0), 0.05)
    la = max(min(float(lam_a), 6.0), 0.05)
    ph_vec = np.exp(-lh + k * math.log(lh) - gammaln(k + 1.0))
    pa_vec = np.exp(-la + k * math.log(la) - gammaln(k + 1.0))
    mat = np.outer(ph_vec, pa_vec)
    # Dixon-Coles tau adjustment on low-scoring cells
    r = float(rho)
    if r != 0.0:
        mat[0, 0] *= max(1.0 - lh * la * r, 1e-6)
        mat[0, 1] *= max(1.0 + lh * r, 1e-6)
        mat[1, 0] *= max(1.0 + la * r, 1e-6)
        mat[1, 1] *= max(1.0 - r, 1e-6)
    tot = float(mat.sum())
    if tot <= 0.0:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    mat /= tot
    p_h = float(np.tril(mat, k=-1).sum())
    p_d = float(np.trace(mat))
    p_a = float(np.triu(mat, k=1).sum())
    s = p_h + p_d + p_a
    return (p_h / s, p_d / s, p_a / s)


def _fit_dc_slice(
    hi: np.ndarray,
    ai: np.ndarray,
    hg: np.ndarray,
    ag: np.ndarray,
    weights: np.ndarray,
    n_teams: int,
    x0: np.ndarray | None = None,
    l2_reg: float = 0.05,
    maxiter: int = 150,
    use_tau: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Fast regularized Dixon-Coles MLE with sum-to-zero constraint via penalty."""
    n_params = 2 * (n_teams - 1) + (2 if use_tau else 1)
    m00 = (hg == 0) & (ag == 0)
    m01 = (hg == 0) & (ag == 1)
    m10 = (hg == 1) & (ag == 0)
    m11 = (hg == 1) & (ag == 1)
    # Soft tau only when integer goals dominate
    if not use_tau:
        has_tau = False
    else:
        has_tau = bool((m00.sum() + m01.sum() + m10.sum() + m11.sum()) >= 5)

    def unpack(p):
        att = np.zeros(n_teams)
        defn = np.zeros(n_teams)
        att[:n_teams - 1] = p[:n_teams - 1]
        defn[:n_teams - 1] = p[n_teams - 1:2 * (n_teams - 1)]
        ha = float(p[2 * (n_teams - 1)])
        rho = 0.20 * float(np.tanh(p[-1])) if use_tau else 0.0
        return att, defn, ha, rho

    def nll_and_grad(p):
        att, defn, ha, rho = unpack(p)
        raw_h = att[hi] - defn[ai] + ha
        raw_a = att[ai] - defn[hi]
        eta_h = np.clip(raw_h, -4.0, 4.0)
        eta_a = np.clip(raw_a, -4.0, 4.0)
        lh = np.exp(eta_h)
        la = np.exp(eta_a)
        ll = float(np.sum(weights * (hg * eta_h - lh + ag * eta_a - la)))

        g_etah = weights * (lh - hg)
        g_etaa = weights * (la - ag)
        g_rho = 0.0

        if has_tau and use_tau:
            t00 = 1.0 - lh[m00] * la[m00] * rho
            t01 = 1.0 + lh[m01] * rho
            t10 = 1.0 + la[m10] * rho
            t11 = 1.0 - rho

            c00 = np.maximum(t00, 1e-6)
            c01 = np.maximum(t01, 1e-6)
            c10 = np.maximum(t10, 1e-6)
            c11 = max(t11, 1e-6)

            ll += float(np.sum(weights[m00] * np.log(c00)))
            ll += float(np.sum(weights[m01] * np.log(c01)))
            ll += float(np.sum(weights[m10] * np.log(c10)))
            ll += float(np.sum(weights[m11]) * math.log(c11))

            a00 = (t00 > 1e-6)
            if a00.any():
                f00 = weights[m00][a00] / c00[a00]
                ll_a = lh[m00][a00] * la[m00][a00]
                d00 = f00 * ll_a * rho
                idx00 = np.where(m00)[0][a00]
                g_etah[idx00] += d00
                g_etaa[idx00] += d00
                g_rho += float(np.sum(f00 * ll_a))

            a01 = (t01 > 1e-6)
            if a01.any():
                f01 = weights[m01][a01] / c01[a01]
                idx01 = np.where(m01)[0][a01]
                g_etah[idx01] -= f01 * lh[m01][a01] * rho
                g_rho -= float(np.sum(f01 * lh[m01][a01]))

            a10 = (t10 > 1e-6)
            if a10.any():
                f10 = weights[m10][a10] / c10[a10]
                idx10 = np.where(m10)[0][a10]
                g_etaa[idx10] -= f10 * la[m10][a10] * rho
                g_rho -= float(np.sum(f10 * la[m10][a10]))

            if t11 > 1e-6:
                g_rho += float(np.sum(weights[m11]) / c11)

        g_etah = np.where((raw_h >= -4.0) & (raw_h <= 4.0), g_etah, 0.0)
        g_etaa = np.where((raw_a >= -4.0) & (raw_a <= 4.0), g_etaa, 0.0)

        sum_att = float(np.sum(att))
        sum_def = float(np.sum(defn))
        pen = l2_reg * float(np.sum(att ** 2) + np.sum(defn ** 2))
        ident = 50.0 * (sum_att ** 2 + sum_def ** 2)
        val = -ll + pen + ident

        g_att = np.bincount(hi, weights=g_etah, minlength=n_teams) + np.bincount(ai, weights=g_etaa, minlength=n_teams)
        g_def = -np.bincount(ai, weights=g_etah, minlength=n_teams) - np.bincount(hi, weights=g_etaa, minlength=n_teams)
        g_att += 2.0 * l2_reg * att + 100.0 * sum_att
        g_def += 2.0 * l2_reg * defn + 100.0 * sum_def

        grad = np.empty(n_params, dtype=float)
        grad[:n_teams - 1] = g_att[:n_teams - 1]
        grad[n_teams - 1:2 * (n_teams - 1)] = g_def[:n_teams - 1]
        grad[2 * (n_teams - 1)] = float(np.sum(g_etah))
        if use_tau:
            th = math.tanh(float(p[-1]))
            grad[-1] = g_rho * 0.20 * (1.0 - th * th)
        return val, grad

    if x0 is None or len(x0) != n_params:
        x0_use = np.zeros(n_params)
        x0_use[2 * (n_teams - 1)] = 0.25
    else:
        x0_use = x0.copy()

    res = minimize(nll_and_grad, x0_use, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-7})
    att, defn, ha, rho = unpack(res.x)
    return att, defn, ha, rho, res.x


# ─────────────────────────────────────────────────────────────────────────────
# Block 1: True Causal Monthly Walk-Forward Dixon-Coles
# ─────────────────────────────────────────────────────────────────────────────
def compute_causal_dixon_coles(
    df: pd.DataFrame,
    half_life_years: float = 1.5,
    goal_cols: tuple[str, str] = ("FTHG", "FTAG"),
    prefix: str = "dc",
    l2_reg: float = 0.08,
    burn_in: int = 100,
    use_tau: bool = True,
) -> pd.DataFrame:
    """Strictly causal monthly walk-forward Dixon-Coles over the ENTIRE dataset."""
    n = len(df)
    dates = pd.to_datetime(df["Date"]).reset_index(drop=True)
    day_arr = dates.values.astype("datetime64[D]").astype(np.int64)
    ym = dates.dt.to_period("M").to_numpy()

    teams_all = sorted(set(df["HomeTeam"].unique()) | set(df["AwayTeam"].unique()))
    t2i = {t: i for i, t in enumerate(teams_all)}
    hi_all = df["HomeTeam"].map(t2i).to_numpy(dtype=np.int64)
    ai_all = df["AwayTeam"].map(t2i).to_numpy(dtype=np.int64)
    hg_raw = pd.to_numeric(df[goal_cols[0]], errors="coerce").to_numpy(dtype=float)
    ag_raw = pd.to_numeric(df[goal_cols[1]], errors="coerce").to_numpy(dtype=float)
    played_mask = np.isfinite(hg_raw) & np.isfinite(ag_raw)
    hg_all = np.where(played_mask, hg_raw, 0.0)
    ag_all = np.where(played_mask, ag_raw, 0.0)

    n_teams = len(teams_all)
    lam_h_out = np.full(n, 1.45, dtype=float)
    lam_a_out = np.full(n, 1.15, dtype=float)
    att_diff_out = np.zeros(n, dtype=float)
    def_diff_out = np.zeros(n, dtype=float)
    ph_out = np.full(n, 0.44, dtype=float)
    pd_out = np.full(n, 0.27, dtype=float)
    pa_out = np.full(n, 0.29, dtype=float)

    # Neutral fallback probabilities for burn-in
    p_def_h, p_def_d, p_def_a = _dc_1x2_probs(1.45, 1.15, -0.05 if use_tau else 0.0)
    ph_out[:] = p_def_h
    pd_out[:] = p_def_d
    pa_out[:] = p_def_a

    prev_x = None
    last_att = np.zeros(n_teams)
    last_def = np.zeros(n_teams)
    last_ha = 0.25
    last_rho = -0.05 if use_tau else 0.0

    # Group row indices by calendar month in chronological order
    months_order = []
    seen_m = set()
    for m in ym:
        if m not in seen_m:
            seen_m.add(m)
            months_order.append(m)

    for m in months_order:
        mask = (ym == m)
        idxs = np.where(mask)[0]
        m_start_day = int(day_arr[idxs[0]])
        past_idx = np.where((day_arr < m_start_day) & played_mask)[0]
        if len(past_idx) < burn_in:
            continue
        # Decay weights anchored at m_start_day (100% causal)
        age_years = np.maximum((m_start_day - day_arr[past_idx]) / 365.25, 0.0)
        weights = 0.5 ** (age_years / half_life_years)
        # Drop negligible weights for speed (> 8 years ago weights < 2.5%)
        keep = weights >= 0.015
        p_idx = past_idx[keep]
        w_use = weights[keep]
        # Remap only active teams present in slice to keep L-BFGS-B tiny & fast
        active_teams = np.unique(np.concatenate([hi_all[p_idx], ai_all[p_idx]]))
        remap = {int(t): j for j, t in enumerate(active_teams)}
        hi_s = np.array([remap[int(t)] for t in hi_all[p_idx]], dtype=np.int64)
        ai_s = np.array([remap[int(t)] for t in ai_all[p_idx]], dtype=np.int64)
        n_act = len(active_teams)

        # Warm start matching active_teams
        x0_s = np.zeros(2 * (n_act - 1) + (2 if use_tau else 1))
        for j in range(n_act - 1):
            t_glob = int(active_teams[j])
            x0_s[j] = last_att[t_glob]
            x0_s[(n_act - 1) + j] = last_def[t_glob]
        x0_s[2 * (n_act - 1)] = last_ha
        if use_tau:
            x0_s[-1] = math.atanh(max(min(last_rho / 0.20, 0.95), -0.95))

        att_s, def_s, ha_s, rho_s, _ = _fit_dc_slice(
            hi_s, ai_s, hg_all[p_idx], ag_all[p_idx], w_use, n_act,
            x0=x0_s, l2_reg=l2_reg, maxiter=120, use_tau=use_tau,
        )
        # Store back into global arrays (unseen teams stay 0.0 = league average prior)
        last_att = np.zeros(n_teams)
        last_def = np.zeros(n_teams)
        for j, t_glob in enumerate(active_teams):
            last_att[int(t_glob)] = att_s[j]
            last_def[int(t_glob)] = def_s[j]
        last_ha = ha_s
        last_rho = rho_s

        for idx in idxs:
            h_i = int(hi_all[idx])
            a_i = int(ai_all[idx])
            ah, dh = float(last_att[h_i]), float(last_def[h_i])
            aa, da = float(last_att[a_i]), float(last_def[a_i])
            lh = float(np.exp(np.clip(ah - da + last_ha, -3.5, 3.5)))
            la = float(np.exp(np.clip(aa - dh, -3.5, 3.5)))
            lam_h_out[idx] = lh
            lam_a_out[idx] = la
            att_diff_out[idx] = ah - aa
            def_diff_out[idx] = dh - da
            ph, pd_, pa = _dc_1x2_probs(lh, la, last_rho if use_tau else 0.0)
            ph_out[idx] = ph
            pd_out[idx] = pd_
            pa_out[idx] = pa

    return pd.DataFrame({
        f"{prefix}_lam_h": lam_h_out,
        f"{prefix}_lam_a": lam_a_out,
        f"{prefix}_att_diff": att_diff_out,
        f"{prefix}_def_diff": def_diff_out,
        f"{prefix}_pH": ph_out,
        f"{prefix}_pD": pd_out,
        f"{prefix}_pA": pa_out,
    }, index=df.index)


# ─────────────────────────────────────────────────────────────────────────────
# Block 2: Online Constantinou & Fenton (2013) Pi-Ratings + Multi-Speed MoV Elo
# ─────────────────────────────────────────────────────────────────────────────
def compute_online_pi_ratings(
    df: pd.DataFrame,
    lam: float = 0.035,
    gamma: float = 0.70,
    c: float = 3.0,
) -> pd.DataFrame:
    """Strictly match-by-match online Pi-Ratings (Constantinou & Fenton 2013)."""
    n = len(df)
    r_h: dict[str, float] = {}
    r_a: dict[str, float] = {}
    hist_tot: dict[str, list[float]] = {}

    opi_home_H = np.zeros(n)
    opi_away_A = np.zeros(n)
    opi_diff = np.zeros(n)
    opi_home_mom5 = np.zeros(n)
    opi_away_mom5 = np.zeros(n)

    def psi(err: float) -> float:
        sign = 1.0 if err >= 0.0 else -1.0
        return sign * c * math.log10(1.0 + abs(err))

    def inv_psi_h(rating: float) -> float:
        sign = 1.0 if rating >= 0.0 else -1.0
        return sign * (10.0 ** (abs(rating) / c) - 1.0)

    for i, row in enumerate(df.itertuples(index=False)):
        h = str(row.HomeTeam)
        a = str(row.AwayTeam)
        hg = float(row.FTHG)
        ag = float(row.FTAG)

        rh = r_h.get(h, 0.0)
        ra = r_a.get(a, 0.0)
        opi_home_H[i] = rh
        opi_away_A[i] = ra
        opi_diff[i] = rh - ra

        hh = hist_tot.get(h)
        ha = hist_tot.get(a)
        cur_h_avg = 0.5 * (rh + r_a.get(h, 0.0))
        cur_a_avg = 0.5 * (r_h.get(a, 0.0) + ra)
        opi_home_mom5[i] = (cur_h_avg - hh[-5]) if (hh and len(hh) >= 5) else 0.0
        opi_away_mom5[i] = (cur_a_avg - ha[-5]) if (ha and len(ha) >= 5) else 0.0

        # Online update AFTER recording pre-match features (only on played matches)
        if not (np.isfinite(hg) and np.isfinite(ag)):
            continue
        pred_gd = inv_psi_h(rh) - inv_psi_h(ra)
        obs_gd = hg - ag
        e = obs_gd - pred_gd
        eh = psi(e)
        ea = psi(-e)

        new_rh = rh + lam * eh
        new_ra_home_team = r_a.get(h, 0.0) + gamma * lam * eh
        new_ra = ra + lam * ea
        new_rh_away_team = r_h.get(a, 0.0) + gamma * lam * ea

        r_h[h] = new_rh
        r_a[h] = new_ra_home_team
        r_a[a] = new_ra
        r_h[a] = new_rh_away_team

        hist_tot.setdefault(h, []).append(0.5 * (r_h[h] + r_a[h]))
        hist_tot.setdefault(a, []).append(0.5 * (r_h[a] + r_a[a]))

    return pd.DataFrame({
        "opi_home_H": opi_home_H,
        "opi_away_A": opi_away_A,
        "opi_diff": opi_diff,
        "opi_home_mom5": opi_home_mom5,
        "opi_away_mom5": opi_away_mom5,
    }, index=df.index)


def compute_multi_elo(df: pd.DataFrame) -> pd.DataFrame:
    """Two-speed Margin-of-Victory Elo (slow structural + fast reactive)."""
    n = len(df)
    ELO_INIT = 1500.0
    HOME_ADV = 65.0

    def run_single(k_base: float, decay: float):
        elo_map: dict[str, float] = {}
        last_season: dict[str, str] = {}
        eh_arr = np.full(n, ELO_INIT)
        ea_arr = np.full(n, ELO_INIT)
        exp_h = np.full(n, 0.5)
        for i, row in enumerate(df.itertuples(index=False)):
            h = str(row.HomeTeam)
            a = str(row.AwayTeam)
            s = str(row.season)
            rh = elo_map.get(h, ELO_INIT)
            ra = elo_map.get(a, ELO_INIT)
            if last_season.get(h) is not None and last_season[h] != s:
                rh = ELO_INIT + decay * (rh - ELO_INIT)
            if last_season.get(a) is not None and last_season[a] != s:
                ra = ELO_INIT + decay * (ra - ELO_INIT)
            eh_arr[i] = rh
            ea_arr[i] = ra
            ex = 1.0 / (1.0 + 10.0 ** ((ra - (rh + HOME_ADV)) / 400.0))
            exp_h[i] = ex

            hg = float(row.FTHG)
            ag = float(row.FTAG)
            if not (np.isfinite(hg) and np.isfinite(ag)):
                continue
            res = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
            mov = 1.0 + 0.25 * math.log1p(abs(hg - ag))
            delta = k_base * mov * (res - ex)
            elo_map[h] = rh + delta
            elo_map[a] = ra - delta
            last_season[h] = s
            last_season[a] = s
        return eh_arr, ea_arr, exp_h

    slow_h, slow_a, slow_exp = run_single(k_base=15.0, decay=0.80)
    fast_h, fast_a, fast_exp = run_single(k_base=32.0, decay=0.60)
    return pd.DataFrame({
        "elo_slow_diff": slow_h - slow_a,
        "elo_fast_diff": fast_h - fast_a,
        "elo_slow_exp_h": slow_exp,
        "elo_mom_diff": (fast_h - slow_h) - (fast_a - slow_a),
    }, index=df.index)


# ─────────────────────────────────────────────────────────────────────────────
# Block 3: Rich Non-Odds Rolling / EWMA Performance & Context
# ─────────────────────────────────────────────────────────────────────────────
def _merge_raw_non_odds_stats(clean_df: pd.DataFrame, raw_path: Path) -> pd.DataFrame:
    df = clean_df.copy()
    if not raw_path.exists():
        for c in NON_ODDS_RAW_STATS:
            df[c] = np.nan
        return df

    raw = pd.read_csv(raw_path, low_memory=False)
    keep = ["Date", "HomeTeam", "AwayTeam"] + [c for c in NON_ODDS_RAW_STATS if c in raw.columns]
    r = raw[keep].copy()
    r["Date"] = pd.to_datetime(r["Date"], format="mixed", dayfirst=True, errors="coerce")
    r = r.dropna(subset=["Date", "HomeTeam", "AwayTeam"])
    r["_k"] = (
        r["Date"].dt.strftime("%Y-%m-%d")
        + "|" + r["HomeTeam"].map(_norm_key_team)
        + "|" + r["AwayTeam"].map(_norm_key_team)
    )
    r = r.drop_duplicates(subset=["_k"], keep="first")

    df["_k"] = (
        pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
        + "|" + df["HomeTeam"].map(_norm_key_team)
        + "|" + df["AwayTeam"].map(_norm_key_team)
    )
    stat_cols = [c for c in NON_ODDS_RAW_STATS if c in r.columns]
    # Drop any pre-existing cols with same name to avoid _x/_y suffixes
    df = df.drop(columns=[c for c in stat_cols if c in df.columns])
    df = df.merge(r[["_k"] + stat_cols], on="_k", how="left").drop(columns=["_k"])
    for c in NON_ODDS_RAW_STATS:
        if c not in df.columns:
            df[c] = np.nan
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _add_synthetic_xg_dc(df: pd.DataFrame, train_cutoff: str = "2023-08-01") -> pd.DataFrame:
    """Training-only Ridge synthetic xG from (Shots, SoT, Corners), blended with Goals."""
    feat_h = ["HS", "HST", "HC"]
    feat_a = ["AS", "AST", "AC"]
    dates = pd.to_datetime(df["Date"])
    tr_mask = (dates < pd.Timestamp(train_cutoff)) & df[feat_h + feat_a + ["FTHG", "FTAG"]].notna().all(axis=1)

    sxg_h = df["FTHG"].to_numpy(dtype=float).copy()
    sxg_a = df["FTAG"].to_numpy(dtype=float).copy()
    if tr_mask.sum() >= 200:
        Xh = pd.concat([
            df.loc[tr_mask, feat_h].rename(columns={"HS": "S", "HST": "ST", "HC": "C"}),
            df.loc[tr_mask, feat_a].rename(columns={"AS": "S", "AST": "ST", "AC": "C"}),
        ], ignore_index=True).to_numpy(dtype=float)
        yh = np.concatenate([
            df.loc[tr_mask, "FTHG"].to_numpy(dtype=float),
            df.loc[tr_mask, "FTAG"].to_numpy(dtype=float),
        ])
        reg = Ridge(alpha=50.0)
        reg.fit(Xh, yh)
        valid_h = df[feat_h + ["FTHG"]].notna().all(axis=1).to_numpy()
        valid_a = df[feat_a + ["FTAG"]].notna().all(axis=1).to_numpy()
        if valid_h.any():
            pred_h = np.clip(reg.predict(df.loc[valid_h, feat_h].to_numpy(dtype=float)), 0.05, 6.0)
            sxg_h[valid_h] = 0.50 * pred_h + 0.50 * df.loc[valid_h, "FTHG"].to_numpy(dtype=float)
        if valid_a.any():
            pred_a = np.clip(reg.predict(df.loc[valid_a, feat_a].to_numpy(dtype=float)), 0.05, 6.0)
            sxg_a[valid_a] = 0.50 * pred_a + 0.50 * df.loc[valid_a, "FTAG"].to_numpy(dtype=float)

    tmp = df[["Date", "HomeTeam", "AwayTeam"]].copy()
    tmp["eff_hg"] = sxg_h
    tmp["eff_ag"] = sxg_a
    return compute_causal_dixon_coles(
        tmp, half_life_years=1.5, goal_cols=("eff_hg", "eff_ag"),
        prefix="dc_sxg", l2_reg=0.08, burn_in=100, use_tau=False,
    )


def compute_rich_non_odds_features(df: pd.DataFrame, elo_slow_exp_h: np.ndarray, total_rounds: int) -> pd.DataFrame:
    """Unified chronological + venue-specific causal EWMA features."""
    n = len(df)
    fthg_arr = pd.to_numeric(df["FTHG"], errors="coerce").to_numpy(dtype=float)
    ftag_arr = pd.to_numeric(df["FTAG"], errors="coerce").to_numpy(dtype=float)
    played_arr = np.isfinite(fthg_arr) & np.isfinite(ftag_arr)
    pts_h = np.where(played_arr, np.where(fthg_arr > ftag_arr, 3.0, np.where(fthg_arr == ftag_arr, 1.0, 0.0)), np.nan)
    pts_a = np.where(played_arr, np.where(ftag_arr > fthg_arr, 3.0, np.where(ftag_arr == fthg_arr, 1.0, 0.0)), np.nan)
    pts_h_norm = pts_h / 3.0
    pts_a_norm = pts_a / 3.0
    # SoS-adjusted excess result (actual outcome - expected outcome from slow Elo)
    exc_h = pts_h_norm - elo_slow_exp_h
    exc_a = pts_a_norm - (1.0 - elo_slow_exp_h)

    hs = df["HS"].to_numpy(dtype=float)
    as_ = df["AS"].to_numpy(dtype=float)
    tot_s = hs + as_
    s_ratio_h = np.where((tot_s > 0) & np.isfinite(tot_s), hs / tot_s, np.nan)
    s_ratio_a = np.where((tot_s > 0) & np.isfinite(tot_s), as_ / tot_s, np.nan)
    ht_gd_h = (df["HTHG"] - df["HTAG"]).to_numpy(dtype=float)
    ht_gd_a = -ht_gd_h
    cards_h = (df["HY"].fillna(0) + 2.0 * df["HR"].fillna(0)).to_numpy(dtype=float)
    cards_a = (df["AY"].fillna(0) + 2.0 * df["AR"].fillna(0)).to_numpy(dtype=float)
    no_card_data = df["HY"].isna() & df["HR"].isna()
    cards_h = np.where(no_card_data, np.nan, cards_h)
    cards_a = np.where(no_card_data, np.nan, cards_a)

    # Combined chronological team-appearance table
    h_df = pd.DataFrame({
        "row_idx": np.arange(n), "Date": pd.to_datetime(df["Date"]), "season": df["season"].astype(str),
        "team": df["HomeTeam"].astype(str), "is_home": 1,
        "pts": pts_h, "gf": df["FTHG"].to_numpy(float), "ga": df["FTAG"].to_numpy(float),
        "gd": (df["FTHG"] - df["FTAG"]).to_numpy(float),
        "sh_f": hs, "sh_a": as_, "st_f": df["HST"].to_numpy(float), "st_a": df["AST"].to_numpy(float),
        "sh_ratio": s_ratio_h, "cor_f": df["HC"].to_numpy(float), "cor_a": df["AC"].to_numpy(float),
        "ht_gd": ht_gd_h, "exc": exc_h, "red": df["HR"].to_numpy(float), "cards": cards_h,
    })
    a_df = pd.DataFrame({
        "row_idx": np.arange(n), "Date": pd.to_datetime(df["Date"]), "season": df["season"].astype(str),
        "team": df["AwayTeam"].astype(str), "is_home": 0,
        "pts": pts_a, "gf": df["FTAG"].to_numpy(float), "ga": df["FTHG"].to_numpy(float),
        "gd": (df["FTAG"] - df["FTHG"]).to_numpy(float),
        "sh_f": as_, "sh_a": hs, "st_f": df["AST"].to_numpy(float), "st_a": df["HST"].to_numpy(float),
        "sh_ratio": s_ratio_a, "cor_f": df["AC"].to_numpy(float), "cor_a": df["HC"].to_numpy(float),
        "ht_gd": ht_gd_a, "exc": exc_a, "red": df["AR"].to_numpy(float), "cards": cards_a,
    })
    apps = pd.concat([h_df, a_df], ignore_index=True).sort_values(
        ["team", "Date", "row_idx"], kind="mergesort"
    ).reset_index(drop=True)

    g = apps.groupby("team", sort=False)
    for col in ["pts", "gf", "ga", "gd", "sh_f", "sh_a", "st_f", "st_a", "sh_ratio", "cor_f", "cor_a", "ht_gd", "exc", "cards"]:
        shifted = g[col].shift(1)
        apps[f"{col}_e5"] = shifted.groupby(apps["team"], sort=False).transform(lambda s: s.ewm(span=5, min_periods=1).mean())
        apps[f"{col}_e15"] = shifted.groupby(apps["team"], sort=False).transform(lambda s: s.ewm(span=15, min_periods=1).mean())

    apps["prev_red"] = g["red"].shift(1)
    apps["rest_days"] = g["Date"].diff().dt.days.clip(lower=0, upper=14)

    # Season-to-date PPG and GD/game (strictly prior PLAYED matches in same season)
    gs = apps.groupby(["team", "season"], sort=False)
    apps["_played"] = apps["pts"].notna().astype(float)
    apps["_pts_0"] = apps["pts"].fillna(0.0)
    apps["_gd_0"] = apps["gd"].fillna(0.0)
    apps["s_played"] = gs["_played"].cumsum() - apps["_played"]
    apps["s_ppg"] = (gs["_pts_0"].cumsum() - apps["_pts_0"]) / np.maximum(apps["s_played"], 1.0)
    apps.loc[apps["s_played"] == 0, "s_ppg"] = np.nan
    apps["s_gd_pg"] = (gs["_gd_0"].cumsum() - apps["_gd_0"]) / np.maximum(apps["s_played"], 1.0)
    apps.loc[apps["s_played"] == 0, "s_gd_pg"] = np.nan

    # Promoted flag: present in season s, absent from immediately previous season
    seasons_sorted = sorted(df["season"].astype(str).unique())
    season_teams = {
        s: set(df.loc[df["season"].astype(str) == s, "HomeTeam"]) | set(df.loc[df["season"].astype(str) == s, "AwayTeam"])
        for s in seasons_sorted
    }
    prev_map = {seasons_sorted[i]: seasons_sorted[i - 1] for i in range(1, len(seasons_sorted))}
    apps["promoted"] = [
        0.0 if (prev_map.get(s) is None or t in season_teams[prev_map[s]]) else 1.0
        for t, s in zip(apps["team"], apps["season"])
    ]

    # Split back to home and away indexed by row_idx
    hh = apps[apps["is_home"] == 1].set_index("row_idx").reindex(np.arange(n))
    aa = apps[apps["is_home"] == 0].set_index("row_idx").reindex(np.arange(n))

    out = pd.DataFrame(index=df.index)
    # Differences (home - away) reduce collinearity and double effective DOF
    out["pts_e5_diff"] = hh["pts_e5"] - aa["pts_e5"]
    out["pts_e15_diff"] = hh["pts_e15"] - aa["pts_e15"]
    out["gf_e5_diff"] = hh["gf_e5"] - aa["gf_e5"]
    out["ga_e5_diff"] = hh["ga_e5"] - aa["ga_e5"]
    out["gd_e5_diff"] = hh["gd_e5"] - aa["gd_e5"]
    out["gd_e15_diff"] = hh["gd_e15"] - aa["gd_e15"]
    out["sh_f_e5_diff"] = hh["sh_f_e5"] - aa["sh_f_e5"]
    out["sh_a_e5_diff"] = hh["sh_a_e5"] - aa["sh_a_e5"]
    out["st_f_e5_diff"] = hh["st_f_e5"] - aa["st_f_e5"]
    out["st_a_e5_diff"] = hh["st_a_e5"] - aa["st_a_e5"]
    out["st_f_e15_diff"] = hh["st_f_e15"] - aa["st_f_e15"]
    out["st_a_e15_diff"] = hh["st_a_e15"] - aa["st_a_e15"]
    out["sh_ratio_e5_diff"] = hh["sh_ratio_e5"] - aa["sh_ratio_e5"]
    out["sh_ratio_e15_diff"] = hh["sh_ratio_e15"] - aa["sh_ratio_e15"]
    out["cor_f_e5_diff"] = hh["cor_f_e5"] - aa["cor_f_e5"]
    out["cor_a_e5_diff"] = hh["cor_a_e5"] - aa["cor_a_e5"]
    out["ht_gd_e5_diff"] = hh["ht_gd_e5"] - aa["ht_gd_e5"]
    out["ht_gd_e15_diff"] = hh["ht_gd_e15"] - aa["ht_gd_e15"]
    out["excess_pts_e5_diff"] = hh["exc_e5"] - aa["exc_e5"]
    out["excess_pts_e15_diff"] = hh["exc_e15"] - aa["exc_e15"]
    out["home_prev_red"] = hh["prev_red"].fillna(0.0)
    out["away_prev_red"] = aa["prev_red"].fillna(0.0)
    out["cards_e5_diff"] = hh["cards_e5"] - aa["cards_e5"]
    out["season_ppg_diff"] = hh["s_ppg"] - aa["s_ppg"]
    out["season_gd_pg_diff"] = hh["s_gd_pg"] - aa["s_gd_pg"]
    out["matchday_progress"] = (0.5 * (hh["s_played"] + aa["s_played"])) / float(max(total_rounds, 1))
    out["home_promoted"] = hh["promoted"]
    out["away_promoted"] = aa["promoted"]
    out["rest_days_diff"] = hh["rest_days"] - aa["rest_days"]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Block 4: External Non-Odds Data (Transfermarkt + Understat)
# ─────────────────────────────────────────────────────────────────────────────
def compute_tm_features(clean_df: pd.DataFrame, league_key: str) -> pd.DataFrame:
    out = pd.DataFrame(index=clean_df.index)
    mv_path = EXT_DIR / f"tm_squad_values_{league_key}.csv"
    fat_path = EXT_DIR / f"tm_fatigue_{league_key}.csv"

    dates = pd.to_datetime(clean_df["Date"])
    base = pd.DataFrame({
        "Date": dates,
        "HomeTeam": clean_df["HomeTeam"].astype(str),
        "AwayTeam": clean_df["AwayTeam"].astype(str),
    }, index=clean_df.index)

    if mv_path.exists():
        mv = pd.read_csv(mv_path, parse_dates=["date"])
        mv = mv.dropna(subset=["date", "team"]).sort_values("date")
        # Compute league median squad value per date (strictly causal cross-section)
        med = mv.groupby("date")["squad_mv_top18"].transform("median")
        mv["mv_rel"] = mv["squad_mv_top18"] / np.maximum(med, 1e6)

        def _join_mv_side(team_col: str, pfx: str) -> pd.DataFrame:
            lhs = pd.DataFrame({
                "date": dates.values,
                "team": clean_df[team_col].astype(str).values,
                "_orig_idx": np.arange(len(clean_df)),
            }).sort_values("date")
            rhs = mv[["team", "date", "squad_mv_top18", "squad_mv_weighted", "mv_rel"]].sort_values("date")
            merged = pd.merge_asof(
                lhs, rhs, on="date", by="team",
                direction="backward", tolerance=pd.Timedelta("365 days"),
                allow_exact_matches=True,
            ).sort_values("_orig_idx").reset_index(drop=True)
            return merged.rename(columns={
                "squad_mv_top18": f"{pfx}_top18",
                "squad_mv_weighted": f"{pfx}_w",
                "mv_rel": f"{pfx}_rel",
            })

        mh = _join_mv_side("HomeTeam", "h")
        ma = _join_mv_side("AwayTeam", "a")
        out["log_mv_ratio"] = np.log((mh["h_top18"] + 1e6) / (ma["a_top18"] + 1e6)).to_numpy()
        out["log_mv_weighted_ratio"] = np.log((mh["h_w"] + 1e5) / (ma["a_w"] + 1e5)).to_numpy()
        out["mv_home_rel_league"] = mh["h_rel"].to_numpy()
        out["mv_away_rel_league"] = ma["a_rel"].to_numpy()
    else:
        for c in ["log_mv_ratio", "log_mv_weighted_ratio", "mv_home_rel_league", "mv_away_rel_league"]:
            out[c] = np.nan

    if fat_path.exists():
        fat = pd.read_csv(fat_path, parse_dates=["date"])
        f = base.merge(
            fat[["team", "date", "all_comp_rest_days", "matches_last_14d", "played_europe_last_7d"]].rename(
                columns={"team": "HomeTeam", "date": "Date",
                         "all_comp_rest_days": "h_r", "matches_last_14d": "h_m14", "played_europe_last_7d": "h_eu"}
            ),
            on=["HomeTeam", "Date"], how="left",
        ).merge(
            fat[["team", "date", "all_comp_rest_days", "matches_last_14d", "played_europe_last_7d"]].rename(
                columns={"team": "AwayTeam", "date": "Date",
                         "all_comp_rest_days": "a_r", "matches_last_14d": "a_m14", "played_europe_last_7d": "a_eu"}
            ),
            on=["AwayTeam", "Date"], how="left",
        )
        out["all_comp_rest_diff"] = (f["h_r"] - f["a_r"]).to_numpy()
        out["matches_14d_diff"] = (f["h_m14"] - f["a_m14"]).to_numpy()
        out["europe_fatigue_diff"] = (f["h_eu"] - f["a_eu"]).to_numpy()
    else:
        for c in ["all_comp_rest_diff", "matches_14d_diff", "europe_fatigue_diff"]:
            out[c] = np.nan

    return out


def compute_understat_seriea_features(clean_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly causal Understat EWMA features + xG-denoised Dixon-Coles for Serie A."""
    hist_path = DATA_DIR / "understat_history_seriea.csv"
    match_path = DATA_DIR / "understat_seriea.csv"
    out = pd.DataFrame(index=clean_df.index)
    us_cols = [
        "us_npxg_diff_5", "us_npxg_diff_15",
        "us_npxga_diff_5", "us_npxga_diff_15",
        "us_npxgd_diff_5", "us_npxgd_diff_15",
        "us_xpts_diff_5", "us_xpts_diff_15",
        "us_finishing_luck_diff_10",
        "us_ppda_diff_5", "us_deep_diff_5", "us_deep_allowed_diff_5",
    ]
    if not hist_path.exists():
        for c in us_cols:
            out[c] = np.nan
        return out, pd.DataFrame(index=clean_df.index)

    uh = pd.read_csv(hist_path)
    uh["date"] = pd.to_datetime(uh["date"], errors="coerce")
    uh = uh.dropna(subset=["date", "team"]).sort_values(["team", "date"])
    uh["team_norm"] = uh["team"].map(_norm_key_team)
    uh["npxgd"] = pd.to_numeric(uh["npxG"], errors="coerce") - pd.to_numeric(uh["npxGA"], errors="coerce")
    uh["fin_luck"] = pd.to_numeric(uh["scored"], errors="coerce") - pd.to_numeric(uh["xG"], errors="coerce")
    uh["ppda"] = pd.to_numeric(uh["ppda_att"], errors="coerce") / np.maximum(
        pd.to_numeric(uh["ppda_def"], errors="coerce"), 1.0
    )

    g = uh.groupby("team_norm", sort=False)
    for col in ["npxG", "npxGA", "npxgd", "xpts", "ppda", "deep", "deep_allowed", "fin_luck"]:
        num = pd.to_numeric(uh[col], errors="coerce")
        shifted = num.groupby(uh["team_norm"], sort=False).shift(1)
        uh[f"{col}_e5"] = shifted.groupby(uh["team_norm"], sort=False).transform(lambda s: s.ewm(span=5, min_periods=1).mean())
        uh[f"{col}_e10"] = shifted.groupby(uh["team_norm"], sort=False).transform(lambda s: s.ewm(span=10, min_periods=1).mean())
        uh[f"{col}_e15"] = shifted.groupby(uh["team_norm"], sort=False).transform(lambda s: s.ewm(span=15, min_periods=1).mean())

    # Join causally using merge_asof on exact/nearest previous row for each (team, match_date)
    # Using exact match on date where possible; fallback to latest strictly < match_date!
    dates = pd.to_datetime(clean_df["Date"])
    feat_keep = [
        "date", "team_norm",
        "npxG_e5", "npxG_e15", "npxGA_e5", "npxGA_e15",
        "npxgd_e5", "npxgd_e15", "xpts_e5", "xpts_e15",
        "fin_luck_e10", "ppda_e5", "deep_e5", "deep_allowed_e5",
    ]
    uh_sub = uh[feat_keep].sort_values("date")

    def join_side(team_series: pd.Series) -> pd.DataFrame:
        lhs = pd.DataFrame({
            "date": dates.values,
            "team_norm": team_series.map(_norm_key_team).values,
            "_orig_idx": np.arange(len(clean_df)),
        }).sort_values("date")
        # Exact date match captures row whose shifted EWMA already excludes match_date!
        # allow_exact_matches=True is strictly causal because every col is ALREADY shift(1).
        merged = pd.merge_asof(
            lhs, uh_sub, on="date", by="team_norm",
            direction="backward", tolerance=pd.Timedelta("30 days"),
            allow_exact_matches=True,
        ).sort_values("_orig_idx").reset_index(drop=True)
        return merged

    hj = join_side(clean_df["HomeTeam"])
    aj = join_side(clean_df["AwayTeam"])

    out["us_npxg_diff_5"] = (hj["npxG_e5"] - aj["npxG_e5"]).to_numpy()
    out["us_npxg_diff_15"] = (hj["npxG_e15"] - aj["npxG_e15"]).to_numpy()
    out["us_npxga_diff_5"] = (hj["npxGA_e5"] - aj["npxGA_e5"]).to_numpy()
    out["us_npxga_diff_15"] = (hj["npxGA_e15"] - aj["npxGA_e15"]).to_numpy()
    out["us_npxgd_diff_5"] = (hj["npxgd_e5"] - aj["npxgd_e5"]).to_numpy()
    out["us_npxgd_diff_15"] = (hj["npxgd_e15"] - aj["npxgd_e15"]).to_numpy()
    out["us_xpts_diff_5"] = (hj["xpts_e5"] - aj["xpts_e5"]).to_numpy()
    out["us_xpts_diff_15"] = (hj["xpts_e15"] - aj["xpts_e15"]).to_numpy()
    out["us_finishing_luck_diff_10"] = (hj["fin_luck_e10"] - aj["fin_luck_e10"]).to_numpy()
    out["us_ppda_diff_5"] = (hj["ppda_e5"] - aj["ppda_e5"]).to_numpy()
    out["us_deep_diff_5"] = (hj["deep_e5"] - aj["deep_e5"]).to_numpy()
    out["us_deep_allowed_diff_5"] = (hj["deep_allowed_e5"] - aj["deep_allowed_e5"]).to_numpy()

    # Build xG-denoised Dixon-Coles using understat_seriea.csv match-level npxG
    dc_xg = pd.DataFrame(index=clean_df.index)
    if match_path.exists():
        um = pd.read_csv(match_path)
        um["date"] = pd.to_datetime(um["date"], errors="coerce")
        um = um.dropna(subset=["date", "home", "away"])
        um["_k"] = (
            um["date"].dt.strftime("%Y-%m-%d")
            + "|" + um["home"].map(_norm_key_team)
            + "|" + um["away"].map(_norm_key_team)
        )
        um = um.drop_duplicates(subset=["_k"], keep="first")

        ck = (
            dates.dt.strftime("%Y-%m-%d")
            + "|" + clean_df["HomeTeam"].map(_norm_key_team)
            + "|" + clean_df["AwayTeam"].map(_norm_key_team)
        )
        m_xg = pd.DataFrame({"_k": ck.values}).merge(
            um[["_k", "npxG_home", "npxG_away", "xG_home", "xG_away"]], on="_k", how="left"
        )
        nh = pd.to_numeric(m_xg["npxG_home"], errors="coerce")
        na = pd.to_numeric(m_xg["npxG_away"], errors="coerce")
        # Fallback to xG if npxG is 0 while xG > 0, else actual goals (pre-2014)
        xh = np.where((nh > 0), nh, pd.to_numeric(m_xg["xG_home"], errors="coerce"))
        xa = np.where((na > 0), na, pd.to_numeric(m_xg["xG_away"], errors="coerce"))
        eff_hg = np.where(np.isfinite(xh), 0.70 * xh + 0.30 * clean_df["FTHG"].to_numpy(float), clean_df["FTHG"].to_numpy(float))
        eff_ag = np.where(np.isfinite(xa), 0.70 * xa + 0.30 * clean_df["FTAG"].to_numpy(float), clean_df["FTAG"].to_numpy(float))

        tmp = clean_df[["Date", "HomeTeam", "AwayTeam"]].copy()
        tmp["eff_hg"] = eff_hg
        tmp["eff_ag"] = eff_ag
        dc_xg = compute_causal_dixon_coles(
            tmp, half_life_years=1.5, goal_cols=("eff_hg", "eff_ag"),
            prefix="dc_xg", l2_reg=0.08, burn_in=100, use_tau=False,
        )

    return out, dc_xg


# ─────────────────────────────────────────────────────────────────────────────
# Public Entrypoint
# ─────────────────────────────────────────────────────────────────────────────
G0_BASE_CAUSAL = [
    "dc_lam_h", "dc_lam_a", "dc_att_diff", "dc_def_diff",
    "dc_pH", "dc_pD", "dc_pA",
    "opi_home_H", "opi_away_A", "opi_diff", "opi_home_mom5", "opi_away_mom5",
    "elo_slow_diff", "elo_fast_diff", "elo_slow_exp_h", "elo_mom_diff",
]

G1_RICH_STATS = [
    "dc_sxg_lam_h", "dc_sxg_lam_a", "dc_sxg_att_diff", "dc_sxg_def_diff",
    "dc_sxg_pH", "dc_sxg_pD", "dc_sxg_pA",
    "pts_e5_diff", "pts_e15_diff", "gf_e5_diff", "ga_e5_diff", "gd_e5_diff", "gd_e15_diff",
    "sh_f_e5_diff", "sh_a_e5_diff", "st_f_e5_diff", "st_a_e5_diff",
    "st_f_e15_diff", "st_a_e15_diff", "sh_ratio_e5_diff", "sh_ratio_e15_diff",
    "cor_f_e5_diff", "cor_a_e5_diff", "ht_gd_e5_diff", "ht_gd_e15_diff",
    "excess_pts_e5_diff", "excess_pts_e15_diff",
    "home_prev_red", "away_prev_red", "cards_e5_diff",
    "season_ppg_diff", "season_gd_pg_diff", "matchday_progress",
    "home_promoted", "away_promoted", "rest_days_diff",
]

G2_EXTERNAL_COMMON = [
    "log_mv_ratio", "log_mv_weighted_ratio", "mv_home_rel_league", "mv_away_rel_league",
    "all_comp_rest_diff", "matches_14d_diff", "europe_fatigue_diff",
]

G2_EXTERNAL_SERIEA = G2_EXTERNAL_COMMON + [
    "dc_xg_lam_h", "dc_xg_lam_a", "dc_xg_att_diff", "dc_xg_def_diff",
    "dc_xg_pH", "dc_xg_pD", "dc_xg_pA",
    "us_npxg_diff_5", "us_npxg_diff_15",
    "us_npxga_diff_5", "us_npxga_diff_15",
    "us_npxgd_diff_5", "us_npxgd_diff_15",
    "us_xpts_diff_5", "us_xpts_diff_15",
    "us_finishing_luck_diff_10",
    "us_ppda_diff_5", "us_deep_diff_5", "us_deep_allowed_diff_5",
]

# Solutions A & B: Strictly causal Starting-XI / Missing-XI feature groups (NO Solution C)
AB_GROUPS: dict[str, list[str]] = {
    "ab1_xi_log_mv": ["xi_log_mv_diff"],
    "ab2_xi_mv_vs_avg": ["xi_mv_vs_avg_diff", "home_xi_mv_vs_avg", "away_xi_mv_vs_avg"],
    "ab3_missing_mv": ["missing_mv_share_diff"],
    "ab4_missing_mins": ["missing_minutes_share_diff", "home_missing_min_share", "away_missing_min_share"],
    "ab5_missing_ga": ["missing_ga_share_diff", "home_missing_ga_share", "away_missing_ga_share"],
    "ab6_xi_continuity": ["xi_continuity_diff"],
    "ab7_missing_star": ["missing_top_star_diff"],
}
ALL_AB_COLS: list[str] = [c for cols in AB_GROUPS.values() for c in cols]


def compute_lineup_features(clean_df: pd.DataFrame, league_key: str) -> pd.DataFrame:
    """Merge strictly causal historical Starting-XI / Missing-XI features by (Date, HomeTeam, AwayTeam)."""
    out = pd.DataFrame(index=clean_df.index)
    lu_path = EXT_DIR / f"tm_lineup_features_{league_key}.csv"
    if not lu_path.exists():
        for c in ALL_AB_COLS:
            out[c] = np.nan
        return out

    lu = pd.read_csv(lu_path, parse_dates=["Date"])
    lu["Date"] = pd.to_datetime(lu["Date"])
    lu["HomeTeam"] = lu["HomeTeam"].astype(str)
    lu["AwayTeam"] = lu["AwayTeam"].astype(str)
    lu = lu.drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"], keep="first")

    base = pd.DataFrame({
        "Date": pd.to_datetime(clean_df["Date"]),
        "HomeTeam": clean_df["HomeTeam"].astype(str),
        "AwayTeam": clean_df["AwayTeam"].astype(str),
    }, index=clean_df.index)
    cols_keep = ["Date", "HomeTeam", "AwayTeam"] + [c for c in ALL_AB_COLS if c in lu.columns]
    merged = base.merge(lu[cols_keep], on=["Date", "HomeTeam", "AwayTeam"], how="left")
    for c in ALL_AB_COLS:
        out[c] = pd.to_numeric(merged[c], errors="coerce").to_numpy() if c in merged.columns else np.nan
    return out


OP_SP_GROUPS: dict[str, list[str]] = {
    "op_goals": ["op_gf_e8_diff", "op_ga_e8_diff", "op_gd_e20_diff"],
    "sp_goals": ["sp_gf_e12_diff", "sp_ga_e12_diff", "sp_gd_e25_diff"],
    "sp_matchup": ["sp_matchup_home", "sp_matchup_away", "sp_matchup_diff"],
    "op_sp_xg": [
        "op_xg_for_e10_diff", "op_xg_ag_e10_diff", "op_xgd_e15_diff",
        "sp_xg_for_e15_diff", "sp_xg_ag_e15_diff", "sp_xgd_e20_diff", "sp_share_diff",
    ],
}
ALL_OP_SP_COLS: list[str] = [c for cols in OP_SP_GROUPS.values() for c in cols]
GOAL_TARGET_COLS: list[str] = [
    "home_op_g", "away_op_g", "home_sp_g", "away_sp_g",
    "home_pen_g", "away_pen_g", "eff_hg", "eff_ag",
]


def compute_op_sp_features(clean_df: pd.DataFrame, league_key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge causal Open-Play/Set-Piece features (X) and SEPARATE match goal targets."""
    feats_out = pd.DataFrame(index=clean_df.index)
    targs_out = pd.DataFrame(index=clean_df.index)
    op_path = EXT_DIR / f"tm_op_sp_{league_key}.csv"
    if not op_path.exists():
        for c in ALL_OP_SP_COLS:
            feats_out[c] = np.nan
        for c in GOAL_TARGET_COLS:
            targs_out[c] = np.nan
        return feats_out, targs_out

    op = pd.read_csv(op_path, parse_dates=["Date"])
    op["Date"] = pd.to_datetime(op["Date"])
    op["HomeTeam"] = op["HomeTeam"].astype(str)
    op["AwayTeam"] = op["AwayTeam"].astype(str)
    op = op.drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"], keep="first")

    base = pd.DataFrame({
        "Date": pd.to_datetime(clean_df["Date"]),
        "HomeTeam": clean_df["HomeTeam"].astype(str),
        "AwayTeam": clean_df["AwayTeam"].astype(str),
    }, index=clean_df.index)
    keep = ["Date", "HomeTeam", "AwayTeam"] + [c for c in ALL_OP_SP_COLS + GOAL_TARGET_COLS if c in op.columns]
    merged = base.merge(op[keep], on=["Date", "HomeTeam", "AwayTeam"], how="left")
    for c in ALL_OP_SP_COLS:
        feats_out[c] = pd.to_numeric(merged[c], errors="coerce").to_numpy() if c in merged.columns else np.nan
    for c in GOAL_TARGET_COLS:
        targs_out[c] = pd.to_numeric(merged[c], errors="coerce").to_numpy() if c in merged.columns else np.nan
    return feats_out, targs_out


def build_no_prior_dataset(
    league_key: str,
    include_lineups: bool = False,
    include_op_sp: bool = False,
    extra_future_df: pd.DataFrame | None = None,
) -> dict:
    """Build complete strictly causal, zero-odds feature DataFrame for one league."""
    sys.path.insert(0, str(ROOT / "src"))
    from leagues import get_league

    lg = get_league(league_key)
    clean_df = pd.read_csv(lg.clean_path, parse_dates=["Date"])
    clean_df = clean_df.sort_values("Date", kind="mergesort").reset_index(drop=True)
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
        for c in NON_ODDS_RAW_STATS:
            fx[c] = np.nan
        fx["_is_future"] = True
        keep_cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "season", "_is_future"] + [
            c for c in NON_ODDS_RAW_STATS if c in clean_df.columns
        ]
        # Avoid duplicate keys if a future fixture somehow already exists in clean_df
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

    total_rounds = 38 if league_key == "seriea" else 34

    print(f"  [1/4] Causal monthly Dixon-Coles ({len(clean_df)} rows)...")
    dc_df = compute_causal_dixon_coles(
        clean_df, half_life_years=1.5, goal_cols=("FTHG", "FTAG"),
        prefix="dc", l2_reg=0.08, burn_in=100, use_tau=True,
    )

    print("  [2/4] Online Pi-Ratings + Multi-Speed MoV Elo...")
    opi_df = compute_online_pi_ratings(clean_df)
    elo_df = compute_multi_elo(clean_df)

    print("  [3/4] Rich non-odds EWMA/SoS/red-card + synthetic-xG Dixon-Coles...")
    rich_df = compute_rich_non_odds_features(clean_df, elo_df["elo_slow_exp_h"].to_numpy(), total_rounds=total_rounds)
    dc_sxg_df = _add_synthetic_xg_dc(clean_df, train_cutoff="2023-08-01")

    print("  [4/4] External data (Transfermarkt MV/fatigue + Understat xG)...")
    tm_df = compute_tm_features(clean_df, league_key)
    if league_key == "seriea":
        us_df, dc_xg_df = compute_understat_seriea_features(clean_df)
        parts = [dc_df, opi_df, elo_df, dc_sxg_df, rich_df, tm_df, us_df, dc_xg_df]
        g2_cols = G2_EXTERNAL_SERIEA
    else:
        parts = [dc_df, opi_df, elo_df, dc_sxg_df, rich_df, tm_df]
        g2_cols = G2_EXTERNAL_COMMON

    if include_lineups:
        print("  [+AB] Merging causal Transfermarkt Starting-XI / Missing-XI features...")
        lu_df = compute_lineup_features(clean_df, league_key)
        parts.append(lu_df)

    goal_targets = None
    if include_op_sp:
        print("  [+OP/SP] Merging causal Open-Play / Set-Piece features (targets kept separate)...")
        op_feats, goal_targets = compute_op_sp_features(clean_df, league_key)
        parts.append(op_feats)

    X = pd.concat(parts, axis=1)
    y = clean_df["FTR"].map({"H": 0, "D": 1, "A": 2}).fillna(-1).to_numpy(dtype=int)

    # Strict leakage assertion: zero bookmaker odds columns or current-match targets in X
    for c in X.columns:
        assert not c.startswith(FORBIDDEN_ODDS_PREFIXES), f"FORBIDDEN ODDS COLUMN FOUND: {c}"
        assert c not in GOAL_TARGET_COLS, f"LEAKED GOAL TARGET IN X: {c}"

    # Verify causal Dixon-Coles is dynamic (not static 15-yr lookup)
    pre_mask = (pd.to_datetime(clean_df["Date"]) < pd.Timestamp("2025-08-01")).to_numpy()
    top_team = clean_df.loc[pre_mask, "HomeTeam"].value_counts().index[0]
    n_uniq_dc = int(X.loc[pre_mask & (clean_df["HomeTeam"] == top_team).to_numpy(), "dc_lam_h"].nunique())
    assert n_uniq_dc > 10, f"Causal DC failed dynamic check for {top_team}: unique={n_uniq_dc}"

    g2_full = list(G0_BASE_CAUSAL) + list(G1_RICH_STATS) + list(g2_cols)
    out = {
        "league": lg,
        "meta": clean_df[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "season"]].copy(),
        "X": X,
        "y": y,
        "is_future": is_future,
        "G0": list(G0_BASE_CAUSAL),
        "G1": list(G0_BASE_CAUSAL) + list(G1_RICH_STATS),
        "G2": g2_full,
        "G2_only": list(g2_cols),
    }
    if include_lineups:
        out["AB_GROUPS"] = {k: list(v) for k, v in AB_GROUPS.items()}
        out["G3_AB"] = g2_full + list(ALL_AB_COLS)
    if include_op_sp:
        out["OP_SP_GROUPS"] = {k: list(v) for k, v in OP_SP_GROUPS.items()}
        out["goal_targets"] = goal_targets
    return out

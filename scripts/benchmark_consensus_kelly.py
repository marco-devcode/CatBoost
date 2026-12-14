#!/usr/bin/env python3
"""Two-Model Consensus Kelly Simulation: 1X2_Ensemble_4Fam + Pure XGBoost Goals Matrix.

Runs both independent zero-odds models side-by-side on Serie A and Eredivisie:
  - Model 1: 1X2_Ensemble_4Fam (CatBoost + HistGBM + Ordinal LogReg + Causal DC)
  - Model 2: XGB_4_Pure_Blend  (Separate + Unified 2x Poisson + Unified 2x HybridXG -> DC matrix)

Tests agreement precision and 5 Kelly v2 strategies (tuned strictly on VAL 2023-25,
evaluated once on untouched TEST_2526 = 2025-08-01..2026-07-06).

Saves full report to models/benchmark_consensus_kelly.json.
Does NOT touch any production file or model.

Usage:
  py -u scripts/benchmark_consensus_kelly.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluate_market import load_odds_by_key  # noqa: E402
from implied import DE_VIG_METHODS  # noqa: E402
from kelly_v2 import _baker_mchale_stake  # noqa: E402
from no_prior_engine import _norm_key_team, build_no_prior_dataset  # noqa: E402
from no_prior_models import fit_eval_ensemble, rps_score  # noqa: E402
from xgb_goals_model import build_goals_feature_frames, run_pure_xgb_goals  # noqa: E402

VAL_START = pd.Timestamp("2023-08-01")
TEST_START = pd.Timestamp("2025-08-01")
TEST_2526_END = pd.Timestamp("2026-07-06")


def align_b365_odds(meta_df: pd.DataFrame, raw_path: Path):
    odds_by_key = load_odds_by_key(raw_path)
    norm_lookup = {
        (str(d_str)[:10], _norm_key_team(h), _norm_key_team(a)): val
        for (d_str, h, a), val in odds_by_key.items()
    }
    odds_rows, bm_probs = [], []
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


def agreement_stats(y: np.ndarray, p1: np.ndarray, p2: np.ndarray, bm_probs: list) -> dict:
    a1 = np.argmax(p1, axis=1)
    a2 = np.argmax(p2, axis=1)
    agree = (a1 == a2)
    disagree = ~agree
    blend = 0.5 * (p1 + p2)
    valid_i = [i for i, b in enumerate(bm_probs) if b is not None]
    bm_rps = rps_score(y[valid_i], np.array([bm_probs[i] for i in valid_i]))
    return {
        "n": int(len(y)),
        "agree_count": int(agree.sum()),
        "agree_pct": round(float(agree.mean() * 100.0), 2),
        "disagree_count": int(disagree.sum()),
        "acc_agree_pct": round(float((a1[agree] == y[agree]).mean() * 100.0), 2) if agree.any() else 0.0,
        "acc_disagree_1x2_pct": round(float((a1[disagree] == y[disagree]).mean() * 100.0), 2) if disagree.any() else 0.0,
        "acc_disagree_xgb_pct": round(float((a2[disagree] == y[disagree]).mean() * 100.0), 2) if disagree.any() else 0.0,
        "rps_1x2": round(rps_score(y, p1), 5),
        "rps_xgb_goals": round(rps_score(y, p2), 5),
        "rps_50_50_blend": round(rps_score(y, blend), 5),
        "rps_bet365": round(bm_rps, 5),
    }


def simulate_consensus(
    p1: np.ndarray,
    s1: np.ndarray,
    p2: np.ndarray,
    s2: np.ndarray,
    y_true: np.ndarray,
    odds_rows: list,
    bm_probs: list,
    dates: np.ndarray,
    X_lu: pd.DataFrame,
    rule: str,
    sizing: str,
    params: dict[str, Any],
    use_brake: bool = False,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    h_miss = X_lu["home_missing_min_share"].to_numpy(dtype=float) if "home_missing_min_share" in X_lu.columns else np.full(len(y_true), np.nan)
    a_miss = X_lu["away_missing_min_share"].to_numpy(dtype=float) if "away_missing_min_share" in X_lu.columns else np.full(len(y_true), np.nan)
    h_mv = X_lu["home_xi_mv_vs_avg"].to_numpy(dtype=float) if "home_xi_mv_vs_avg" in X_lu.columns else np.full(len(y_true), np.nan)
    a_mv = X_lu["away_xi_mv_vs_avg"].to_numpy(dtype=float) if "away_xi_mv_vs_avg" in X_lu.columns else np.full(len(y_true), np.nan)

    candidates = []
    braked_cnt = 0
    for i in range(len(y_true)):
        o = odds_rows[i]
        pb = bm_probs[i]
        if o is None or pb is None:
            continue

        a1 = int(np.argmax(p1[i]))
        a2 = int(np.argmax(p2[i]))

        if rule == "1X2_Only":
            cands = [(c, float(p1[i, c]), float(s1[i, c])) for c in range(3)]
        elif rule == "XGB_Goals_Only":
            cands = [(c, float(p2[i, c]), float(s2[i, c])) for c in range(3)]
        elif rule == "Consensus_A_mean":
            if a1 != a2:
                continue
            c = a1
            p_use = 0.5 * (float(p1[i, c]) + float(p2[i, c]))
            sg = max(abs(float(p1[i, c]) - float(p2[i, c])) / 2.0, float(s1[i, c]), 0.012)
            cands = [(c, p_use, sg)]
        elif rule == "Consensus_A_min":
            if a1 != a2:
                continue
            c = a1
            p_use = min(float(p1[i, c]), float(p2[i, c]))
            sg = max(abs(float(p1[i, c]) - float(p2[i, c])) / 2.0, float(s1[i, c]), 0.012)
            cands = [(c, p_use, sg)]
        elif rule == "Consensus_B_BothEV":
            min_ev_chk = float(params.get("min_ev", 0.01))
            cands = []
            for c in range(3):
                if (float(p1[i, c]) * float(o[c]) - 1.0) > min_ev_chk and (float(p2[i, c]) * float(o[c]) - 1.0) > min_ev_chk:
                    p_use = min(float(p1[i, c]), float(p2[i, c]))
                    sg = max(abs(float(p1[i, c]) - float(p2[i, c])) / 2.0, 0.015)
                    cands.append((c, p_use, sg))
            if not cands:
                continue
        else:
            raise ValueError(f"Unknown rule: {rule}")

        best_k, best_c, best_cap = 0.0, None, False
        for c, p_use, sg in cands:
            odd = float(o[c])
            if sizing == "s1_baker_mchale":
                k, cap = _baker_mchale_stake(
                    p_use, sg, odd,
                    z=params.get("z", 0.5),
                    lam=params.get("lam", 0.18),
                    kappa=params.get("kappa", 1.0),
                    min_ev=params.get("min_ev", 0.01),
                    max_single=params.get("max_single", 0.025),
                )
            elif sizing == "s3_soft_bl":
                delta = params.get("delta", 0.06)
                sig0 = params.get("sigma0", 0.03)
                gap = p_use - float(pb[c])
                tau = 1.0 / (1.0 + (gap / delta) ** 2 + (sg / sig0) ** 2)
                p_size = float(pb[c]) + tau * (p_use - float(pb[c]))
                k, cap = _baker_mchale_stake(
                    p_size, sg * (1.0 - 0.5 * tau), odd,
                    z=params.get("z", 0.25),
                    lam=params.get("lam", 0.22),
                    kappa=params.get("kappa", 0.75),
                    min_ev=params.get("min_ev", 0.008),
                    max_single=params.get("max_single", 0.025),
                )
            else:
                raise ValueError(sizing)

            if k > 0.0 and k > best_k:
                best_k, best_c, best_cap = k, c, cap

        if best_c is None:
            continue

        if use_brake:
            alert = False
            if best_c == 0 and ((np.isfinite(h_miss[i]) and h_miss[i] >= 0.25) or (np.isfinite(h_mv[i]) and h_mv[i] <= 0.85)):
                alert = True
            elif best_c == 2 and ((np.isfinite(a_miss[i]) and a_miss[i] >= 0.25) or (np.isfinite(a_mv[i]) and a_mv[i] <= 0.85)):
                alert = True
            if alert:
                braked_cnt += 1
                continue

        candidates.append({
            "date": pd.Timestamp(dates[i]),
            "pick": best_c,
            "odds": float(o[best_c]),
            "stake_frac": float(best_k),
            "capped": bool(best_cap),
            "win": bool(int(y_true[i]) == best_c),
        })

    # Per-round simultaneous exposure normalization (3-day clusters, max 6%)
    max_round = float(params.get("max_round_exposure", 0.06))
    if candidates:
        candidates.sort(key=lambda x: x["date"])
        cluster, c_start = [], candidates[0]["date"]
        for bet in candidates:
            if (bet["date"] - c_start).days <= 2:
                cluster.append(bet)
            else:
                tot = sum(b["stake_frac"] for b in cluster)
                if tot > max_round:
                    for b in cluster:
                        b["stake_frac"] *= max_round / tot
                cluster, c_start = [bet], bet["date"]
        if cluster:
            tot = sum(b["stake_frac"] for b in cluster)
            if tot > max_round:
                for b in cluster:
                    b["stake_frac"] *= max_round / tot

    bankroll, peak, max_dd, total_staked, wins, capped_cnt = 1000.0, 1000.0, 0.0, 0.0, 0, 0
    pnls, odds_list = [], []
    for b in candidates:
        st = bankroll * b["stake_frac"]
        total_staked += st
        odds_list.append(b["odds"])
        if b["capped"]:
            capped_cnt += 1
        pnl = st * (b["odds"] - 1.0) if b["win"] else -st
        if b["win"]:
            wins += 1
        bankroll += pnl
        pnls.append(pnl)
        peak = max(peak, bankroll)
        max_dd = max(max_dd, (peak - bankroll) / max(peak, 1e-9))

    n_b = len(pnls)
    prof = bankroll - 1000.0
    p_val = 1.0
    if n_b >= 5:
        rng = np.random.default_rng(42)
        arr = np.asarray(pnls, dtype=float)
        idx = rng.integers(0, n_b, size=(n_bootstrap, n_b))
        p_val = float((arr[idx].sum(axis=1) <= 0.0).mean())

    return {
        "rule": rule,
        "sizing": sizing,
        "use_brake": use_brake,
        "n_bets": n_b,
        "braked_count": braked_cnt,
        "wins": wins,
        "losses": n_b - wins,
        "win_rate_pct": round((wins / n_b * 100.0) if n_b else 0.0, 2),
        "avg_odds": round(float(np.mean(odds_list)) if odds_list else 0.0, 2),
        "bankroll_finale": round(bankroll, 2),
        "profit": round(prof, 2),
        "roi_pct": round(prof / 10.0, 2),
        "yield_pct": round((prof / total_staked * 100.0) if total_staked > 0 else 0.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "capped_count": capped_cnt,
        "capped_pct": round((capped_cnt / n_b * 100.0) if n_b else 0.0, 2),
        "bootstrap_p_value": round(p_val, 4),
    }


def tune_consensus_on_val(p1_va, s1_va, p2_va, s2_va, y_va, odds_va, bm_va, dates_va, X_lu_va, rule, sizing, use_brake):
    grid = []
    if sizing == "s1_baker_mchale":
        for z in [0.25, 0.5, 0.75]:
            for lam in [0.12, 0.18]:
                for min_ev in [0.005, 0.015, 0.025]:
                    grid.append({"z": z, "lam": lam, "kappa": 1.0, "min_ev": min_ev, "max_single": 0.025, "max_round_exposure": 0.06})
    else:
        for delta in [0.04, 0.06, 0.08]:
            for lam in [0.15, 0.22]:
                for min_ev in [0.005, 0.010, 0.015]:
                    grid.append({"delta": delta, "sigma0": 0.03, "z": 0.25, "lam": lam, "kappa": 0.75, "min_ev": min_ev, "max_single": 0.025, "max_round_exposure": 0.06})

    best_score, best_cfg = -1e9, grid[0]
    for cfg in grid:
        res = simulate_consensus(
            p1_va, s1_va, p2_va, s2_va, y_va, odds_va, bm_va, dates_va, X_lu_va,
            rule=rule, sizing=sizing, params=cfg, use_brake=use_brake, n_bootstrap=200,
        )
        n_ok = 1.0 if res["n_bets"] >= 5 else 0.2
        score = n_ok * (res["yield_pct"] * 0.6 + res["roi_pct"] * 0.4) - 0.15 * res["max_drawdown_pct"]
        if score > best_score:
            best_score, best_cfg = score, cfg
    return best_cfg


def run_league(league_key: str, locked_meta: dict) -> dict:
    t0 = time.time()
    print(f"\n{'='*78}")
    print(f"  TWO-MODEL CONSENSUS KELLY BENCHMARK: {league_key.upper()}")
    print(f"{'='*78}")

    # Model 1: 1X2_Ensemble_4Fam (best A/B features, allow_dirichlet=False)
    ds1 = build_no_prior_dataset(league_key, include_lineups=True, include_op_sp=False)
    # Model 2: Pure XGBoost Goals Matrix (XGB_4_Pure_Blend)
    ds2 = build_goals_feature_frames(league_key)

    # Strict row-by-row alignment verification between Model 1 and Model 2
    m1_keys = list(zip(ds1["meta"]["Date"].astype(str), ds1["meta"]["HomeTeam"].astype(str), ds1["meta"]["AwayTeam"].astype(str)))
    m2_keys = list(zip(ds2["meta"]["Date"].astype(str), ds2["meta"]["HomeTeam"].astype(str), ds2["meta"]["AwayTeam"].astype(str)))
    assert m1_keys == m2_keys, f"ALIGNMENT MISMATCH between 1X2 and XGB Goals datasets for {league_key}!"
    print(f"  [OK] Exact 100% row-by-row alignment verified ({len(m1_keys)} matches)")

    meta = ds1["meta"]
    dates = pd.to_datetime(meta["Date"])
    tr_mask = (dates < VAL_START).to_numpy()
    va_mask = ((dates >= VAL_START) & (dates < TEST_START)).to_numpy()
    te_mask = ((dates >= TEST_START) & (dates <= TEST_2526_END)).to_numpy()

    cols_1x2 = (ds1["G2"] + ds1["AB_GROUPS"]["ab3_missing_mv"]) if league_key == "seriea" else ds1["G3_AB"]
    ens1 = fit_eval_ensemble(ds1["X"], ds1["y"], cols_1x2, tr_mask, va_mask, te_mask, allow_dirichlet=False, locked_params=locked_meta)
    xgb2 = run_pure_xgb_goals(ds2, tr_mask, va_mask, te_mask)

    p1_va, s1_va = ens1["ens_va"], ens1["sigma_va"]
    p1_te, s1_te = ens1["ens_te"], ens1["sigma_te"]
    p2_va, s2_va = xgb2["blend_p_va"], xgb2["blend_sig_va"]
    p2_te, s2_te = xgb2["blend_p_te"], xgb2["blend_sig_te"]

    odds_all, bm_all = align_b365_odds(meta, Path(ds1["league"].raw_path))
    va_idx = np.where(va_mask)[0]
    te_idx = np.where(te_mask)[0]
    odds_va, bm_va, dates_va = [odds_all[i] for i in va_idx], [bm_all[i] for i in va_idx], dates.iloc[va_idx].to_numpy()
    odds_te, bm_te, dates_te = [odds_all[i] for i in te_idx], [bm_all[i] for i in te_idx], dates.iloc[te_idx].to_numpy()
    X_lu_va = ds1["X"].iloc[va_idx]
    X_lu_te = ds1["X"].iloc[te_idx]

    # Agreement diagnostics
    ag_va = agreement_stats(ds1["y"][va_idx], p1_va, p2_va, bm_va)
    ag_te = agreement_stats(ds1["y"][te_idx], p1_te, p2_te, bm_te)
    print(f"\n  --- AGREEMENT STATS ---")
    print(f"    VAL       : agree={ag_va['agree_pct']}% ({ag_va['agree_count']}/{ag_va['n']}) | Acc(agree)={ag_va['acc_agree_pct']}% vs Acc(disagree 1X2={ag_va['acc_disagree_1x2_pct']}%, XGB={ag_va['acc_disagree_xgb_pct']}%) | RPS(50/50)={ag_va['rps_50_50_blend']:.5f} vs BM={ag_va['rps_bet365']:.5f}")
    print(f"    TEST_2526 : agree={ag_te['agree_pct']}% ({ag_te['agree_count']}/{ag_te['n']}) | Acc(agree)={ag_te['acc_agree_pct']}% vs Acc(disagree 1X2={ag_te['acc_disagree_1x2_pct']}%, XGB={ag_te['acc_disagree_xgb_pct']}%) | RPS(50/50)={ag_te['rps_50_50_blend']:.5f} vs BM={ag_te['rps_bet365']:.5f}")

    # Kelly v2 Consensus Comparison
    print(f"\n  --- CONSENSUS KELLY COMPARISON ON TEST_2526 ({league_key.upper()}) ---")
    configs = [
        ("1X2_Only", False),
        ("XGB_Goals_Only", False),
        ("Consensus_A_mean", False),
        ("Consensus_A_min", False),
        ("Consensus_B_BothEV", False),
        ("Consensus_A_min", True),
        ("Consensus_B_BothEV", True),
    ]
    kelly_out = {}
    for rule, use_brk in configs:
        key = f"{rule}{'_Brake' if use_brk else ''}"
        kelly_out[key] = {}
        for sizing in ["s1_baker_mchale", "s3_soft_bl"]:
            cfg = tune_consensus_on_val(p1_va, s1_va, p2_va, s2_va, ds1["y"][va_idx], odds_va, bm_va, dates_va, X_lu_va, rule, sizing, use_brk)
            r_va = simulate_consensus(p1_va, s1_va, p2_va, s2_va, ds1["y"][va_idx], odds_va, bm_va, dates_va, X_lu_va, rule, sizing, cfg, use_brake=use_brk)
            r_te = simulate_consensus(p1_te, s1_te, p2_te, s2_te, ds1["y"][te_idx], odds_te, bm_te, dates_te, X_lu_te, rule, sizing, cfg, use_brake=use_brk)
            kelly_out[key][sizing] = {"params": cfg, "val": r_va, "test_2526": r_te}
            print(
                f"    [{key:24s} | {sizing:15s}] "
                f"VAL:{r_va['n_bets']:3d}b ROI={r_va['roi_pct']:+6.2f}% | "
                f"TEST:{r_te['n_bets']:3d}b WR={r_te['win_rate_pct']:5.1f}% @{r_te['avg_odds']:.2f} "
                f"ROI={r_te['roi_pct']:+6.2f}% Yld={r_te['yield_pct']:+6.2f}% DD={r_te['max_drawdown_pct']:5.2f}% "
                f"Cap={r_te['capped_count']:2d}({r_te['capped_pct']:4.1f}%) p={r_te['bootstrap_p_value']:.3f}"
            )

    elapsed = round(time.time() - t0, 1)
    print(f"  Completed {league_key.upper()} in {elapsed}s")

    return {
        "league": league_key,
        "elapsed_s": elapsed,
        "agreement": {"val": ag_va, "test_2526": ag_te},
        "kelly_results": kelly_out,
    }


def main():
    prev = json.loads((ROOT / "models" / "benchmark_no_prior_results.json").read_text(encoding="utf-8"))
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "leagues": {}}
    for lg_key in ["seriea", "eredivisie"]:
        out["leagues"][lg_key] = run_league(lg_key, prev["leagues"][lg_key]["ensemble_meta"])

    out_path = ROOT / "models" / "benchmark_consensus_kelly.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved consensus Kelly report to {out_path}")


if __name__ == "__main__":
    main()

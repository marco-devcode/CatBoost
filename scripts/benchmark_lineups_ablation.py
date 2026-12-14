#!/usr/bin/env python3
"""Macro + Micro Feature-by-Feature Ablation for Solutions A/B (Lineups & Missing-XI) and D (Turnover Brake).

Reuses locked G2 hyperparams from models/benchmark_no_prior_results.json so deltas
are 100% apples-to-apples (zero hyperparameter tuning noise) and fast.

Outputs:
  - models/benchmark_lineups_ablation.json

Usage:
  py -u scripts/benchmark_lineups_ablation.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluate_market import load_odds_by_key  # noqa: E402
from implied import DE_VIG_METHODS  # noqa: E402
from kelly_v2 import simulate_kelly_strategy, tune_kelly_on_val  # noqa: E402
from no_prior_engine import _norm_key_team, build_no_prior_dataset  # noqa: E402
from no_prior_models import (  # noqa: E402
    ece_score,
    fit_catboost_bag,
    fit_eval_ensemble,
    log_loss_score,
    rps_score,
)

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


def metrics_dict(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = np.argmax(probs, axis=1)
    return {
        "n": int(len(y_true)),
        "rps": round(rps_score(y_true, probs), 5),
        "log_loss": round(log_loss_score(y_true, probs), 5),
        "accuracy_pct": round(float((preds == y_true).mean() * 100.0), 2),
        "ece": round(ece_score(y_true, probs), 5),
    }


def apply_turnover_brake_to_kelly(
    probs: np.ndarray,
    sigmas: np.ndarray,
    y_true: np.ndarray,
    odds_rows: list,
    bm_probs: list,
    dates: np.ndarray,
    X_slice: pd.DataFrame,
    strategy: str,
    params: dict,
    min_miss_thresh: float = 0.25,
    mv_ratio_thresh: float = 0.85,
    brake_mode: str = "skip",  # "skip" or "halve"
) -> dict:
    """Apply pre-match Kelly Turnover Brake on the backed team (home pick=0, away pick=2)."""
    # Scale down probabilities of impacted team? No: keep model clean and brake stakes in Kelly!
    # Run base candidate extraction then brake stakes where backed team hits turnover alert.
    h_miss = X_slice["home_missing_min_share"].to_numpy(dtype=float)
    a_miss = X_slice["away_missing_min_share"].to_numpy(dtype=float)
    h_mv = X_slice["home_xi_mv_vs_avg"].to_numpy(dtype=float)
    a_mv = X_slice["away_xi_mv_vs_avg"].to_numpy(dtype=float)

    n = len(y_true)
    # Build modified odds_rows / prob mask? Better: execute same logic directly for exact audit count
    from kelly_v2 import _baker_mchale_stake

    braked = 0
    candidates = []
    for i in range(n):
        o = odds_rows[i]
        pb = bm_probs[i]
        if o is None or pb is None:
            continue
        pm = probs[i]
        sg = sigmas[i]
        best_k = 0.0
        best_c = None
        best_cap = False
        for c in range(3):
            if strategy == "s1_baker_mchale":
                k, cap = _baker_mchale_stake(
                    float(pm[c]), float(sg[c]), float(o[c]),
                    z=params.get("z", 0.5), lam=params.get("lam", 0.18),
                    kappa=params.get("kappa", 1.0), min_ev=params.get("min_ev", 0.015),
                    max_single=params.get("max_single", 0.025),
                )
            elif strategy == "s3_soft_bl":
                delta = params.get("delta", 0.06)
                sig0 = params.get("sigma0", 0.03)
                gap = float(pm[c] - pb[c])
                tau = 1.0 / (1.0 + (gap / delta) ** 2 + (float(sg[c]) / sig0) ** 2)
                p_size = float(pb[c] + tau * (pm[c] - pb[c]))
                k, cap = _baker_mchale_stake(
                    p_size, float(sg[c]) * (1.0 - 0.5 * tau), float(o[c]),
                    z=params.get("z", 0.25), lam=params.get("lam", 0.22),
                    kappa=params.get("kappa", 0.75), min_ev=params.get("min_ev", 0.008),
                    max_single=params.get("max_single", 0.025),
                )
            else:
                raise ValueError(strategy)
            if k > 0.0 and k > best_k:
                best_k, best_c, best_cap = k, c, cap

        if best_c is None:
            continue

        # Check turnover brake on backed team (only H=0 or A=2)
        alert = False
        if best_c == 0:
            if (np.isfinite(h_miss[i]) and h_miss[i] >= min_miss_thresh) or (np.isfinite(h_mv[i]) and h_mv[i] <= mv_ratio_thresh):
                alert = True
        elif best_c == 2:
            if (np.isfinite(a_miss[i]) and a_miss[i] >= min_miss_thresh) or (np.isfinite(a_mv[i]) and a_mv[i] <= mv_ratio_thresh):
                alert = True

        if alert:
            braked += 1
            if brake_mode == "skip":
                continue
            best_k *= 0.5

        candidates.append({
            "date": pd.Timestamp(dates[i]),
            "pick": best_c,
            "odds": float(o[best_c]),
            "stake_frac": float(best_k),
            "capped": bool(best_cap),
            "win": bool(int(y_true[i]) == best_c),
        })

    # Per-round exposure normalization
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
    pnls = []
    for b in candidates:
        st = bankroll * b["stake_frac"]
        total_staked += st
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
        idx = rng.integers(0, n_b, size=(2000, n_b))
        p_val = float((arr[idx].sum(axis=1) <= 0.0).mean())

    return {
        "n_bets": n_b,
        "braked_count": braked,
        "brake_mode": brake_mode,
        "wins": wins,
        "win_rate_pct": round((wins / n_b * 100.0) if n_b else 0.0, 2),
        "bankroll_finale": round(bankroll, 2),
        "profit": round(prof, 2),
        "roi_pct": round(prof / 10.0, 2),
        "yield_pct": round((prof / total_staked * 100.0) if total_staked > 0 else 0.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "capped_count": capped_cnt,
        "capped_pct": round((capped_cnt / n_b * 100.0) if n_b else 0.0, 2),
        "bootstrap_p_value": round(p_val, 4),
    }


def run_league(league_key: str, locked_meta: dict) -> dict:
    t0 = time.time()
    print(f"\n{'='*76}")
    print(f"  ABLATION SOLUTIONS A/B (LINEUPS & MISSING-XI) + D (TURNOVER BRAKE): {league_key.upper()}")
    print(f"{'='*76}")

    ds = build_no_prior_dataset(league_key, include_lineups=True)
    lg = ds["league"]
    meta = ds["meta"]
    X = ds["X"]
    y = ds["y"]

    dates = pd.to_datetime(meta["Date"])
    tr_mask = (dates < VAL_START).to_numpy()
    va_mask = ((dates >= VAL_START) & (dates < TEST_START)).to_numpy()
    trva_mask = tr_mask | va_mask
    te2526_mask = ((dates >= TEST_START) & (dates <= TEST_2526_END)).to_numpy()
    te_full_mask = (dates >= TEST_START).to_numpy()

    odds_all, bm_all = align_b365_odds(meta, Path(lg.raw_path))
    va_idx = np.where(va_mask)[0]
    te2526_idx = np.where(te2526_mask)[0]
    odds_va = [odds_all[i] for i in va_idx]
    bm_va = [bm_all[i] for i in va_idx]
    dates_va = dates.iloc[va_idx].to_numpy()
    odds_2526 = [odds_all[i] for i in te2526_idx]
    bm_2526 = [bm_all[i] for i in te2526_idx]
    dates_2526 = dates.iloc[te2526_idx].to_numpy()

    bm_va_i = [i for i, p in enumerate(bm_va) if p is not None]
    bm_2526_i = [i for i, p in enumerate(bm_2526) if p is not None]
    bm_va_m = metrics_dict(y[va_idx][bm_va_i], np.array([bm_va[i] for i in bm_va_i]))
    bm_2526_m = metrics_dict(y[te2526_idx][bm_2526_i], np.array([bm_2526[i] for i in bm_2526_i]))
    print(f"  Splits: TRAIN={tr_mask.sum()} | VAL={va_mask.sum()} | TEST_2526={te2526_mask.sum()} (B365={len(bm_2526_i)}) | TEST_FULL={te_full_mask.sum()}")
    print(f"  Bet365 REF -> VAL RPS={bm_va_m['rps']:.5f} Acc={bm_va_m['accuracy_pct']:.2f}% | TEST_2526 RPS={bm_2526_m['rps']:.5f} Acc={bm_2526_m['accuracy_pct']:.2f}%")

    # Locked G2 hyperparameters from previous benchmark (strictly zero tuning noise!)
    cb_raw = dict(locked_meta["cb_cfg"])
    cb_iter = int(cb_raw.pop("iterations"))
    cb_cfg = cb_raw
    base_cols = ds["G2"]
    all_ab_cols = [c for cols in ds["AB_GROUPS"].values() for c in cols]
    g3_cols = ds["G3_AB"]

    # ── MICRO ABLATION (CatBoost 3-seed with IDENTICAL locked hyperparams) ──
    MICRO_SEEDS = [42, 101, 202]
    print("\n  --- MICRO ABLATION: CatBoost (locked G2 hyperparams, 3-seed) ---")

    def eval_cb(cols: list[str]):
        pv, _, imp = fit_catboost_bag(X.loc[tr_mask, cols], y[tr_mask], X.loc[va_mask, cols], cb_cfg, cb_iter, seeds=MICRO_SEEDS)
        pt, _, imp_full = fit_catboost_bag(X.loc[trva_mask, cols], y[trva_mask], X.loc[te2526_mask, cols], cb_cfg, cb_iter, seeds=MICRO_SEEDS)
        return metrics_dict(y[va_mask], pv), metrics_dict(y[te2526_mask], pt), imp_full

    g2_va_m, g2_2526_m, _ = eval_cb(base_cols)
    print(f"    [BASE G2]             ({len(base_cols):2d}f) VAL RPS={g2_va_m['rps']:.5f} | TEST_2526 RPS={g2_2526_m['rps']:.5f} Acc={g2_2526_m['accuracy_pct']:.2f}% ECE={g2_2526_m['ece']:.5f}")

    all_va_m, all_2526_m, all_imp = eval_cb(g3_cols)
    print(f"    [G2 + ALL A/B]        ({len(g3_cols):2d}f) VAL RPS={all_va_m['rps']:.5f} ({all_va_m['rps']-g2_va_m['rps']:+.5f}) | TEST_2526 RPS={all_2526_m['rps']:.5f} ({all_2526_m['rps']-g2_2526_m['rps']:+.5f}) Acc={all_2526_m['accuracy_pct']:.2f}% ECE={all_2526_m['ece']:.5f}")

    add_one_in = {}
    val_selected_groups = []
    for gname, gcols in ds["AB_GROUPS"].items():
        m_v, m_t, _ = eval_cb(base_cols + gcols)
        dv = round(m_v["rps"] - g2_va_m["rps"], 5)
        dt = round(m_t["rps"] - g2_2526_m["rps"], 5)
        da = round(m_t["accuracy_pct"] - g2_2526_m["accuracy_pct"], 2)
        if dv < 0.0:
            val_selected_groups.append(gname)
        add_one_in[gname] = {
            "cols": gcols,
            "val": m_v, "test_2526": m_t,
            "delta_val_rps": dv, "delta_test_rps": dt, "delta_test_acc_pp": da,
        }
        print(f"    [+ {gname:18s}] VAL dRPS={dv:+.5f} | TEST_2526 RPS={m_t['rps']:.5f} dRPS={dt:+.5f} Acc={m_t['accuracy_pct']:.2f}% ({da:+.2f}pp) ECE={m_t['ece']:.5f}")

    print("\n  --- LEAVE-ONE-OUT from (G2 + ALL A/B) ---")
    leave_one_out = {}
    for gname, gcols in ds["AB_GROUPS"].items():
        rem = [c for c in g3_cols if c not in gcols]
        m_v, m_t, _ = eval_cb(rem)
        # Positive delta = removing this feature HURT RPS (so feature helped!)
        dv = round(m_v["rps"] - all_va_m["rps"], 5)
        dt = round(m_t["rps"] - all_2526_m["rps"], 5)
        leave_one_out[gname] = {
            "val_rps_without": m_v["rps"], "test_rps_without": m_t["rps"],
            "hurt_val_when_removed": dv, "hurt_test_when_removed": dt,
        }
        print(f"    [- {gname:18s}] VAL hurt={dv:+.5f} | TEST_2526 hurt={dt:+.5f}")

    # Feature importance ranking for A/B features inside G2 + ALL A/B
    imp_ranked = sorted(
        [(g3_cols[i], round(float(all_imp[i]), 4)) for i in range(len(g3_cols))],
        key=lambda x: x[1], reverse=True,
    )
    ab_imp = [
        {"feature": f, "rank": r + 1, "of": len(g3_cols), "importance": v}
        for r, (f, v) in enumerate(imp_ranked)
        if f in all_ab_cols
    ]
    print("\n  --- A/B FEATURE IMPORTANCE RANKS (inside G2 + ALL A/B) ---")
    for item in ab_imp:
        print(f"    #{item['rank']:2d}/{item['of']}  {item['feature']:28s} : {item['importance']:.4f}")

    # ── MACRO ENSEMBLE COMPARISON (NO Dirichlet, raw/temp only) ─────────────
    print("\n  --- MACRO 4-FAMILY ENSEMBLE (allow_dirichlet=False) ---")
    sel_cols = base_cols + [c for g in val_selected_groups for c in ds["AB_GROUPS"][g]]
    print(f"    VAL-selected A/B groups: {val_selected_groups} ({len(sel_cols)} total features)")

    macro = {}
    ens_objs = {}
    for label, cols in [
        ("base_G2", base_cols),
        ("G2_all_AB", g3_cols),
        ("G2_val_selected_AB", sel_cols),
    ]:
        ens = fit_eval_ensemble(
            X, y, cols, tr_mask, va_mask, te2526_mask,
            allow_dirichlet=False, locked_params=locked_meta,
        )
        m_v = metrics_dict(y[va_mask], ens["ens_va"])
        m_t = metrics_dict(y[te2526_mask], ens["ens_te"])
        ens_objs[label] = ens
        macro[label] = {
            "n_features": len(cols),
            "cal_mode": ens["cal_mode"],
            "weights": ens["weights"],
            "val": m_v,
            "test_2526": m_t,
        }
        print(f"    [{label:20s}] cal={ens['cal_mode']:18s} VAL RPS={m_v['rps']:.5f} Acc={m_v['accuracy_pct']:.2f}% | TEST_2526 RPS={m_t['rps']:.5f} Acc={m_t['accuracy_pct']:.2f}% ECE={m_t['ece']:.5f}")

    # ── SOLUTION D: PRE-MATCH KELLY TURNOVER BRAKE (on TEST_2526) ───────────
    print("\n  --- SOLUTION D: PRE-MATCH KELLY TURNOVER BRAKE (TEST_2526) ---")
    best_label = "G2_val_selected_AB" if val_selected_groups else "G2_all_AB"
    best_ens = ens_objs[best_label]
    kelly_cmp = {}
    for strat in ["s1_baker_mchale", "s3_soft_bl"]:
        params = tune_kelly_on_val(
            strat, best_ens["ens_va"], best_ens["sigma_va"],
            y[va_idx], odds_va, bm_va, dates_va,
        )
        no_brake = simulate_kelly_strategy(
            best_ens["ens_te"], best_ens["sigma_te"], y[te2526_idx],
            odds_2526, bm_2526, dates_2526, strategy=strat, params=params,
        )
        brake_halve = apply_turnover_brake_to_kelly(
            best_ens["ens_te"], best_ens["sigma_te"], y[te2526_idx],
            odds_2526, bm_2526, dates_2526, X.loc[te2526_mask],
            strategy=strat, params=params, min_miss_thresh=0.25, mv_ratio_thresh=0.85, brake_mode="halve",
        )
        brake_skip = apply_turnover_brake_to_kelly(
            best_ens["ens_te"], best_ens["sigma_te"], y[te2526_idx],
            odds_2526, bm_2526, dates_2526, X.loc[te2526_mask],
            strategy=strat, params=params, min_miss_thresh=0.25, mv_ratio_thresh=0.85, brake_mode="skip",
        )
        kelly_cmp[strat] = {
            "params": params,
            "model_used": best_label,
            "no_brake": no_brake,
            "brake_halve": brake_halve,
            "brake_skip": brake_skip,
        }
        print(f"    [{strat}] NO BRAKE    : {no_brake['n_bets']:3d}b WR={no_brake['win_rate_pct']:5.1f}% ROI={no_brake['roi_pct']:+6.2f}% Yld={no_brake['yield_pct']:+6.2f}% DD={no_brake['max_drawdown_pct']:5.2f}% Cap={no_brake['capped_count']:2d}")
        print(f"    [{strat}] BRAKE HALVE : {brake_halve['n_bets']:3d}b (braked={brake_halve['braked_count']:2d}) WR={brake_halve['win_rate_pct']:5.1f}% ROI={brake_halve['roi_pct']:+6.2f}% Yld={brake_halve['yield_pct']:+6.2f}% DD={brake_halve['max_drawdown_pct']:5.2f}%")
        print(f"    [{strat}] BRAKE SKIP  : {brake_skip['n_bets']:3d}b (braked={brake_skip['braked_count']:2d}) WR={brake_skip['win_rate_pct']:5.1f}% ROI={brake_skip['roi_pct']:+6.2f}% Yld={brake_skip['yield_pct']:+6.2f}% DD={brake_skip['max_drawdown_pct']:5.2f}%")

    elapsed = round(time.time() - t0, 1)
    print(f"  Completed {league_key.upper()} in {elapsed}s")

    return {
        "league": league_key,
        "elapsed_s": elapsed,
        "bet365_ref": {"val": bm_va_m, "test_2526": bm_2526_m},
        "micro_base_G2": {"val": g2_va_m, "test_2526": g2_2526_m},
        "micro_all_AB": {"val": all_va_m, "test_2526": all_2526_m},
        "add_one_in": add_one_in,
        "leave_one_out": leave_one_out,
        "ab_feature_importances": ab_imp,
        "val_selected_groups": val_selected_groups,
        "macro_ensemble": macro,
        "kelly_turnover_brake_test_2526": kelly_cmp,
    }


def main():
    prev = json.loads((ROOT / "models" / "benchmark_no_prior_results.json").read_text(encoding="utf-8"))
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "leagues": {}}
    for lg_key in ["seriea", "eredivisie"]:
        locked = prev["leagues"][lg_key]["ensemble_meta"]
        out["leagues"][lg_key] = run_league(lg_key, locked)

    out_path = ROOT / "models" / "benchmark_lineups_ablation.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full A/B/D ablation report to {out_path}")


if __name__ == "__main__":
    main()

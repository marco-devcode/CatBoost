#!/usr/bin/env python3
"""Head-to-Head Benchmark: Pure XGBoost Goal-Prediction Models from scratch.

Evaluates on BOTH Serie A and Eredivisie (TEST_2526 = 2025-08-01..2026-07-06)
and compares against:
  - CatBoost GoalA_Poisson_Blend (from models/benchmark_goals_opsp.json)
  - 1X2_Ensemble_4Fam            (from models/benchmark_goals_opsp.json)
  - Bet365 Reference             (aligned strictly by date/home/away key)

Saves report to models/benchmark_xgb_goals.json.
Does NOT modify any production file or model.

Usage:
  py -u scripts/benchmark_xgb_goals.py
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
from no_prior_engine import _norm_key_team  # noqa: E402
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


def run_league(league_key: str, prev_ref: dict) -> dict:
    t0 = time.time()
    print(f"\n{'='*78}")
    print(f"  PURE XGBOOST GOAL MODELS (FROM SCRATCH): {league_key.upper()}")
    print(f"{'='*78}")

    ds = build_goals_feature_frames(league_key)
    meta = ds["meta"]
    dates = pd.to_datetime(meta["Date"])
    tr_mask = (dates < VAL_START).to_numpy()
    va_mask = ((dates >= VAL_START) & (dates < TEST_START)).to_numpy()
    te_mask = ((dates >= TEST_START) & (dates <= TEST_2526_END)).to_numpy()
    print(f"  Features={len(ds['features'])} | TRAIN={tr_mask.sum()} (2x={tr_mask.sum()*2}) | VAL={va_mask.sum()} | TEST_2526={te_mask.sum()}")

    out = run_pure_xgb_goals(ds, tr_mask, va_mask, te_mask)

    # Print model table
    b365 = prev_ref["bet365_ref_test_2526"]
    cb_goal = prev_ref["goal_models"]["GoalA_Poisson_Blend"]["test_2526"]
    ens_1x2 = prev_ref["ens_1x2"]["test_2526"]
    print(f"\n  --- RESULTS ON TEST_2526 (Bet365 RPS={b365['rps']:.5f} / repo={b365['rps']*2/3:.5f}, Acc={b365['accuracy_pct']:.2f}%) ---")
    print(f"    [REF CatBoost GoalBlend] RPS={cb_goal['rps']:.5f} Acc={cb_goal['accuracy_pct']:.2f}% ECE={cb_goal['ece']:.5f} MAE={cb_goal['mae_total_goals']:.3f} O2.5={cb_goal['over25_acc_pct']:.1f}% BTTS={cb_goal['btts_acc_pct']:.1f}%")
    print(f"    [REF 1X2_Ensemble_4Fam ] RPS={ens_1x2['rps']:.5f} Acc={ens_1x2['accuracy_pct']:.2f}% ECE={ens_1x2['ece']:.5f}")

    for mname, mobj in out["models"].items():
        if mname == "XGB_4_Pure_Blend":
            mv, mt = mobj["val"], mobj["test"]
            print(
                f"    [{mname:25s}] ({mobj['selected_matrix']:10s}) "
                f"VAL={mv['rps']:.5f} | TEST={mt['rps']:.5f} (repo={mt['rps_repo_scale']:.5f}) "
                f"Acc={mt['accuracy_pct']:.2f}% DrawRec={mt['draw_recall_pct']:4.1f}% ECE={mt['ece']:.5f} "
                f"MAE={mt['mae_total_goals']:.3f} O2.5={mt['over25_acc_pct']:.1f}% BTTS={mt['btts_acc_pct']:.1f}% "
                f"(a={mt['alpha']:.3f}, rho={mt['rho']:+.3f}, T={mt['temp']:.3f})"
            )
            print(f"      weights: {mobj['weights']}")
        else:
            sel = mobj["selected_matrix"]
            mt_p = mobj["poisson_dc"]["test"]
            mt_n = mobj["negbin_dc"]["test"]
            print(f"    [{mname:25s}] Poisson: VAL={mobj['poisson_dc']['val']['rps']:.5f} TEST={mt_p['rps']:.5f} Acc={mt_p['accuracy_pct']:.2f}% ECE={mt_p['ece']:.5f} MAE={mt_p['mae_total_goals']:.3f} O2.5={mt_p['over25_acc_pct']:.1f}% BTTS={mt_p['btts_acc_pct']:.1f}% (rho={mt_p['rho']:+.3f})")
            print(f"    {'':27s} NegBin : VAL={mobj['negbin_dc']['val']['rps']:.5f} TEST={mt_n['rps']:.5f} Acc={mt_n['accuracy_pct']:.2f}% ECE={mt_n['ece']:.5f} (a={mt_n['alpha']:.3f}, rho={mt_n['rho']:+.3f})  [sel={sel}]")

    print("\n  --- TOP-15 XGBOOST GAIN FEATURES ---")
    for fname, pct in out["top15_features_gain_pct"]:
        print(f"    {fname:28s}: {pct:5.2f}%")

    # Kelly v2 on XGB_4_Pure_Blend
    odds_all, bm_all = align_b365_odds(meta, Path(ds["league"].raw_path))
    va_idx = np.where(va_mask)[0]
    te_idx = np.where(te_mask)[0]
    odds_va, bm_va, dates_va = [odds_all[i] for i in va_idx], [bm_all[i] for i in va_idx], dates.iloc[va_idx].to_numpy()
    odds_te, bm_te, dates_te = [odds_all[i] for i in te_idx], [bm_all[i] for i in te_idx], dates.iloc[te_idx].to_numpy()

    print("\n  --- KELLY v2 (XGB_4_Pure_Blend on TEST_2526) ---")
    kelly_out = {}
    for strat in ["s1_baker_mchale", "s3_soft_bl"]:
        params = tune_kelly_on_val(
            strat, out["blend_p_va"], out["blend_sig_va"],
            ds["y_1x2"][va_idx], odds_va, bm_va, dates_va,
        )
        res_te = simulate_kelly_strategy(
            out["blend_p_te"], out["blend_sig_te"],
            ds["y_1x2"][te_idx], odds_te, bm_te, dates_te,
            strategy=strat, params=params,
        )
        kelly_out[strat] = res_te
        print(
            f"    [XGB_4_Pure_Blend | {strat:15s}] "
            f"{res_te['n_bets']:3d}b WR={res_te['win_rate_pct']:5.1f}% "
            f"ROI={res_te['roi_pct']:+6.2f}% Yld={res_te['yield_pct']:+6.2f}% "
            f"DD={res_te['max_drawdown_pct']:5.2f}% Cap={res_te['capped_count']:2d}({res_te['capped_pct']:4.1f}%)"
        )

    elapsed = round(time.time() - t0, 1)
    print(f"  Completed {league_key.upper()} in {elapsed}s")

    return {
        "league": league_key,
        "elapsed_s": elapsed,
        "n_features": len(ds["features"]),
        "refs": {"bet365_test_2526": b365, "catboost_goal_blend": cb_goal, "ens_1x2": ens_1x2},
        "models": out["models"],
        "top15_features_gain_pct": out["top15_features_gain_pct"],
        "kelly_test_2526": kelly_out,
    }


def main():
    prev = json.loads((ROOT / "models" / "benchmark_goals_opsp.json").read_text(encoding="utf-8"))
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "leagues": {}}
    for lg_key in ["seriea", "eredivisie"]:
        out["leagues"][lg_key] = run_league(lg_key, prev["leagues"][lg_key])

    out_path = ROOT / "models" / "benchmark_xgb_goals.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved XGBoost goals report to {out_path}")


if __name__ == "__main__":
    main()

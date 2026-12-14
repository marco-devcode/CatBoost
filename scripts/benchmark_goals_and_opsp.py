#!/usr/bin/env python3
"""Part 1: Open-Play vs Set-Piece Ablation on best 1X2 model.
Part 2: Poisson Goal-Number Models (A/B/C) standalone & Super-Ensemble with 1X2 + Kelly v2.

Saves full report to models/benchmark_goals_opsp.json.
Does NOT touch any production file or model.

Usage:
  py -u scripts/benchmark_goals_and_opsp.py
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
from goals_model import fit_eval_goal_models  # noqa: E402
from implied import DE_VIG_METHODS  # noqa: E402
from kelly_v2 import simulate_kelly_strategy, tune_kelly_on_val  # noqa: E402
from no_prior_engine import (  # noqa: E402
    GOAL_TARGET_COLS,
    _norm_key_team,
    build_no_prior_dataset,
)
from no_prior_models import (  # noqa: E402
    compute_epistemic_sigma,
    ece_score,
    fit_catboost_bag,
    fit_eval_ensemble,
    log_loss_score,
    optimize_ensemble_weights,
    rps_score,
)

VAL_START = pd.Timestamp("2023-08-01")
TEST_START = pd.Timestamp("2025-08-01")
TEST_2526_END = pd.Timestamp("2026-07-06")
MICRO_SEEDS = [42, 101, 202]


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


def metrics_1x2(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = np.argmax(probs, axis=1)
    d_mask = (y_true == 1)
    d_rec = float((preds[d_mask] == 1).mean() * 100.0) if d_mask.any() else 0.0
    return {
        "n": int(len(y_true)),
        "rps": round(rps_score(y_true, probs), 5),
        "log_loss": round(log_loss_score(y_true, probs), 5),
        "accuracy_pct": round(float((preds == y_true).mean() * 100.0), 2),
        "ece": round(ece_score(y_true, probs), 5),
        "draw_recall_pct": round(d_rec, 2),
    }


def run_league(league_key: str, locked_meta: dict) -> dict:
    t0 = time.time()
    print(f"\n{'='*78}")
    print(f"  OPEN-PLAY / SET-PIECE ABLATION + POISSON GOAL MODELS: {league_key.upper()}")
    print(f"{'='*78}")

    ds = build_no_prior_dataset(league_key, include_lineups=True, include_op_sp=True)
    lg = ds["league"]
    meta = ds["meta"]
    X = ds["X"]
    y = ds["y"]
    hg = meta["FTHG"].to_numpy(dtype=float)
    ag = meta["FTAG"].to_numpy(dtype=float)
    gt = ds["goal_targets"]

    # Strict target-leakage & Solution C verification
    for c in GOAL_TARGET_COLS:
        assert c not in X.columns, f"TARGET LEAKAGE: {c}"
    for c in ("days_to_next_europe", "league_stakes", "match_stakes"):
        assert c not in X.columns, f"SOLUTION C FORBIDDEN: {c}"

    dates = pd.to_datetime(meta["Date"])
    tr_mask = (dates < VAL_START).to_numpy()
    va_mask = ((dates >= VAL_START) & (dates < TEST_START)).to_numpy()
    trva_mask = tr_mask | va_mask
    te_mask = ((dates >= TEST_START) & (dates <= TEST_2526_END)).to_numpy()

    odds_all, bm_all = align_b365_odds(meta, Path(lg.raw_path))
    va_idx = np.where(va_mask)[0]
    te_idx = np.where(te_mask)[0]
    odds_va, bm_va, dates_va = [odds_all[i] for i in va_idx], [bm_all[i] for i in va_idx], dates.iloc[va_idx].to_numpy()
    odds_te, bm_te, dates_te = [odds_all[i] for i in te_idx], [bm_all[i] for i in te_idx], dates.iloc[te_idx].to_numpy()

    bm_te_i = [i for i, p in enumerate(bm_te) if p is not None]
    bm_te_m = metrics_1x2(y[te_idx][bm_te_i], np.array([bm_te[i] for i in bm_te_i]))
    print(f"  Bet365 REF TEST_2526 -> RPS={bm_te_m['rps']:.5f} Acc={bm_te_m['accuracy_pct']:.2f}% DrawRec={bm_te_m['draw_recall_pct']:.2f}%")

    # Base best feature set from previous A/B ablation
    if league_key == "seriea":
        base_cols = ds["G2"] + ds["AB_GROUPS"]["ab3_missing_mv"]
        base_label = "G2+ab3_missing_mv"
    else:
        base_cols = ds["G3_AB"]
        base_label = "G2+all_AB"

    cb_raw = dict(locked_meta["cb_cfg"])
    cb_iter = int(cb_raw.pop("iterations"))
    cb_cfg = cb_raw

    # ── PART 1: Open-Play vs Set-Piece Ablation on Best 1X2 Model ───────────
    print(f"\n  --- PART 1: OPEN-PLAY / SET-PIECE ABLATION (Base: {base_label}, {len(base_cols)}f) ---")

    def eval_cb(cols: list[str]):
        pv, _, _ = fit_catboost_bag(X.loc[tr_mask, cols], y[tr_mask], X.loc[va_mask, cols], cb_cfg, cb_iter, seeds=MICRO_SEEDS)
        pt, _, imp = fit_catboost_bag(X.loc[trva_mask, cols], y[trva_mask], X.loc[te_mask, cols], cb_cfg, cb_iter, seeds=MICRO_SEEDS)
        return metrics_1x2(y[va_mask], pv), metrics_1x2(y[te_mask], pt), imp

    b_va, b_te, _ = eval_cb(base_cols)
    print(f"    [BASE {base_label:17s}] VAL RPS={b_va['rps']:.5f} | TEST_2526 RPS={b_te['rps']:.5f} Acc={b_te['accuracy_pct']:.2f}% ECE={b_te['ece']:.5f} DrawRec={b_te['draw_recall_pct']:.2f}%")

    op_ablation = {"base": {"label": base_label, "n_features": len(base_cols), "val": b_va, "test_2526": b_te}}
    all_op_cols = [c for cols in ds["OP_SP_GROUPS"].values() for c in cols]
    val_selected_op = []
    for gname, gcols in ds["OP_SP_GROUPS"].items():
        mv, mt, _ = eval_cb(base_cols + gcols)
        dv = round(mv["rps"] - b_va["rps"], 5)
        dt = round(mt["rps"] - b_te["rps"], 5)
        if dv < 0.0:
            val_selected_op.append(gname)
        op_ablation[gname] = {
            "cols": gcols, "val": mv, "test_2526": mt,
            "delta_val_rps": dv, "delta_test_rps": dt,
        }
        print(f"    [+ {gname:14s}] ({len(gcols):2d}f) VAL dRPS={dv:+.5f} | TEST_2526 RPS={mt['rps']:.5f} dRPS={dt:+.5f} Acc={mt['accuracy_pct']:.2f}% ECE={mt['ece']:.5f}")

    all_op_va, all_op_te, all_op_imp = eval_cb(base_cols + all_op_cols)
    op_ablation["all_op_sp"] = {
        "n_features": len(base_cols) + len(all_op_cols),
        "val": all_op_va, "test_2526": all_op_te,
        "delta_val_rps": round(all_op_va["rps"] - b_va["rps"], 5),
        "delta_test_rps": round(all_op_te["rps"] - b_te["rps"], 5),
    }
    print(f"    [+ ALL OP/SP     ] ({len(all_op_cols):2d}f) VAL dRPS={all_op_va['rps']-b_va['rps']:+.5f} | TEST_2526 RPS={all_op_te['rps']:.5f} dRPS={all_op_te['rps']-b_te['rps']:+.5f} Acc={all_op_te['accuracy_pct']:.2f}% ECE={all_op_te['ece']:.5f}")

    # Feature importance ranks of OP/SP features
    cols_all_op = base_cols + all_op_cols
    ranked = sorted([(cols_all_op[i], round(float(all_op_imp[i]), 4)) for i in range(len(cols_all_op))], key=lambda x: x[1], reverse=True)
    op_imp = [
        {"feature": f, "rank": r + 1, "of": len(cols_all_op), "importance": v}
        for r, (f, v) in enumerate(ranked) if f in all_op_cols
    ]
    print("  --- OP/SP FEATURE IMPORTANCE RANKS ---")
    for item in op_imp[:10]:
        print(f"    #{item['rank']:2d}/{item['of']}  {item['feature']:24s} : {item['importance']:.4f}")

    # Choose feature set for Part 2: base + VAL-selected OP/SP (strictly zero test peeking)
    best_feat_cols = base_cols + [c for g in val_selected_op for c in ds["OP_SP_GROUPS"][g]]
    print(f"\n  Feature set locked for Part 2 (VAL-selected OP/SP={val_selected_op}): {len(best_feat_cols)} features")

    # ── PART 2: Goal-Number Prediction Models + Super-Ensemble with 1X2 ─────
    print("\n  --- PART 2: POISSON GOAL-NUMBER MODELS (STANDALONE) ---")
    gm_res = fit_eval_goal_models(X, y, hg, ag, gt, best_feat_cols, tr_mask, va_mask, te_mask)
    gm_summary = {}
    for gname, obj in gm_res.items():
        mv, mt = obj["val"], obj["test_2526"]
        gm_summary[gname] = {"val": mv, "test_2526": mt}
        print(
            f"    [{gname:24s}] "
            f"VAL RPS={mv['rps']:.5f} | "
            f"TEST_2526 RPS={mt['rps']:.5f} Acc={mt['accuracy_pct']:.2f}% DrawRec={mt['draw_recall_pct']:4.1f}% "
            f"ECE={mt['ece']:.5f} | MAE={mt['mae_total_goals']:.3f} O2.5={mt['over25_acc_pct']:.1f}% BTTS={mt['btts_acc_pct']:.1f}% "
            f"(rho={mt['rho']:+.3f}, T={mt['temp']:.3f})"
        )

    # Current 4-family 1X2 ensemble (raw/temp, NO Dirichlet)
    ens_1x2 = fit_eval_ensemble(
        X, y, best_feat_cols, tr_mask, va_mask, te_mask,
        allow_dirichlet=False, locked_params=locked_meta,
    )
    m1_va = metrics_1x2(y[va_mask], ens_1x2["ens_va"])
    m1_te = metrics_1x2(y[te_mask], ens_1x2["ens_te"])
    print(f"\n    [1X2_Ensemble_4Fam       ] VAL RPS={m1_va['rps']:.5f} | TEST_2526 RPS={m1_te['rps']:.5f} Acc={m1_te['accuracy_pct']:.2f}% DrawRec={m1_te['draw_recall_pct']:4.1f}% ECE={m1_te['ece']:.5f}")

    # Super-Ensemble: optimize convex weights strictly on VAL combining 1X2 + 4 Goal Models
    sup_names = ["1X2_Ensemble"] + list(gm_res.keys())
    sup_va_list = [ens_1x2["ens_va"]] + [gm_res[k]["p_va"] for k in gm_res]
    sup_te_list = [ens_1x2["ens_te"]] + [gm_res[k]["p_te"] for k in gm_res]
    sup_w = optimize_ensemble_weights(y[va_mask], sup_va_list, l2_div=0.0005)
    sup_p_va = np.tensordot(sup_w, np.stack(sup_va_list, axis=0), axes=(0, 0))
    sup_p_te = np.tensordot(sup_w, np.stack(sup_te_list, axis=0), axes=(0, 0))
    sup_sig_va = compute_epistemic_sigma(sup_va_list, sup_w, cb_seed_stack=None)
    sup_sig_te = compute_epistemic_sigma(sup_te_list, sup_w, cb_seed_stack=None)

    ms_va = metrics_1x2(y[va_mask], sup_p_va)
    ms_te = metrics_1x2(y[te_mask], sup_p_te)
    w_dict = {sup_names[i]: round(float(sup_w[i]), 4) for i in range(len(sup_names))}
    print(f"    [SUPER_ENS (1X2+Goals)   ] VAL RPS={ms_va['rps']:.5f} | TEST_2526 RPS={ms_te['rps']:.5f} Acc={ms_te['accuracy_pct']:.2f}% DrawRec={ms_te['draw_recall_pct']:4.1f}% ECE={ms_te['ece']:.5f}")
    print(f"      Super-Ensemble weights: {w_dict}")

    # Best standalone goal model (by VAL RPS)
    best_gm_name = min(gm_res, key=lambda k: gm_res[k]["val"]["rps"])
    best_gm = gm_res[best_gm_name]
    gm_sig_va = np.full_like(best_gm["p_va"], 0.025)
    gm_sig_te = np.full_like(best_gm["p_te"], 0.025)

    # ── Kelly v2 Comparison on TEST_2526 ────────────────────────────────────
    print("\n  --- KELLY v2 COMPARISON (TEST_2526) ---")
    kelly_out = {}
    for m_lbl, p_va, s_va, p_te, s_te in [
        ("1X2_Ensemble", ens_1x2["ens_va"], ens_1x2["sigma_va"], ens_1x2["ens_te"], ens_1x2["sigma_te"]),
        (best_gm_name, best_gm["p_va"], gm_sig_va, best_gm["p_te"], gm_sig_te),
        ("SUPER_ENS", sup_p_va, sup_sig_va, sup_p_te, sup_sig_te),
    ]:
        kelly_out[m_lbl] = {}
        for strat in ["s1_baker_mchale", "s3_soft_bl"]:
            params = tune_kelly_on_val(strat, p_va, s_va, y[va_idx], odds_va, bm_va, dates_va)
            res_te = simulate_kelly_strategy(p_te, s_te, y[te_idx], odds_te, bm_te, dates_te, strategy=strat, params=params)
            kelly_out[m_lbl][strat] = res_te
            print(
                f"    [{m_lbl:22s} | {strat:15s}] "
                f"{res_te['n_bets']:3d}b WR={res_te['win_rate_pct']:5.1f}% "
                f"ROI={res_te['roi_pct']:+6.2f}% Yld={res_te['yield_pct']:+6.2f}% "
                f"DD={res_te['max_drawdown_pct']:5.2f}% Cap={res_te['capped_count']:2d}({res_te['capped_pct']:4.1f}%)"
            )

    elapsed = round(time.time() - t0, 1)
    print(f"  Completed {league_key.upper()} in {elapsed}s")

    return {
        "league": league_key,
        "elapsed_s": elapsed,
        "bet365_ref_test_2526": bm_te_m,
        "op_sp_ablation": op_ablation,
        "op_sp_importances": op_imp,
        "val_selected_op_sp": val_selected_op,
        "goal_models": gm_summary,
        "best_goal_model_by_val": best_gm_name,
        "ens_1x2": {"val": m1_va, "test_2526": m1_te},
        "super_ensemble": {"weights": w_dict, "val": ms_va, "test_2526": ms_te},
        "kelly_test_2526": kelly_out,
    }


def main():
    prev = json.loads((ROOT / "models" / "benchmark_no_prior_results.json").read_text(encoding="utf-8"))
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "leagues": {}}
    for lg_key in ["seriea", "eredivisie"]:
        locked = prev["leagues"][lg_key]["ensemble_meta"]
        out["leagues"][lg_key] = run_league(lg_key, locked)

    out_path = ROOT / "models" / "benchmark_goals_opsp.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full Open-Play/Set-Piece + Goal-Models report to {out_path}")


if __name__ == "__main__":
    main()

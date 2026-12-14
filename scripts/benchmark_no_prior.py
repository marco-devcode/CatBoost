#!/usr/bin/env python3
"""Complete Zero-Leakage Ablation Benchmark: Pure No-Prior Models & Kelly v2.

Runs on BOTH Serie A and Eredivisie without touching any production files/models.
Saves detailed report to models/benchmark_no_prior_results.json.

Usage:
  py scripts/benchmark_no_prior.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluate_market import load_odds_by_key  # noqa: E402
from implied import DE_VIG_METHODS  # noqa: E402
from kelly_v2 import simulate_kelly_strategy, tune_kelly_on_val  # noqa: E402
from leagues import get_league  # noqa: E402
from no_prior_engine import _norm_key_team, build_no_prior_dataset  # noqa: E402
from no_prior_models import (  # noqa: E402
    ece_score,
    fit_catboost_bag,
    fit_eval_ensemble,
    log_loss_score,
    rps_score,
    tune_catboost_single,
)

VAL_START = pd.Timestamp("2023-08-01")
TEST_START = pd.Timestamp("2025-08-01")
LIVE_START = pd.Timestamp("2026-08-01")


def align_b365_odds(meta_df: pd.DataFrame, raw_path: Path):
    """Align B365 opening odds strictly by (date, home, away) key."""
    odds_by_key = load_odds_by_key(raw_path)
    # Build normalized fallback lookup in case team name formatting differs slightly
    norm_lookup = {}
    for (d_str, h, a), val in odds_by_key.items():
        norm_lookup[(str(d_str)[:10], _norm_key_team(h), _norm_key_team(a))] = val

    odds_rows = []
    bm_probs = []
    for row in meta_df.itertuples(index=False):
        d_str = pd.Timestamp(row.Date).strftime("%Y-%m-%d")
        k1 = (d_str, str(row.HomeTeam), str(row.AwayTeam))
        entry = odds_by_key.get(k1)
        if entry is None:
            k2 = (d_str, _norm_key_team(row.HomeTeam), _norm_key_team(row.AwayTeam))
            entry = norm_lookup.get(k2)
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


def eval_current_pure_baseline(lg, test_meta: pd.DataFrame, y_test_new: np.ndarray) -> dict:
    """Evaluate existing production pure model (catboost_*_v1_pure.cbm) on exact same test split."""
    pure_path = ROOT / "models" / f"{lg.model_name}_pure.cbm"
    X_test_prod = pd.read_csv(lg.split_path("X_test_v2"))
    y_test_prod = pd.read_csv(lg.split_path("y_test_v2")).squeeze().to_numpy(dtype=int)
    m_pure = CatBoostClassifier()
    m_pure.load_model(str(pure_path))
    p_cols = list(m_pure.feature_names_)
    probs = m_pure.predict_proba(X_test_prod[p_cols])
    return {
        "metrics": metrics_dict(y_test_prod, probs),
        "probs": probs,
        "y": y_test_prod,
    }


def run_league(league_key: str) -> dict:
    t0 = time.time()
    print(f"\n{'='*72}")
    print(f"  BENCHMARK PURE NO-PRIOR: {league_key.upper()}")
    print(f"{'='*72}")

    ds = build_no_prior_dataset(league_key)
    lg = ds["league"]
    meta = ds["meta"]
    X = ds["X"]
    y = ds["y"]

    dates = pd.to_datetime(meta["Date"])
    tr_mask = (dates < VAL_START).to_numpy()
    va_mask = ((dates >= VAL_START) & (dates < TEST_START)).to_numpy()
    te_mask = (dates >= TEST_START).to_numpy()
    trva_mask = tr_mask | va_mask

    # Align Bet365 odds for ALL rows strictly by key
    odds_all, bm_all = align_b365_odds(meta, Path(lg.raw_path))
    va_idx = np.where(va_mask)[0]
    te_idx = np.where(te_mask)[0]
    odds_va = [odds_all[i] for i in va_idx]
    bm_va = [bm_all[i] for i in va_idx]
    odds_te = [odds_all[i] for i in te_idx]
    bm_te = [bm_all[i] for i in te_idx]
    dates_va = dates.iloc[va_idx].to_numpy()
    dates_te = dates.iloc[te_idx].to_numpy()

    # Live 26/27 subset inside Test
    live_rel = np.where(pd.to_datetime(dates_te) >= LIVE_START)[0]
    odds_live = [odds_te[i] for i in live_rel]
    bm_live = [bm_te[i] for i in live_rel]
    dates_live = dates_te[live_rel]

    # Bet365 reference metrics on Val & Test (exact rows with valid B365 odds)
    bm_va_valid_i = [i for i, p in enumerate(bm_va) if p is not None]
    bm_te_valid_i = [i for i, p in enumerate(bm_te) if p is not None]
    bm_va_metrics = metrics_dict(y[va_idx][bm_va_valid_i], np.array([bm_va[i] for i in bm_va_valid_i]))
    bm_te_metrics = metrics_dict(y[te_idx][bm_te_valid_i], np.array([bm_te[i] for i in bm_te_valid_i]))

    # Sanity checks
    mv_cov_va = float(X.loc[va_mask, "log_mv_ratio"].notna().mean() * 100.0)
    mv_cov_te = float(X.loc[te_mask, "log_mv_ratio"].notna().mean() * 100.0)
    fat_cov_va = float(X.loc[va_mask, "all_comp_rest_diff"].notna().mean() * 100.0)
    fat_cov_te = float(X.loc[te_mask, "all_comp_rest_diff"].notna().mean() * 100.0)
    us_cov_te = float(X.loc[te_mask, "us_npxgd_diff_15"].notna().mean() * 100.0) if "us_npxgd_diff_15" in X.columns else 0.0
    # Verify Transfermarkt squad MV varies over time for top club
    top_club = meta.loc[tr_mask, "HomeTeam"].value_counts().index[0]
    club_mv_uniq = int(X.loc[tr_mask & (meta["HomeTeam"] == top_club).to_numpy(), "log_mv_ratio"].nunique())
    assert club_mv_uniq > 20, f"TM MV static check failed for {top_club}: {club_mv_uniq}"

    print(f"  Splits: TRAIN={tr_mask.sum()} | VAL={va_mask.sum()} | TEST={te_mask.sum()} (B365={len(bm_te_valid_i)}) | LIVE={len(live_rel)}")
    print(f"  External coverage: MV val={mv_cov_va:.1f}% test={mv_cov_te:.1f}% | Fatigue val={fat_cov_va:.1f}% test={fat_cov_te:.1f}% | Understat test={us_cov_te:.1f}%")
    print(f"  Bet365 REF -> VAL RPS={bm_va_metrics['rps']:.5f} Acc={bm_va_metrics['accuracy_pct']:.2f}% | TEST RPS={bm_te_metrics['rps']:.5f} Acc={bm_te_metrics['accuracy_pct']:.2f}%")

    # Step 0: Existing production pure baseline
    base_pure = eval_current_pure_baseline(lg, meta.loc[te_mask], y[te_mask])
    print(f"  [0] Baseline Pure Attuale -> TEST RPS={base_pure['metrics']['rps']:.5f} Acc={base_pure['metrics']['accuracy_pct']:.2f}% ECE={base_pure['metrics']['ece']:.5f}")

    # Align prod pure test rows strictly by _test_keys (NOT positional clean_df slice!)
    from evaluate_market import _test_keys
    prod_keys = _test_keys(lg, "2025-08-01")[:len(base_pure["y"])]
    odds_by_k = load_odds_by_key(Path(lg.raw_path))
    p_odds, p_bm, p_dates = [], [], []
    for k in prod_keys:
        o = odds_by_k.get(k, {}).get("b365_open")
        if o and all(v is not None and float(v) > 1.0 for v in o):
            tup = (float(o[0]), float(o[1]), float(o[2]))
            p_odds.append(tup)
            p_bm.append(DE_VIG_METHODS["additive"](tup))
        else:
            p_odds.append(None)
            p_bm.append(None)
        p_dates.append(k[0])
    base_kelly_te = simulate_kelly_strategy(
        base_pure["probs"], None, base_pure["y"],
        p_odds, p_bm, p_dates,
        strategy="s0_legacy",
    )

    # Steps 1, 2, 3: Ablation ladder with CatBoost 5-seed bag on G0, G1, G2
    ablation = {
        "0_baseline_pure_attuale": {
            "val": None,
            "test": base_pure["metrics"],
            "n_features": 29,
        }
    }
    for label, cols in [
        ("1_G0_causal_dc_opi_elo", ds["G0"]),
        ("2_G1_rich_non_odds_stats", ds["G1"]),
        ("3_G2_external_tm_us", ds["G2"]),
    ]:
        cfg, best_it, _ = tune_catboost_single(X.loc[tr_mask, cols], y[tr_mask], X.loc[va_mask, cols], y[va_mask])
        p_va, _, _ = fit_catboost_bag(X.loc[tr_mask, cols], y[tr_mask], X.loc[va_mask, cols], cfg, best_it)
        p_te, _, _ = fit_catboost_bag(X.loc[trva_mask, cols], y[trva_mask], X.loc[te_mask, cols], cfg, best_it)
        m_va = metrics_dict(y[va_mask], p_va)
        m_te = metrics_dict(y[te_mask], p_te)
        ablation[label] = {"val": m_va, "test": m_te, "n_features": len(cols), "cb_cfg": {**cfg, "iterations": best_it}}
        print(f"  [{label}] ({len(cols):2d} feat) -> VAL RPS={m_va['rps']:.5f} Acc={m_va['accuracy_pct']:.2f}% | TEST RPS={m_te['rps']:.5f} Acc={m_te['accuracy_pct']:.2f}% ECE={m_te['ece']:.5f}")

    # Step 4: Full 4-Family Ensemble + RPS-Optimal Weights + Calibration
    ens = fit_eval_ensemble(X, y, ds["G2"], tr_mask, va_mask, te_mask)
    m_ens_va = metrics_dict(y[va_mask], ens["ens_va"])
    m_ens_te = metrics_dict(y[te_mask], ens["ens_te"])
    m_ens_va_raw = metrics_dict(y[va_mask], ens["ens_va_raw"])
    m_ens_te_raw = metrics_dict(y[te_mask], ens["ens_te_raw"])

    ablation["4_G2_ensemble_calibrated"] = {
        "val": m_ens_va,
        "test": m_ens_te,
        "val_raw": m_ens_va_raw,
        "test_raw": m_ens_te_raw,
        "cal_mode": ens["cal_mode"],
        "weights": ens["weights"],
        "n_features": len(ds["G2"]),
    }
    print(f"  [4_G2_ensemble_calibrated] cal={ens['cal_mode']} weights={ens['weights']}")
    print(f"      VAL  RPS={m_ens_va['rps']:.5f} Acc={m_ens_va['accuracy_pct']:.2f}% ECE={m_ens_va['ece']:.5f} (raw ECE={m_ens_va_raw['ece']:.5f})")
    print(f"      TEST RPS={m_ens_te['rps']:.5f} Acc={m_ens_te['accuracy_pct']:.2f}% ECE={m_ens_te['ece']:.5f} (raw ECE={m_ens_te_raw['ece']:.5f})")

    # Individual model breakdown
    indiv = {}
    for mname in ens["names"]:
        indiv[mname] = {
            "val": metrics_dict(y[va_mask], ens["val_models"][mname]),
            "test": metrics_dict(y[te_mask], ens["test_models"][mname]),
        }
        print(f"      model {mname:22s}: VAL RPS={indiv[mname]['val']['rps']:.5f} | TEST RPS={indiv[mname]['test']['rps']:.5f} Acc={indiv[mname]['test']['accuracy_pct']:.2f}%")

    # Step 4 Kelly v2 Comparison (tune strictly on Val, evaluate on Val, Test, and Live 26/27)
    print(f"\n  --- KELLY SIMULATION COMPARISON ({league_key.upper()}) ---")
    print(f"    [Baseline Pure + s0_legacy] TEST: {base_kelly_te['n_bets']} bet | WR={base_kelly_te['win_rate_pct']:.2f}% | ROI={base_kelly_te['roi_pct']:+.2f}% | Yield={base_kelly_te['yield_pct']:+.2f}% | DD={base_kelly_te['max_drawdown_pct']:.2f}% | Capped={base_kelly_te['capped_count']} ({base_kelly_te['capped_pct']:.1f}%)")

    kelly_results = {"baseline_pure_s0_legacy_test": base_kelly_te}
    for strat in ["s0_legacy", "s1_baker_mchale", "s2_cred_band", "s3_soft_bl"]:
        best_params = tune_kelly_on_val(
            strat, ens["ens_va"], ens["sigma_va"], y[va_idx], odds_va, bm_va, dates_va
        )
        res_va = simulate_kelly_strategy(
            ens["ens_va"], ens["sigma_va"], y[va_idx], odds_va, bm_va, dates_va,
            strategy=strat, params=best_params,
        )
        res_te = simulate_kelly_strategy(
            ens["ens_te"], ens["sigma_te"], y[te_idx], odds_te, bm_te, dates_te,
            strategy=strat, params=best_params,
        )
        res_live = simulate_kelly_strategy(
            ens["ens_te"][live_rel], ens["sigma_te"][live_rel], y[te_idx][live_rel],
            odds_live, bm_live, dates_live,
            strategy=strat, params=best_params,
        )
        kelly_results[strat] = {
            "params": best_params,
            "val": res_va,
            "test": res_te,
            "live_2627": res_live,
        }
        print(
            f"    [Ens + {strat:15s}] "
            f"VAL: {res_va['n_bets']:3d}b ROI={res_va['roi_pct']:+6.2f}% Yld={res_va['yield_pct']:+6.2f}% Cap={res_va['capped_count']:2d} | "
            f"TEST: {res_te['n_bets']:3d}b WR={res_te['win_rate_pct']:5.1f}% ROI={res_te['roi_pct']:+6.2f}% Yld={res_te['yield_pct']:+6.2f}% DD={res_te['max_drawdown_pct']:5.2f}% Cap={res_te['capped_count']:2d}({res_te['capped_pct']:4.1f}%) p={res_te['bootstrap_p_value']:.3f} | "
            f"LIVE: {res_live['n_bets']:2d}b ROI={res_live['roi_pct']:+6.2f}%"
        )

    elapsed = round(time.time() - t0, 1)
    print(f"  Completed {league_key.upper()} in {elapsed}s")

    return {
        "league": league_key,
        "elapsed_s": elapsed,
        "splits": {
            "train": int(tr_mask.sum()),
            "val": int(va_mask.sum()),
            "test": int(te_mask.sum()),
            "test_with_b365": len(bm_te_valid_i),
            "live_2627": int(len(live_rel)),
        },
        "coverage": {
            "mv_val_pct": round(mv_cov_va, 1),
            "mv_test_pct": round(mv_cov_te, 1),
            "fatigue_val_pct": round(fat_cov_va, 1),
            "fatigue_test_pct": round(fat_cov_te, 1),
            "understat_test_pct": round(us_cov_te, 1),
        },
        "bet365_ref": {
            "val": bm_va_metrics,
            "test": bm_te_metrics,
        },
        "ablation": ablation,
        "individual_models": indiv,
        "ensemble_meta": {
            "weights": ens["weights"],
            "cal_mode": ens["cal_mode"],
            "dc_prefix": ens["dc_prefix"],
            "dc_temp": ens["dc_temp"],
            "ord_C": ens["ord_C"],
            "cb_cfg": ens["cb_cfg"],
            "hgb_cfg": ens["hgb_cfg"],
        },
        "top15_features": ens["cb_imp_top15"],
        "kelly": kelly_results,
    }


def main():
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "leagues": {},
    }
    for lg_key in ["seriea", "eredivisie"]:
        out["leagues"][lg_key] = run_league(lg_key)

    out_path = ROOT / "models" / "benchmark_no_prior_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full benchmark report to {out_path}")


if __name__ == "__main__":
    main()

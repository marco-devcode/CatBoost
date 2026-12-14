#!/usr/bin/env python3
"""Kelly v2 Simulation Engine — Baker-McHale Uncertainty Shrinkage & Portfolio Normalization.

Implements 4 strategies side-by-side (tuning strictly on Validation, NEVER on Test):
  - Strategy 0: Legacy Dynamic Kelly (src/kelly_dynamic.py)
  - Strategy 1: Pure Baker-McHale Uncertainty-Shrunk Portfolio Kelly (NO market-gap filter)
  - Strategy 2: Uncertainty-Shrunk Portfolio Kelly + Adverse-Selection Credibility Band
  - Strategy 3: Soft Credibility-Weighted (Black-Litterman) Kelly

Does NOT modify src/kelly_dynamic.py or any production file.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from kelly_dynamic import dynamic_kelly_breakdown, select_value_bet_stake  # noqa: E402


def _baker_mchale_stake(
    p_bar: float,
    sigma: float,
    odds: float,
    z: float = 0.5,
    lam: float = 0.18,
    kappa: float = 1.0,
    min_ev: float = 0.015,
    odds_min: float = 1.35,
    odds_max: float = 4.50,
    max_single: float = 0.025,
) -> tuple[float, bool]:
    """Return (stake_fraction, was_capped)."""
    if odds < odds_min or odds > odds_max:
        return 0.0, False
    p_eff = float(np.clip(p_bar - z * sigma, 1e-4, 1.0 - 1e-4))
    ev_eff = p_eff * odds - 1.0
    if ev_eff <= min_ev:
        return 0.0, False
    b = odds - 1.0
    f_full = ev_eff / b
    shrink = (ev_eff ** 2) / (ev_eff ** 2 + kappa * ((sigma * odds) ** 2) + 1e-12)
    raw = lam * f_full * shrink
    if raw <= 0.0:
        return 0.0, False
    capped = raw > max_single
    return min(raw, max_single), capped


def simulate_kelly_strategy(
    probs: np.ndarray,
    sigmas: np.ndarray | None,
    y_true: np.ndarray,
    odds_rows: list[tuple[float, float, float] | None],
    bm_probs: list[list[float] | None],
    dates: np.ndarray,
    strategy: str = "s1_baker_mchale",
    params: dict[str, Any] | None = None,
    initial_bankroll: float = 1000.0,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate a Kelly strategy with per-round simultaneous exposure normalization."""
    cfg = dict(params or {})
    if sigmas is None:
        sigmas = np.full_like(probs, 0.015, dtype=float)

    n = len(y_true)
    # Build candidate picks per match first so we can normalize simultaneous matchday exposure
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
        best_ev = 0.0
        for c in range(3):
            if strategy == "s0_legacy":
                k = select_value_bet_stake(pm[c], pb[c], o[c])
                cap = dynamic_kelly_breakdown(pm[c], o[c])["capped"] if k > 0 else False
                ev_c = float(pm[c] * o[c] - 1.0)
            elif strategy == "s1_baker_mchale":
                k, cap = _baker_mchale_stake(
                    float(pm[c]), float(sg[c]), float(o[c]),
                    z=cfg.get("z", 0.5),
                    lam=cfg.get("lam", 0.18),
                    kappa=cfg.get("kappa", 1.0),
                    min_ev=cfg.get("min_ev", 0.015),
                    odds_min=cfg.get("odds_min", 1.35),
                    odds_max=cfg.get("odds_max", 4.50),
                    max_single=cfg.get("max_single", 0.025),
                )
                ev_c = float(pm[c] * o[c] - 1.0)
            elif strategy == "s2_cred_band":
                gap = float(pm[c] - pb[c])
                max_gap = cfg.get("max_edge_gap", 0.10)
                if gap > max_gap:
                    k, cap, ev_c = 0.0, False, -1.0
                else:
                    k, cap = _baker_mchale_stake(
                        float(pm[c]), float(sg[c]), float(o[c]),
                        z=cfg.get("z", 0.5),
                        lam=cfg.get("lam", 0.18),
                        kappa=cfg.get("kappa", 1.0),
                        min_ev=cfg.get("min_ev", 0.012),
                        odds_min=cfg.get("odds_min", 1.35),
                        odds_max=cfg.get("odds_max", 4.50),
                        max_single=cfg.get("max_single", 0.025),
                    )
                    ev_c = float(pm[c] * o[c] - 1.0)
            elif strategy == "s3_soft_bl":
                delta = cfg.get("delta", 0.06)
                sig0 = cfg.get("sigma0", 0.03)
                gap = float(pm[c] - pb[c])
                tau = 1.0 / (1.0 + (gap / delta) ** 2 + (float(sg[c]) / sig0) ** 2)
                # Blend toward market ONLY inside sizing (prediction model stays 100% pure no-prior)
                p_size = float(pb[c] + tau * (pm[c] - pb[c]))
                k, cap = _baker_mchale_stake(
                    p_size, float(sg[c]) * (1.0 - 0.5 * tau), float(o[c]),
                    z=cfg.get("z", 0.25),
                    lam=cfg.get("lam", 0.22),
                    kappa=cfg.get("kappa", 0.75),
                    min_ev=cfg.get("min_ev", 0.008),
                    odds_min=cfg.get("odds_min", 1.35),
                    odds_max=cfg.get("odds_max", 4.50),
                    max_single=cfg.get("max_single", 0.025),
                )
                ev_c = float(p_size * o[c] - 1.0)
            else:
                raise ValueError(f"Unknown Kelly strategy: {strategy}")

            if k > 0.0 and k > best_k:
                best_k = k
                best_c = c
                best_cap = cap
                best_ev = ev_c

        if best_c is not None:
            candidates.append({
                "idx": i,
                "date": pd.Timestamp(dates[i]),
                "pick": best_c,
                "odds": float(o[best_c]),
                "stake_frac": float(best_k),
                "capped": bool(best_cap),
                "win": bool(int(y_true[i]) == best_c),
                "ev": best_ev,
            })

    # Per-round simultaneous exposure normalization (3-day round clusters) for v2 strategies
    if strategy != "s0_legacy" and candidates:
        max_round = float(cfg.get("max_round_exposure", 0.06))
        candidates.sort(key=lambda x: x["date"])
        cluster: list[dict] = []
        cluster_start = candidates[0]["date"]
        for bet in candidates:
            if (bet["date"] - cluster_start).days <= 2:
                cluster.append(bet)
            else:
                tot = sum(b["stake_frac"] for b in cluster)
                if tot > max_round:
                    scale = max_round / tot
                    for b in cluster:
                        b["stake_frac"] *= scale
                cluster = [bet]
                cluster_start = bet["date"]
        if cluster:
            tot = sum(b["stake_frac"] for b in cluster)
            if tot > max_round:
                scale = max_round / tot
                for b in cluster:
                    b["stake_frac"] *= scale

    bankroll = initial_bankroll
    peak = initial_bankroll
    max_dd = 0.0
    total_staked = 0.0
    wins = 0
    capped_cnt = 0
    bet_pnls = []
    bet_fracs = []

    for b in candidates:
        sf = b["stake_frac"]
        if sf <= 0.0:
            continue
        stake = bankroll * sf
        total_staked += stake
        bet_fracs.append(sf)
        if b["capped"]:
            capped_cnt += 1
        if b["win"]:
            pnl = stake * (b["odds"] - 1.0)
            wins += 1
        else:
            pnl = -stake
        bankroll += pnl
        bet_pnls.append(pnl)
        if bankroll > peak:
            peak = bankroll
        dd = (peak - bankroll) / max(peak, 1e-9)
        if dd > max_dd:
            max_dd = dd

    n_bets = len(bet_pnls)
    profit = bankroll - initial_bankroll
    roi_pct = (profit / initial_bankroll) * 100.0
    yield_pct = (profit / total_staked) * 100.0 if total_staked > 0 else 0.0

    # Bootstrap p-value: P(profit <= 0)
    if n_bets >= 5:
        rng = np.random.default_rng(seed)
        arr = np.asarray(bet_pnls, dtype=float)
        idx = rng.integers(0, n_bets, size=(n_bootstrap, n_bets))
        boot_sums = arr[idx].sum(axis=1)
        p_val = float((boot_sums <= 0.0).mean())
    else:
        p_val = 1.0

    return {
        "strategy": strategy,
        "params": cfg,
        "n_bets": n_bets,
        "wins": wins,
        "losses": n_bets - wins,
        "win_rate_pct": round((wins / n_bets * 100.0) if n_bets else 0.0, 2),
        "bankroll_finale": round(float(bankroll), 2),
        "profit": round(float(profit), 2),
        "roi_pct": round(float(roi_pct), 2),
        "yield_pct": round(float(yield_pct), 2),
        "total_staked_pct": round((total_staked / initial_bankroll) * 100.0, 1),
        "avg_stake_pct": round((float(np.mean(bet_fracs)) * 100.0) if bet_fracs else 0.0, 2),
        "max_drawdown_pct": round(float(max_dd * 100.0), 2),
        "capped_count": capped_cnt,
        "capped_pct": round((capped_cnt / n_bets * 100.0) if n_bets else 0.0, 2),
        "bootstrap_p_value": round(p_val, 4),
    }


def tune_kelly_on_val(
    strategy: str,
    probs_va: np.ndarray,
    sigmas_va: np.ndarray,
    y_va: np.ndarray,
    odds_va: list,
    bm_va: list,
    dates_va: np.ndarray,
) -> dict[str, Any]:
    """Tune Kelly v2 strategy parameters STRICTLY on Validation (maximizing risk-adjusted ROI/yield)."""
    if strategy == "s0_legacy":
        return {}

    grid: list[dict[str, Any]] = []
    if strategy == "s1_baker_mchale":
        for z in [0.25, 0.5, 0.75]:
            for lam in [0.12, 0.18]:
                for min_ev in [0.015, 0.025, 0.04]:
                    grid.append({"z": z, "lam": lam, "kappa": 1.0, "min_ev": min_ev, "max_single": 0.025, "max_round_exposure": 0.06})
    elif strategy == "s2_cred_band":
        for max_gap in [0.08, 0.10, 0.12, 0.14]:
            for lam in [0.12, 0.18]:
                for min_ev in [0.008, 0.015, 0.025]:
                    grid.append({"z": 0.5, "lam": lam, "kappa": 1.0, "min_ev": min_ev, "max_edge_gap": max_gap, "max_single": 0.025, "max_round_exposure": 0.06})
    elif strategy == "s3_soft_bl":
        for delta in [0.04, 0.06, 0.08]:
            for lam in [0.15, 0.22]:
                for min_ev in [0.005, 0.010, 0.015]:
                    grid.append({"delta": delta, "sigma0": 0.03, "z": 0.25, "lam": lam, "kappa": 0.75, "min_ev": min_ev, "max_single": 0.025, "max_round_exposure": 0.06})

    best_score = -1e9
    best_cfg = grid[0]
    for cfg in grid:
        res = simulate_kelly_strategy(
            probs_va, sigmas_va, y_va, odds_va, bm_va, dates_va,
            strategy=strategy, params=cfg, n_bootstrap=200,
        )
        # Prefer positive yield with meaningful sample (>= 15 bets) and controlled drawdown
        n_ok = 1.0 if res["n_bets"] >= 15 else 0.2
        score = n_ok * (res["yield_pct"] * 0.6 + res["roi_pct"] * 0.4) - 0.15 * res["max_drawdown_pct"]
        if score > best_score:
            best_score = score
            best_cfg = cfg
    return best_cfg

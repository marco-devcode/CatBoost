#!/usr/bin/env python3
"""Unit tests for Solutions A/B (Missing-XI) and D (Pre-match lineup check).

Verifies:
  1. compute_live_missing_xi detects full regular XI (NONE, 1.0) vs heavy rotation/star injury (SEVERE, 0.0).
  2. prematch_lineup_check.py --dry-run exits 0 cleanly without API_FOOTBALL_KEY and leaves JSON untouched.
  3. Zero Solution C columns (days_to_next_europe, league_stakes) exist in src/no_prior_engine.py.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lineups_client import compute_live_missing_xi  # noqa: E402


def test_missing_xi_brake():
    baseline = {
        "inter": {
            f"player {i}": {
                "minutes": 2000.0 if i <= 11 else 200.0,
                "mv": 50_000_000.0 if i <= 2 else (25_000_000.0 if i <= 11 else 5_000_000.0),
                "xg_xa": 12.0 if i <= 2 else (3.0 if i <= 11 else 0.3),
            }
            for i in range(1, 16)
        }
    }
    full_xi = [f"Player {i}" for i in range(1, 12)]
    res_full = compute_live_missing_xi("Inter", full_xi, [], baseline)
    assert res_full["turnover_alert"] == "NONE", res_full
    assert res_full["kelly_brake_multiplier"] == 1.0, res_full
    assert res_full["xi_published"] is True, res_full
    print("  OK   test1: full regular XI -> NONE (brake=1.0)")

    # Heavy rotation: swap 4 starters + top 2 stars out
    rotated_xi = [f"Player {i}" for i in range(5, 16)]
    res_rot = compute_live_missing_xi("Inter", rotated_xi, [], baseline)
    assert res_rot["turnover_alert"] == "SEVERE", res_rot
    assert res_rot["kelly_brake_multiplier"] == 0.0, res_rot
    print(
        f"  OK   test2: heavy rotation -> SEVERE (brake=0.0, "
        f"miss_min={res_rot['missing_minutes_share']}, miss_xg={res_rot['missing_xg_share']})"
    )

    # Pre-lineup confirmed injury of top 2 stars
    injs = [{"player": "Player 1", "type": "Missing Fixture", "reason": "Muscle"}]
    res_inj = compute_live_missing_xi("Inter", None, injs, baseline)
    assert res_inj["xi_published"] is False and res_inj["n_injuries"] == 1, res_inj
    assert res_inj["missing_xg_share"] is not None and res_inj["missing_xg_share"] > 0.20, res_inj
    print(
        f"  OK   test3: pre-lineup injury -> alert={res_inj['turnover_alert']} "
        f"(brake={res_inj['kelly_brake_multiplier']}, miss_xg={res_inj['missing_xg_share']})"
    )


def test_prematch_dry_run_no_key():
    jp = ROOT / "webapp" / "public" / "predictions_seriea.json"
    h_before = hashlib.sha256(jp.read_bytes()).hexdigest()
    env = dict(os.environ)
    env.pop("API_FOOTBALL_KEY", None)
    cp = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "prematch_lineup_check.py"), "--league", "seriea", "--dry-run"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert cp.returncode == 0, f"exit={cp.returncode} stderr={cp.stderr}"
    h_after = hashlib.sha256(jp.read_bytes()).hexdigest()
    assert h_before == h_after, "predictions_seriea.json was modified!"
    print("  OK   test4: prematch_lineup_check --dry-run senza API_FOOTBALL_KEY -> exit 0, JSON intatto")


def test_no_solution_c():
    txt = (ROOT / "src" / "no_prior_engine.py").read_text(encoding="utf-8")
    for forbidden in ("days_to_next_europe", "league_stakes", "match_stakes"):
        assert forbidden not in txt, f"Found forbidden Solution C identifier: {forbidden}"
    print("  OK   test5: nessuna feature della Soluzione C presente in src/no_prior_engine.py")


if __name__ == "__main__":
    test_missing_xi_brake()
    test_prematch_dry_run_no_key()
    test_no_solution_c()
    print("\nTUTTI I TEST A/B/D PASSANO")

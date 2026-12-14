#!/usr/bin/env python3
"""Stage 2 Pre-Match Lineup Check & Kelly Turnover Brake (Solution D).

Reads webapp/public/predictions_<league>.json, checks unplayed fixtures kicking
off within [now - 10 min, now + window_minutes], queries API-Football v3 for
official starting lineups and confirmed injuries/suspensions, computes live
Missing-XI shares, and attaches optional `prematch_lineup` metadata.

Exits cleanly with code 0 (leaving JSON untouched) when API_FOOTBALL_KEY is
unset or no fixtures fall inside the kickoff window.

Usage:
  py scripts/prematch_lineup_check.py --league seriea --window-minutes 90 [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from leagues import get_league  # noqa: E402
from lineups_client import (  # noqa: E402
    compute_live_missing_xi,
    fetch_fixture_injuries,
    fetch_fixture_lineups,
    fetch_fixtures_for_date,
    load_player_baseline,
    norm_player,
)


def _match_api_fixture(home: str, away: str, api_fixtures: list[dict]) -> dict | None:
    nh = norm_player(home)
    na = norm_player(away)
    for fx in api_fixtures:
        fh = norm_player(fx.get("home") or "")
        fa = norm_player(fx.get("away") or "")
        if (nh == fh or nh in fh or fh in nh) and (na == fa or na in fa or fa in na):
            return fx
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 2 pre-match official lineup & injury check")
    ap.add_argument("--league", default="seriea", help="seriea | eredivisie")
    ap.add_argument("--window-minutes", type=int, default=90, dest="window_minutes")
    ap.add_argument("--dry-run", action="store_true", dest="dry_run")
    args = ap.parse_args()

    api_key = os.environ.get("API_FOOTBALL_KEY", "").strip()
    if not api_key:
        print("[prematch] API_FOOTBALL_KEY non impostata: salto pulito senza modificare i JSON.")
        return 0

    lg = get_league(args.league)
    json_path = Path(lg.json_path)
    if not json_path.exists():
        print(f"[prematch] JSON non trovato: {json_path}")
        return 0

    data = json.loads(json_path.read_text(encoding="utf-8"))
    now = dt.datetime.now(dt.timezone.utc)
    today_str = now.strftime("%Y-%m-%d")

    fx_resp = fetch_fixtures_for_date(args.league, today_str, api_key=api_key)
    if fx_resp["status"] != "ok":
        print(f"[prematch] Fetch fixtures non riuscito ({fx_resp['status']}): nessuna modifica.")
        return 0

    # Keep only fixtures kicking off inside [now - 10m, now + window_minutes]
    lo_ts = (now - dt.timedelta(minutes=10)).timestamp()
    hi_ts = (now + dt.timedelta(minutes=args.window_minutes)).timestamp()
    imminent = [
        fx for fx in fx_resp["fixtures"]
        if fx.get("timestamp") and lo_ts <= float(fx["timestamp"]) <= hi_ts
    ]
    if not imminent:
        print(f"[prematch] Nessuna partita {args.league} in avvio entro {args.window_minutes} min.")
        return 0

    baseline = load_player_baseline(args.league)
    checked_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    updated = 0

    # Walk fixtures inside predictions_<league>.json (supports dict or list giornate)
    def iter_matches():
        giornate = data.get("giornate", {})
        if isinstance(giornate, dict):
            for g_v in giornate.values():
                if isinstance(g_v, list):
                    for m in g_v:
                        if isinstance(m, dict):
                            yield m
                elif isinstance(g_v, dict):
                    for m in g_v.get("partite", []):
                        if isinstance(m, dict):
                            yield m
        elif isinstance(giornate, list):
            for g_v in giornate:
                if isinstance(g_v, dict):
                    for m in g_v.get("partite", []):
                        if isinstance(m, dict):
                            yield m

    for m in iter_matches():
        if m.get("played") is True or m.get("ok") is not None or m.get("esito") is not None:
            continue
        fx = _match_api_fixture(m.get("home", ""), m.get("away", ""), imminent)
        if fx is None or not fx.get("fixture_id"):
            continue

        fid = int(fx["fixture_id"])
        lineups = fetch_fixture_lineups(fid, api_key=api_key)
        injuries = fetch_fixture_injuries(fid, api_key=api_key)

        h_name = fx.get("home") or m.get("home", "")
        a_name = fx.get("away") or m.get("away", "")
        h_stats = compute_live_missing_xi(h_name, lineups.get(h_name), injuries.get(h_name), baseline)
        a_stats = compute_live_missing_xi(a_name, lineups.get(a_name), injuries.get(a_name), baseline)

        # Combined turnover alert & brake multiplier
        worst_mult = min(h_stats["kelly_brake_multiplier"], a_stats["kelly_brake_multiplier"])
        alert = "SEVERE" if worst_mult == 0.0 else ("MODERATE" if worst_mult == 0.5 else "NONE")

        prev_lu = m.get("prematch_lineup") if isinstance(m.get("prematch_lineup"), dict) else {}
        kelly_obj = m.get("kelly")
        orig_stake_pct = prev_lu.get("orig_stake_pct")
        if isinstance(kelly_obj, dict) and kelly_obj.get("stake_pct") is not None:
            if orig_stake_pct is None:
                orig_stake_pct = float(kelly_obj["stake_pct"])
            pick = kelly_obj.get("pick")
            if pick == "H":
                team_mult = h_stats["kelly_brake_multiplier"]
            elif pick == "A":
                team_mult = a_stats["kelly_brake_multiplier"]
            else:
                team_mult = worst_mult
            if team_mult == 0.0:
                m["kelly"] = None
            elif team_mult < 1.0:
                kelly_obj["stake_pct"] = round(float(orig_stake_pct) * team_mult, 2)

        m["prematch_lineup"] = {
            "checked_at": checked_at,
            "fixture_id": fid,
            "xi_published": bool(h_stats["xi_published"] and a_stats["xi_published"]),
            "home_injuries": h_stats["n_injuries"],
            "away_injuries": a_stats["n_injuries"],
            "home_missing_min_share": h_stats["missing_minutes_share"],
            "away_missing_min_share": a_stats["missing_minutes_share"],
            "home_missing_mv_share": h_stats["missing_mv_share"],
            "away_missing_mv_share": a_stats["missing_mv_share"],
            "home_missing_xg_share": h_stats["missing_xg_share"],
            "away_missing_xg_share": a_stats["missing_xg_share"],
            "turnover_alert": alert,
            "kelly_brake_multiplier": worst_mult,
            **({"orig_stake_pct": orig_stake_pct} if orig_stake_pct is not None else {}),
        }
        updated += 1
        print(
            f"[prematch] {m.get('home')} - {m.get('away')}: "
            f"xi={m['prematch_lineup']['xi_published']} alert={alert} brake={worst_mult}"
        )

    if updated > 0 and not args.dry_run:
        json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[prematch] Aggiornato {json_path.name} ({updated} partite).")
    elif args.dry_run:
        print(f"[prematch] DRY-RUN completato ({updated} partite rilevate, nessun file scritto).")
    else:
        print("[prematch] Nessuna partita corrispondente trovata nel JSON locale.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

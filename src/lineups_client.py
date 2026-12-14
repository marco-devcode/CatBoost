#!/usr/bin/env python3
"""Live API-Football v3 + Understat/Transfermarkt Player Baseline Client (Solutions A & B).

Endpoints used (API-Football free tier: 100 req/day):
  - GET /fixtures?league={id}&season={year}&date={YYYY-MM-DD}
  - GET /fixtures/lineups?fixture={fixture_id}
  - GET /injuries?fixture={fixture_id}

Gracefully degrades without crashing when API_FOOTBALL_KEY is unset.
Zero Solution C features (no look-ahead Europe schedule, no league stakes).
"""
from __future__ import annotations

import gzip
import json
import os
import re
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = ROOT / "data" / "external"

API_FOOTBALL_BASE = "https://v3.football.api-sports.io"
API_LEAGUE_IDS = {
    "seriea": 135,
    "eredivisie": 88,
}


def norm_player(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9 ]", " ", s).lower()
    return re.sub(r"\s+", " ", s).strip()


def _player_match(query_name: str, baseline_keys: dict[str, dict[str, float]]) -> dict[str, float] | None:
    nq = norm_player(query_name)
    if not nq:
        return None
    if nq in baseline_keys:
        return baseline_keys[nq]
    # Fallback: match by surname (last token) if unique
    parts = nq.split()
    if len(parts) >= 1:
        last = parts[-1]
        if len(last) >= 4:
            hits = [v for k, v in baseline_keys.items() if k.split() and k.split()[-1] == last]
            if len(hits) == 1:
                return hits[0]
    return None


def _api_get(path: str, params: dict[str, Any], api_key: str, timeout: int = 20) -> dict[str, Any]:
    qs = urllib.parse.urlencode(params)
    url = f"{API_FOOTBALL_BASE}{path}?{qs}"
    req = urllib.request.Request(
        url,
        headers={
            "x-apisports-key": api_key,
            "User-Agent": "CatBoost-Prematch/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_fixtures_for_date(league_key: str, date_str: str, season: int | None = None, api_key: str | None = None) -> dict[str, Any]:
    key = api_key if api_key is not None else os.environ.get("API_FOOTBALL_KEY", "").strip()
    if not key:
        return {"status": "missing_api_key", "fixtures": []}
    lid = API_LEAGUE_IDS.get(league_key)
    if lid is None:
        return {"status": "unsupported_league", "fixtures": []}
    if season is None:
        y, m = int(date_str[:4]), int(date_str[5:7])
        season = y if m >= 7 else y - 1
    try:
        payload = _api_get("/fixtures", {"league": lid, "season": season, "date": date_str}, key)
        out = []
        for item in payload.get("response", []):
            fx = item.get("fixture", {})
            tm = item.get("teams", {})
            out.append({
                "fixture_id": fx.get("id"),
                "timestamp": fx.get("timestamp"),
                "date": (fx.get("date") or "")[:10],
                "status_short": (fx.get("status") or {}).get("short"),
                "home": (tm.get("home") or {}).get("name"),
                "away": (tm.get("away") or {}).get("name"),
            })
        return {"status": "ok", "fixtures": out}
    except Exception as exc:  # noqa: BLE001
        return {"status": f"error: {exc}", "fixtures": []}


def fetch_fixture_lineups(fixture_id: int, api_key: str | None = None) -> dict[str, list[str]]:
    key = api_key if api_key is not None else os.environ.get("API_FOOTBALL_KEY", "").strip()
    if not key:
        return {}
    try:
        payload = _api_get("/fixtures/lineups", {"fixture": fixture_id}, key)
        out: dict[str, list[str]] = {}
        for item in payload.get("response", []):
            tname = (item.get("team") or {}).get("name") or ""
            start_xi = [
                (p.get("player") or {}).get("name", "")
                for p in item.get("startXI", [])
                if (p.get("player") or {}).get("name")
            ]
            if tname and start_xi:
                out[tname] = start_xi
        return out
    except Exception:  # noqa: BLE001
        return {}


def fetch_fixture_injuries(fixture_id: int, api_key: str | None = None) -> dict[str, list[dict[str, str]]]:
    key = api_key if api_key is not None else os.environ.get("API_FOOTBALL_KEY", "").strip()
    if not key:
        return {}
    try:
        payload = _api_get("/injuries", {"fixture": fixture_id}, key)
        out: dict[str, list[dict[str, str]]] = {}
        for item in payload.get("response", []):
            tname = (item.get("team") or {}).get("name") or ""
            p = item.get("player") or {}
            pname = p.get("name", "")
            if tname and pname:
                out.setdefault(tname, []).append({
                    "player": pname,
                    "type": str(p.get("type") or ""),
                    "reason": str(p.get("reason") or ""),
                })
        return out
    except Exception:  # noqa: BLE001
        return {}


def fetch_understat_players_seriea(season: int = 2025, refresh: bool = False) -> list[dict[str, Any]]:
    """Cache/load Understat Serie A player xG+xA data (graceful offline fallback)."""
    cache_path = EXT_DIR / "understat_players_seriea.json"
    if cache_path.exists() and not refresh:
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    if not refresh:
        return []
    url = f"https://understat.com/getLeagueData/Serie_A/{season}"
    ref = f"https://understat.com/league/Serie_A/{season}"
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": ref,
                "X-Requested-With": "XMLHttpRequest",
                "Accept-Encoding": "gzip",
            },
        )
        with urllib.request.urlopen(req, timeout=25) as r:
            raw = r.read()
            if r.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
        players = json.loads(raw.decode("utf-8", errors="replace")).get("players", [])
        if players:
            EXT_DIR.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(players, ensure_ascii=False), encoding="utf-8")
        return players
    except Exception:  # noqa: BLE001
        return []


def load_player_baseline(league_key: str) -> dict[str, dict[str, dict[str, float]]]:
    """Load per-team normalized player weights: {team_norm: {player_norm: {minutes, mv, xg_xa}}}."""
    baseline: dict[str, dict[str, dict[str, float]]] = {}

    # 1. Understat xG + xA (Serie A only, if cached)
    if league_key == "seriea":
        for p in fetch_understat_players_seriea(refresh=False):
            t_raw = str(p.get("team_title") or "").split(",")[0].strip()
            pname = norm_player(p.get("player_name") or "")
            if not t_raw or not pname:
                continue
            tn = norm_player(t_raw)
            entry = baseline.setdefault(tn, {}).setdefault(pname, {"minutes": 0.0, "mv": 0.0, "xg_xa": 0.0})
            try:
                xg_xa = float(p.get("xG") or 0.0) + float(p.get("xA") or 0.0)
                mins = float(p.get("time") or 0.0)
            except (TypeError, ValueError):
                xg_xa, mins = 0.0, 0.0
            entry["xg_xa"] = max(entry["xg_xa"], xg_xa)
            entry["minutes"] = max(entry["minutes"], mins)

    # 2. Transfermarkt cached appearances (last 240d before snapshot) + latest valuations
    cmap_path = EXT_DIR / f"tm_club_map_{league_key}.csv"
    apps_path = EXT_DIR / "appearances.csv.gz"
    vals_path = EXT_DIR / "player_valuations.csv.gz"
    if cmap_path.exists() and apps_path.exists() and vals_path.exists():
        cmap = pd.read_csv(cmap_path)
        cid_to_team = {int(r.club_id): norm_player(r.team) for r in cmap.itertuples(index=False)}
        cids = set(cid_to_team.keys())
        apps = pd.read_csv(
            apps_path, compression="gzip",
            usecols=["player_id", "player_club_id", "player_name", "date", "minutes_played"],
            low_memory=False,
        )
        apps["date"] = pd.to_datetime(apps["date"], errors="coerce")
        apps = apps[(apps["player_club_id"].isin(cids)) & (apps["date"] >= "2025-11-01")].copy()
        if len(apps):
            agg = apps.groupby(["player_club_id", "player_id", "player_name"], as_index=False)["minutes_played"].sum()
            vals = pd.read_csv(
                vals_path, compression="gzip",
                usecols=["player_id", "date", "market_value_in_eur"],
                low_memory=False,
            )
            vals = vals[vals["player_id"].isin(set(agg["player_id"].unique()))].sort_values("date")
            latest_mv = vals.groupby("player_id")["market_value_in_eur"].last().to_dict()
            for r in agg.itertuples(index=False):
                tn = cid_to_team.get(int(r.player_club_id), "")
                pn = norm_player(r.player_name)
                if not tn or not pn:
                    continue
                entry = baseline.setdefault(tn, {}).setdefault(pn, {"minutes": 0.0, "mv": 0.0, "xg_xa": 0.0})
                entry["minutes"] = max(entry["minutes"], float(r.minutes_played or 0.0))
                entry["mv"] = max(entry["mv"], float(latest_mv.get(r.player_id, 0.0) or 0.0))

    return baseline


def compute_live_missing_xi(
    team: str,
    starting_xi: list[str] | None,
    injuries: list[dict[str, str]] | None,
    baseline: dict[str, dict[str, dict[str, float]]],
) -> dict[str, Any]:
    """Compute live Missing-XI shares and Kelly Turnover Brake multiplier.

    Works both when official starting_xi is published (~45-60 min pre-match)
    and earlier using confirmed injuries/suspensions list.
    """
    xi = starting_xi or []
    inj = injuries or []
    tn = norm_player(team)
    team_players = baseline.get(tn)
    if team_players is None:
        # Substring fallback on team name
        for k, v in baseline.items():
            if tn and (tn in k or k in tn):
                team_players = v
                break
    team_players = team_players or {}

    if not team_players:
        return {
            "xi_published": bool(len(xi) >= 9),
            "n_injuries": len(inj),
            "missing_minutes_share": None,
            "missing_mv_share": None,
            "missing_xg_share": None,
            "xi_strength_vs_avg": None,
            "turnover_alert": "NONE",
            "kelly_brake_multiplier": 1.0,
        }

    def _share_from_metric(metric: str) -> float | None:
        vals_sorted = sorted([float(d.get(metric, 0.0)) for d in team_players.values()], reverse=True)
        top11 = float(sum(vals_sorted[:11]))
        if top11 <= 0.0:
            return None
        if len(xi) >= 9:
            # Official XI available: directly measure strength present vs top-11 regular squad
            present = 0.0
            for pname in xi:
                rec = _player_match(pname, team_players)
                if rec is not None:
                    present += float(rec.get(metric, 0.0))
            return float(np.clip(1.0 - present / top11, 0.0, 1.0))
        if inj:
            # Pre-lineup: sum confirmed missing players' share
            missed = 0.0
            for irec in inj:
                rec = _player_match(irec.get("player", ""), team_players)
                if rec is not None:
                    missed += float(rec.get(metric, 0.0))
            return float(np.clip(missed / top11, 0.0, 1.0))
        return 0.0

    miss_min = _share_from_metric("minutes")
    miss_mv = _share_from_metric("mv")
    miss_xg = _share_from_metric("xg_xa")
    xi_strength = round(1.0 - miss_mv, 4) if miss_mv is not None else (round(1.0 - miss_min, 4) if miss_min is not None else None)

    # Turnover / Absence brake thresholds
    vals_for_alert = [v for v in (miss_min, miss_mv, miss_xg) if v is not None]
    worst = max(vals_for_alert) if vals_for_alert else 0.0
    if worst >= 0.35:
        alert = "SEVERE"
        mult = 0.0
    elif worst >= 0.22:
        alert = "MODERATE"
        mult = 0.5
    else:
        alert = "NONE"
        mult = 1.0

    return {
        "xi_published": bool(len(xi) >= 9),
        "n_injuries": len(inj),
        "missing_minutes_share": round(miss_min, 4) if miss_min is not None else None,
        "missing_mv_share": round(miss_mv, 4) if miss_mv is not None else None,
        "missing_xg_share": round(miss_xg, 4) if miss_xg is not None else None,
        "xi_strength_vs_avg": xi_strength,
        "turnover_alert": alert,
        "kelly_brake_multiplier": mult,
    }

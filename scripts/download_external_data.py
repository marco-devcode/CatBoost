#!/usr/bin/env python3
"""Download and build strictly causal Transfermarkt R2 external feature tables.

Downloads (if not already cached in data/external/):
  - clubs.csv.gz             (0.05 MB)
  - games.csv.gz             (5.00 MB)
  - player_valuations.csv.gz (7.20 MB)
  - appearances.csv.gz       (45.25 MB)

Builds strictly causal per-league tables in data/external/:
  - tm_squad_values_<league>.csv: (team, date, club_id, squad_mv_top18, squad_mv_weighted, squad_mv_n_players)
    * NEVER uses player_valuations.current_club_id (2026 club = historical leakage).
    * Uses appearances.csv.gz where player_club_id == club_id and app_date in [d - 240d, d - 1d].
    * Uses player_valuations.csv.gz latest valuation with val_date <= d.
    * Dates after snapshot cutoff (2026-07-06) carry forward the club's snapshot valuation.
  - tm_fatigue_<league>.csv: (team, date, club_id, all_comp_rest_days, matches_last_14d, played_europe_last_7d)
    * Uses games.csv.gz across ALL competitions strictly with game_date < d.
    * Dates after snapshot cutoff (2026-07-06) set fatigue fields to NaN.

Usage:
  py scripts/download_external_data.py
"""
from __future__ import annotations

import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = ROOT / "data" / "external"
EXT_DIR.mkdir(parents=True, exist_ok=True)

R2_BASE = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/"
R2_FILES = [
    "clubs.csv.gz",
    "games.csv.gz",
    "player_valuations.csv.gz",
    "appearances.csv.gz",
]
SNAPSHOT_CUTOFF = pd.Timestamp("2026-07-06")
EUROPE_COMPS = {"CL", "EL", "UCOL", "ECL", "CLQ", "ELQ", "UCQ"}
LOOKBACK_DAYS = 240

LEAGUE_CFG = {
    "seriea": {
        "clean_csv": ROOT / "data" / "serie_a_clean.csv",
        "comp_id": "IT1",
        "aliases": {
            "Atalanta": "Atalanta Bergamasca Calcio",
            "Bari": "SSC Bari",
            "Benevento": "Benevento Calcio",
            "Bologna": "Bologna Football Club 1909",
            "Brescia": "Brescia Calcio",
            "Cagliari": "Cagliari Calcio",
            "Carpi": "AC Carpi",
            "Catania": "Catania FC",
            "Cesena": "Cesena FC",
            "Chievo": "AC Chievo Verona",
            "Como": "Como 1907",
            "Cremonese": "US Cremonese",
            "Crotone": "FC Crotone",
            "Empoli": "FC Empoli",
            "Fiorentina": "ACF Fiorentina",
            "Frosinone": "Frosinone Calcio",
            "Genoa": "Genoa CFC",
            "Inter": "Football Club Internazionale Milano",
            "Juventus": "Juventus Football Club",
            "Lazio": "Società Sportiva Lazio",
            "Lecce": "US Lecce",
            "Livorno": "US Livorno 1915",
            "Milan": "Associazione Calcio Milan",
            "Monza": "AC Monza",
            "Napoli": "Società Sportiva Calcio Napoli",
            "Novara": "Novara FC",
            "Palermo": "Palermo FC",
            "Parma": "Parma Calcio 1913",
            "Pescara": "Delfino Pescara 1936",
            "Pisa": "Pisa Sporting Club",
            "Roma": "Associazione Sportiva Roma",
            "Salernitana": "US Salernitana 1919",
            "Sampdoria": "UC Sampdoria",
            "Sassuolo": "US Sassuolo Calcio",
            "Siena": "Siena FC",
            "Spal": "SPAL",
            "Spezia": "Spezia Calcio",
            "Torino": "Torino Football Club",
            "Udinese": "Udinese Calcio",
            "Venezia": "Venezia FC",
            "Verona": "Hellas Verona",
        },
        # Direct search substrings fallback if exact alias name differs slightly
        "tokens": {
            "Atalanta": ["atalanta"],
            "Bari": ["bari"],
            "Benevento": ["benevento"],
            "Bologna": ["bologna"],
            "Brescia": ["brescia"],
            "Cagliari": ["cagliari"],
            "Carpi": ["carpi"],
            "Catania": ["catania"],
            "Cesena": ["cesena"],
            "Chievo": ["chievo"],
            "Como": ["como"],
            "Cremonese": ["cremonese"],
            "Crotone": ["crotone"],
            "Empoli": ["empoli"],
            "Fiorentina": ["fiorentina"],
            "Frosinone": ["frosinone"],
            "Genoa": ["genoa"],
            "Inter": ["internazionale", "inter milan"],
            "Juventus": ["juventus"],
            "Lazio": ["lazio"],
            "Lecce": ["lecce"],
            "Livorno": ["livorno"],
            "Milan": ["ac milan", "associazione calcio milan"],
            "Monza": ["monza"],
            "Napoli": ["napoli"],
            "Novara": ["novara"],
            "Palermo": ["palermo"],
            "Parma": ["parma"],
            "Pescara": ["pescara"],
            "Pisa": ["pisa"],
            "Roma": ["as roma", "associazione sportiva roma"],
            "Salernitana": ["salernitana"],
            "Sampdoria": ["sampdoria"],
            "Sassuolo": ["sassuolo"],
            "Siena": ["siena"],
            "Spal": ["spal"],
            "Spezia": ["spezia"],
            "Torino": ["torino"],
            "Udinese": ["udinese"],
            "Venezia": ["venezia"],
            "Verona": ["hellas verona", "verona"],
        },
    },
    "eredivisie": {
        "clean_csv": ROOT / "data" / "eredivisie_clean.csv",
        "comp_id": "NL1",
        "aliases": {
            "AZ Alkmaar": "AZ Alkmaar",
            "Ajax": "AFC Ajax",
            "Almere City": "Almere City FC",
            "Cambuur": "SC Cambuur Leeuwarden",
            "Den Haag": "ADO Den Haag",
            "Dordrecht": "FC Dordrecht",
            "Excelsior": "Excelsior Rotterdam",
            "FC Emmen": "FC Emmen",
            "Feyenoord": "Feyenoord Rotterdam",
            "For Sittard": "Fortuna Sittard",
            "Go Ahead Eagles": "Go Ahead Eagles",
            "Graafschap": "De Graafschap Doetinchem",
            "Groningen": "FC Groningen",
            "Heerenveen": "SC Heerenveen",
            "Heracles": "Heracles Almelo",
            "NAC Breda": "NAC Breda",
            "Nijmegen": "NEC Nijmegen",
            "PSV Eindhoven": "PSV Eindhoven",
            "Roda": "Roda JC Kerkrade",
            "Sparta Rotterdam": "Sparta Rotterdam",
            "Telstar": "SC Telstar",
            "Twente": "FC Twente Enschede",
            "Utrecht": "FC Utrecht",
            "VVV Venlo": "VVV-Venlo",
            "Vitesse": "Vitesse Arnhem",
            "Volendam": "FC Volendam",
            "Waalwijk": "RKC Waalwijk",
            "Willem II": "Willem II Tilburg",
            "Zwolle": "PEC Zwolle",
        },
        "tokens": {
            "AZ Alkmaar": ["alkmaar"],
            "Ajax": ["ajax"],
            "Almere City": ["almere"],
            "Cambuur": ["cambuur"],
            "Den Haag": ["den haag"],
            "Dordrecht": ["dordrecht"],
            "Excelsior": ["excelsior"],
            "FC Emmen": ["emmen"],
            "Feyenoord": ["feyenoord"],
            "For Sittard": ["fortuna sittard", "sittard"],
            "Go Ahead Eagles": ["go ahead"],
            "Graafschap": ["graafschap"],
            "Groningen": ["groningen"],
            "Heerenveen": ["heerenveen"],
            "Heracles": ["heracles"],
            "NAC Breda": ["nac breda", "breda"],
            "Nijmegen": ["nec nijmegen", "nijmegen"],
            "PSV Eindhoven": ["psv"],
            "Roda": ["roda jc", "roda"],
            "Sparta Rotterdam": ["sparta rotterdam"],
            "Telstar": ["telstar"],
            "Twente": ["twente"],
            "Utrecht": ["utrecht"],
            "VVV Venlo": ["venlo"],
            "Vitesse": ["vitesse"],
            "Volendam": ["volendam"],
            "Waalwijk": ["waalwijk", "rkc"],
            "Willem II": ["willem ii"],
            "Zwolle": ["zwolle"],
        },
    },
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9 ]", " ", s).lower()
    return re.sub(r"\s+", " ", s).strip()


def download_file(fname: str) -> Path:
    dest = EXT_DIR / fname
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  [cache] {fname} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest
    url = R2_BASE + fname
    print(f"  [download] {fname} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = r.read()
    dest.write_bytes(data)
    print(f"  [saved] {fname} ({len(data) / 1e6:.2f} MB)")
    return dest


def map_teams_to_club_ids(teams: list[str], clubs: pd.DataFrame, cfg: dict) -> dict[str, int]:
    comp_id = cfg["comp_id"]
    c_df = clubs.copy()
    c_df["norm_name"] = c_df["name"].fillna("").map(norm)
    c_df["norm_code"] = c_df["club_code"].fillna("").map(lambda x: norm(x.replace("-", " ")))
    c_df["in_comp"] = (c_df["domestic_competition_id"] == comp_id).astype(int)
    # Sort preferring clubs in target domestic competition
    c_df = c_df.sort_values(["in_comp", "last_season"], ascending=[False, False])

    mapping: dict[str, int] = {}
    unmatched: list[str] = []

    for t in teams:
        alias_n = norm(cfg["aliases"].get(t, t))
        t_n = norm(t)
        hit = None

        # 1. Exact alias match in target comp, then global
        m = c_df[(c_df["in_comp"] == 1) & (c_df["norm_name"] == alias_n)]
        if len(m) == 0:
            m = c_df[c_df["norm_name"] == alias_n]
        if len(m) > 0:
            hit = int(m.iloc[0]["club_id"])

        # 2. Exact normalized dataset name
        if hit is None:
            m = c_df[(c_df["in_comp"] == 1) & (c_df["norm_name"] == t_n)]
            if len(m) == 0:
                m = c_df[c_df["norm_name"] == t_n]
            if len(m) > 0:
                hit = int(m.iloc[0]["club_id"])

        # 3. Token substring match (preferring target comp)
        if hit is None:
            for tok in cfg["tokens"].get(t, [t_n]):
                tok_n = norm(tok)
                if not tok_n:
                    continue
                m = c_df[(c_df["in_comp"] == 1) & (
                    c_df["norm_name"].str.contains(rf"\b{re.escape(tok_n)}\b", regex=True)
                    | c_df["norm_code"].str.contains(rf"\b{re.escape(tok_n)}\b", regex=True)
                )]
                if len(m) == 0:
                    m = c_df[
                        c_df["norm_name"].str.contains(rf"\b{re.escape(tok_n)}\b", regex=True)
                        | c_df["norm_code"].str.contains(rf"\b{re.escape(tok_n)}\b", regex=True)
                    ]
                if len(m) > 0:
                    hit = int(m.iloc[0]["club_id"])
                    break

        if hit is not None:
            mapping[t] = hit
        else:
            unmatched.append(t)

    print(f"  Team mapping: {len(mapping)}/{len(teams)} matched")
    if unmatched:
        print(f"  [WARN] Unmatched teams: {unmatched}")
    return mapping


def build_fatigue_table(
    clean_df: pd.DataFrame,
    team_to_cid: dict[str, int],
    games: pd.DataFrame,
) -> pd.DataFrame:
    cids = set(team_to_cid.values())
    # All-competition games involving any club in this league
    g_h = games[games["home_club_id"].isin(cids)][["home_club_id", "date", "competition_id"]].rename(
        columns={"home_club_id": "club_id"}
    )
    g_a = games[games["away_club_id"].isin(cids)][["away_club_id", "date", "competition_id"]].rename(
        columns={"away_club_id": "club_id"}
    )
    cg = pd.concat([g_h, g_a], ignore_index=True)
    cg["date_ns"] = cg["date"].values.astype("datetime64[D]").astype(np.int64)
    cg["is_eu"] = cg["competition_id"].isin(EUROPE_COMPS).astype(np.int8)
    cg = cg.sort_values(["club_id", "date_ns"])

    club_dates: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for cid, grp in cg.groupby("club_id"):
        club_dates[int(cid)] = (
            grp["date_ns"].to_numpy(dtype=np.int64),
            grp["is_eu"].to_numpy(dtype=np.int8),
        )

    # Unique (team, date) pairs from league clean_df
    td = pd.concat([
        clean_df[["HomeTeam", "Date"]].rename(columns={"HomeTeam": "team", "Date": "date"}),
        clean_df[["AwayTeam", "Date"]].rename(columns={"AwayTeam": "team", "Date": "date"}),
    ], ignore_index=True).drop_duplicates().sort_values(["team", "date"])

    cutoff_day = int(SNAPSHOT_CUTOFF.to_datetime64().astype("datetime64[D]").astype(np.int64))
    rows = []
    for team, d in zip(td["team"], td["date"]):
        cid = team_to_cid.get(team)
        if cid is None or cid not in club_dates:
            rows.append((team, d, cid, np.nan, np.nan, np.nan))
            continue
        d_day = int(d.to_datetime64().astype("datetime64[D]").astype(np.int64))
        if d_day > cutoff_day:
            rows.append((team, d, cid, np.nan, np.nan, np.nan))
            continue
        arr_d, arr_eu = club_dates[cid]
        idx_hi = int(np.searchsorted(arr_d, d_day, side="left"))  # strictly < d_day
        if idx_hi == 0:
            rows.append((team, d, cid, np.nan, 0.0, 0.0))
            continue
        prev_day = int(arr_d[idx_hi - 1])
        rest = float(min(max(d_day - prev_day, 0), 14))
        idx_14 = int(np.searchsorted(arr_d, d_day - 14, side="left"))
        idx_7 = int(np.searchsorted(arr_d, d_day - 7, side="left"))
        m14 = float(idx_hi - idx_14)
        eu7 = 1.0 if int(arr_eu[idx_7:idx_hi].sum()) > 0 else 0.0
        rows.append((team, d, cid, rest, m14, eu7))

    return pd.DataFrame(
        rows,
        columns=["team", "date", "club_id", "all_comp_rest_days", "matches_last_14d", "played_europe_last_7d"],
    )


def build_squad_value_table(
    clean_df: pd.DataFrame,
    team_to_cid: dict[str, int],
    apps: pd.DataFrame,
    vals: pd.DataFrame,
) -> pd.DataFrame:
    cids = set(team_to_cid.values())
    a = apps[apps["player_club_id"].isin(cids)].copy()
    a["day"] = a["date"].values.astype("datetime64[D]").astype(np.int64)
    a["mins"] = pd.to_numeric(a["minutes_played"], errors="coerce").fillna(0.0).astype(np.float32)
    a["pid"] = a["player_id"].astype(np.int64)
    a = a.sort_values(["player_club_id", "day"])

    # Pre-index player valuations ONLY for players who appeared for these clubs
    rel_pids = set(a["pid"].unique())
    v = vals[vals["player_id"].isin(rel_pids)].copy()
    v["day"] = v["date"].values.astype("datetime64[D]").astype(np.int64)
    v["mv"] = pd.to_numeric(v["market_value_in_eur"], errors="coerce").fillna(0.0).astype(np.float64)
    v = v[v["mv"] > 0].sort_values(["player_id", "day"])

    # Build fast per-player sorted arrays
    val_index: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for pid, grp in v.groupby("player_id", sort=False):
        val_index[int(pid)] = (
            grp["day"].to_numpy(dtype=np.int64),
            grp["mv"].to_numpy(dtype=np.float64),
        )

    # Pre-index appearances per club_id
    app_index: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for cid, grp in a.groupby("player_club_id", sort=False):
        app_index[int(cid)] = (
            grp["day"].to_numpy(dtype=np.int64),
            grp["pid"].to_numpy(dtype=np.int64),
            grp["mins"].to_numpy(dtype=np.float64),
        )

    td = pd.concat([
        clean_df[["HomeTeam", "Date"]].rename(columns={"HomeTeam": "team", "Date": "date"}),
        clean_df[["AwayTeam", "Date"]].rename(columns={"AwayTeam": "team", "Date": "date"}),
    ], ignore_index=True).drop_duplicates().sort_values(["team", "date"])

    cutoff_day = int(SNAPSHOT_CUTOFF.to_datetime64().astype("datetime64[D]").astype(np.int64))
    rows = []
    last_known: dict[int, tuple[float, float, int]] = {}

    for team, d in zip(td["team"], td["date"]):
        cid = team_to_cid.get(team)
        if cid is None or cid not in app_index:
            rows.append((team, d, cid, np.nan, np.nan, 0))
            continue
        d_day = int(d.to_datetime64().astype("datetime64[D]").astype(np.int64))
        eff_day = min(d_day, cutoff_day)  # carry forward snapshot strictly causally

        if d_day > cutoff_day and cid in last_known:
            top18, wavg, nply = last_known[cid]
            rows.append((team, d, cid, top18, wavg, nply))
            continue

        arr_d, arr_p, arr_m = app_index[cid]
        # strictly < eff_day for appearances
        idx_hi = int(np.searchsorted(arr_d, eff_day, side="left"))
        idx_lo = int(np.searchsorted(arr_d, eff_day - LOOKBACK_DAYS, side="left"))
        if idx_hi <= idx_lo:
            rows.append((team, d, cid, np.nan, np.nan, 0))
            continue

        pids_w = arr_p[idx_lo:idx_hi]
        mins_w = arr_m[idx_lo:idx_hi]
        # aggregate minutes per active player in window
        p_mins: dict[int, float] = {}
        for p_id, m_val in zip(pids_w, mins_w):
            pi = int(p_id)
            p_mins[pi] = p_mins.get(pi, 0.0) + float(m_val)

        mv_list = []
        mv_w_num = 0.0
        mv_w_den = 0.0
        for pi, m_tot in p_mins.items():
            vi = val_index.get(pi)
            if vi is None:
                continue
            vd, vmv = vi
            # latest valuation with val_date <= eff_day
            pos = int(np.searchsorted(vd, eff_day, side="right")) - 1
            if pos < 0:
                continue
            cur_mv = float(vmv[pos])
            mv_list.append(cur_mv)
            w_val = max(m_tot, 1.0)
            mv_w_num += cur_mv * w_val
            mv_w_den += w_val

        if not mv_list:
            rows.append((team, d, cid, np.nan, np.nan, 0))
            continue

        mv_list.sort(reverse=True)
        top18 = float(sum(mv_list[:18]))
        wavg = float(mv_w_num / mv_w_den) if mv_w_den > 0 else float(np.mean(mv_list))
        nply = int(len(mv_list))
        last_known[cid] = (top18, wavg, nply)
        rows.append((team, d, cid, top18, wavg, nply))

    return pd.DataFrame(
        rows,
        columns=["team", "date", "club_id", "squad_mv_top18", "squad_mv_weighted", "squad_mv_n_players"],
    )


def report_coverage(name: str, clean_df: pd.DataFrame, mv_df: pd.DataFrame, fat_df: pd.DataFrame):
    m = clean_df[["Date", "HomeTeam", "AwayTeam"]].copy()
    m = m.merge(
        mv_df[["team", "date", "squad_mv_top18"]].rename(columns={"team": "HomeTeam", "date": "Date", "squad_mv_top18": "h_mv"}),
        on=["HomeTeam", "Date"], how="left",
    ).merge(
        mv_df[["team", "date", "squad_mv_top18"]].rename(columns={"team": "AwayTeam", "date": "Date", "squad_mv_top18": "a_mv"}),
        on=["AwayTeam", "Date"], how="left",
    ).merge(
        fat_df[["team", "date", "all_comp_rest_days"]].rename(columns={"team": "HomeTeam", "date": "Date", "all_comp_rest_days": "h_fat"}),
        on=["HomeTeam", "Date"], how="left",
    ).merge(
        fat_df[["team", "date", "all_comp_rest_days"]].rename(columns={"team": "AwayTeam", "date": "Date", "all_comp_rest_days": "a_fat"}),
        on=["AwayTeam", "Date"], how="left",
    )
    m["has_mv"] = m["h_mv"].notna() & m["a_mv"].notna()
    m["has_fat"] = m["h_fat"].notna() & m["a_fat"].notna()
    print(f"  Coverage {name}:")
    for lbl, sub in [
        ("TRAIN (<2023-08)", m[m["Date"] < "2023-08-01"]),
        ("VAL (2023-25)   ", m[(m["Date"] >= "2023-08-01") & (m["Date"] < "2025-08-01")]),
        ("TEST (>=2025-08)", m[m["Date"] >= "2025-08-01"]),
    ]:
        print(
            f"    {lbl} n={len(sub):4d} | MV={sub['has_mv'].mean()*100:5.1f}% | Fatigue={sub['has_fat'].mean()*100:5.1f}%"
        )


def main():
    print("=== Step 1: Download Transfermarkt R2 Snapshot ===")
    paths = {f: download_file(f) for f in R2_FILES}

    print("\n=== Loading Transfermarkt CSV tables ===")
    clubs = pd.read_csv(paths["clubs.csv.gz"], compression="gzip", low_memory=False)
    games = pd.read_csv(
        paths["games.csv.gz"],
        compression="gzip",
        usecols=["game_id", "competition_id", "date", "home_club_id", "away_club_id"],
        low_memory=False,
    )
    games["date"] = pd.to_datetime(games["date"], errors="coerce")
    games = games.dropna(subset=["date", "home_club_id", "away_club_id"])
    games["home_club_id"] = games["home_club_id"].astype(np.int64)
    games["away_club_id"] = games["away_club_id"].astype(np.int64)

    vals = pd.read_csv(
        paths["player_valuations.csv.gz"],
        compression="gzip",
        usecols=["player_id", "date", "market_value_in_eur"],
        low_memory=False,
    )
    vals["date"] = pd.to_datetime(vals["date"], errors="coerce")
    vals = vals.dropna(subset=["date", "player_id", "market_value_in_eur"])

    apps = pd.read_csv(
        paths["appearances.csv.gz"],
        compression="gzip",
        usecols=["player_id", "player_club_id", "date", "minutes_played"],
        low_memory=False,
    )
    apps["date"] = pd.to_datetime(apps["date"], errors="coerce")
    apps = apps.dropna(subset=["date", "player_id", "player_club_id"])
    apps["player_club_id"] = apps["player_club_id"].astype(np.int64)

    print(f"  clubs={len(clubs)}, games={len(games)}, vals={len(vals)}, apps={len(apps)}")

    for lg_key, cfg in LEAGUE_CFG.items():
        print(f"\n=== Processing {lg_key.upper()} ===")
        clean_df = pd.read_csv(cfg["clean_csv"], parse_dates=["Date"])
        teams = sorted(set(clean_df["HomeTeam"].dropna().unique()) | set(clean_df["AwayTeam"].dropna().unique()))
        team_to_cid = map_teams_to_club_ids(teams, clubs, cfg)

        # Save mapping for audit
        pd.DataFrame(
            [{"team": t, "club_id": cid} for t, cid in sorted(team_to_cid.items())]
        ).to_csv(EXT_DIR / f"tm_club_map_{lg_key}.csv", index=False)

        fat_df = build_fatigue_table(clean_df, team_to_cid, games)
        fat_out = EXT_DIR / f"tm_fatigue_{lg_key}.csv"
        fat_df.to_csv(fat_out, index=False)
        print(f"  Saved {fat_out.name} ({len(fat_df)} rows)")

        mv_df = build_squad_value_table(clean_df, team_to_cid, apps, vals)
        mv_out = EXT_DIR / f"tm_squad_values_{lg_key}.csv"
        mv_df.to_csv(mv_out, index=False)
        print(f"  Saved {mv_out.name} ({len(mv_df)} rows)")

        report_coverage(lg_key.upper(), clean_df, mv_df, fat_df)


if __name__ == "__main__":
    main()

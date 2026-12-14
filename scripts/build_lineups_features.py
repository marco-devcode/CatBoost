#!/usr/bin/env python3
"""Download Transfermarkt game_lineups.csv.gz and build strictly causal Missing-XI features.

Caches:
  - data/external/game_lineups.csv.gz (~126 MB, already gitignored)

Outputs:
  - data/external/tm_lineup_features_seriea.csv
  - data/external/tm_lineup_features_eredivisie.csv

All features are 100% strictly causal:
  - Player minutes & G+A come from appearances.csv.gz with app_date < match_date.
  - Player market values come from player_valuations.csv.gz with val_date <= match_date.
  - xi_mv_vs_avg compares today's XI MV with the club's previous 5 league matches (shift(1)).
  - xi_continuity compares today's XI with the club's immediately previous league match.
  - ZERO Solution C features (no look-ahead Europe schedule, no league stakes).

Usage:
  py -u scripts/build_lineups_features.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = ROOT / "data" / "external"
EXT_DIR.mkdir(parents=True, exist_ok=True)

LINEUPS_URL = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/game_lineups.csv.gz"
SNAPSHOT_CUTOFF = pd.Timestamp("2026-07-06")

LEAGUES = {
    "seriea": {"clean_csv": ROOT / "data" / "serie_a_clean.csv", "comp_id": "IT1"},
    "eredivisie": {"clean_csv": ROOT / "data" / "eredivisie_clean.csv", "comp_id": "NL1"},
}


def download_lineups() -> Path:
    dest = EXT_DIR / "game_lineups.csv.gz"
    if dest.exists() and dest.stat().st_size > 10_000_000:
        print(f"  [cache] game_lineups.csv.gz ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest
    print("  [download] game_lineups.csv.gz (~126 MB) ...")
    req = urllib.request.Request(LINEUPS_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read()
    dest.write_bytes(data)
    print(f"  [saved] game_lineups.csv.gz ({len(data) / 1e6:.2f} MB)")
    return dest


def stream_filter_lineups(lineups_path: Path, target_gids: set[int]) -> pd.DataFrame:
    """Stream-read game_lineups.csv.gz in chunks keeping only IT1/NL1 starting_lineup."""
    chunks = []
    total_rows = 0
    kept_rows = 0
    for chunk in pd.read_csv(
        lineups_path,
        compression="gzip",
        usecols=["game_id", "date", "player_id", "club_id", "type"],
        chunksize=250_000,
        low_memory=False,
    ):
        total_rows += len(chunk)
        sub = chunk[
            (chunk["type"] == "starting_lineup")
            & (chunk["game_id"].isin(target_gids))
        ][["game_id", "player_id", "club_id"]].copy()
        if len(sub):
            sub["game_id"] = sub["game_id"].astype(np.int64)
            sub["player_id"] = sub["player_id"].astype(np.int64)
            sub["club_id"] = sub["club_id"].astype(np.int64)
            chunks.append(sub)
            kept_rows += len(sub)
    print(f"  Stream-filtered {total_rows:,} lineup rows -> kept {kept_rows:,} starting_lineup rows")
    if not chunks:
        return pd.DataFrame(columns=["game_id", "player_id", "club_id"])
    return pd.concat(chunks, ignore_index=True)


def match_games_to_clean(
    clean_df: pd.DataFrame,
    team_to_cid: dict[str, int],
    games_comp: pd.DataFrame,
) -> pd.DataFrame:
    """Match each league match to Transfermarkt game_id with +/-2 day tolerance."""
    g_idx: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for row in games_comp.itertuples(index=False):
        key = (int(row.home_club_id), int(row.away_club_id))
        d_day = int(pd.Timestamp(row.date).to_datetime64().astype("datetime64[D]").astype(np.int64))
        g_idx.setdefault(key, []).append((d_day, int(row.game_id)))

    gids = []
    for row in clean_df.itertuples(index=False):
        hc = team_to_cid.get(str(row.HomeTeam))
        ac = team_to_cid.get(str(row.AwayTeam))
        if hc is None or ac is None:
            gids.append(None)
            continue
        cands = g_idx.get((hc, ac))
        if not cands:
            gids.append(None)
            continue
        d_day = int(pd.Timestamp(row.Date).to_datetime64().astype("datetime64[D]").astype(np.int64))
        best_gid = None
        best_diff = 3  # allow max +/-2 days
        for gd, gid in cands:
            diff = abs(gd - d_day)
            if diff < best_diff:
                best_diff = diff
                best_gid = gid
        gids.append(best_gid)
    return gids


def build_league_lineup_features(
    lg_key: str,
    cfg: dict,
    games_all: pd.DataFrame,
    lineups_df: pd.DataFrame,
    apps_all: pd.DataFrame,
    vals_all: pd.DataFrame,
) -> None:
    print(f"\n=== Building Missing-XI features: {lg_key.upper()} ===")
    clean_df = pd.read_csv(cfg["clean_csv"], parse_dates=["Date"]).sort_values("Date", kind="mergesort").reset_index(drop=True)
    cmap_df = pd.read_csv(EXT_DIR / f"tm_club_map_{lg_key}.csv")
    team_to_cid = {str(r.team): int(r.club_id) for r in cmap_df.itertuples(index=False)}
    cids = set(team_to_cid.values())

    games_comp = games_all[games_all["competition_id"] == cfg["comp_id"]].copy()
    matched_gids = match_games_to_clean(clean_df, team_to_cid, games_comp)
    clean_df["game_id"] = matched_gids

    # Map game_id -> {(club_id): set(player_ids)}
    comp_gid_set = set(int(g) for g in matched_gids if g is not None)
    lu_sub = lineups_df[lineups_df["game_id"].isin(comp_gid_set)]
    xi_map: dict[tuple[int, int], set[int]] = {}
    for (gid, cid), grp in lu_sub.groupby(["game_id", "club_id"], sort=False):
        xi_map[(int(gid), int(cid))] = set(int(p) for p in grp["player_id"].values)

    # Check coverage by split
    def has_both_xi(row):
        if pd.isna(row.game_id):
            return False
        gid = int(row.game_id)
        hc = team_to_cid.get(str(row.HomeTeam))
        ac = team_to_cid.get(str(row.AwayTeam))
        if hc is None or ac is None:
            return False
        return len(xi_map.get((gid, hc), set())) >= 9 and len(xi_map.get((gid, ac), set())) >= 9

    cov_flags = np.array([has_both_xi(r) for r in clean_df.itertuples(index=False)])
    dates = clean_df["Date"]
    for lbl, mask in [
        ("TRAIN (<2023-08)    ", (dates < "2023-08-01").to_numpy()),
        ("VAL (2023-25)       ", ((dates >= "2023-08-01") & (dates < "2025-08-01")).to_numpy()),
        ("TEST_2526 (25-26)   ", ((dates >= "2025-08-01") & (dates <= SNAPSHOT_CUTOFF)).to_numpy()),
        ("TEST_FULL (>=25-08) ", (dates >= "2025-08-01").to_numpy()),
    ]:
        print(f"  Lineup coverage {lbl}: n={mask.sum():4d} | matched={cov_flags[mask].mean()*100:5.1f}% ({cov_flags[mask].sum()}/{mask.sum()})")

    # Pre-index strictly causal club appearances & player valuations
    a = apps_all[apps_all["player_club_id"].isin(cids)].copy()
    a["day"] = a["date"].values.astype("datetime64[D]").astype(np.int64)
    a["mins"] = pd.to_numeric(a["minutes_played"], errors="coerce").fillna(0.0).astype(np.float64)
    a["ga"] = (
        pd.to_numeric(a["goals"], errors="coerce").fillna(0.0)
        + pd.to_numeric(a["assists"], errors="coerce").fillna(0.0)
    ).astype(np.float64)
    a["pid"] = a["player_id"].astype(np.int64)
    a = a.sort_values(["player_club_id", "day"])

    rel_pids = set(a["pid"].unique()) | set(lu_sub["player_id"].unique())
    v = vals_all[vals_all["player_id"].isin(rel_pids)].copy()
    v["day"] = v["date"].values.astype("datetime64[D]").astype(np.int64)
    v["mv"] = pd.to_numeric(v["market_value_in_eur"], errors="coerce").fillna(0.0).astype(np.float64)
    v = v[v["mv"] > 0].sort_values(["player_id", "day"])

    val_index: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for pid, grp in v.groupby("player_id", sort=False):
        val_index[int(pid)] = (grp["day"].to_numpy(np.int64), grp["mv"].to_numpy(np.float64))

    app_index: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for cid, grp in a.groupby("player_club_id", sort=False):
        app_index[int(cid)] = (
            grp["day"].to_numpy(np.int64),
            grp["pid"].to_numpy(np.int64),
            grp["mins"].to_numpy(np.float64),
            grp["ga"].to_numpy(np.float64),
        )

    def get_mv(pid: int, d_day: int) -> float:
        vi = val_index.get(pid)
        if vi is None:
            return 0.0
        vd, vmv = vi
        pos = int(np.searchsorted(vd, d_day, side="right")) - 1  # val_date <= d_day
        return float(vmv[pos]) if pos >= 0 else 0.0

    # Walk chronologically per club to maintain strictly causal prev-5 xi_mv & prev XI set
    prev_xi_mv: dict[int, list[float]] = {}
    prev_xi_set: dict[int, set[int]] = {}

    def compute_club_features(cid: int, d_day: int, xi: set[int]) -> dict[str, float]:
        # 1. Today's XI total market value (using val_date <= match_date)
        xi_mvs = [get_mv(pid, d_day) for pid in xi]
        xi_mv_sum = float(sum(xi_mvs))
        xi_valid = xi_mv_sum > 0.0

        # 2. xi_mv_vs_avg (strictly shift(1) over club's previous 5 matches)
        hist_mv = prev_xi_mv.get(cid, [])
        if xi_valid and len(hist_mv) >= 1:
            avg5 = float(np.mean(hist_mv[-5:]))
            xi_mv_vs_avg = float(xi_mv_sum / avg5) if avg5 > 0 else np.nan
        else:
            xi_mv_vs_avg = np.nan

        # 3. xi_continuity (overlap with club's immediately previous match)
        p_set = prev_xi_set.get(cid)
        xi_cont = float(len(xi & p_set) / 11.0) if p_set else np.nan

        # 4. Active squad strictly BEFORE d_day (appearances.date < d_day)
        ai = app_index.get(cid)
        missing_mv = np.nan
        missing_min = np.nan
        missing_ga = np.nan
        missing_star = np.nan

        if ai is not None:
            arr_d, arr_p, arr_m, arr_ga = ai
            idx_hi = int(np.searchsorted(arr_d, d_day, side="left"))  # strictly < d_day

            # 240d window for active MV & top-2 stars
            idx_lo_240 = int(np.searchsorted(arr_d, d_day - 240, side="left"))
            if idx_hi > idx_lo_240:
                active_pids = set(int(p) for p in arr_p[idx_lo_240:idx_hi])
                squad_mvs = sorted([(get_mv(p, d_day), p) for p in active_pids], reverse=True)
                top11_mv_sum = float(sum(x[0] for x in squad_mvs[:11]))
                if top11_mv_sum > 0 and xi_valid:
                    missing_mv = float(np.clip(1.0 - xi_mv_sum / top11_mv_sum, 0.0, 1.0))
                top2 = [x[1] for x in squad_mvs[:2] if x[0] > 0]
                if top2:
                    miss_cnt = sum(1 for p in top2 if p not in xi)
                    missing_star = float(miss_cnt / len(top2))

            # 180d window for minutes share
            idx_lo_180 = int(np.searchsorted(arr_d, d_day - 180, side="left"))
            if idx_hi > idx_lo_180:
                p_mins: dict[int, float] = {}
                for pid, mv in zip(arr_p[idx_lo_180:idx_hi], arr_m[idx_lo_180:idx_hi]):
                    pi = int(pid)
                    p_mins[pi] = p_mins.get(pi, 0.0) + float(mv)
                top11_mins = float(sum(sorted(p_mins.values(), reverse=True)[:11]))
                if top11_mins >= 900.0:
                    xi_mins = float(sum(p_mins.get(p, 0.0) for p in xi))
                    missing_min = float(np.clip(1.0 - xi_mins / top11_mins, 0.0, 1.0))

            # 365d window for G+A offensive production share
            idx_lo_365 = int(np.searchsorted(arr_d, d_day - 365, side="left"))
            if idx_hi > idx_lo_365:
                p_ga: dict[int, float] = {}
                for pid, gv in zip(arr_p[idx_lo_365:idx_hi], arr_ga[idx_lo_365:idx_hi]):
                    pi = int(pid)
                    p_ga[pi] = p_ga.get(pi, 0.0) + float(gv)
                top11_ga = float(sum(sorted(p_ga.values(), reverse=True)[:11]))
                if top11_ga >= 10.0:
                    xi_ga = float(sum(p_ga.get(p, 0.0) for p in xi))
                    missing_ga = float(np.clip(1.0 - xi_ga / top11_ga, 0.0, 1.0))

        # Update club history AFTER computing pre-match features
        if xi_valid:
            prev_xi_mv.setdefault(cid, []).append(xi_mv_sum)
        if len(xi) >= 9:
            prev_xi_set[cid] = xi

        return {
            "xi_mv": xi_mv_sum if xi_valid else np.nan,
            "xi_mv_vs_avg": xi_mv_vs_avg,
            "missing_mv_share": missing_mv,
            "missing_min_share": missing_min,
            "missing_ga_share": missing_ga,
            "xi_continuity": xi_cont,
            "missing_top_star": missing_star,
        }

    out_rows = []
    for r in clean_df.itertuples(index=False):
        d_ts = pd.Timestamp(r.Date)
        d_day = int(d_ts.to_datetime64().astype("datetime64[D]").astype(np.int64))
        gid = int(r.game_id) if pd.notna(r.game_id) else None
        hc = team_to_cid.get(str(r.HomeTeam))
        ac = team_to_cid.get(str(r.AwayTeam))

        hf = None
        af = None
        if gid is not None and hc is not None:
            h_xi = xi_map.get((gid, hc))
            if h_xi and len(h_xi) >= 9:
                hf = compute_club_features(hc, d_day, h_xi)
        if gid is not None and ac is not None:
            a_xi = xi_map.get((gid, ac))
            if a_xi and len(a_xi) >= 9:
                af = compute_club_features(ac, d_day, a_xi)

        if hf is None or af is None:
            out_rows.append({
                "Date": d_ts, "HomeTeam": str(r.HomeTeam), "AwayTeam": str(r.AwayTeam),
                "xi_log_mv_diff": np.nan,
                "xi_mv_vs_avg_diff": np.nan,
                "home_xi_mv_vs_avg": hf["xi_mv_vs_avg"] if hf else np.nan,
                "away_xi_mv_vs_avg": af["xi_mv_vs_avg"] if af else np.nan,
                "missing_mv_share_diff": np.nan,
                "missing_minutes_share_diff": np.nan,
                "home_missing_min_share": hf["missing_min_share"] if hf else np.nan,
                "away_missing_min_share": af["missing_min_share"] if af else np.nan,
                "missing_ga_share_diff": np.nan,
                "home_missing_ga_share": hf["missing_ga_share"] if hf else np.nan,
                "away_missing_ga_share": af["missing_ga_share"] if af else np.nan,
                "xi_continuity_diff": np.nan,
                "missing_top_star_diff": np.nan,
            })
        else:
            xi_log_diff = (
                float(np.log((hf["xi_mv"] + 1e6) / (af["xi_mv"] + 1e6)))
                if (np.isfinite(hf["xi_mv"]) and np.isfinite(af["xi_mv"]))
                else np.nan
            )
            out_rows.append({
                "Date": d_ts, "HomeTeam": str(r.HomeTeam), "AwayTeam": str(r.AwayTeam),
                "xi_log_mv_diff": xi_log_diff,
                "xi_mv_vs_avg_diff": hf["xi_mv_vs_avg"] - af["xi_mv_vs_avg"],
                "home_xi_mv_vs_avg": hf["xi_mv_vs_avg"],
                "away_xi_mv_vs_avg": af["xi_mv_vs_avg"],
                "missing_mv_share_diff": hf["missing_mv_share"] - af["missing_mv_share"],
                "missing_minutes_share_diff": hf["missing_min_share"] - af["missing_min_share"],
                "home_missing_min_share": hf["missing_min_share"],
                "away_missing_min_share": af["missing_min_share"],
                "missing_ga_share_diff": hf["missing_ga_share"] - af["missing_ga_share"],
                "home_missing_ga_share": hf["missing_ga_share"],
                "away_missing_ga_share": af["missing_ga_share"],
                "xi_continuity_diff": hf["xi_continuity"] - af["xi_continuity"],
                "missing_top_star_diff": hf["missing_top_star"] - af["missing_top_star"],
            })

    out_df = pd.DataFrame(out_rows)
    out_path = EXT_DIR / f"tm_lineup_features_{lg_key}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved {out_path.name} ({len(out_df)} rows)")
    # Sanity stats on TEST_2526
    sub = out_df[(out_df["Date"] >= "2025-08-01") & (out_df["Date"] <= SNAPSHOT_CUTOFF)]
    print(f"  TEST_2526 non-null rates:")
    for c in [
        "xi_log_mv_diff", "xi_mv_vs_avg_diff", "missing_mv_share_diff",
        "missing_minutes_share_diff", "missing_ga_share_diff",
        "xi_continuity_diff", "missing_top_star_diff",
    ]:
        print(f"    {c:28s}: {sub[c].notna().mean()*100:5.1f}%  mean={sub[c].mean():+.4f}  std={sub[c].std():.4f}")


def main():
    lu_path = download_lineups()

    print("\n=== Loading cached Transfermarkt tables ===")
    games = pd.read_csv(
        EXT_DIR / "games.csv.gz",
        compression="gzip",
        usecols=["game_id", "competition_id", "date", "home_club_id", "away_club_id"],
        low_memory=False,
    )
    games["date"] = pd.to_datetime(games["date"], errors="coerce")
    games = games.dropna(subset=["date", "home_club_id", "away_club_id"])
    games = games[games["competition_id"].isin({"IT1", "NL1"})].copy()
    games["game_id"] = games["game_id"].astype(np.int64)
    games["home_club_id"] = games["home_club_id"].astype(np.int64)
    games["away_club_id"] = games["away_club_id"].astype(np.int64)
    target_gids = set(games["game_id"].unique())
    print(f"  Target IT1+NL1 games: {len(target_gids)}")

    lineups_df = stream_filter_lineups(lu_path, target_gids)

    apps = pd.read_csv(
        EXT_DIR / "appearances.csv.gz",
        compression="gzip",
        usecols=["player_id", "player_club_id", "date", "minutes_played", "goals", "assists"],
        low_memory=False,
    )
    apps["date"] = pd.to_datetime(apps["date"], errors="coerce")
    apps = apps.dropna(subset=["date", "player_id", "player_club_id"])
    apps["player_club_id"] = apps["player_club_id"].astype(np.int64)

    vals = pd.read_csv(
        EXT_DIR / "player_valuations.csv.gz",
        compression="gzip",
        usecols=["player_id", "date", "market_value_in_eur"],
        low_memory=False,
    )
    vals["date"] = pd.to_datetime(vals["date"], errors="coerce")
    vals = vals.dropna(subset=["date", "player_id", "market_value_in_eur"])

    for lg_key, cfg in LEAGUES.items():
        build_league_lineup_features(lg_key, cfg, games, lineups_df, apps, vals)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download Transfermarkt game_events.csv.gz and build strictly causal Open-Play vs Set-Piece tables.

Caches:
  - data/external/game_events.csv.gz (~45.5 MB, gitignored)

Outputs:
  - data/external/tm_op_sp_seriea.csv
  - data/external/tm_op_sp_eredivisie.csv

Each output file contains:
  - Match keys: Date, HomeTeam, AwayTeam
  - Per-match TARGETS (NEVER put in X! Used strictly as targets for GoalModel_C/B):
      home_op_g, away_op_g, home_sp_g, away_sp_g, home_pen_g, away_pen_g, eff_hg, eff_ag
  - Strictly CAUSAL features (all shift(1) on chronological per-team timeline):
      op_gf_e8_diff, op_ga_e8_diff, op_gd_e20_diff,
      sp_gf_e12_diff, sp_ga_e12_diff, sp_gd_e25_diff,
      sp_matchup_home, sp_matchup_away, sp_matchup_diff,
      op_xg_for_e10_diff, op_xg_ag_e10_diff, op_xgd_e15_diff,
      sp_xg_for_e15_diff, sp_xg_ag_e15_diff, sp_xgd_e20_diff, sp_share_diff

Usage:
  py -u scripts/build_openplay_setpiece.py
"""
from __future__ import annotations

import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EXT_DIR = DATA_DIR / "external"
EXT_DIR.mkdir(parents=True, exist_ok=True)

EVENTS_URL = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/game_events.csv.gz"
SNAPSHOT_CUTOFF = pd.Timestamp("2026-07-06")
TRAIN_CUTOFF = pd.Timestamp("2023-08-01")

LEAGUES = {
    "seriea": {
        "clean_csv": DATA_DIR / "serie_a_clean.csv",
        "raw_csv": DATA_DIR / "serie_a_raw.csv",
        "comp_id": "IT1",
    },
    "eredivisie": {
        "clean_csv": DATA_DIR / "eredivisie_clean.csv",
        "raw_csv": DATA_DIR / "eredivisie_raw.csv",
        "comp_id": "NL1",
    },
}

SET_PIECE_KEYWORDS = (
    "corner",
    "free kick",
    "free-kick",
    "direct free",
    "indirect free",
    "throw-in",
)


def _norm_key_team(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9 ]", " ", s).lower()
    return re.sub(r"\s+", " ", s).strip()


def download_events() -> Path:
    dest = EXT_DIR / "game_events.csv.gz"
    if dest.exists() and dest.stat().st_size > 10_000_000:
        print(f"  [cache] game_events.csv.gz ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest
    print("  [download] game_events.csv.gz (~45.5 MB) ...")
    req = urllib.request.Request(EVENTS_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=240) as r:
        data = r.read()
    dest.write_bytes(data)
    print(f"  [saved] game_events.csv.gz ({len(data) / 1e6:.2f} MB)")
    return dest


def classify_goal(desc: str) -> str:
    d = str(desc or "").lower()
    if "penalty" in d and "missed" not in d:
        return "pen"
    for kw in SET_PIECE_KEYWORDS:
        if kw in d:
            return "sp"
    return "op"


def stream_filter_goal_events(events_path: Path, target_gids: set[int]) -> pd.DataFrame:
    chunks = []
    total_rows = 0
    kept_rows = 0
    for chunk in pd.read_csv(
        events_path,
        compression="gzip",
        usecols=["game_id", "type", "club_id", "description"],
        chunksize=250_000,
        low_memory=False,
    ):
        total_rows += len(chunk)
        sub = chunk[(chunk["type"] == "Goals") & (chunk["game_id"].isin(target_gids))].copy()
        if len(sub):
            sub["game_id"] = sub["game_id"].astype(np.int64)
            sub["club_id"] = pd.to_numeric(sub["club_id"], errors="coerce").fillna(-1).astype(np.int64)
            sub["bucket"] = sub["description"].map(classify_goal)
            chunks.append(sub[["game_id", "club_id", "bucket", "description"]])
            kept_rows += len(sub)
    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["game_id", "club_id", "bucket", "description"])
    print(f"  Stream-filtered {total_rows:,} event rows -> kept {kept_rows:,} IT1+NL1 goal rows")
    if len(df):
        vc = df["bucket"].value_counts()
        tot = float(len(df))
        print(
            f"  Goal bucket distribution: "
            f"Open-Play={vc.get('op', 0)} ({vc.get('op', 0)/tot*100:.1f}%) | "
            f"Set-Piece={vc.get('sp', 0)} ({vc.get('sp', 0)/tot*100:.1f}%) | "
            f"Penalty={vc.get('pen', 0)} ({vc.get('pen', 0)/tot*100:.1f}%)"
        )
    return df[["game_id", "club_id", "bucket"]]


def match_games_to_clean(clean_df: pd.DataFrame, team_to_cid: dict[str, int], games_comp: pd.DataFrame) -> list:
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
        best_gid, best_diff = None, 3
        for gd, gid in cands:
            diff = abs(gd - d_day)
            if diff < best_diff:
                best_diff = diff
                best_gid = gid
        gids.append(best_gid)
    return gids


def merge_non_odds_shots_corners(clean_df: pd.DataFrame, raw_path: Path) -> pd.DataFrame:
    df = clean_df.copy()
    raw = pd.read_csv(raw_path, low_memory=False)
    keep = ["Date", "HomeTeam", "AwayTeam"] + [c for c in ["HS", "AS", "HST", "AST", "HC", "AC"] if c in raw.columns]
    r = raw[keep].copy()
    r["Date"] = pd.to_datetime(r["Date"], dayfirst=True, errors="coerce")
    r = r.dropna(subset=["Date", "HomeTeam", "AwayTeam"])
    r["_k"] = r["Date"].dt.strftime("%Y-%m-%d") + "|" + r["HomeTeam"].map(_norm_key_team) + "|" + r["AwayTeam"].map(_norm_key_team)
    r = r.drop_duplicates(subset=["_k"], keep="first")

    df["_k"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d") + "|" + df["HomeTeam"].map(_norm_key_team) + "|" + df["AwayTeam"].map(_norm_key_team)
    cols = [c for c in ["HS", "AS", "HST", "AST", "HC", "AC"] if c in r.columns]
    df = df.merge(r[["_k"] + cols], on="_k", how="left").drop(columns=["_k"])
    for c in ["HS", "AS", "HST", "AST", "HC", "AC"]:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    return df


def build_league_op_sp(lg_key: str, cfg: dict, games_all: pd.DataFrame, events_df: pd.DataFrame) -> None:
    print(f"\n=== Building Open-Play / Set-Piece table: {lg_key.upper()} ===")
    clean_df = pd.read_csv(cfg["clean_csv"], parse_dates=["Date"]).sort_values("Date", kind="mergesort").reset_index(drop=True)
    clean_df = merge_non_odds_shots_corners(clean_df, cfg["raw_csv"])

    cmap_df = pd.read_csv(EXT_DIR / f"tm_club_map_{lg_key}.csv")
    team_to_cid = {str(r.team): int(r.club_id) for r in cmap_df.itertuples(index=False)}
    games_comp = games_all[games_all["competition_id"] == cfg["comp_id"]].copy()
    clean_df["game_id"] = match_games_to_clean(clean_df, team_to_cid, games_comp)

    # Aggregate goal counts by (game_id, club_id, bucket)
    gids_set = set(int(g) for g in clean_df["game_id"].dropna().unique())
    ev = events_df[events_df["game_id"].isin(gids_set)]
    ev_counts: dict[tuple[int, int, str], int] = {}
    for (gid, cid, bkt), cnt in ev.groupby(["game_id", "club_id", "bucket"]).size().items():
        ev_counts[(int(gid), int(cid), str(bkt))] = int(cnt)

    n = len(clean_df)
    h_op = np.full(n, np.nan)
    a_op = np.full(n, np.nan)
    h_sp = np.full(n, np.nan)
    a_sp = np.full(n, np.nan)
    h_pen = np.full(n, np.nan)
    a_pen = np.full(n, np.nan)
    matched = np.zeros(n, dtype=bool)

    for i, r in enumerate(clean_df.itertuples(index=False)):
        if pd.isna(r.game_id):
            continue
        gid = int(r.game_id)
        hc = team_to_cid.get(str(r.HomeTeam))
        ac = team_to_cid.get(str(r.AwayTeam))
        if hc is None or ac is None:
            continue
        matched[i] = True
        h_op[i] = float(ev_counts.get((gid, hc, "op"), 0))
        h_sp[i] = float(ev_counts.get((gid, hc, "sp"), 0))
        h_pen[i] = float(ev_counts.get((gid, hc, "pen"), 0))
        a_op[i] = float(ev_counts.get((gid, ac, "op"), 0))
        a_sp[i] = float(ev_counts.get((gid, ac, "sp"), 0))
        a_pen[i] = float(ev_counts.get((gid, ac, "pen"), 0))

    dates = pd.to_datetime(clean_df["Date"])
    for lbl, mask in [
        ("TRAIN (<2023-08)  ", (dates < "2023-08-01").to_numpy()),
        ("VAL (2023-25)     ", ((dates >= "2023-08-01") & (dates < "2025-08-01")).to_numpy()),
        ("TEST_2526 (25-26) ", ((dates >= "2025-08-01") & (dates <= SNAPSHOT_CUTOFF)).to_numpy()),
    ]:
        print(f"  Event coverage {lbl}: n={mask.sum():4d} | matched={matched[mask].mean()*100:5.1f}% ({matched[mask].sum()}/{mask.sum()})")

    # Build base npxG (Serie A Understat) or synthetic sXG (Eredivisie) for OP/SP xG split
    fthg = clean_df["FTHG"].to_numpy(dtype=float)
    ftag = clean_df["FTAG"].to_numpy(dtype=float)

    tr_mask = (dates < TRAIN_CUTOFF).to_numpy()
    # Synthetic xG (training-only Ridge from HS/HST/HC)
    sxg_h = fthg.copy()
    sxg_a = ftag.copy()
    valid_tr_sxg = tr_mask & clean_df[["HS", "HST", "HC", "AS", "AST", "AC"]].notna().all(axis=1).to_numpy()
    if valid_tr_sxg.sum() >= 200:
        Xs_tr = pd.concat([
            clean_df.loc[valid_tr_sxg, ["HS", "HST", "HC"]].rename(columns={"HS": "S", "HST": "ST", "HC": "C"}),
            clean_df.loc[valid_tr_sxg, ["AS", "AST", "AC"]].rename(columns={"AS": "S", "AST": "ST", "AC": "C"}),
        ], ignore_index=True).to_numpy(float)
        ys_tr = np.concatenate([fthg[valid_tr_sxg], ftag[valid_tr_sxg]])
        reg_sxg = Ridge(alpha=50.0).fit(Xs_tr, ys_tr)
        vh = clean_df[["HS", "HST", "HC"]].notna().all(axis=1).to_numpy()
        va = clean_df[["AS", "AST", "AC"]].notna().all(axis=1).to_numpy()
        if vh.any():
            sxg_h[vh] = np.clip(reg_sxg.predict(clean_df.loc[vh, ["HS", "HST", "HC"]].to_numpy(float)), 0.05, 6.0)
        if va.any():
            sxg_a[va] = np.clip(reg_sxg.predict(clean_df.loc[va, ["AS", "AST", "AC"]].to_numpy(float)), 0.05, 6.0)

    # Denoised match target eff_hg / eff_ag (Serie A uses Understat npxG when available)
    base_xg_h = sxg_h.copy()
    base_xg_a = sxg_a.copy()
    eff_hg = 0.50 * sxg_h + 0.50 * fthg
    eff_ag = 0.50 * sxg_a + 0.50 * ftag
    if lg_key == "seriea" and (DATA_DIR / "understat_seriea.csv").exists():
        um = pd.read_csv(DATA_DIR / "understat_seriea.csv")
        um["date"] = pd.to_datetime(um["date"], errors="coerce")
        um = um.dropna(subset=["date", "home", "away"])
        um["_k"] = um["date"].dt.strftime("%Y-%m-%d") + "|" + um["home"].map(_norm_key_team) + "|" + um["away"].map(_norm_key_team)
        um = um.drop_duplicates(subset=["_k"], keep="first")
        ck = dates.dt.strftime("%Y-%m-%d") + "|" + clean_df["HomeTeam"].map(_norm_key_team) + "|" + clean_df["AwayTeam"].map(_norm_key_team)
        m_xg = pd.DataFrame({"_k": ck.values}).merge(um[["_k", "npxG_home", "npxG_away", "xG_home", "xG_away"]], on="_k", how="left")
        nh = pd.to_numeric(m_xg["npxG_home"], errors="coerce").to_numpy()
        na = pd.to_numeric(m_xg["npxG_away"], errors="coerce").to_numpy()
        xh = np.where(nh > 0, nh, pd.to_numeric(m_xg["xG_home"], errors="coerce").to_numpy())
        xa = np.where(na > 0, na, pd.to_numeric(m_xg["xG_away"], errors="coerce").to_numpy())
        base_xg_h = np.where(np.isfinite(xh), xh, sxg_h)
        base_xg_a = np.where(np.isfinite(xa), xa, sxg_a)
        eff_hg = np.where(np.isfinite(xh), 0.55 * xh + 0.45 * fthg, eff_hg)
        eff_ag = np.where(np.isfinite(xa), 0.55 * xa + 0.45 * ftag, eff_ag)

    # First-pass chronological per-team timeline for Open-Play/Set-Piece Goals EWMAs
    h_df = pd.DataFrame({
        "row_idx": np.arange(n), "Date": dates, "team": clean_df["HomeTeam"].astype(str), "is_home": 1,
        "op_gf": h_op, "op_ga": a_op, "sp_gf": h_sp, "sp_ga": a_sp,
        "cor": clean_df["HC"].to_numpy(float), "base_xg_f": base_xg_h, "base_xg_a": base_xg_a,
    })
    a_df = pd.DataFrame({
        "row_idx": np.arange(n), "Date": dates, "team": clean_df["AwayTeam"].astype(str), "is_home": 0,
        "op_gf": a_op, "op_ga": h_op, "sp_gf": a_sp, "sp_ga": h_sp,
        "cor": clean_df["AC"].to_numpy(float), "base_xg_f": base_xg_a, "base_xg_a": base_xg_h,
    })
    apps = pd.concat([h_df, a_df], ignore_index=True).sort_values(["team", "Date", "row_idx"], kind="mergesort").reset_index(drop=True)
    g = apps.groupby("team", sort=False)

    # Strictly causal shifted EWMAs on Goals
    for col, spans in [("op_gf", (8, 20)), ("op_ga", (8, 20)), ("sp_gf", (12, 25)), ("sp_ga", (12, 25))]:
        sh = g[col].shift(1)
        for sp in spans:
            apps[f"{col}_e{sp}"] = sh.groupby(apps["team"], sort=False).transform(lambda s: s.ewm(span=sp, min_periods=1).mean())

    # Training-only Ridge estimating match-level sp_xg from (Corners, causal prior sp_gf_e25)
    sp_prior = np.nan_to_num(apps["sp_gf_e25"].to_numpy(dtype=float), nan=0.28)
    cor_med = apps.loc[apps["Date"] < TRAIN_CUTOFF, "cor"].dropna().median()
    cor_med = float(cor_med) if np.isfinite(cor_med) else 5.0
    cor_arr = np.nan_to_num(apps["cor"].to_numpy(dtype=float), nan=cor_med)
    tr_app = (apps["Date"] < TRAIN_CUTOFF).to_numpy() & apps["sp_gf"].notna().to_numpy()
    X_sp = np.column_stack([cor_arr, sp_prior])
    y_sp = apps["sp_gf"].to_numpy(dtype=float)
    reg_sp = Ridge(alpha=20.0).fit(X_sp[tr_app], y_sp[tr_app])
    apps["sp_xg_f"] = np.clip(reg_sp.predict(X_sp), 0.02, 2.5)
    apps["op_xg_f"] = np.maximum(0.05, apps["base_xg_f"].to_numpy(float) - apps["sp_xg_f"].to_numpy(float))

    # Map opponent's sp_xg_f and op_xg_f back as sp_xg_a / op_xg_a via row_idx
    opp_h = apps[apps["is_home"] == 1].set_index("row_idx")[["sp_xg_f", "op_xg_f"]]
    opp_a = apps[apps["is_home"] == 0].set_index("row_idx")[["sp_xg_f", "op_xg_f"]]
    apps["sp_xg_a"] = np.where(
        apps["is_home"] == 1,
        apps["row_idx"].map(opp_a["sp_xg_f"]).to_numpy(float),
        apps["row_idx"].map(opp_h["sp_xg_f"]).to_numpy(float),
    )
    apps["op_xg_a"] = np.where(
        apps["is_home"] == 1,
        apps["row_idx"].map(opp_a["op_xg_f"]).to_numpy(float),
        apps["row_idx"].map(opp_h["op_xg_f"]).to_numpy(float),
    )
    apps["op_xgd"] = apps["op_xg_f"] - apps["op_xg_a"]
    apps["sp_xgd"] = apps["sp_xg_f"] - apps["sp_xg_a"]
    apps["sp_share"] = apps["sp_xg_f"] / np.maximum(apps["op_xg_f"] + apps["sp_xg_f"], 0.1)

    # Strictly causal shifted EWMAs on OP/SP xG
    g2 = apps.groupby("team", sort=False)
    for col, spans in [
        ("op_xg_f", (10,)), ("op_xg_a", (10,)), ("op_xgd", (15,)),
        ("sp_xg_f", (15,)), ("sp_xg_a", (15,)), ("sp_xgd", (20,)),
        ("sp_share", (20,)),
    ]:
        sh = g2[col].shift(1)
        for sp in spans:
            apps[f"{col}_e{sp}"] = sh.groupby(apps["team"], sort=False).transform(lambda s: s.ewm(span=sp, min_periods=1).mean())

    hh = apps[apps["is_home"] == 1].set_index("row_idx").reindex(np.arange(n))
    aa = apps[apps["is_home"] == 0].set_index("row_idx").reindex(np.arange(n))

    out = pd.DataFrame({
        "Date": dates,
        "HomeTeam": clean_df["HomeTeam"].astype(str),
        "AwayTeam": clean_df["AwayTeam"].astype(str),
        # Match targets (SEPARATE from X!)
        "home_op_g": h_op,
        "away_op_g": a_op,
        "home_sp_g": h_sp,
        "away_sp_g": a_sp,
        "home_pen_g": h_pen,
        "away_pen_g": a_pen,
        "eff_hg": np.clip(eff_hg, 0.0, 10.0),
        "eff_ag": np.clip(eff_ag, 0.0, 10.0),
        # Strictly causal OP/SP Goals features
        "op_gf_e8_diff": (hh["op_gf_e8"] - aa["op_gf_e8"]).to_numpy(),
        "op_ga_e8_diff": (hh["op_ga_e8"] - aa["op_ga_e8"]).to_numpy(),
        "op_gd_e20_diff": ((hh["op_gf_e20"] - hh["op_ga_e20"]) - (aa["op_gf_e20"] - aa["op_ga_e20"])).to_numpy(),
        "sp_gf_e12_diff": (hh["sp_gf_e12"] - aa["sp_gf_e12"]).to_numpy(),
        "sp_ga_e12_diff": (hh["sp_ga_e12"] - aa["sp_ga_e12"]).to_numpy(),
        "sp_gd_e25_diff": ((hh["sp_gf_e25"] - hh["sp_ga_e25"]) - (aa["sp_gf_e25"] - aa["sp_ga_e25"])).to_numpy(),
        # Tactical Set-Piece Matchup interactions
        "sp_matchup_home": (hh["sp_gf_e25"] * aa["sp_ga_e25"]).to_numpy(),
        "sp_matchup_away": (aa["sp_gf_e25"] * hh["sp_ga_e25"]).to_numpy(),
        "sp_matchup_diff": (hh["sp_gf_e25"] * aa["sp_ga_e25"] - aa["sp_gf_e25"] * hh["sp_ga_e25"]).to_numpy(),
        # Strictly causal OP/SP xG features
        "op_xg_for_e10_diff": (hh["op_xg_f_e10"] - aa["op_xg_f_e10"]).to_numpy(),
        "op_xg_ag_e10_diff": (hh["op_xg_a_e10"] - aa["op_xg_a_e10"]).to_numpy(),
        "op_xgd_e15_diff": (hh["op_xgd_e15"] - aa["op_xgd_e15"]).to_numpy(),
        "sp_xg_for_e15_diff": (hh["sp_xg_f_e15"] - aa["sp_xg_f_e15"]).to_numpy(),
        "sp_xg_ag_e15_diff": (hh["sp_xg_a_e15"] - aa["sp_xg_a_e15"]).to_numpy(),
        "sp_xgd_e20_diff": (hh["sp_xgd_e20"] - aa["sp_xgd_e20"]).to_numpy(),
        "sp_share_diff": (hh["sp_share_e20"] - aa["sp_share_e20"]).to_numpy(),
    })
    out_path = EXT_DIR / f"tm_op_sp_{lg_key}.csv"
    out.to_csv(out_path, index=False)
    print(f"  Saved {out_path.name} ({len(out)} rows)")


def main():
    ev_path = download_events()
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

    events_df = stream_filter_goal_events(ev_path, target_gids)
    for lg_key, cfg in LEAGUES.items():
        build_league_op_sp(lg_key, cfg, games, events_df)


if __name__ == "__main__":
    main()

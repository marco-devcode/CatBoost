export interface MatchPrediction {
  home: string;
  away: string;
  date: string;
  prob: { H: number; D: number; A: number };
  pred: "H" | "D" | "A";
  risultato?: string;
  esito?: "H" | "D" | "A";
  ok?: boolean;
  // Quote bookmaker (1X2) — solo se la fonte le porta (football-data)
  bm?: { H: number; D: number; A: number } | null;
  // Probabilità bookmaker normalizzate (overround rimosso)
  bm_prob?: { H: number; D: number; A: number } | null;
  // Suggerimento Kelly sulla giocata con edge migliore (solo future)
  kelly?: {
    pick: "H" | "D" | "A";
    model_p: number;
    odd: number;
    stake_pct: number;
  } | null;
  // Feature usate dal modello (per trasparenza), in ordine FEATURE_ORDER.
  // Il valore puo' essere null: il valore mancante (squadra con meno di 5
  // partite con statistiche) non e' rappresentabile in JSON come NaN, quindi
  // la pipeline lo scrive come null.
  features?: Record<string, number | null>;
  // Dual-Model Pure No-Prior: stima gol attesi XGBoost + consenso 1X2/Gol
  goals?: {
    lam_h: number;
    lam_a: number;
    over25: number;
    btts: number;
  };
  consensus?: {
    argmax_agree: boolean;
    pred_1x2: string;
    pred_goals: string;
  };
  prematch_lineup?: Record<string, unknown>;
}

export interface KellyBet {
  n: number;
  giornata?: string;
  home: string;
  away: string;
  date: string;
  pick: "H" | "D" | "A";
  pick_label: "Casa" | "Pareggio" | "Trasferta";
  odd: number;
  model_p: number;
  bm_p: number;
  // Passaggi del sizing dinamico (src/kelly_dynamic.py), esposti per puntata.
  full_kelly_pct: number | null;
  c_dynamic: number | null;
  max_cap_pct: number | null;
  capped: boolean;
  kelly_pct: number;
  stake: number;
  esito?: "H" | "D" | "A";
  win: boolean;
  payout: number;
  delta: number;
  bankroll_dopo: number;
  model_p_1x2?: number;
  model_p_goals?: number;
  consensus_agree?: boolean;
}

export interface KellySummary {
  bankroll_iniziale: number;
  bankroll_finale: number;
  profitto: number;
  roi_pct: number;
  scommesse: number;
  vinte?: number;
  perse?: number;
  stake_totale_pct: number;
  // Kelly dinamico: non esiste una frazione unica, la quota decide quanto
  // Kelly pieno si prende (c_dynamic) entro un hard cap. `fraction` e' stata
  // sostituita da questi parametri.
  mode: "dinamico" | "consenso_v2";
  odds_thresholds: [number, number, number];
  c_dynamic: [number, number, number, number];
  cap_odds_threshold: number;
  max_caps_pct: [number, number];
  /** Puntate troncate dal MAX_CAP (in predict_fixtures) */
  capped?: number;
  /** Puntate troncate dal MAX_CAP (in evaluate.py) */
  n_troncate_al_cap?: number;
  consensus_rule?: string;
  sizing_mode?: string;
  yield_pct?: number;
  max_drawdown_pct?: number;
  braked_count?: number;
  // Dettaglio di ogni puntata effettivamente simulata
  scommesse_dettaglio?: KellyBet[];
}

export interface PredictionsData {
  meta: {
    last_update: string;
    stagione: string;
    // Campionato: presente da quando il repo serve piu' leghe. Il JSON e'
    // per lega (predictions_<lega>.json) e questo campo identifica quale.
    league?: string;
    league_name?: string;
    ultima_giornata_giocata?: number;
    prossima_giornata?: number;
    nota?: string;
    fonte?: string;
    model_rps?: number;
    bookmaker_rps?: number;
    beats_bookmaker_rps?: boolean;
    architecture?: string;
    kelly?: KellySummary;
  };
  stats: { corrette: number; total: number };
  giornate: Record<string, MatchPrediction[]>;
}

/** Campionato selezionabile in UI. I JSON sono uno per lega. */
export interface LeagueOption {
  key: string;
  name: string;
  json: string;
}

# Dual-Model Pure No-Prior: Predizioni Serie A ed Eredivisie

Sistema probabilistico per la previsione dei risultati calcistici e la simulazione di value bet contro **Bet365** su **Serie A** ed **Eredivisie**, con dashboard **Next.js** deployata su **Vercel**.

Caratteristica principale: **zero quote di mercato in input nei modelli predittivi**. Tutte le stime nascono esclusivamente da dati calcistici storici, statistiche avanzate e segnali esterni rigorosamente causali (nessun leakage temporale, nessuna feature di look-ahead).

---

## Architettura Dual-Model Pure No-Prior

Il sistema affianca due modelli indipendenti e ne combina le probabilita `1X2` (media 50/50 per il pronostico pubblicato) e il consenso sul valore atteso per il portafoglio Kelly:

1. **Modello 1 (`1X2_Ensemble_4Fam`)**: blend convesso RPS-ottimale di 4 famiglie distinte:
   - **Dixon-Coles walk-forward mensile causale** (`L-BFGS-B` con gradiente analitico, mezza vita 1.5 anni)
   - **Ordinal Cumulative Logistic Regression** (proportional odds, ottimizzata per RPS)
   - **CatBoost MultiClass** (bag 5-seed regolarizzato)
   - **HistGradientBoostingClassifier** (alberi ad istogramma asimmetrici)
   - Feature set: **79 feature** in Serie A (`G2+ab3_missing_mv`) e **72 feature** in Eredivisie (`G3_AB`).

2. **Modello 2 (`XGB_4_Pure_Blend`, Goals Matrix)**: motore puro **XGBoost Poisson** addestrato da zero su feature asimmetriche **attacco vs difesa** (`74` feature in Serie A, `62` in Eredivisie):
   - `XGB_1_Separate_Poisson` (modelli separati casa e trasferta)
   - `XGB_2_Unified_2x_Poisson` (modello unificato su `2*N` righe squadra-partita)
   - `XGB_3_Unified_2x_HybridXG` (target denoisato gol + xG sintetici / npxG)
   - Conversione dei gol attesi `(lam_h, lam_a)` in matrice punteggi **Poisson-Dixon-Coles** calibrata per ottenere `1X2`, `Over 2.5` e `BTTS`.

### Fonti dati causali (zero quote)
- **football-data.co.uk**: risultati, gol, tiri, tiri in porta, angoli, cartellini ed espulsioni storiche.
- **Transfermarkt**: valori di mercato delle rose (`Top-18 MV`), fatica reale multi-competizione degli ultimi 7/14 giorni, formazioni e assenze **Missing-XI** (Soluzioni A/B), eventi Open-Play vs Set-Piece.
- **Understat** (Serie A): `npxG`, `npxGA`, `xPTS`, `PPDA`, `deep` e finishing luck con EWMA shiftate.
- **API-Football** (opzionale, live pre-match via `API_FOOTBALL_KEY`): verifica formazioni ufficiali e infortuni ~45-75 min prima del calcio d'inizio (Soluzione D, `scripts/prematch_lineup_check.py`).

---

## Consensus Kelly v2

Il modulo di sizing (`src/dual_model.py` + `src/kelly_v2.py`) sostituisce il vecchio Kelly singolo:

- **Regola `Consensus_B_BothEV`**: la scommessa viene simulata solo quando **entrambi** i modelli (`1X2_Ensemble_4Fam` e `XGB_4_Pure_Blend`) rilevano un valore atteso positivo sulla stessa giocata.
- **Probabilita conservativa**: `p_min = min(p_1x2, p_gol)` con incertezza epistemica stimata dalla divergenza tra i due modelli.
- **Shrinkage Baker-McHale**: `s1_baker_mchale` oppure `s3_soft_bl` (selezionato rigorosamente su validazione `2023-2025`), con cap singola puntata al **2.5%**.
- **Turnover Brake**: blocco o riduzione automatica dello stake in presenza di rotazione pesante / assenze importanti (`missing_min_share >= 25%` o `xi_mv_vs_avg <= 0.85`).
- **Normalizzazione di giornata**: esposizione massima complessiva limitata al **6%** del bankroll su cluster temporali di 3 giorni (applicata sia sul backtest sia sulle partite future).

---

## Risultati verificati

### 1. Test set storico intatto (`TEST_2526`, 2025-08-01 .. 2026-07-06)

| Campionato | Gare | RPS Blend (scala repo / 2-soglie) | RPS Bet365 (repo / 2-soglie) | Acc Blend (Consenso) | Gol MAE / O2.5 / BTTS | Kelly v2 ROI / Yield / Max DD |
|---|---:|---:|---:|---:|---:|---|
| **Serie A** | 380 | `0.1331` / `0.19958` | `0.1310` / `0.19657` | `53.68%` (`93.42%`, acc `54.08%`) | `1.2638` / `53.16%` / `46.58%` | `-3.29%` / `-12.42%` / `5.84%` (`52` bet, `15` bloccate) |
| **Eredivisie** | 306 | `0.1316` / `0.19734` | `0.1297` / `0.19461` | `50.65%` (`94.12%`, acc `51.39%`) | `1.2926` / `61.76%` / `63.07%` | **`+0.14%`** / **`+9.02%`** / **`0.59%`** (`43` bet, `0` cap, `6` bloccate) |

### 2. Stagione live 26/27 (100% out-of-sample, modelli live addestrati su `< 2026-08-01`)

| Campionato | Giocate con quote | Accuracy | RPS Modello vs Bet365 | Consensus Kelly v2 (`consenso_v2`) |
|---|---:|---:|---:|---|
| **Serie A** | `127/127` | **`63%` (`80/127`)** | `0.1218` vs `0.1202` | `38` bet, `€966.10` (`ROI -3.4%`, `Yield -18.8%`, `DD 8.07%`) |
| **Eredivisie** | `134/134` | `49%` (`65/134`) | **`0.1375` vs `0.1388` (batte Bet365)** | `26` bet, **`€1002.34`** (`ROI +0.2%`, `Yield +31.2%`, `DD 0.24%`) |

---

## Struttura del repository

```text
CatBoost/
├── src/
│   ├── no_prior_engine.py     # Feature engine causale zero-quote (DC, Pi, Elo, EWMA, TM, Understat)
│   ├── no_prior_models.py     # 1X2_Ensemble_4Fam (DC, Ordinal LogReg, CatBoost 5-seed, HistGBM)
│   ├── xgb_goals_model.py     # XGBoost Poisson asimmetrico + matrice Poisson-DC
│   ├── dual_model.py          # Bundle Dual-Model, Consensus_B_BothEV, turnover brake, cap 6%/3g
│   ├── kelly_v2.py            # Sizing Baker-McHale e normalizzazione portafoglio
│   ├── lineups_client.py      # Client API-Football v3 (Stage 2 pre-match)
│   ├── model.py               # Training legacy .cbm + training/salvataggio models/dual_<lega>.pkl
│   ├── evaluate.py            # Report finale JSON/MD coerente con Dual-Model e Consensus Kelly v2
│   └── predict_fixtures.py    # Generazione webapp/public/predictions_<lega>.json (con fallback locale)
├── scripts/
│   ├── download_external_data.py   # Scarico dataset Transfermarkt R2 (gitignored in data/external/)
│   ├── build_lineups_features.py   # Costruzione feature causali Starting-XI / Missing-XI (A/B)
│   ├── build_openplay_setpiece.py  # Eventi Open-Play vs Set-Piece (target separati per HybridXG)
│   ├── prematch_lineup_check.py    # Check formazioni ufficiali live e freno turnover idempotente
│   └── test_*.py                   # Suite di 11 test automatici
├── webapp/                    # Dashboard Next.js 15 (/, /kelly, /modello)
└── .github/workflows/
    ├── pipeline.yml           # Pipeline completa lun/gio 06:00 UTC + suite test
    ├── daily-update.yml       # Aggiornamento quotidiano quote/risultati 00:00 UTC
    └── prematch-lineups.yml   # Controllo formazioni ufficiali live pre-partita
```

---

## Automazione GitHub Actions

- **`pipeline.yml`**: ogni lunedi e giovedi alle `06:00 UTC`, esegue download, cleaning, ratings, feature engineering, cache `data/external`, aggiornamento non bloccante Transfermarkt/lineups/open-play, training (`model.py`), valutazione (`evaluate.py`), generazione predizioni (`predict_fixtures.py`) e l'intera suite `scripts/test_*.py`.
- **`daily-update.yml`**: ogni giorno alle `00:00 UTC` (timeout `60` min), aggiorna `webapp/public/predictions_*.json` con gli ultimi risultati e quote pre-partita.
- **`prematch-lineups.yml`**: controlla le partite imminenti nei weekend con `API_FOOTBALL_KEY` (se il secret non e impostato esce con `0` senza modificare i JSON).

Secret richiesti su GitHub per funzionalita live complete:
- `THEODDSAPI_KEY`: quote pre-partita per le giornate future.
- `API_FOOTBALL_KEY`: formazioni ufficiali e infortuni pre-match (Soluzione D).

---

## Esecuzione locale e test

```powershell
# 1. Dipendenze Python (include xgboost, catboost, scikit-learn, scipy, pandas, numpy)
pip install -r requirements.txt

# 2. Dati esterni Transfermarkt (salvati in data/external/, esclusi da Git)
py scripts/download_external_data.py
py scripts/build_lineups_features.py
py scripts/build_openplay_setpiece.py

# 3. Training, valutazione e predizioni (es. Serie A; ripeti con eredivisie)
py -u src/model.py --league seriea
$env:LEAGUE='seriea'; py -u src/evaluate.py
py -u src/predict_fixtures.py --league seriea

# 4. Suite di test (11/11)
Get-ChildItem scripts/test_*.py | ForEach-Object { py $_.FullName; if ($LASTEXITCODE -ne 0) { exit 1 } }

# 5. Webapp Next.js
cd webapp
npm install
npm run dev      # http://localhost:3000
npm run build    # verifica build e tipi TypeScript
```

*Stime statistiche sperimentali basate su dati pubblici: non costituiscono consiglio di scommessa.*

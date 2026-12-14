# Dashboard Predizioni: Serie A ed Eredivisie

Dashboard mobile-first in **Next.js 15** che pubblica le previsioni giornata per giornata di **Serie A** ed **Eredivisie** (stagione 26/27), generate dalla pipeline **Dual-Model Pure No-Prior** (`1X2_Ensemble_4Fam` + `XGB_4_Pure_Blend`) con **Consensus Kelly v2**.

**Come funziona**: i workflow GitHub Actions aggiornano i dati (`daily-update.yml` ogni giorno alle 00:00 UTC e `pipeline.yml` ogni lunedi e giovedi alle 06:00 UTC), ri-allenano i modelli, calcolano probabilita `1X2`, `xG` attesi, `Over 2.5`, `BTTS` e consenso Kelly, salvano `webapp/public/predictions_seriea.json` e `webapp/public/predictions_eredivisie.json` e fanno push su `main`. Il push avvia il redeploy automatico su Vercel.

---

## Pagine della dashboard

- **`/` (Predizioni)**: selettore campionato (`Serie A` / `Eredivisie`) e navigazione per giornata, probabilita `1X2` blend (zero quote in input), strip **`xG` / `Over 2.5` / `BTTS`**, badge **`Consenso 1X2+Gol`** o **`Divergenza 1X2/Gol`** (sia su future che giocate), eventuale alert **`Turnover SEVERE/MODERATE`**, quote Bet365 e confronto RPS.
- **`/kelly` (Portafoglio Kelly)**: simulazione **Consensus Kelly v2** (`Consensus_B_BothEV`, shrinkage Baker-McHale, freno turnover, cap 6% per cluster di 3 giorni), grafico equity con scala Y adattiva, KPI (`ROI`, `Yield`, `Max Drawdown`, puntate bloccate da turnover) e registro dettagliato con confronto `1X2` vs `XGB Gol` per singola puntata.
- **`/modello` (Metodologia)**: spiegazione dell'architettura Dual-Model Pure No-Prior, dei blocchi feature (Dixon-Coles walk-forward causale, Pi-Ratings, Multi-Speed Elo, Transfermarkt MV/fatica/formazioni, Understat Serie A, XGBoost Goals asimmetrico) e risultati verificati su `TEST_2526`.

---

## Deploy su Vercel (passo-passo)

### 1. Import del progetto
1. Vai su [vercel.com/new](https://vercel.com/new)
2. **Add New... -> Project** -> seleziona `marco-devcode/CatBoost`
3. Nella schermata di configurazione:
   - **Framework Preset**: Next.js (rilevato automaticamente)
   - **Root Directory**: premi **Edit** e seleziona `webapp`
4. Lascia tutto il resto di default (i JSON sono statici dentro `webapp/public/`).

### 2. Aggiornamenti automatici
- `daily-update.yml`: ogni giorno alle 00:00 UTC (quote, risultati e JSON di entrambe le leghe).
- `pipeline.yml`: lunedi e giovedi alle 06:00 UTC (pipeline completa + report + suite test).
- `prematch-lineups.yml`: controllo formazioni ufficiali pre-partita quando `API_FOOTBALL_KEY` e configurata.

---

## Sviluppo locale

```bash
cd webapp
npm install
npm run dev    # http://localhost:3000
npm run build  # verifica build di produzione e tipi TypeScript
```

## Struttura

```text
webapp/
├── app/
│   ├── layout.tsx              # metadata, header e footer Dual-Model
│   ├── page.tsx                # dashboard giornata per giornata
│   ├── kelly/page.tsx          # portafoglio Consensus Kelly v2 + equity chart
│   ├── modello/page.tsx        # metodologia e metriche TEST_2526
│   └── globals.css             # tema dark mobile-first
├── lib/
│   ├── leagues.ts              # configurazione campionati (Serie A, Eredivisie)
│   └── types.ts                # tipi TypeScript (MatchPrediction, KellySummary, KellyBet)
└── public/
    ├── predictions_seriea.json
    └── predictions_eredivisie.json
```

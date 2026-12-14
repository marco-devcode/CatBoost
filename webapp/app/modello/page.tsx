"use client";

import Link from "next/link";

// Dati reali del modello Dual-Model Pure No-Prior (verificati contro models/final_report_{seriea,eredivisie}.json)
const DATASET = {
  partite: 6190,
  stagioni: 17,
  squadre: 41,
  dal: "28 agosto 2010",
  al: "8 novembre 2026",
  esiti: { H: 2682, D: 1598, A: 1910 },
};

const DUAL_CONFIG = {
  decay: 1.5,
  optimizer: "L-BFGS-B (gradiente analitico)",
  modello: "Dixon-Coles walk-forward mensile causale (zero leakage)",
  architettura: "Dual-Model Pure No-Prior (1X2 Ensemble + XGBoost Goals)",
  kellyRule: "Consensus_B_BothEV + Baker-McHale + Turnover Brake + Cap 6%/giornata (3g)",
};

const METRICHE_SERIEA = {
  testMatches: 380,
  accuracy: 0.5368,
  accuracyBookmaker: 0.5395,
  rpsRepo: 0.1331,
  rpsBookmakerRepo: 0.131,
  rps2Thresh: 0.19958,
  rpsBookmaker2Thresh: 0.19657,
  f1Macro: 0.4311,
  agreePct: 93.42,
  agreeAccPct: 54.08,
  maeGoals: 1.2638,
  over25Pct: 53.16,
  bttsPct: 46.58,
  kellyRoi: -3.29,
  kellyYield: -12.42,
  kellyMaxDd: 5.84,
  kellyBets: 52,
  kellyBraked: 15,
};

const METRICHE_EREDIVISIE = {
  testMatches: 306,
  accuracy: 0.5065,
  accuracyBookmaker: 0.5327,
  rpsRepo: 0.1316,
  rpsBookmakerRepo: 0.1297,
  rps2Thresh: 0.19734,
  rpsBookmaker2Thresh: 0.19461,
  f1Macro: 0.3775,
  agreePct: 94.12,
  agreeAccPct: 51.39,
  maeGoals: 1.2926,
  over25Pct: 61.76,
  bttsPct: 63.07,
  kellyRoi: 0.14,
  kellyYield: 9.02,
  kellyMaxDd: 0.59,
  kellyBets: 43,
  kellyBraked: 6,
};

const FEATURE_BLOCKS = [
  {
    gruppo: "Dixon-Coles walk-forward mensile causale",
    spiegazione:
      "Ogni mese i parametri di attacco, difesa, vantaggio casa e correlazione tau vengono ristimati con L-BFGS-B e gradiente analitico solo su partite giocate prima dell'inizio del mese (mezza vita 1,5 anni, zero leakage temporale).",
    campi: [
      {
        nome: "dc_lam_h / dc_lam_a",
        etichetta: "Gol attesi casa e trasferta",
        dettaglio: "Intensity Poisson da exp(attacco - difesa + vantaggio casa).",
      },
      {
        nome: "dc_pH / dc_pD / dc_pA",
        etichetta: "Probabilita 1X2 analitiche",
        dettaglio: "Somma della matrice bivariate 0..8 x 0..8 con correzione tau sui punteggi bassi.",
      },
      {
        nome: "dc_sxg_* / dc_xg_*",
        etichetta: "Varianti denoisate su xG sintetici e Understat",
        dettaglio: "Dixon-Coles fitto su blend di gol e tiri/npxG per ridurre il rumore della finitura.",
      },
    ],
  },
  {
    gruppo: "Online Pi-Ratings e Multi-Speed Elo",
    spiegazione:
      "Rating dinamici aggiornati partita per partita dopo il calcio d'inizio (strictly causal) con doppia velocita per separare forza strutturale e forma recente.",
    campi: [
      {
        nome: "opi_home_H / opi_away_A / opi_diff",
        etichetta: "Pi-Ratings online (Constantinou & Fenton 2013)",
        dettaglio: "Aggiornati con errore compresso log10 e momentum sulle ultime 5 gare.",
      },
      {
        nome: "elo_slow_diff / elo_fast_diff / elo_mom_diff",
        etichetta: "Elo Margin-of-Victory a doppia velocita",
        dettaglio: "Lento (K=15, decadimento 0.80) e veloce (K=32, decadimento 0.60) pesati per scarto reti.",
      },
    ],
  },
  {
    gruppo: "Statistiche rolling/EWMA e disciplina (zero quote)",
    spiegazione:
      "Differenziali esponenziali su finestre e5/e15 di punti, gol, tiri, tiri in porta, angoli, dominio primo tempo, eccesso punti rispetto all'Elo atteso, cartellini ed espulsioni precedenti.",
    campi: [
      {
        nome: "pts_e5/e15, gd_e5/e15, excess_pts_e5/e15",
        etichetta: "Forma e forza dell'avversario (SoS)",
        dettaglio: "Punti reali meno probabilita attesa dall'Elo lento.",
      },
      {
        nome: "sh_f/a, st_f/a, cor_f/a, ht_gd",
        etichetta: "Produzione offensiva e pressione territoriale",
        dettaglio: "Tiri totali, tiri in porta, rapporto tiri, angoli e differenza reti all'intervallo.",
      },
      {
        nome: "home_prev_red / away_prev_red / cards_e5_diff",
        etichetta: "Disciplina e proxy squalifiche",
        dettaglio: "Segnala espulsioni nella gara precedente e carico cartellini recente.",
      },
    ],
  },
  {
    gruppo: "Dati esterni Transfermarkt (MV, fatica europea, formazioni A/B)",
    spiegazione:
      "Valori di mercato delle rose, fatica multi-competizione reale degli ultimi 7/14 giorni e metriche causali sui titolari e assenze (Missing-XI) rispetto al valore medio stagionale.",
    campi: [
      {
        nome: "log_mv_ratio / mv_*_rel_league",
        etichetta: "Valore di mercato relativo della rosa",
        dettaglio: "Rapporto logaritmico Top-18 MV e posizionamento rispetto alla mediana di lega.",
      },
      {
        nome: "all_comp_rest_diff / matches_14d_diff / europe_fatigue_diff",
        etichetta: "Fatica reale tutte le competizioni",
        dettaglio: "Giorni di riposo e impegni europei giocati nei 7 giorni precedenti (no look-ahead).",
      },
      {
        nome: "missing_mv_share_diff / xi_mv_vs_avg / missing_min_share",
        etichetta: "Formazioni ufficiali e Missing-XI (A/B)",
        dettaglio: "Quota di valore o minuti mancanti nell'undici titolare; usata anche per il turnover brake.",
      },
    ],
  },
  {
    gruppo: "Understat Serie A (npxG, xPTS, PPDA, deep)",
    spiegazione:
      "Per la Serie A il modello integra metriche avanzate causali Understat (non-penalty xG, xPTS, pressione PPDA, ingressi in area e fortuna realizzativa).",
    campi: [
      {
        nome: "us_npxg_diff / us_npxga_diff / us_npxgd_diff",
        etichetta: "Non-penalty xG fatti e subiti",
        dettaglio: "Qualita reale delle occasioni escluse quelle su rigore (e5/e15).",
      },
      {
        nome: "us_ppda_diff_5 / us_deep_diff_5 / us_finishing_luck_diff_10",
        etichetta: "Pressing, rifinitura e regressione",
        dettaglio: "Intensita difensiva, passaggi chiave in area e scarto gol vs xG.",
      },
    ],
  },
  {
    gruppo: "Feature asimmetriche attacco vs difesa (XGBoost Goals)",
    spiegazione:
      "Il secondo modello predice separatamente i gol attesi (lambda_h, lambda_a) senza schiacciare le variabili in semplici differenze casa-trasferta.",
    campi: [
      {
        nome: "team_gf_e5/e15 vs opp_ga_e5/e15",
        etichetta: "Incrocio attacco squadra vs difesa avversaria",
        dettaglio: "Include sia statistiche complessive sia per ruolo casa/trasferta.",
      },
      {
        nome: "att_x_opp_def_g / sot / sp / npxg",
        etichetta: "Interazioni moltiplicative dirette",
        dettaglio: "Cattura i mismatch tra attacco forte e difesa debole su gol, tiri, calci piazzati e npxG.",
      },
    ],
  },
];

const STEPS = [
  {
    n: 1,
    titolo: "Dati storici ed esterni (zero quote)",
    testo:
      "Scarico di football-data.co.uk per risultati e statistiche di gioco, integrati con Transfermarkt (valori rosa, fatica europea, formazioni/assenze) e Understat (Serie A).",
  },
  {
    n: 2,
    titolo: "Motore causale walk-forward",
    testo:
      "Calcolo mensile Dixon-Coles con gradiente analitico, Pi-Ratings online, Multi-Speed Elo ed EWMA rigorosamente shiftate (nessuna informazione futura).",
  },
  {
    n: 3,
    titolo: "Modello 1: 1X2 Ensemble (4 Famiglie)",
    testo:
      "Combinazione convessa RPS-ottimale di Dixon-Coles, Ordinal Logistic Regression, CatBoost 5-seed e HistGradientBoostingClassifier (Serie A 79 feature, Eredivisie 72).",
  },
  {
    n: 4,
    titolo: "Modello 2: XGBoost Goals Matrix",
    testo:
      "Blend di 3 XGBoost Poisson puri (Separate Home/Away, Unified 2x Poisson, Unified 2x HybridXG) convertito in matrice punteggi Poisson-DC calibrata (1X2, Over 2.5, BTTS).",
  },
  {
    n: 5,
    titolo: "Validazione temporale rigorosa",
    testo:
      "Tuning su TRAIN (< 2023-08-01) -> VAL (2023-2025), test storico intatto su TEST_2526 e modelli live fitti solo su gare < 2026-08-01 (stagione 26/27 100% out-of-sample).",
  },
  {
    n: 6,
    titolo: "Consensus Kelly v2 e Turnover Brake",
    testo:
      "Scommessa simulata solo quando entrambi i modelli concordano su EV positivo (Consensus_B_BothEV), con p_min = min(p_1x2, p_gol), Baker-McHale, freno turnover e cap 6% per giornata.",
  },
];

export default function ModelPage() {
  const pctH = ((DATASET.esiti.H / DATASET.partite) * 100).toFixed(1);
  const pctD = ((DATASET.esiti.D / DATASET.partite) * 100).toFixed(1);
  const pctA = ((DATASET.esiti.A / DATASET.partite) * 100).toFixed(1);

  return (
    <main>
      <div className="title-row">
        <div className="title-block">
          <h1>Come funziona il modello</h1>
          <p className="title-sub">
            {DUAL_CONFIG.architettura} su{" "}
            {DATASET.partite.toLocaleString("it-IT")} partite storiche Serie A ({DATASET.stagioni}{" "}
            stagioni) ed Eredivisie. Zero quote in input.
          </p>
        </div>
        <Link href="/" className="btn">
          Torna alle predizioni
        </Link>
      </div>

      <section className="kpis" aria-label="Metriche TEST_2526 Serie A ed Eredivisie">
        <div className="kpi">
          <div className="kpi-label">Serie A RPS (TEST_2526)</div>
          <div className="kpi-value">
            {METRICHE_SERIEA.rpsRepo.toFixed(4).replace(".", ",")}
          </div>
          <div className="kpi-delta">
            Bet365 {METRICHE_SERIEA.rpsBookmakerRepo.toFixed(4).replace(".", ",")} · Acc{" "}
            {(METRICHE_SERIEA.accuracy * 100).toFixed(1).replace(".", ",")}% ({METRICHE_SERIEA.testMatches} gare)
          </div>
        </div>

        <div className="kpi">
          <div className="kpi-label">Eredivisie RPS (TEST_2526)</div>
          <div className="kpi-value">
            {METRICHE_EREDIVISIE.rpsRepo.toFixed(4).replace(".", ",")}
          </div>
          <div className="kpi-delta">
            Bet365 {METRICHE_EREDIVISIE.rpsBookmakerRepo.toFixed(4).replace(".", ",")} · Acc{" "}
            {(METRICHE_EREDIVISIE.accuracy * 100).toFixed(1).replace(".", ",")}% ({METRICHE_EREDIVISIE.testMatches} gare)
          </div>
        </div>

        <div className="kpi">
          <div className="kpi-label">Consenso 1X2 + XGB Gol</div>
          <div className="kpi-value">
            {METRICHE_SERIEA.agreePct.toFixed(1).replace(".", ",")}% /{" "}
            {METRICHE_EREDIVISIE.agreePct.toFixed(1).replace(".", ",")}%
          </div>
          <div className="kpi-delta">
            Serie A acc {METRICHE_SERIEA.agreeAccPct.toFixed(1).replace(".", ",")}% · Eredivisie acc{" "}
            {METRICHE_EREDIVISIE.agreeAccPct.toFixed(1).replace(".", ",")}%
          </div>
        </div>

        <div className="kpi">
          <div className="kpi-label">Consensus Kelly v2</div>
          <div className="kpi-value">
            +{METRICHE_EREDIVISIE.kellyRoi.toFixed(2).replace(".", ",")}%
          </div>
          <div className="kpi-delta">
            Eredivisie Yield +{METRICHE_EREDIVISIE.kellyYield.toFixed(1).replace(".", ",")}% · DD{" "}
            {METRICHE_EREDIVISIE.kellyMaxDd.toFixed(2).replace(".", ",")}% (cap 6%/3g)
          </div>
        </div>
      </section>

      <div className="doc-shell">
        <nav className="doc-toc" aria-label="Indice metodologia">
          <div className="doc-toc-title">In questa pagina</div>
          <ul className="doc-toc-list">
            <li>
              <a href="#panoramica">Panoramica</a>
            </li>
            <li>
              <a href="#pipeline">Pipeline (6 passi)</a>
            </li>
            <li>
              <a href="#dati">I dati</a>
            </li>
            <li>
              <a href="#architettura">Dual-Model</a>
            </li>
            <li>
              <a href="#feature">Blocchi feature</a>
            </li>
            <li>
              <a href="#metriche">Risultati TEST_2526</a>
            </li>
            <li>
              <a href="#limiti">Limiti noti</a>
            </li>
          </ul>
        </nav>

        <div className="panel doc-prose">
          <section id="panoramica" className="doc-section">
            <h2>Panoramica in breve</h2>
            <p>
              Nessuna quota di mercato entra mai nei modelli predittivi. L&apos;obiettivo
              e costruire una stima calcistica realmente indipendente da Bet365
              affiancando due famiglie distinte: un{" "}
              <strong>1X2 Ensemble a 4 modelli</strong> e una{" "}
              <strong>matrice punteggi XGBoost Poisson</strong> costruita su
              feature asimmetriche attacco vs difesa.
            </p>
            <p>
              La simulazione di portafoglio (<strong>Consensus Kelly v2</strong>)
              entra a mercato solo quando entrambi i modelli concordano su un
              edge positivo (<code>Consensus_B_BothEV</code>), utilizzando la
              probabilita piu prudente tra i due, uno shrinkage di incertezza
              Baker-McHale, un freno automatico in caso di turnover estremo e
              normalizzazione dell&apos;esposizione massima al{" "}
              <strong>6% per giornata</strong> (cluster di 3 giorni).
            </p>
            <div className="doc-callout">
              I modelli live in produzione sono addestrati esclusivamente su
              partite precedenti al <code>2026-08-01</code>: l&apos;intera
              stagione 26/27 pubblicata nella dashboard e quindi 100%
              out-of-sample.
            </div>
          </section>

          <section id="pipeline" className="doc-section">
            <h2>La pipeline in 6 passaggi</h2>
            <div className="pipeline-grid">
              {STEPS.map((s) => (
                <article key={s.n} className="pipeline-step">
                  <div className="pipeline-step-head">
                    <span className="step-index">{s.n}</span>
                    <h3>{s.titolo}</h3>
                  </div>
                  <p>{s.testo}</p>
                </article>
              ))}
            </div>
          </section>

          <section id="dati" className="doc-section">
            <h2>I dati</h2>
            <p>
              Fonte storica principale: <strong>football-data.co.uk</strong> (
              {DATASET.partite.toLocaleString("it-IT")} partite Serie A su{" "}
              {DATASET.stagioni} stagioni e {DATASET.squadre} squadre dal{" "}
              {DATASET.dal} al {DATASET.al}). Le feature esterne provengono da{" "}
              <strong>Transfermarkt</strong> (valori di mercato, fatica europea
              reale e formazioni/assenze) e <strong>Understat</strong> (npxG,
              xPTS, PPDA e deep per la Serie A).
            </p>
            <h3>Distribuzione storica degli esiti (Serie A)</h3>
            <div
              className="dist-bar"
              role="img"
              aria-label={`Distribuzione esiti: Casa ${pctH}%, Pareggio ${pctD}%, Trasferta ${pctA}%`}
            >
              <div className="dist-h" style={{ width: `${pctH}%` }} />
              <div className="dist-d" style={{ width: `${pctD}%` }} />
              <div className="dist-a" style={{ width: `${pctA}%` }} />
            </div>
            <div className="dist-legend num">
              <span>
                <strong>Casa (1):</strong> {pctH}% ({DATASET.esiti.H})
              </span>
              <span>
                <strong>Pareggio (X):</strong> {pctD}% ({DATASET.esiti.D})
              </span>
              <span>
                <strong>Trasferta (2):</strong> {pctA}% ({DATASET.esiti.A})
              </span>
            </div>
          </section>

          <section id="architettura" className="doc-section">
            <h2>Dual-Model Pure No-Prior</h2>
            <p>
              Ogni partita riceve due valutazioni indipendenti, poi fuse in media
              50/50 per il pronostico 1X2 pubblicato e messe a confronto nella
              regola di consenso per il Kelly:
            </p>
            <ul className="doc-list">
              <li>
                <strong>1X2_Ensemble_4Fam:</strong> blend RPS-ottimale di{" "}
                <code>Dixon-Coles</code> ({DUAL_CONFIG.modello}),{" "}
                <code>OrdinalLogReg</code>, <code>CatBoost 5-seed</code> e{" "}
                <code>HistGradientBoostingClassifier</code>. Usa{" "}
                <code>79 feature</code> in Serie A (<code>G2+ab3_missing_mv</code>)
                e <code>72 feature</code> in Eredivisie (<code>G3_AB</code>).
              </li>
              <li>
                <strong>XGB_4_Pure_Blend (Goals Matrix):</strong> tre modelli{" "}
                <code>XGBRegressor(count:poisson)</code> addestrati da zero con{" "}
                <code>74 feature</code> asimmetriche in Serie A e{" "}
                <code>62</code> in Eredivisie (Separate Home/Away, Unified 2x
                Poisson e Unified 2x HybridXG). Le stime{" "}
                <code>(lam_h, lam_a)</code> alimentano una matrice punteggi
                Poisson-Dixon-Coles da cui derivano 1X2, Over 2.5 e BTTS.
              </li>
              <li>
                <strong>Consensus Kelly v2:</strong>{" "}
                <code>{DUAL_CONFIG.kellyRule}</code>.
              </li>
            </ul>
          </section>

          <section id="feature" className="doc-section">
            <h2>Blocchi feature (zero quote in input)</h2>
            <p>
              Tutte le variabili sono rigorosamente causali e controllate con
              asserzioni automatiche per escludere qualsiasi colonna di quota o
              risultato della partita corrente.
            </p>
            {FEATURE_BLOCKS.map((g) => (
              <div key={g.gruppo} className="doc-group">
                <h3>{g.gruppo}</h3>
                <p>{g.spiegazione}</p>
                <div
                  tabIndex={0}
                  role="region"
                  aria-label={`Variabili ${g.gruppo}`}
                  className="table-wrap"
                >
                  <table>
                    <thead>
                      <tr>
                        <th scope="col">Chiave</th>
                        <th scope="col">Descrizione</th>
                        <th scope="col">Dettaglio</th>
                      </tr>
                    </thead>
                    <tbody>
                      {g.campi.map((c) => (
                        <tr key={c.nome}>
                          <td>
                            <code>{c.nome}</code>
                          </td>
                          <td>{c.etichetta}</td>
                          <td>{c.dettaglio}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ))}
          </section>

          <section id="metriche" className="doc-section">
            <h2>Risultati verificati su TEST_2526</h2>
            <div className="table-wrap" tabIndex={0} role="region" aria-label="Riepilogo metriche TEST_2526">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Campionato</th>
                    <th scope="col" className="n">Gare</th>
                    <th scope="col" className="n">RPS Blend (repo)</th>
                    <th scope="col" className="n">RPS Bet365</th>
                    <th scope="col" className="n">Acc Blend</th>
                    <th scope="col" className="n">MAE Gol</th>
                    <th scope="col" className="n">O2.5 / BTTS</th>
                    <th scope="col" className="n">Kelly v2 ROI / DD</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td><strong>Serie A</strong></td>
                    <td className="n">{METRICHE_SERIEA.testMatches}</td>
                    <td className="n">{METRICHE_SERIEA.rpsRepo.toFixed(4)}</td>
                    <td className="n">{METRICHE_SERIEA.rpsBookmakerRepo.toFixed(4)}</td>
                    <td className="n">{(METRICHE_SERIEA.accuracy * 100).toFixed(2)}%</td>
                    <td className="n">{METRICHE_SERIEA.maeGoals.toFixed(3)}</td>
                    <td className="n">
                      {METRICHE_SERIEA.over25Pct.toFixed(1)}% / {METRICHE_SERIEA.bttsPct.toFixed(1)}%
                    </td>
                    <td className="n">
                      {METRICHE_SERIEA.kellyRoi.toFixed(2)}% / {METRICHE_SERIEA.kellyMaxDd.toFixed(2)}%
                    </td>
                  </tr>
                  <tr>
                    <td><strong>Eredivisie</strong></td>
                    <td className="n">{METRICHE_EREDIVISIE.testMatches}</td>
                    <td className="n">{METRICHE_EREDIVISIE.rpsRepo.toFixed(4)}</td>
                    <td className="n">{METRICHE_EREDIVISIE.rpsBookmakerRepo.toFixed(4)}</td>
                    <td className="n">{(METRICHE_EREDIVISIE.accuracy * 100).toFixed(2)}%</td>
                    <td className="n">{METRICHE_EREDIVISIE.maeGoals.toFixed(3)}</td>
                    <td className="n">
                      {METRICHE_EREDIVISIE.over25Pct.toFixed(1)}% / {METRICHE_EREDIVISIE.bttsPct.toFixed(1)}%
                    </td>
                    <td className="n">
                      +{METRICHE_EREDIVISIE.kellyRoi.toFixed(2)}% / {METRICHE_EREDIVISIE.kellyMaxDd.toFixed(2)}%
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div className="doc-callout warn" style={{ marginTop: "14px" }}>
              Il filtro di consenso e il freno turnover riducono drasticamente
              il drawdown rispetto alla baseline pura legacy: Serie A{" "}
              <strong>{METRICHE_SERIEA.kellyRoi.toFixed(2)}% ROI</strong> (DD{" "}
              <strong>{METRICHE_SERIEA.kellyMaxDd.toFixed(2)}%</strong> su{" "}
              {METRICHE_SERIEA.kellyBets} bet, {METRICHE_SERIEA.kellyBraked}{" "}
              bloccate) ed Eredivisie{" "}
              <strong>+{METRICHE_EREDIVISIE.kellyRoi.toFixed(2)}% ROI</strong>{" "}
              (Yield{" "}
              <strong>+{METRICHE_EREDIVISIE.kellyYield.toFixed(2)}%</strong>, DD{" "}
              <strong>{METRICHE_EREDIVISIE.kellyMaxDd.toFixed(2)}%</strong> su{" "}
              {METRICHE_EREDIVISIE.kellyBets} bet). Consulta la{" "}
              <Link href="/kelly" className="inline-link">
                pagina Portafoglio Kelly
              </Link>{" "}
              per il registro live della stagione corrente.
            </div>
          </section>

          <section id="limiti" className="doc-section">
            <h2>Limiti noti</h2>
            <ul className="doc-list">
              <li>
                <strong>Campione stagionale limitato:</strong> una singola stagione
                contiene poche centinaia di gare per lega; la varianza statistica
                sulle scommesse value resta elevata.
              </li>
              <li>
                <strong>Efficienza del mercato Bet365:</strong> senza usare quote
                in input, i bookmaker incorporano ancora informazione privata e
                notizie dell&apos;ultimo minuto piu velocemente.
              </li>
              <li>
                <strong>Formazioni live subordinate ad API key:</strong> lo stage
                pre-match (~45-75 min prima del calcio d&apos;inizio) richiede il
                secret <code>API_FOOTBALL_KEY</code> attivo in GitHub Actions.
              </li>
              <li>
                <strong>Quote future non disponibili:</strong> sulle giornate
                lontane nel calendario le quote di mercato non esistono ancora.
              </li>
            </ul>
          </section>
        </div>
      </div>
    </main>
  );
}

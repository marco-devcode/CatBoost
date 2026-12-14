# Report Finale - Dual-Model Pure No-Prior Serie A

**Data**: 2026-12-14 15:59
**Architettura**: Dual-Model Pure No-Prior (1X2 Ensemble + XGBoost Goals) + Consensus Kelly v2 (`dual_no_prior`)
**Feature 1X2**: `G2+ab3_missing_mv` (79 feature, zero quote) | **XGBoost Gol**: 74 feature asimmetriche

---

## 1. Metriche Test Set 25/26 (n = 380, zero leakage)

| Modello | RPS scala repo | RPS 2-soglie | Accuracy |
|---------|---------------|--------------|----------|
| **Dual-Model Blend (50/50)** | 0.1331 | 0.19958 | 53.68% |
| 1X2 Ensemble (4 Famiglie) | - | 0.19993 | 53.16% |
| XGBoost Goals Matrix (Pure) | - | 0.20021 | 52.37% |
| Consenso argmax (93.4% gare) | - | - | 54.08% |

**Metriche Gol XGBoost**: MAE gol totali `1.2638` | Over 2.5 `53.16%` | BTTS `46.58%`

---

## 2. Recall per Classe (Dual-Model Blend)

| Metrica | Valore |
|---------|--------|
| **Recall Home Win** | 79.73% |
| **Recall Draw** | 4.04% |
| **Recall Away Win** | 61.65% |
| **F1 Macro** | 0.4311 |

---

## 3. Confronto con Bookmaker Bet365

| | RPS scala repo | Accuracy |
|--|----------------|----------|
| **Dual-Model Pure No-Prior** | 0.1331 | 53.68% |
| **Bet365** | 0.1310 | 53.95% |
| **Delta** | -0.0021 BM vince | -0.0027 |

---

## 4. Consensus Kelly v2 Simulation (TEST_2526)

| Metrica | Valore |
|---------|--------|
| Regola / Sizing | `Consensus_B_BothEV` / `s1_baker_mchale` |
| Scommesse piazzate | 52 (bloccate turnover brake: 15) |
| Bankroll iniziale | €1000 |
| Bankroll finale | €967.15 |
| Profitto | €-32.85 |
| ROI | -3.29% |
| Yield | -12.42% |
| Max Drawdown | 5.84% |
| Puntate al cap | 2 |

---

## 4b. SHAP Analysis — Flag Neopromossa

> Mean |SHAP| misura quanto ogni feature sposta la predizione in media sul test set.
> Se ≈ 0 → il flag non porta segnale e può essere rimosso. Se `home_promoted`
> e `away_promoted` hanno valori simili → erano ridondanti, conviene unificarli.

| Flag | mean |SHAP| | Rank su 29 feature |
|------|-------------|------|
| home_promoted | 0.000000 | 16/29 |
| away_promoted | 0.000468 | 17/29 |

![SHAP Summary](shap_summary.png)

---

## 5. Classification Report

```
              precision    recall  f1-score   support

           H     0.5492    0.8141    0.6559       199
           D     0.5000    0.0256    0.0488       117
           A     0.5882    0.6395    0.6128       172

    accuracy                         0.5635       488
   macro avg     0.5458    0.4931    0.4392       488
weighted avg     0.5511    0.5635    0.4951       488

```

---

## 6. Confusion Matrix

![Confusion Matrix](confusion_matrix_final.png)

---

*Generato automaticamente da `src/evaluate.py`*

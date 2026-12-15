# Report Finale - Dual-Model Pure No-Prior Serie A

**Data**: 2026-12-15 00:27
**Architettura**: Dual-Model Pure No-Prior (1X2 Ensemble + XGBoost Goals) + Consensus Kelly v2 (`dual_no_prior`)
**Feature 1X2**: `G2+ab3_missing_mv` (79 feature, zero quote) | **XGBoost Gol**: 74 feature asimmetriche

---

## 1. Metriche Test Set 25/26 (n = 380, zero leakage)

| Modello | RPS scala repo | RPS 2-soglie | Accuracy |
|---------|---------------|--------------|----------|
| **Dual-Model Blend (50/50)** | 0.1331 | 0.19969 | 53.68% |
| 1X2 Ensemble (4 Famiglie) | - | 0.20007 | 53.16% |
| XGBoost Goals Matrix (Pure) | - | 0.20027 | 52.63% |
| Consenso argmax (94.7% gare) | - | - | 53.89% |

**Metriche Gol XGBoost**: MAE gol totali `1.2650` | Over 2.5 `53.16%` | BTTS `47.11%`

---

## 2. Recall per Classe (Dual-Model Blend)

| Metrica | Valore |
|---------|--------|
| **Recall Home Win** | 79.73% |
| **Recall Draw** | 4.04% |
| **Recall Away Win** | 61.65% |
| **F1 Macro** | 0.4309 |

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
| Scommesse piazzate | 51 (bloccate turnover brake: 16) |
| Bankroll iniziale | €1000 |
| Bankroll finale | €963.52 |
| Profitto | €-36.48 |
| ROI | -3.65% |
| Yield | -14.38% |
| Max Drawdown | 5.90% |
| Puntate al cap | 2 |

---

## 4b. SHAP Analysis — Flag Neopromossa

> Mean |SHAP| misura quanto ogni feature sposta la predizione in media sul test set.
> Se ≈ 0 → il flag non porta segnale e può essere rimosso. Se `home_promoted`
> e `away_promoted` hanno valori simili → erano ridondanti, conviene unificarli.

| Flag | mean |SHAP| | Rank su 29 feature |
|------|-------------|------|
| home_promoted | 0.000000 | 16/29 |
| away_promoted | 0.000219 | 17/29 |

![SHAP Summary](shap_summary.png)

---

## 5. Classification Report

```
              precision    recall  f1-score   support

           H     0.5549    0.8045    0.6568       220
           D     0.6000    0.0236    0.0455       127
           A     0.5735    0.6464    0.6078       181

    accuracy                         0.5625       528
   macro avg     0.5761    0.4915    0.4367       528
weighted avg     0.5721    0.5625    0.4929       528

```

---

## 6. Confusion Matrix

![Confusion Matrix](confusion_matrix_final.png)

---

*Generato automaticamente da `src/evaluate.py`*

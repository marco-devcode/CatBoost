# Report Finale - Dual-Model Pure No-Prior Eredivisie

**Data**: 2026-12-14 15:57
**Architettura**: Dual-Model Pure No-Prior (1X2 Ensemble + XGBoost Goals) + Consensus Kelly v2 (`dual_no_prior`)
**Feature 1X2**: `G3_AB` (72 feature, zero quote) | **XGBoost Gol**: 62 feature asimmetriche

---

## 1. Metriche Test Set 25/26 (n = 306, zero leakage)

| Modello | RPS scala repo | RPS 2-soglie | Accuracy |
|---------|---------------|--------------|----------|
| **Dual-Model Blend (50/50)** | 0.1316 | 0.19734 | 50.65% |
| 1X2 Ensemble (4 Famiglie) | - | 0.19658 | 51.63% |
| XGBoost Goals Matrix (Pure) | - | 0.19864 | 50.00% |
| Consenso argmax (94.1% gare) | - | - | 51.39% |

**Metriche Gol XGBoost**: MAE gol totali `1.2926` | Over 2.5 `61.76%` | BTTS `63.07%`

---

## 2. Recall per Classe (Dual-Model Blend)

| Metrica | Valore |
|---------|--------|
| **Recall Home Win** | 77.21% |
| **Recall Draw** | 0.00% |
| **Recall Away Win** | 55.56% |
| **F1 Macro** | 0.3775 |

---

## 3. Confronto con Bookmaker Bet365

| | RPS scala repo | Accuracy |
|--|----------------|----------|
| **Dual-Model Pure No-Prior** | 0.1316 | 50.65% |
| **Bet365** | 0.1297 | 53.27% |
| **Delta** | -0.0019 BM vince | -0.0262 |

---

## 4. Consensus Kelly v2 Simulation (TEST_2526)

| Metrica | Valore |
|---------|--------|
| Regola / Sizing | `Consensus_B_BothEV` / `s3_soft_bl` |
| Scommesse piazzate | 43 (bloccate turnover brake: 6) |
| Bankroll iniziale | €1000 |
| Bankroll finale | €1001.37 |
| Profitto | €+1.37 |
| ROI | +0.14% |
| Yield | +9.02% |
| Max Drawdown | 0.59% |
| Puntate al cap | 0 |

---

## 4b. SHAP Analysis — Flag Neopromossa

> Mean |SHAP| misura quanto ogni feature sposta la predizione in media sul test set.
> Se ≈ 0 → il flag non porta segnale e può essere rimosso. Se `home_promoted`
> e `away_promoted` hanno valori simili → erano ridondanti, conviene unificarli.

| Flag | mean |SHAP| | Rank su 29 feature |
|------|-------------|------|
| home_promoted | 0.002755 | 16/29 |
| away_promoted | 0.002296 | 17/29 |

![SHAP Summary](shap_summary.png)

---

## 5. Classification Report

```
              precision    recall  f1-score   support

           H     0.5234    0.7791    0.6262       172
           D     0.0000    0.0000    0.0000       110
           A     0.5321    0.6385    0.5804       130

    accuracy                         0.5267       412
   macro avg     0.3518    0.4725    0.4022       412
weighted avg     0.3864    0.5267    0.4446       412

```

---

## 6. Confusion Matrix

![Confusion Matrix](confusion_matrix_final.png)

---

*Generato automaticamente da `src/evaluate.py`*

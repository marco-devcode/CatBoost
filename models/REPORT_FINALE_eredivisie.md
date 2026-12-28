# Report Finale - Dual-Model Pure No-Prior Eredivisie

**Data**: 2026-12-28 15:37
**Architettura**: Dual-Model Pure No-Prior (1X2 Ensemble + XGBoost Goals) + Consensus Kelly v2 (`dual_no_prior`)
**Feature 1X2**: `G3_AB` (72 feature, zero quote) | **XGBoost Gol**: 62 feature asimmetriche

---

## 1. Metriche Test Set 25/26 (n = 306, zero leakage)

| Modello | RPS scala repo | RPS 2-soglie | Accuracy |
|---------|---------------|--------------|----------|
| **Dual-Model Blend (50/50)** | 0.1318 | 0.19765 | 50.65% |
| 1X2 Ensemble (4 Famiglie) | - | 0.19670 | 51.31% |
| XGBoost Goals Matrix (Pure) | - | 0.19912 | 49.67% |
| Consenso argmax (94.4% gare) | - | - | 51.21% |

**Metriche Gol XGBoost**: MAE gol totali `1.2941` | Over 2.5 `61.76%` | BTTS `62.75%`

---

## 2. Recall per Classe (Dual-Model Blend)

| Metrica | Valore |
|---------|--------|
| **Recall Home Win** | 77.21% |
| **Recall Draw** | 0.00% |
| **Recall Away Win** | 55.56% |
| **F1 Macro** | 0.3773 |

---

## 3. Confronto con Bookmaker Bet365

| | RPS scala repo | Accuracy |
|--|----------------|----------|
| **Dual-Model Pure No-Prior** | 0.1318 | 50.65% |
| **Bet365** | 0.1297 | 53.27% |
| **Delta** | -0.0021 BM vince | -0.0262 |

---

## 4. Consensus Kelly v2 Simulation (TEST_2526)

| Metrica | Valore |
|---------|--------|
| Regola / Sizing | `Consensus_B_BothEV` / `s1_baker_mchale` |
| Scommesse piazzate | 101 (bloccate turnover brake: 9) |
| Bankroll iniziale | €1000 |
| Bankroll finale | €940.04 |
| Profitto | €-59.96 |
| ROI | -6.00% |
| Yield | -9.01% |
| Max Drawdown | 14.76% |
| Puntate al cap | 9 |

---

## 4b. SHAP Analysis — Flag Neopromossa

> Mean |SHAP| misura quanto ogni feature sposta la predizione in media sul test set.
> Se ≈ 0 → il flag non porta segnale e può essere rimosso. Se `home_promoted`
> e `away_promoted` hanno valori simili → erano ridondanti, conviene unificarli.

| Flag | mean |SHAP| | Rank su 29 feature |
|------|-------------|------|
| home_promoted | 0.002214 | 16/29 |
| away_promoted | 0.002208 | 17/29 |

![SHAP Summary](shap_summary.png)

---

## 5. Classification Report

```
              precision    recall  f1-score   support

           H     0.5157    0.7872    0.6232       188
           D     0.0000    0.0000    0.0000       119
           A     0.5357    0.6081    0.5696       148

    accuracy                         0.5231       455
   macro avg     0.3505    0.4651    0.3976       455
weighted avg     0.3873    0.5231    0.4428       455

```

---

## 6. Confusion Matrix

![Confusion Matrix](confusion_matrix_final.png)

---

*Generato automaticamente da `src/evaluate.py`*

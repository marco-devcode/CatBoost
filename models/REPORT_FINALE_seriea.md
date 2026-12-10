# 🏆 Report Finale — CatBoost Serie A Match Prediction

**Data**: 2026-12-10 21:58
**Modello migliore**: Baseline (Pi-Rating + FE) — Serie A (`v1_baseline`)

---

## 1. Confronto Modelli

| Modello | Feature | RPS ↓ | Accuracy |
|---------|---------|-------|----------|
| Baseline (Pi-Rating + FE) — Serie A | 29 | 0.1290 | 56.76% ◄ **BEST**|

---

## 2. Metriche Modello Migliore

| Metrica | Valore | Note |
|---------|--------|------|
| **Accuracy** | 0.5676 | Target > 0.52 |
| **RPS** | 0.1290 | Più basso = meglio |
| **Recall Home Win** | 81.02% | |
| **Recall Draw** | 2.42% | Classe più difficile |
| **Recall Away Win** | 65.17% | |

---

## 3. Confronto con Bookmaker Bet365

| | RPS ↓ | Accuracy |
|--|-------|----------|
| **CatBoost (v1_baseline)** | 0.1290 | 56.76% |
| **Bet365** | 0.1290 | 56.18% |
| **Delta** | +0.0001 ✅ | +0.0058 ✅ |

---

## 4. Kelly Betting Simulation (didattica, test set)

> ⚠️ Simulazione retrospettiva su dati storici: i risultati reali futuri saranno
> quasi sempre più conservativi. Kelly dinamico: la quota decide quanto
> Kelly pieno si prende (c_dynamic da 50% a
> 10%), con hard cap del
> 5% / 2%.

| Metrica | Valore |
|---------|--------|
| Scommesse piazzate | 78 |
| Bankroll iniziale | €1000 |
| Bankroll finale | €1016.32 |
| Profitto | €+16.32 |
| ROI | +1.6% |
| Stake totale | 32.2% del bankroll |

![Kelly Simulation](kelly_simulation.png)

---

## 4b. SHAP Analysis — Flag Neopromossa

> Mean |SHAP| misura quanto ogni feature sposta la predizione in media sul test set.
> Se ≈ 0 → il flag non porta segnale e può essere rimosso. Se `home_promoted`
> e `away_promoted` hanno valori simili → erano ridondanti, conviene unificarli.

| Flag | mean |SHAP| | Rank su 29 feature |
|------|-------------|------|
| home_promoted | 0.000000 | 16/29 |
| away_promoted | 0.000217 | 17/29 |

![SHAP Summary](shap_summary.png)

---

## 5. Classification Report

```
              precision    recall  f1-score   support

           H     0.5609    0.8102    0.6629       216
           D     0.6000    0.0242    0.0465       124
           A     0.5771    0.6517    0.6121       178

    accuracy                         0.5676       518
   macro avg     0.5793    0.4954    0.4405       518
weighted avg     0.5758    0.5676    0.4979       518

```

---

## 6. Confusion Matrix

![Confusion Matrix](confusion_matrix_final.png)

---

*Generato automaticamente da `src/evaluate.py`*

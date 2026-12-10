# 🏆 Report Finale — CatBoost Eredivisie Match Prediction

**Data**: 2026-12-10 22:00
**Modello migliore**: Baseline (Pi-Rating + FE) — Eredivisie (`v1_baseline`)

---

## 1. Confronto Modelli

| Modello | Feature | RPS ↓ | Accuracy |
|---------|---------|-------|----------|
| Baseline (Pi-Rating + FE) — Eredivisie | 29 | 0.1326 | 52.28% ◄ **BEST**|

---

## 2. Metriche Modello Migliore

| Metrica | Valore | Note |
|---------|--------|------|
| **Accuracy** | 0.5228 | Target > 0.52 |
| **RPS** | 0.1326 | Più basso = meglio |
| **Recall Home Win** | 78.33% | |
| **Recall Draw** | 0.00% | Classe più difficile |
| **Recall Away Win** | 61.97% | |

---

## 3. Confronto con Bookmaker Bet365

| | RPS ↓ | Accuracy |
|--|-------|----------|
| **CatBoost (v1_baseline)** | 0.1326 | 52.28% |
| **Bet365** | 0.1326 | 52.28% |
| **Delta** | +0.0001 ✅ | +0.0000 ⚠️ |

---

## 4. Kelly Betting Simulation (didattica, test set)

> ⚠️ Simulazione retrospettiva su dati storici: i risultati reali futuri saranno
> quasi sempre più conservativi. Kelly dinamico: la quota decide quanto
> Kelly pieno si prende (c_dynamic da 50% a
> 10%), con hard cap del
> 5% / 2%.

| Metrica | Valore |
|---------|--------|
| Scommesse piazzate | 133 |
| Bankroll iniziale | €1000 |
| Bankroll finale | €1062.54 |
| Profitto | €+62.54 |
| ROI | +6.2% |
| Stake totale | 72.3% del bankroll |

![Kelly Simulation](kelly_simulation.png)

---

## 4b. SHAP Analysis — Flag Neopromossa

> Mean |SHAP| misura quanto ogni feature sposta la predizione in media sul test set.
> Se ≈ 0 → il flag non porta segnale e può essere rimosso. Se `home_promoted`
> e `away_promoted` hanno valori simili → erano ridondanti, conviene unificarli.

| Flag | mean |SHAP| | Rank su 29 feature |
|------|-------------|------|
| home_promoted | 0.002218 | 16/29 |
| away_promoted | 0.002184 | 17/29 |

![SHAP Summary](shap_summary.png)

---

## 5. Classification Report

```
              precision    recall  f1-score   support

           H     0.5127    0.7833    0.6198       180
           D     0.0000    0.0000    0.0000       116
           A     0.5399    0.6197    0.5770       142

    accuracy                         0.5228       438
   macro avg     0.3509    0.4677    0.3989       438
weighted avg     0.3857    0.5228    0.4418       438

```

---

## 6. Confusion Matrix

![Confusion Matrix](confusion_matrix_final.png)

---

*Generato automaticamente da `src/evaluate.py`*

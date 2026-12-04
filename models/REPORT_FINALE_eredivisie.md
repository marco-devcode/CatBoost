# 🏆 Report Finale — CatBoost Eredivisie Match Prediction

**Data**: 2026-12-04 06:43
**Modello migliore**: Baseline (Pi-Rating + FE) — Eredivisie (`v1_baseline`)

---

## 1. Confronto Modelli

| Modello | Feature | RPS ↓ | Accuracy |
|---------|---------|-------|----------|
| Baseline (Pi-Rating + FE) — Eredivisie | 29 | 0.1318 | 52.33% ◄ **BEST**|

---

## 2. Metriche Modello Migliore

| Metrica | Valore | Note |
|---------|--------|------|
| **Accuracy** | 0.5233 | Target > 0.52 |
| **RPS** | 0.1318 | Più basso = meglio |
| **Recall Home Win** | 78.98% | |
| **Recall Draw** | 0.00% | Classe più difficile |
| **Recall Away Win** | 61.43% | |

---

## 3. Confronto con Bookmaker Bet365

| | RPS ↓ | Accuracy |
|--|-------|----------|
| **CatBoost (v1_baseline)** | 0.1318 | 52.33% |
| **Bet365** | 0.1319 | 52.33% |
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
| Scommesse piazzate | 125 |
| Bankroll iniziale | €1000 |
| Bankroll finale | €1079.28 |
| Profitto | €+79.28 |
| ROI | +7.9% |
| Stake totale | 63.8% del bankroll |

![Kelly Simulation](kelly_simulation.png)

---

## 4b. SHAP Analysis — Flag Neopromossa

> Mean |SHAP| misura quanto ogni feature sposta la predizione in media sul test set.
> Se ≈ 0 → il flag non porta segnale e può essere rimosso. Se `home_promoted`
> e `away_promoted` hanno valori simili → erano ridondanti, conviene unificarli.

| Flag | mean |SHAP| | Rank su 29 feature |
|------|-------------|------|
| home_promoted | 0.002195 | 16/29 |
| away_promoted | 0.002701 | 17/29 |

![SHAP Summary](shap_summary.png)

---

## 5. Classification Report

```
              precision    recall  f1-score   support

           H     0.5073    0.7898    0.6178       176
           D     0.0000    0.0000    0.0000       114
           A     0.5513    0.6143    0.5811       140

    accuracy                         0.5233       430
   macro avg     0.3529    0.4680    0.3996       430
weighted avg     0.3871    0.5233    0.4420       430

```

---

## 6. Confusion Matrix

![Confusion Matrix](confusion_matrix_final.png)

---

*Generato automaticamente da `src/evaluate.py`*

# 🏆 Report Finale — CatBoost Serie A Match Prediction

**Data**: 2026-12-07 18:21
**Modello migliore**: Baseline (Pi-Rating + FE) — Serie A (`v1_baseline`)

---

## 1. Confronto Modelli

| Modello | Feature | RPS ↓ | Accuracy |
|---------|---------|-------|----------|
| Baseline (Pi-Rating + FE) — Serie A | 29 | 0.1279 | 57.09% ◄ **BEST**|

---

## 2. Metriche Modello Migliore

| Metrica | Valore | Note |
|---------|--------|------|
| **Accuracy** | 0.5709 | Target > 0.52 |
| **RPS** | 0.1279 | Più basso = meglio |
| **Recall Home Win** | 81.43% | |
| **Recall Draw** | 2.48% | Classe più difficile |
| **Recall Away Win** | 65.54% | |

---

## 3. Confronto con Bookmaker Bet365

| | RPS ↓ | Accuracy |
|--|-------|----------|
| **CatBoost (v1_baseline)** | 0.1279 | 57.09% |
| **Bet365** | 0.1281 | 56.50% |
| **Delta** | +0.0002 ✅ | +0.0059 ✅ |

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
| away_promoted | 0.000219 | 17/29 |

![SHAP Summary](shap_summary.png)

---

## 5. Classification Report

```
              precision    recall  f1-score   support

           H     0.5607    0.8143    0.6641       210
           D     0.6000    0.0248    0.0476       121
           A     0.5859    0.6554    0.6187       177

    accuracy                         0.5709       508
   macro avg     0.5822    0.4981    0.4435       508
weighted avg     0.5788    0.5709    0.5014       508

```

---

## 6. Confusion Matrix

![Confusion Matrix](confusion_matrix_final.png)

---

*Generato automaticamente da `src/evaluate.py`*

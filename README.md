# ✈️ Pre-Departure Flight Delay Prediction using SMOTE

## Why we built it

To test whether a delay can be predicted before the plane leaves the gate.


![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![SMOTE](https://img.shields.io/badge/Imbalance-SMOTE-red)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> **Can we predict flight departure delays of 15+ minutes using only information available before the plane leaves the gate?**

---

## 📌 Table of Contents
- [Overview](#overview)
- [Team](#team)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [How to Run](#how-to-run)
- [Conclusion](#conclusion)

---

## 📖 Overview

Flight delays cost airlines billions and passengers valuable time. The aviation industry typically reacts to disruptions *after* they begin. This project flips that — building a machine learning system that predicts delays **before departure**, using pre-departure features, with delay and arrival columns removed to limit data leakage.

**Target Variable:** `DEP_DEL15`

| Class | Meaning |
|-------|---------|
| `0` | On Time (≤ 14 minutes late) |
| `1` | Delayed (≥ 15 minutes late) |

---

## 👥 Team

| Name |
|------|
| Dakshina Moorthy Ramesh |
| Harmeek Singh Wazir |
| Saran Nagarajan |
| Aswin Manmathan Sreedharan |

---

## 📊 Dataset

- **Source:** [BTS On-Time Performance Dataset](https://www.transtats.bts.gov/)
- **Period:** December 2024 – February 2025
- **Size:** 1,635,000+ flight records
- **Features:** Spatial, temporal, and airline details

### Class Distribution (Before SMOTE)

| Class | Count | Percentage |
|-------|-------|------------|
| On Time (0) | 1,287,747 | 78.8% |
| Delayed (1) | 320,487 | 19.6% |
| Missing (NaN) | 26,978 | 1.6% |

> ⚠️ **The Imbalance Trap:** A naive classifier always predicting "On Time" achieves 80% accuracy — making accuracy a misleading metric. We evaluate using **Recall, Precision, and F1-Score** instead.

---

## ⚙️ Methodology

### 1. Feature Engineering

| Technique | Description |
|-----------|-------------|
| **Leakage Prevention** | Removed all post-departure variables (arrival delay, weather causes, etc.) |
| **Categorical Encoding** | Label + frequency encoding for airlines, origins, destinations |
| **Temporal Extraction** | Departure hour, arrival hour and a rush-hour flag |

### 2. Handling Imbalance — SMOTE

SMOTE (Synthetic Minority Over-sampling Technique) was applied **on training data only** within the pipeline, improving the imbalance ratio from 4:1 to 2:1.

### 3. Modeling Strategy

- **Temporal split validation** — trained on Dec–Jan, tested on Feb to avoid look-ahead bias
- **Models compared:** Logistic Regression, Decision Tree, XGBoost
- **Class weighting:** also applied to all three models, on top of SMOTE

---

## 📈 Results

### Model Performance, February test set (default 0.5 threshold)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 57.00% | 25.17% | 60.20% | 35.50% | 0.610 |
| Decision Tree | 66.43% | 25.32% | 36.32% | 29.84% | 0.602 |
| **XGBoost** | 48.53% | 24.58% | 78.25% | 37.41% | **0.640** |

XGBoost ranks delayed flights best (highest ROC-AUC). At a threshold of 0.541 it reaches 70% recall and 26% precision on delayed flights, with 54% accuracy.

### Limitations
- The 0.541 threshold was chosen on the February test set, so the figures at that threshold are optimistic. A separate validation month would fix this.
- ROC-AUC of 0.640 is a weak signal. No weather or air traffic data is used.

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/Dakshu13/Delay-Flight-Prediction-using-SMOTE.git
cd Delay-Flight-Prediction-using-SMOTE
```

### 2. Install dependencies

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost matplotlib seaborn jupyter
```

### 3. Run the notebook

Download the three monthly files from BTS, update the paths in the first cell, then open `FlightDelayPrediction.ipynb`.

---

## ✅ Conclusion

By using **only pre-departure data**, applying **temporal validation**, and combining **SMOTE with XGBoost**, this project shows that pre-departure data alone gives only a modest signal for flight delays.

---


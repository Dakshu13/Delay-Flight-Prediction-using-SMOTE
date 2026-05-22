# Delay-Flight-Prediction-using-SMOTE

Here's the full README content — just copy everything between the lines and paste it into your GitHub README:

```markdown
# ✈️ Pre-Departure Flight Delay Prediction using SMOTE

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-green)
![SMOTE](https://img.shields.io/badge/Imbalance-SMOTE-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> **Can we predict flight departure delays of 15+ minutes using only information available before the plane leaves the gate?**

---

## 📌 Table of Contents
- [Overview](#overview)
- [Team](#team)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Conclusion](#conclusion)

---

## 📖 Overview

Flight delays cost airlines billions and passengers valuable time. The aviation industry typically reacts to disruptions *after* they begin. This project flips that — building a machine learning system that predicts delays **before departure**, using only pre-departure features to eliminate data leakage entirely.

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
|-------|-------|-----------|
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
| **Temporal Extraction** | Departure hour, day of week, and month extracted as cyclic features |

### 2. Handling Imbalance — SMOTE

SMOTE (Synthetic Minority Over-sampling Technique) was applied **on training data only** within the pipeline, improving the imbalance ratio from 4:1 to 2:1.

```
Before SMOTE → On Time: 887,822 (79.9%) | Delayed: 222,667 (20.1%)
After SMOTE  → On Time: 887,822 (66.7%) | Delayed: 443,911 (33.3%)
```

### 3. Modeling Strategy

- **Temporal split validation** — trained on Dec–Jan, tested on Feb to avoid look-ahead bias
- **Models compared:** Logistic Regression, Decision Tree, XGBoost, LightGBM
- **Hyperparameter tuning** applied to XGBoost (best performer)
- **Optimal threshold:** 0.458 (selected via Precision-Recall curve)

---

## 📈 Results

### Model Performance — February Test Set

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Train Time |
|-------|----------|-----------|--------|----------|----------|------------|
| Logistic Regression | 57.0% | 25.17% | 60.2% | 35.5% | 0.610 | 3.51s |
| Decision Tree | 66.43% | 25.32% | 36.32% | 29.84% | 0.602 | 13.13s |
| **XGBoost** ⭐ | **59.28%** | **26.71%** | **61.48%** | **37.24%** | **0.641** | 24.68s |
| LightGBM | 58.94% | 26.57% | 61.78% | 37.16% | 0.640 | 21.12s |

### 🏆 Winner: XGBoost
- Highest ROC-AUC: **0.641**
- Best F1-Score: **37.24%** (after tuning)
- Optimal decision threshold: **0.458**

### Top Predictive Features
| XGBoost | LightGBM |
|---------|----------|
| Departure Hour | Carrier Code |
| Day of Week | Origin City Market |
| Carrier Code | Distance |
| Cancelled | Departure Hour |
| Arrival Hour | Origin Airport |

---

## 🗂️ Project Structure

```
Delay-Flight-Prediction-using-SMOTE/
│
├── data/                   # Raw and processed datasets
├── notebooks/
│   ├── 01_EDA.ipynb        # Exploratory Data Analysis
│   ├── 02_Feature_Engineering.ipynb
│   ├── 03_Modeling.ipynb   # Model training & evaluation
│   └── 04_Tuning.ipynb     # Hyperparameter tuning & PR curve
├── models/                 # Saved model artifacts
├── outputs/                # Plots, confusion matrices, ROC curves
├── README.md
└── requirements.txt
```

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/Dakshu13/Delay-Flight-Prediction-using-SMOTE.git
cd Delay-Flight-Prediction-using-SMOTE
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebooks in order
```bash
jupyter notebook notebooks/01_EDA.ipynb
```

### Requirements
```
pandas
numpy
scikit-learn
xgboost
lightgbm
imbalanced-learn
matplotlib
seaborn
jupyter
```

---

## ✅ Conclusion

By using **only pre-departure data**, applying **temporal validation**, and combining **SMOTE with XGBoost**, this project demonstrates that flight delays can be meaningfully predicted before a plane ever leaves the gate — turning reactive delay management into proactive forecasting.

---

## 📄 License

This project is licensed under the MIT License.
```

To add it on GitHub — tap **Code** → tap `README.md` → tap **Edit** → paste this in → commit.

# Delay-Flight-Prediction-using-SMOTE

A machine learning project that predicts flight departure delays of 15+ minutes using only pre-departure information — before the plane leaves the gate.
Team

Dakshina Moorthy Ramesh
Harmeek Singh Wazir
Saran Nagarajan
Aswin Manmathan Sreedharan

Problem Statement
Flight delays cost airlines money and passengers time. The aviation industry typically reacts to disruptions after they begin rather than anticipating them. This project asks: can we predict departure delays using only information available before takeoff?
Dataset

Source: BTS On-Time Performance Dataset
Period: December 2024 – February 2025
Size: 1,635,000+ flight records
Features: Spatial, temporal, and airline details

Target Variable
DEP_DEL15 — binary classification:

Class 0: On Time (≤ 14 minutes late)
Class 1: Delayed (≥ 15 minutes late)

Methodology
Feature Engineering

Leakage Prevention: Removed all post-departure variables (arrival delay, weather causes, etc.)
Categorical Encoding: Label and frequency encoding for airlines, origins, and destinations
Temporal Extraction: Scheduled timestamps broken into hour of day, day of week, and month

Class Imbalance — SMOTE
The dataset was heavily imbalanced (~79% on-time). A naive classifier guessing "on-time" always would achieve 80% accuracy — making accuracy a misleading metric. We applied SMOTE (Synthetic Minority Over-sampling Technique) on the training set only to achieve a more balanced 2:1 ratio.
Modeling Strategy

Temporal split validation (train on Dec–Jan, test on Feb) to avoid look-ahead bias
Models compared: Logistic Regression, Decision Tree, XGBoost, LightGBM
Evaluation metrics: Precision, Recall, F1-Score, ROC-AUC

Results
ModelAccuracyPrecisionRecallF1-ScoreROC-AUCLogistic Regression57.0%25.17%60.2%35.5%0.610Decision Tree66.43%25.32%36.32%29.84%0.602XGBoost59.28%26.71%61.48%37.24%0.641LightGBM58.94%26.57%61.78%37.16%0.640
XGBoost emerged as the best model after hyperparameter tuning, with an optimal decision threshold of 0.458.
Key Findings

Departure hour is the strongest single predictor of delays
Delay rates spike in the late afternoon/evening as early-morning delays cascade through the network
Specific carriers (OH, B6, G4) and routes (to PBI, ELP, JFK) show structurally higher delay rates

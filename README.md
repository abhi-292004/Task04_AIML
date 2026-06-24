# Task 04 - Preprocessing Protocol

Dataset Used: Titanic Survival Prediction Dataset (Kaggle)

Records: 891
Features: Passenger demographics and travel information
Target: Survival Prediction

## Objective

Build a reusable and leak-free preprocessing pipeline for machine learning workflows.

## Features

- Missing value imputation
- Numerical feature scaling
- Categorical feature encoding
- Train-test leakage prevention
- Pipeline serialization using Joblib

## Configuration Driven Design

The configuration file controls:

- Random seed
- Test split ratio
- Model save path

## Edge Case Handling

- Missing values
- Unknown categories
- Reusable inference pipeline

## Output

A fitted preprocessing pipeline saved as:

models/preprocessor.pkl

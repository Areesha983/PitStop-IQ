# PitStop IQ
### An Explainable Machine Learning Application for Formula 1 Pit Stop Prediction

PitStop IQ is an Explainable Machine Learning project that predicts whether a Formula 1 driver is likely to make a pit stop on the following lap. It combines predictive modeling with SHAP and LIME explanations to help users understand both the model's predictions and the factors influencing them.

Developed as an academic project for the Introduction to Machine Learning course at the Institute of Business Administration (IBA), Karachi.

## Features

- Predict the probability of a pit stop on the next lap.
- Explore historical Formula 1 races by season, Grand Prix, session, driver, and lap.
- Enter custom lap telemetry for manual predictions.
- Explain predictions using SHAP and LIME.
- Evaluate explanation quality using local fidelity, SHAP reconstruction error, feature agreement, and directional agreement.
- Compare historical predictions with the actual outcome on the following lap.

## Dataset

The project uses publicly available Formula 1 timing and telemetry data collected through the TIF1 Python package.

The processed dataset contains:

- 99,464 driver-lap observations.
- Four seasons: 2022–2025.
- 23 model input features: 19 numerical and 4 categorical.
- A binary target, `PitNextLap`.

Each observation represents a driver's current lap. The target indicates whether that driver makes a pit stop on the next consecutive lap.

The 2022–2024 seasons are used for model development and cross-validation. The 2025 season is held out for final evaluation.

## Machine Learning Methodology

The project compares three models:

- Logistic Regression
- Random Forest
- XGBoost

A soft-voting ensemble is also evaluated.

The selected baseline is an XGBoost classifier. Race-grouped cross-validation is used during model selection, with Average Precision as the primary metric due to the highly imbalanced target.

The classification threshold is selected using out-of-fold predictions from the development data, rather than the held-out test set.

### Held-out Test Performance

The selected model was evaluated on the 2025 season.

| Metric | Result |
|---|---:|
| Average Precision | 0.0978 |
| ROC-AUC | 0.7506 |
| Precision | 0.1015 |
| Recall | 0.4293 |
| F1-score | 0.1642 |
| Balanced Accuracy | 0.6527 |

The model identifies a proportion of actual pit stops, but its precision is low and it produces false-positive alerts. These results should be interpreted in the context of the highly imbalanced target. The model is an academic baseline, not a production-ready race strategy system.

## Explainability

PitStop IQ uses two complementary local explanation methods.

### SHAP

SHAP estimates how individual features contribute to a model prediction. Feature contributions are mapped back to the original input features.

The SHAP reconstruction diagnostic checks whether the baseline value plus feature contributions reconstructs the model's predicted positive-class probability.

### LIME

LIME creates a locally weighted surrogate model around the selected observation. It identifies features influencing the local approximation.

The application reports local fidelity and compares the surrogate prediction with the original model prediction.

### Explanation Evaluation

The explainability experiments include:

- LIME local fidelity.
- SHAP reconstruction error.
- Top-three feature agreement.
- Directional agreement among shared features.
- Individual case studies.
- LIME stability across five random seeds.

SHAP and LIME use different approaches and assumptions, so their explanations can differ. Neither should be interpreted as a definitive causal explanation.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- SHAP
- LIME
- Streamlit
- TIF1
- Matplotlib
- Joblib

## Project Structure

```text
PitStop-IQ/
├── app/
│   ├── app.py
│   └── prediction.py
├── artifacts/
│   └── pitstop_iq_explainers.joblib
├── data/
│   └── processed/
│       ├── all_races.csv
│       └── modeling/
│           ├── development_2022_2024.csv
│           ├── heldout_test_2025.csv
│           └── feature_columns.txt
├── models/
│   └── pitstop_iq_selected_model.joblib
├── notebooks/
│   ├── 01_EDA_and_Data_Audit.ipynb
│   ├── 02_Preprocessing_and_Feature_Engineering.ipynb
│   ├── 03_Model_Training_and_Experiments.ipynb
│   ├── 04_Model_Evaluation.ipynb
│   └── 05_SHAP_and_LIME.ipynb
├── results/
├── src/
│   ├── explainability.py
│   └── race_data.py
├── .gitignore
└── requirements.txt


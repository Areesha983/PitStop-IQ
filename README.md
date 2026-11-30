# PitStop IQ

### Explainable machine learning for Formula 1 next-lap pit-stop prediction

![Python](https://img.shields.io/badge/Python-3.13-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B) ![Tests](https://img.shields.io/badge/Local%20tests-35%20passed-success)

PitStop IQ estimates whether a Formula 1 driver will make a pit stop on the following lap using current-lap telemetry, tyre information and race conditions. It combines machine learning with SHAP and LIME to explain individual predictions, compare historical race strategies and investigate model reliability.

Developed as a two-person academic project for the **Introduction to Machine Learning** course at the **Institute of Business Administration (IBA), Karachi**.

**Live application:** [https://f1-pitstop-iq.streamlit.app/](https://share.streamlit.io/)

**Shared repository:** [Areesha983/PitStop-IQ](https://github.com/Areesha983/PitStop-IQ)

## Application features

| Page | Functionality |
|---|---|
| Single Lap Intelligence | Manual telemetry input or historical lap selection, next-lap pit-stop score, SHAP and LIME explanations, explanation diagnostics and input validation. |
| Race Strategy Explorer | Compare three XGBoost models across a driver's 2025 race, inspect probability curves, thresholds, tyre stints, observed events, lap-level results and export historical predictions. |
| Model Insights | Explore saved model experiments, feature ablation, forward temporal validation, explanation quality, case studies, stability and limitations. |

The original 23-feature XGBoost model remains the interactive inference model. The two experimental models are represented by precomputed predictions in the historical explorer. SHAP and LIME explanations apply to the original model only.

## Dataset and prediction target

Publicly available F1 timing and telemetry data was collected using **TIF1** and processed into driver-lap observations spanning 2022–2025.

| Partition | Seasons | Observations | Purpose |
|---|---|---:|---|
| Development | 2022–2024 | 73,251 | Training, feature selection and validation |
| Evaluation | 2025 | 26,213 | Initially held-out evaluation; subsequently reused for retrospective comparison |
| Total | 2022–2025 | **99,464** | Processed modeling observations |

The binary target `PitNextLap` indicates whether a driver pits on the next consecutive lap. The original inputs comprise 23 features (19 numerical and four categorical), covering race progress, position, tyre compound and age, lap and sector times, speed measurements, weather and track status.

The final temporal candidate adds five historical features: `PaceChange`, `PositionChange`, `PaceRelativeToBest`, `TyreAgeRatio` and `TrackTempChange`. Historical features are computed within race/driver groups using information available by the current completed lap.

## System architecture

```mermaid
flowchart TD
    A[F1 timing and telemetry / TIF1] --> B[Data audit and preprocessing]
    B --> C[2022–2024 development data]
    B --> D[2025 evaluation data]
    C --> E[Grouped CV and forward temporal validation]
    E --> F[Original XGBoost pipeline]
    E --> G[Strategy and temporal candidates]
    F --> H[SHAP and LIME artifacts]
    F --> I[Single Lap Intelligence]
    H --> I
    D --> J[Historical model evaluation]
    F --> J
    G --> J
    J --> K[Saved predictions and research results]
    K --> L[Race Strategy Explorer]
    K --> M[Model Insights]
    H --> L
```

## Machine learning methodology

- Interpretable Logistic Regression baseline; Random Forest and XGBoost black-box models; soft-voting ensemble experiments.
- Race-grouped cross-validation during original model selection to reduce cross-race leakage.
- Average Precision (AP) as the primary ranking metric because pit-stop events are rare.
- Advanced feature engineering, individual/group feature ablation and hyperparameter optimization.
- Additional CatBoost and LightGBM experiments with original, contextual and temporal feature sets.
- Forward temporal validation: train on 2022 and validate on 2023; train on 2022–2023 and validate on 2024.
- Classification thresholds selected using development validation predictions rather than optimizing on 2025 outcomes.

### 2025 retrospective model comparison

| Metric | Original XGBoost | Strategy XGBoost | Temporal XGBoost |
|---|---:|---:|---:|
| Features | 23 | 27 | 28 |
| Average Precision | 0.09776 | 0.08521 | **0.10552** |
| ROC-AUC | 0.75061 | 0.71518 | **0.75973** |
| Accuracy | 86.21% | 87.77% | **91.90%** |
| Precision | 10.15% | 10.02% | **13.60%** |
| Recall | **42.93%** | 36.03% | 29.26% |
| F1-score | 0.16416 | 0.15676 | **0.18565** |
| Brier score (lower is better) | 0.029784 | 0.030447 | **0.029730** |
| Classification threshold | 8.02% | 9.35% | 11.70% |
| True positives | 355 | 298 | 242 |
| False positives | 3,143 | 2,677 | 1,538 |
| False negatives | 472 | 529 | 585 |
| True negatives | 22,243 | 22,709 | 23,848 |

The temporal candidate improved AP by approximately **7.94% relative** and F1 by **13.09% relative** compared with the original model. At their respective thresholds, false alerts decreased by **51.07%**, but recall decreased by 13.66 percentage points. The false-alert reduction therefore cannot be attributed solely to better ranking. Accuracy is also potentially misleading given the approximately 3.15% positive prevalence in 2025.

The strategy-enhanced candidate improved development scores but performed worse on 2025, demonstrating why development improvements must be checked on later seasons.

### Forward temporal validation

| Validation season | Original XGBoost AP | Temporal XGBoost AP |
|---|---:|---:|
| 2023 | 0.117239 | 0.128159 |
| 2024 | 0.083623 | 0.102164 |
| Mean | 0.100431 | **0.115162** |

The temporal candidate improved mean AP by approximately 14.7% in these two validation splits. These results are promising but are not proof of generalization to unseen future seasons.

## Explainable AI

### SHAP

SHAP estimates feature contributions to individual predictions. Contributions are mapped back to the original input features. A reconstruction diagnostic checks whether the baseline plus contributions reconstructs the predicted positive-class probability.

### LIME

LIME fits a locally weighted surrogate around a selected observation. The application reports local fidelity (R²), surrogate prediction, black-box prediction and their absolute difference, along with feature contributions and agreement with SHAP.

### Explanation evaluation

The research includes 30-observation configuration experiments, a 50-observation evaluation, three representative cases and a five-seed stability experiment.

| Diagnostic (50 observations) | Original LIME | Revised LIME |
|---|---:|---:|
| Mean local fidelity (R²) | 0.4390 | 0.2202 |
| Mean absolute surrogate prediction error | 0.05213 | 0.02531 |
| Mean top-three feature agreement with SHAP | 66.67% | 60.67% |

The revised LIME configuration reduces mean surrogate prediction error by approximately **51.46%**, at the cost of lower neighborhood fidelity and feature agreement. The mean SHAP reconstruction error in the revised evaluation is approximately `2.35e-8`. Five-seed testing produced identical top-three feature sets (Jaccard similarity 1.0) for one representative observation; this does not establish stability across all observations. Some LIME surrogate predictions fall outside the probability interval because the surrogate is not constrained to [0, 1].

SHAP and LIME have different assumptions. Agreement is a diagnostic, not a guarantee of explanation correctness, and neither method establishes causality.

## Repository structure

```text
PitStop-IQ/
├── app/
│   ├── app.py
│   ├── prediction.py
│   └── pages/
│       ├── 01_Race_Strategy_Explorer.py
│       └── 02_Model_Insights.py
├── artifacts/
│   └── pitstop_iq_explainers.joblib
├── data/processed/
│   ├── all_races.csv
│   └── modeling/
│       ├── development_2022_2024.csv
│       ├── heldout_test_2025.csv
│       └── feature_columns.txt
├── models/
│   └── pitstop_iq_selected_model.joblib
├── notebooks/
├── results/
├── src/
│   ├── explainability.py
│   ├── explainability_v2.py
│   ├── race_data.py
│   ├── strategy_features.py
│   ├── input_validation.py
│   └── ui_navigation.py
├── tests/
│   ├── test_explainability.py
│   ├── test_input_validation.py
│   └── test_strategy_features.py
├── .streamlit/config.toml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

### Research notebooks

| Notebook | Purpose |
|---|---|
| 01 | Exploratory data analysis and data audit |
| 02 | Preprocessing and feature engineering |
| 03 | Model training and comparative experiments |
| 04 | Model evaluation |
| 05 | SHAP and LIME |
| 06 | Advanced feature engineering and ablation |
| 07 | Enhanced model tuning |
| 08 | Threshold calibration and evaluation |
| 09 | Explainability validation |
| 10 | Explainability enhancement |
| 11 | Context-aware modeling, temporal validation and historical explorer export |

Key result files include `selected_model_summary.json`, `temporal_model_final_comparison.csv`, `context_model_temporal_results.csv`, `lime_selected_config.json`, `race_explorer_predictions_2025.csv` and `race_explorer_config.json` in `results/`.

## Getting started

Python 3.13 is the locally tested version. From a terminal:

```bash
git clone https://github.com/Areesha983/PitStop-IQ.git
cd PitStop-IQ
python -m venv .venv
```

Activate the environment (Windows CMD):

```cmd
.venv\Scripts\activate.bat
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install application dependencies and launch:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

Open `http://localhost:8501` if the browser does not open automatically. The committed original model and explanation artifacts enable inference without retraining. Use only trusted serialized artifacts.

For notebook reproduction and automated testing:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

Run notebooks in numerical order when reproducing the full research workflow. Experimental model artifacts can be generated locally; they are not required for historical comparison in the app.

## Testing and reproducibility

The local Windows/Python 3.13 environment passed **35 automated tests in 28.13 seconds**, with three non-fatal SHAP/Matplotlib pending-deprecation warnings. `pip check` reported no broken requirements.

| Test category | Passed |
|---|---:|
| Strategy feature engineering (including race/driver isolation and future-information checks) | 10 |
| Explainability and inference (including reconstruction, encoding and reproducibility) | 12 |
| Manual input validation | 13 |
| Total | **35** |

These are local test results, not a guarantee of cloud compatibility or predictive performance. Browser-level interaction tests should be repeated after deployment updates.

## Deployment

The app is deployed through Streamlit Community Cloud using the deployment fork. Configuration:

- Branch: `main`
- Entry point: `app/app.py`
- Python: 3.13
- Deployment dependencies: `requirements.txt`

The shared repository remains the source for team development. After changes are pushed there, synchronize the deployment fork using **Sync fork → Update branch** on GitHub. Streamlit monitors the fork and redeploys from its updated branch. Resolve any merge conflicts before updating.

## Technology stack

Python · pandas · NumPy · scikit-learn · XGBoost · CatBoost · LightGBM · SHAP · LIME · Streamlit · TIF1 · Matplotlib · Altair · Joblib · pytest · Jupyter.

## Limitations and future work

- Pit-stop events are rare; precision remains low and the temporal model trades recall for fewer false alerts.
- Scores are uncalibrated model probability estimates, not guaranteed real-world probabilities.
- 2025 was originally held out but has since been examined repeatedly. Results of subsequent model development are retrospective, not independent prospective evidence.
- Future evaluation on an untouched season is needed to verify improvements.
- The model uses observed telemetry and does not fully account for team strategy, competitor gaps, pit-lane time loss or scheduled race distance.
- SHAP/LIME validation applies to the original model only; the experimental models require their own explanation validation.
- Explanation fidelity and stability vary by observation; neither explanation method proves causation.
- This is an educational prototype, not a production-ready race strategy or safety-critical decision system.



## References

- Chen, T. and Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. [Paper](https://doi.org/10.1145/2939672.2939785).
- Lundberg, S. M. and Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. [Paper](https://arxiv.org/abs/1705.07874).
- Ribeiro, M. T., Singh, S. and Guestrin, C. (2016). *Why Should I Trust You? Explaining the Predictions of Any Classifier*. [Paper](https://doi.org/10.1145/2939672.2939778).
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [SHAP documentation](https://shap.readthedocs.io/)
- [Streamlit documentation](https://docs.streamlit.io/)

---



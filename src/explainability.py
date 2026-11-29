
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import shap

from lime.lime_tabular import LimeTabularExplainer


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "pitstop_iq_selected_model.joblib"

SUMMARY_PATH = PROJECT_ROOT / "results" / "selected_model_summary.json"

DEVELOPMENT_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "modeling"
    / "development_2022_2024.csv"
)

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
EXPLAINER_ARTIFACT_PATH = (
    ARTIFACT_DIR / "pitstop_iq_explainers.joblib"
)


# ============================================================
# 2. LOAD SAVED MODEL AND REFERENCE DATA
# ============================================================

def load_explainability_resources():

    model = joblib.load(MODEL_PATH)

    summary = json.loads(
        SUMMARY_PATH.read_text(encoding="utf-8")
    )

    development_df = pd.read_csv(DEVELOPMENT_DATA_PATH)

    feature_columns = summary["feature_columns"]

    numeric_features = summary["numeric_features"]

    categorical_features = summary["categorical_features"]

    X_background = development_df[feature_columns].copy()

    return (
        model,
        summary,
        X_background,
        feature_columns,
        numeric_features,
        categorical_features
    )


# ============================================================
# 3. INITIALIZE SHAP AND LIME EXPLAINERS
# ============================================================

def create_explainers():

    (
        model,
        summary,
        X_background,
        feature_columns,
        numeric_features,
        categorical_features
    ) = load_explainability_resources()

    preprocessor = model.named_steps["preprocessor"]

    xgb_model = model.named_steps["model"]

    # --------------------------------------------------------
    # SHAP: Transform background data using saved preprocessor
    # --------------------------------------------------------

    X_background_transformed = preprocessor.transform(
        X_background
    )

    transformed_feature_names = (
        preprocessor.get_feature_names_out()
    )

    X_background_transformed = pd.DataFrame(
        X_background_transformed,
        columns=transformed_feature_names
    )

    shap_explainer = shap.TreeExplainer(
        xgb_model,
        data=X_background_transformed,
        model_output="probability",
        feature_perturbation="interventional"
    )


    # --------------------------------------------------------
    # LIME: Use original 23 features
    # --------------------------------------------------------

    categorical_indices = [
        feature_columns.index(feature)
        for feature in categorical_features
    ]

    categorical_names = {}

    # Convert categorical values into string representations.
    X_lime_background = X_background.copy()

    for feature in categorical_features:

        X_lime_background[feature] = (
            X_lime_background[feature]
            .fillna("MISSING")
            .astype(str)
        )

        categories = (
            X_lime_background[feature]
            .astype("category")
            .cat.categories
        )

        X_lime_background[feature] = (
            pd.Categorical(
                X_lime_background[feature],
                categories=categories
            ).codes
        )

        categorical_names[
            feature_columns.index(feature)
        ] = categories.tolist()

    # Impute numeric missing values using the medians
    # learned by the original model training pipeline.

    numeric_imputer = (
        preprocessor
        .named_transformers_["numeric"]
        .named_steps["imputer"]
    )

    numeric_medians = dict(
        zip(numeric_features, numeric_imputer.statistics_)
    )

    for feature in numeric_features:

        X_lime_background[feature] = (
            X_lime_background[feature]
            .fillna(numeric_medians[feature])
        )

    lime_training_data = (
        X_lime_background[feature_columns].astype(float)
    )


    lime_explainer = LimeTabularExplainer(
        training_data=lime_training_data.values,
        feature_names=feature_columns,
        categorical_features=categorical_indices,
        categorical_names=categorical_names,
        mode="classification",
        class_names=["No Pit Stop", "Pit Stop"],
        discretize_continuous=False,
        random_state=42
    )


    return {
        "model": model,
        "summary": summary,
        "background": X_background,
        "feature_columns": feature_columns,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "preprocessor": preprocessor,
        "xgb_model": xgb_model,
        "shap_explainer": shap_explainer,
        "lime_explainer": lime_explainer,
        "transformed_feature_names": transformed_feature_names,
        "lime_training_data": lime_training_data.values,
        "categorical_indices": categorical_indices,
        "categorical_names": categorical_names
    }



# ============================================================
# 4. SHAP EXPLANATION
# ============================================================

def explain_with_shap(resources, input_df):

    preprocessor = resources["preprocessor"]

    xgb_model = resources["xgb_model"]

    explainer = resources["shap_explainer"]

    feature_columns = resources["feature_columns"]

    transformed_names = resources["transformed_feature_names"]

    transformed_input = preprocessor.transform(input_df[feature_columns])

    transformed_input = pd.DataFrame(
        transformed_input,
        columns=transformed_names
    )

    shap_values = explainer(transformed_input)

    values = np.asarray(shap_values.values)

    if values.ndim == 3:
        values = values[:, :, 1]

    transformed_contributions = values[0]

    base_value = float(np.asarray(shap_values.base_values).reshape(-1)[0])

    # Group one-hot encoded columns back into original features.

    grouped_contributions = {}

    for original_feature in feature_columns:

        matching_indices = [
            i for i, name in enumerate(transformed_names)
            if name == f"numeric__{original_feature}"
            or name.startswith(
                f"categorical__{original_feature}_"
            )
        ]

        if matching_indices:

            grouped_contributions[original_feature] = float(
                transformed_contributions[matching_indices].sum()
            )

    reconstructed_probability = (
        base_value + sum(grouped_contributions.values())
    )

    actual_probability = float(
        resources["model"].predict_proba(input_df[feature_columns])[0, 1]
    )

    reconstruction_error = abs(
        actual_probability - reconstructed_probability
    )

    shap_df = pd.DataFrame({
        "Feature": list(grouped_contributions.keys()),
        "SHAP Value": list(grouped_contributions.values())
    })

    shap_df["Absolute SHAP"] = shap_df["SHAP Value"].abs()

    shap_df = shap_df.sort_values(
        "Absolute SHAP",
        ascending=False
    ).reset_index(drop=True)

    return {
        "contributions": shap_df,
        "base_value": base_value,
        "reconstructed_probability": reconstructed_probability,
        "actual_probability": actual_probability,
        "reconstruction_error": reconstruction_error
    }



def explain_with_lime(resources, input_df):

    explainer = resources["lime_explainer"]

    model = resources["model"]

    feature_columns = resources["feature_columns"]

    categorical_features = resources["categorical_features"]

    numeric_features = resources["numeric_features"]

    row = input_df[feature_columns].iloc[0].copy()

    # Use the numeric medians learned during model training.
    # These are the same values used to prepare LIME's
    # reference data.

    preprocessor = resources["preprocessor"]

    numeric_imputer = (
        preprocessor
        .named_transformers_["numeric"]
        .named_steps["imputer"]
    )

    numeric_medians = dict(
        zip(numeric_features, numeric_imputer.statistics_)
    )

    # Encode categorical values using the categories
    # stored by the LIME explainer.

    lime_row = row.copy()

    for feature in categorical_features:

        index = feature_columns.index(feature)

        categories = explainer.categorical_names[index]

        value = str(row[feature])

        if pd.isna(row[feature]):
            value = "MISSING"

        if value not in categories:
            value = categories[0]

        lime_row[feature] = categories.index(value)

    # Impute missing numeric values using training medians.

    for feature in numeric_features:

        lime_row[feature] = pd.to_numeric(
            lime_row[feature],
            errors="coerce"
        )

        if pd.isna(lime_row[feature]):
            lime_row[feature] = numeric_medians[feature]

    lime_row = lime_row.astype(float).values

    # LIME generates perturbed observations using its
    # original training distribution.

    def predict_function(encoded_data):

        decoded_data = pd.DataFrame(
            encoded_data,
            columns=feature_columns
        )

        for feature in categorical_features:

            index = feature_columns.index(feature)

            categories = explainer.categorical_names[index]

            decoded_data[feature] = [
                categories[
                    min(
                        max(int(round(value)), 0),
                        len(categories) - 1
                    )
                ]
                for value in decoded_data[feature]
            ]

        for feature in numeric_features:

            decoded_data[feature] = pd.to_numeric(
                decoded_data[feature],
                errors="coerce"
            )

        # Restore original boolean types.

        decoded_data["FreshTyre"] = (
            decoded_data["FreshTyre"].astype(str) == "True"
        )

        decoded_data["Rainfall"] = (
            decoded_data["Rainfall"].astype(str) == "True"
        )

        return model.predict_proba(
            decoded_data[feature_columns]
        )

    explanation = explainer.explain_instance(
        data_row=lime_row,
        predict_fn=predict_function,
        labels=(1,),
        num_features=10,
        num_samples=5000
    )

    local_prediction = explanation.local_pred

    surrogate_prediction = float(
        local_prediction[0]
        if len(local_prediction) == 1
        else local_prediction[1]
    )

    # Use the original observation for the black-box prediction.
    black_box_prediction = float(
        model.predict_proba(input_df[feature_columns])[0, 1]
    )

    lime_fidelity = float(explanation.score)

    lime_list = explanation.as_list(label=1)

    lime_df = pd.DataFrame(
        lime_list,
        columns=["Feature", "LIME Weight"]
    )

    lime_df["Absolute Weight"] = lime_df["LIME Weight"].abs()

    lime_df = lime_df.sort_values(
        "Absolute Weight",
        ascending=False
    ).reset_index(drop=True)

    return {
        "explanation": explanation,
        "contributions": lime_df,
        "fidelity": lime_fidelity,
        "surrogate_prediction": surrogate_prediction,
        "black_box_prediction": black_box_prediction,
        "prediction_difference": abs(
            black_box_prediction - surrogate_prediction
        )
    }


# ============================================================
# 6. TOP-3 FEATURE AGREEMENT
# ============================================================


def calculate_feature_agreement(shap_result, lime_result):

    shap_df = shap_result["contributions"].copy()

    lime_df = lime_result["contributions"].copy()

    # Map LIME's feature descriptions to original feature names.
    # Examples:
    # "TyreLife <= 6" -> "TyreLife"
    # "Compound=SOFT" -> "Compound"

    original_features = shap_df["Feature"].tolist()

    def map_lime_feature(lime_description):

        lime_description = str(lime_description).strip()

        # Match the longest original feature name first.
        # This avoids accidental partial matches.

        matching_features = [
            feature
            for feature in original_features
            if (
                lime_description == feature
                or lime_description.startswith(feature + " ")
                or lime_description.startswith(feature + "=")
                or lime_description.startswith(feature + "<")
                or lime_description.startswith(feature + ">")
            )
        ]

        if matching_features:
            return max(matching_features, key=len)

        return None

    lime_df["Original Feature"] = (
        lime_df["Feature"].apply(map_lime_feature)
    )

    lime_df = lime_df.dropna(
        subset=["Original Feature"]
    )

    # If multiple LIME rules map to the same original feature,
    # retain the rule with the largest absolute contribution.

    lime_df["Absolute Weight"] = lime_df["LIME Weight"].abs()

    lime_grouped = (
        lime_df.sort_values(
            "Absolute Weight",
            ascending=False
        )
        .drop_duplicates(
            subset=["Original Feature"]
        )
    )

    shap_top3_df = shap_df.head(3)

    lime_top3_df = lime_grouped.head(3)

    shap_top3 = shap_top3_df["Feature"].tolist()

    lime_top3 = lime_top3_df["Original Feature"].tolist()

    shared_features = set(shap_top3) & set(lime_top3)

    # Top-3 feature agreement.

    top3_agreement = len(shared_features) / 3

    # Directional agreement among shared features.

    shap_directions = dict(
        zip(
            shap_df["Feature"],
            shap_df["SHAP Value"]
        )
    )

    lime_directions = dict(
        zip(
            lime_grouped["Original Feature"],
            lime_grouped["LIME Weight"]
        )
    )

    directional_matches = []

    for feature in shared_features:

        shap_sign = np.sign(shap_directions[feature])

        lime_sign = np.sign(lime_directions[feature])

        directional_matches.append(
            shap_sign == lime_sign
        )

    directional_agreement = (
        float(np.mean(directional_matches))
        if directional_matches
        else np.nan
    )

    return {
        "shap_top3": shap_top3,
        "lime_top3": lime_top3,
        "shared_features": sorted(shared_features),
        "shared_count": len(shared_features),
        "top3_agreement": top3_agreement,
        "directional_agreement": directional_agreement
    }


# ============================================================
# 7. SAVE AND LOAD EXPLAINER ARTIFACTS
# ============================================================


# ============================================================
# 7. SAVE AND LOAD EXPLAINER ARTIFACTS
# ============================================================

def save_explainers():

    print("Creating SHAP and LIME explainers...")

    resources = create_explainers()

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    artifact_bundle = {

        # Save the actual SHAP explainer.
        "shap_explainer": resources["shap_explainer"],

        # Save LIME's reference data and configuration.
        # The LIME object itself is reconstructed when loaded.
        "lime_training_data": resources["lime_training_data"],

        "categorical_indices": resources["categorical_indices"],

        "categorical_names": resources["categorical_names"],

        "feature_columns": resources["feature_columns"],

        "transformed_feature_names": (
            resources["transformed_feature_names"]
        ),

        "lime_configuration": {
            "mode": "classification",
            "class_names": ["No Pit Stop", "Pit Stop"],
            "discretize_continuous": False,
            "random_state": 42
        }
    }

    joblib.dump(
        artifact_bundle,
        EXPLAINER_ARTIFACT_PATH
    )

    print("\nExplainer artifacts saved successfully.")

    print("Artifact:", EXPLAINER_ARTIFACT_PATH)

    return EXPLAINER_ARTIFACT_PATH


def load_saved_explainers():

    if not EXPLAINER_ARTIFACT_PATH.exists():

        raise FileNotFoundError(
            f"Explainer artifacts not found: "
            f"{EXPLAINER_ARTIFACT_PATH}. "
            f"Run save_explainers() first."
        )

    # Load the existing trained model.
    model = joblib.load(MODEL_PATH)

    summary = json.loads(
        SUMMARY_PATH.read_text(encoding="utf-8")
    )

    artifact_bundle = joblib.load(
        EXPLAINER_ARTIFACT_PATH
    )

    # Load saved LIME reference data.
    lime_config = artifact_bundle["lime_configuration"]

    lime_explainer = LimeTabularExplainer(
        training_data=artifact_bundle["lime_training_data"],
        feature_names=artifact_bundle["feature_columns"],
        categorical_features=artifact_bundle["categorical_indices"],
        categorical_names=artifact_bundle["categorical_names"],
        mode=lime_config["mode"],
        class_names=lime_config["class_names"],
        discretize_continuous=lime_config["discretize_continuous"],
        random_state=lime_config["random_state"]
    )

    return {
        "model": model,
        "summary": summary,
        "feature_columns": summary["feature_columns"],
        "numeric_features": summary["numeric_features"],
        "categorical_features": summary["categorical_features"],
        "preprocessor": model.named_steps["preprocessor"],
        "xgb_model": model.named_steps["model"],
        "shap_explainer": artifact_bundle["shap_explainer"],
        "lime_explainer": lime_explainer,
        "transformed_feature_names": (
            artifact_bundle["transformed_feature_names"]
        )
    }

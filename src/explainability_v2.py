"""Reproducible local explanations for the original PitStop IQ model."""
import joblib
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from src.explainability import (
    load_saved_explainers,
    explain_with_shap,
    EXPLAINER_ARTIFACT_PATH,
)


def load_resources():
    resources = load_saved_explainers()
    artifact = joblib.load(EXPLAINER_ARTIFACT_PATH)
    for key in ("lime_training_data", "categorical_indices", "categorical_names"):
        resources[key] = artifact[key]
    return resources


def category_token(feature, value):
    """Normalize a category without changing its meaning."""
    if pd.isna(value) or str(value) == "MISSING":
        return "MISSING"
    if feature in ("FreshTyre", "Rainfall"):
        text = str(value).strip().lower()
        if text in ("true", "1", "1.0"):
            return "True"
        if text in ("false", "0", "0.0"):
            return "False"
        raise ValueError(f"Invalid Boolean: {feature}={value!r}")
    if feature == "TrackStatus":
        number = float(value)
        if not np.isfinite(number) or not number.is_integer():
            raise ValueError(f"Invalid TrackStatus: {value!r}")
        return str(int(number))
    return str(value)


def decode_category(feature, token):
    if token == "MISSING":
        return np.nan
    if feature in ("FreshTyre", "Rainfall"):
        return token == "True"
    if feature == "TrackStatus":
        return int(token)
    return token


def explain_with_lime_v2(
    resources, input_df, seed=42, num_samples=5000,
    discretize=True, kernel_width=None
):
    features = list(resources["feature_columns"])
    categorical = list(resources["categorical_features"])
    numerical = list(resources["numeric_features"])
    model = resources["model"]
    preprocessor = resources["preprocessor"]

    if len(input_df) != 1:
        raise ValueError("Exactly one observation is required.")
    missing = set(features) - set(input_df.columns)
    if missing:
        raise ValueError(f"Missing input features: {sorted(missing)}")

    original = input_df[features].copy()
    row = original.iloc[0]
    # Preserve saved code order; do not mutate shared resources.
    category_names = {
        features.index(f): [category_token(f, v) for v in
                            resources["categorical_names"][features.index(f)]]
        for f in categorical
    }
    numeric_imputer = (
        preprocessor.named_transformers_["numeric"].named_steps["imputer"]
    )
    medians = dict(zip(numerical, numeric_imputer.statistics_))
    encoded_row = np.empty(len(features), dtype=float)
    unseen_categories = []

    for i, feature in enumerate(features):
        if feature in categorical:
            token = category_token(feature, row[feature])
            if token not in category_names[i]:
                # Preserve the original observation even if this category
                # was absent from the saved LIME reference sample.
                category_names[i].append(token)
                unseen_categories.append(feature)
            encoded_row[i] = category_names[i].index(token)
        else:
            value = pd.to_numeric(row[feature], errors="raise")
            encoded_row[i] = medians[feature] if pd.isna(value) else value

    if not np.isfinite(encoded_row).all():
        raise ValueError("Non-finite LIME input after imputation.")

    def decode(encoded_data):
        decoded = pd.DataFrame(encoded_data, columns=features)
        for feature in categorical:
            i = features.index(feature)
            names = category_names[i]
            codes = np.rint(decoded[feature].to_numpy()).astype(int)
            if ((codes < 0) | (codes >= len(names))).any():
                raise ValueError(f"Invalid LIME category code: {feature}")
            decoded[feature] = [decode_category(feature, names[c]) for c in codes]
        for feature in numerical:
            decoded[feature] = pd.to_numeric(decoded[feature], errors="raise")
        return decoded[features]

    def predict_function(encoded_data):
        return model.predict_proba(decode(encoded_data))

    black_box_probability = float(model.predict_proba(original)[0, 1])
    decoded_row = decode(encoded_row.reshape(1, -1))
    encoded_probability = float(model.predict_proba(decoded_row)[0, 1])

    # Verify the fitted model receives equivalent transformed features.
    def dense(values):
        return values.toarray() if hasattr(values, "toarray") else np.asarray(values)

    original_transformed = dense(preprocessor.transform(original))
    decoded_transformed = dense(preprocessor.transform(decoded_row))
    if not np.allclose(original_transformed, decoded_transformed,
                       rtol=1e-8, atol=1e-8, equal_nan=True):
        raise ValueError("LIME round trip changed model preprocessing. "
                         f"Original={black_box_probability:.10f}, "
                         f"decoded={encoded_probability:.10f}")
    if not np.isclose(black_box_probability, encoded_probability,
                      atol=1e-6, rtol=1e-5):
        raise ValueError("LIME encoding changed the model prediction. "
                         f"Original={black_box_probability:.10f}, "
                         f"decoded={encoded_probability:.10f}")

    config = dict(
        training_data=np.asarray(resources["lime_training_data"], dtype=float),
        feature_names=features,
        categorical_features=list(resources["categorical_indices"]),
        categorical_names=category_names,
        mode="classification",
        class_names=["No Pit Stop", "Pit Stop"],
        discretize_continuous=discretize,
        feature_selection="none",
        random_state=seed,
    )
    if kernel_width is not None:
        config["kernel_width"] = float(kernel_width)
    explainer = LimeTabularExplainer(**config)
    explanation = explainer.explain_instance(
        data_row=encoded_row, predict_fn=predict_function,
        labels=(1,), num_features=len(features), num_samples=num_samples,
    )
    weights = explanation.local_exp[1]
    rules = explanation.as_list(label=1)
    contributions = pd.DataFrame([
        {"Feature": features[i], "Rule": rule, "LIME Weight": float(weight)}
        for (i, weight), (rule, _) in zip(weights, rules)
    ])
    contributions["Absolute Weight"] = contributions["LIME Weight"].abs()
    contributions = contributions.sort_values(
        "Absolute Weight", ascending=False, kind="stable"
    ).reset_index(drop=True)
    surrogate = float(np.asarray(explanation.local_pred).reshape(-1)[0])
    return {
        "explanation": explanation,
        "contributions": contributions,
        "fidelity": float(explanation.score),
        "surrogate_prediction": surrogate,
        "black_box_prediction": black_box_probability,
        "decoded_probability": encoded_probability,
        "encoding_error": abs(black_box_probability - encoded_probability),
        "prediction_difference": abs(black_box_probability - surrogate),
        "seed": seed,
        "num_samples": num_samples,
        "discretize": discretize,
        "kernel_width": kernel_width,
        "unseen_categories": unseen_categories,
    }


def calculate_agreement_v2(shap_result, lime_result):
    shap_df = shap_result["contributions"].sort_values("Absolute SHAP", ascending=False)
    lime_df = lime_result["contributions"].sort_values("Absolute Weight", ascending=False)
    shap_top3 = shap_df["Feature"].head(3).tolist()
    lime_top3 = lime_df["Feature"].head(3).tolist()
    shared = sorted(set(shap_top3) & set(lime_top3))
    shap_weights = shap_df.set_index("Feature")["SHAP Value"]
    lime_weights = lime_df.set_index("Feature")["LIME Weight"]
    matches = [
        np.sign(shap_weights[f]) == np.sign(lime_weights[f])
        for f in shared
        if abs(shap_weights[f]) > 1e-12 and abs(lime_weights[f]) > 1e-12
    ]
    # Rule-sign agreement is heuristic, not causal equivalence.
    directional = float(np.mean(matches)) if matches and lime_result["discretize"] else np.nan
    return {
        "shap_top3": shap_top3,
        "lime_top3": lime_top3,
        "shared_features": shared,
        "shared_count": len(shared),
        "top3_agreement": len(shared) / 3,
        "directional_agreement": directional,
    }

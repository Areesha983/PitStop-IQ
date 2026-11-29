
from pathlib import Path
import json
import joblib
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "pitstop_iq_selected_model.joblib"
SUMMARY_PATH = BASE_DIR / "results" / "selected_model_summary.json"


def load_model():
    """Load the trained model and its configuration."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Model summary not found: {SUMMARY_PATH}")

    model = joblib.load(MODEL_PATH)

    with open(SUMMARY_PATH, "r", encoding="utf-8") as file:
        summary = json.load(file)

    return model, summary


def validate_input(input_data, feature_columns):
    """Validate and arrange input features in the model's expected order."""

    missing_features = [
        feature for feature in feature_columns
        if feature not in input_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Preserve the exact feature order used during training.
    input_df = pd.DataFrame(
        [[input_data[feature] for feature in feature_columns]],
        columns=feature_columns
    )

    return input_df


def make_prediction(model, input_df, threshold):
    """Generate class probabilities and the final threshold-based prediction."""

    probabilities = model.predict_proba(input_df)[0]

    no_pit_probability = float(probabilities[0])
    pit_probability = float(probabilities[1])

    predicted_class = int(pit_probability >= threshold)

    return {
        "predicted_class": predicted_class,
        "prediction": (
            "Pit Stop Likely"
            if predicted_class == 1
            else "No Pit Stop Expected"
        ),
        "pit_probability": pit_probability,
        "no_pit_probability": no_pit_probability,
        "threshold": float(threshold)
    }


def predict_from_input(model, input_data, summary):
    """Validate user input and return the model prediction."""

    feature_columns = summary["feature_columns"]
    threshold = float(summary["classification_threshold"])
    input_df = validate_input(input_data, feature_columns)

    result = make_prediction(
        model=model,
        input_df=input_df,
        threshold=threshold
    )

    return result, input_df

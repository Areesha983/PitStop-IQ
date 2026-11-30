"""
Generate plain-language interpretations of
PitStop IQ model predictions.
"""

FEATURE_LABELS = {
    "LapNumber": "current race lap",
    "Stint": "current tyre stint",
    "TyreLife": "tyre age",
    "Position": "race position",
    "LapTimeSeconds": "lap time",
    "Sector1Time": "sector one time",
    "Sector2Time": "sector two time",
    "Sector3Time": "sector three time",
    "SpeedI1": "first intermediate speed",
    "SpeedI2": "second intermediate speed",
    "SpeedFL": "finish-line speed",
    "SpeedST": "speed trap measurement",
    "AirTemp": "air temperature",
    "TrackTemp": "track temperature",
    "Humidity": "humidity",
    "Pressure": "air pressure",
    "WindSpeed": "wind speed",
    "WindDirectionSin": "wind direction component",
    "WindDirectionCos": "wind direction component",
    "Compound": "tyre compound",
    "FreshTyre": "tyre freshness",
    "Rainfall": "rainfall",
    "TrackStatus": "track conditions"
}


def friendly_name(feature):

    return FEATURE_LABELS.get(
        feature,
        feature
    )


def generate_plain_explanation(
    shap_result,
    lime_result,
    threshold
):

    probability = float(
        shap_result["actual_probability"]
    )

    contributions = (
        shap_result["contributions"]
        .copy()
    )

    increasing = (
        contributions[
            contributions["SHAP Value"] > 0
        ]
        .sort_values(
            "SHAP Value",
            ascending=False
        )
        .head(3)
    )

    decreasing = (
        contributions[
            contributions["SHAP Value"] < 0
        ]
        .sort_values(
            "SHAP Value",
            ascending=True
        )
        .head(3)
    )

    increasing_names = [
        friendly_name(f)
        for f in increasing["Feature"]
    ]

    decreasing_names = [
        friendly_name(f)
        for f in decreasing["Feature"]
    ]

    increasing_names = list(
        dict.fromkeys(increasing_names)
    )

    decreasing_names = list(
        dict.fromkeys(decreasing_names)
    )

    paragraphs = [

        f"The model estimates a "
        f"{probability:.1%} chance of a pit stop "
        f"on the next lap."
    ]

    if probability >= threshold:

        paragraphs.append(
            f"This exceeds the model's "
            f"{threshold:.1%} alert threshold, "
            "so a pit-stop alert is generated."
        )

    else:

        paragraphs.append(
            f"This is below the model's "
            f"{threshold:.1%} alert threshold, "
            "so no pit-stop alert is generated."
        )

    if increasing_names:

        paragraphs.append(
            "According to SHAP, the observed "
            "values of the following features "
            "contributed most toward increasing "
            "the estimated probability: "
            + ", ".join(increasing_names)
            + "."
        )

    if decreasing_names:

        paragraphs.append(
            "The observed values of these features "
            "contributed toward decreasing "
            "the estimated probability: "
            + ", ".join(decreasing_names)
            + "."
        )

    if lime_result["fidelity"] < 0.5:

        paragraphs.append(
            "The LIME surrogate has limited local "
            "fidelity for this observation, so its "
            "feature weights should be interpreted "
            "with caution."
        )

    paragraphs.append(
        "These explanations describe the behavior "
        "of the trained model. They do not establish "
        "causal relationships or guarantee that "
        "a driver will make a pit stop."
    )

    return "\n\n".join(paragraphs)
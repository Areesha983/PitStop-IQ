"""
Integration tests for the PitStop IQ
explanation pipeline.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from src.explainability import (
    explain_with_shap
)

from src.explainability_v2 import (
    load_resources,
    explain_with_lime_v2,
    calculate_agreement_v2
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def resources():
    return load_resources()


@pytest.fixture(scope="module")
def config():

    path = (
        PROJECT_ROOT
        / "results"
        / "lime_selected_config.json"
    )

    with open(path) as file:
        return json.load(file)


@pytest.fixture(scope="module")
def observation(resources):

    path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "modeling"
        / "heldout_test_2025.csv"
    )

    data = pd.read_csv(path)

    features = resources["feature_columns"]

    return data.sample(
        n=1,
        random_state=42
    )[features]


@pytest.fixture(scope="module")
def lime_result(
    resources,
    config,
    observation
):

    return explain_with_lime_v2(
        resources,
        observation,
        seed=42,
        num_samples=config["num_samples"],
        discretize=config["discretize"],
        kernel_width=config["kernel_width"]
    )


@pytest.fixture(scope="module")
def shap_result(resources, observation):

    return explain_with_shap(
        resources,
        observation
    )


def test_probability_range(
    resources,
    observation
):

    probabilities = resources[
        "model"
    ].predict_proba(observation)[0]

    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_probability_sum(
    resources,
    observation
):

    probabilities = resources[
        "model"
    ].predict_proba(observation)[0]

    assert np.isclose(
        probabilities.sum(),
        1,
        atol=1e-6
    )


def test_lime_encoding_consistency(lime_result):

    assert lime_result["encoding_error"] < 1e-6


def test_shap_reconstruction(shap_result):

    assert (
        shap_result["reconstruction_error"]
        < 1e-5
    )


def test_same_model_output(
    lime_result,
    shap_result
):

    assert np.isclose(
        lime_result["black_box_prediction"],
        shap_result["actual_probability"],
        atol=1e-6
    )


def test_lime_original_features(
    resources,
    lime_result
):

    explained_features = set(
        lime_result["contributions"]["Feature"]
    )

    original_features = set(
        resources["feature_columns"]
    )

    assert explained_features == original_features


def test_shap_original_features(
    resources,
    shap_result
):

    explained_features = set(
        shap_result["contributions"]["Feature"]
    )

    original_features = set(
        resources["feature_columns"]
    )

    assert explained_features == original_features


def test_lime_fidelity_finite(lime_result):

    assert np.isfinite(
        lime_result["fidelity"]
    )

    assert lime_result["fidelity"] <= 1.000001


def test_lime_surrogate_error(lime_result):

    expected_error = abs(
        lime_result["black_box_prediction"]
        - lime_result["surrogate_prediction"]
    )

    assert np.isclose(
        expected_error,
        lime_result["prediction_difference"],
        atol=1e-8
    )


def test_feature_agreement(
    lime_result,
    shap_result
):

    agreement = calculate_agreement_v2(
        shap_result,
        lime_result
    )

    expected = len(
        set(agreement["lime_top3"])
        & set(agreement["shap_top3"])
    ) / 3

    assert 0 <= agreement["top3_agreement"] <= 1

    assert np.isclose(
        agreement["top3_agreement"],
        expected
    )


def test_directional_agreement(
    lime_result,
    shap_result
):

    agreement = calculate_agreement_v2(
        shap_result,
        lime_result
    )

    directional = agreement[
        "directional_agreement"
    ]

    assert (
        np.isnan(directional)
        or 0 <= directional <= 1
    )


def test_lime_reproducibility(
    resources,
    config,
    observation,
    lime_result
):

    repeated = explain_with_lime_v2(
        resources,
        observation,
        seed=42,
        num_samples=config["num_samples"],
        discretize=config["discretize"],
        kernel_width=config["kernel_width"]
    )

    assert np.isclose(
        repeated["fidelity"],
        lime_result["fidelity"],
        atol=1e-8
    )

    original_weights = (
        lime_result["contributions"]
        .set_index("Feature")
        ["LIME Weight"]
        .sort_index()
    )

    repeated_weights = (
        repeated["contributions"]
        .set_index("Feature")
        ["LIME Weight"]
        .sort_index()
    )

    pd.testing.assert_series_equal(
        original_weights,
        repeated_weights,
        check_exact=False,
        rtol=1e-6,
        atol=1e-8
    )
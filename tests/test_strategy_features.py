import numpy as np
import pandas as pd

from src.strategy_features import (
    add_strategy_features,
    STRATEGY_FEATURES
)


def sample_data():

    return pd.DataFrame({
        "RaceID": ["Race1"] * 5,
        "Driver": ["VER"] * 5,
        "LapNumber": [1, 2, 3, 4, 5],
        "Position": [5, 4, 4, 3, 6],
        "TyreLife": [1, 2, 3, 1, 2],
        "Stint": [1, 1, 1, 2, 2]
    })


def test_row_preservation():

    data = sample_data()

    result = add_strategy_features(data)

    assert len(result) == len(data)


def test_feature_creation():

    result = add_strategy_features(
        sample_data()
    )

    assert all(
        feature in result.columns
        for feature in STRATEGY_FEATURES
    )


def test_position_change():

    result = add_strategy_features(
        sample_data()
    )

    assert np.isnan(
        result.loc[0, "PositionChange"]
    )

    assert result.loc[1, "PositionChange"] == 1

    assert result.loc[2, "PositionChange"] == 0

    assert result.loc[4, "PositionChange"] == -3


def test_previous_tyre_life():

    result = add_strategy_features(
        sample_data()
    )

    assert np.isnan(
        result.loc[0, "PreviousTyreLife"]
    )

    assert result.loc[1, "PreviousTyreLife"] == 1

    assert result.loc[3, "PreviousTyreLife"] == 3


def test_stint_change():

    result = add_strategy_features(
        sample_data()
    )

    assert result.loc[3, "StintChanged"] == 1

    assert result.loc[4, "StintChanged"] == 0


def test_stint_progress():

    result = add_strategy_features(
        sample_data()
    )

    assert result["StintProgress"].tolist() == [
        1, 2, 3, 1, 2
    ]


def test_no_future_information():

    data = sample_data()

    full = add_strategy_features(data)

    partial = add_strategy_features(
        data.iloc[:3]
    )

    pd.testing.assert_frame_equal(
        full.iloc[:3][STRATEGY_FEATURES]
        .reset_index(drop=True),

        partial[STRATEGY_FEATURES]
        .reset_index(drop=True)
    )


def test_driver_isolation():

    first = sample_data()

    second = sample_data().assign(
        Driver="HAM"
    )

    combined = pd.concat(
        [first, second],
        ignore_index=True
    )

    result = add_strategy_features(combined)

    first_laps = result.groupby(
        ["RaceID", "Driver"]
    ).head(1)

    assert first_laps[
        "PreviousTyreLife"
    ].isna().all()


def test_missing_lap_history():

    data = sample_data()

    data = data[
        data["LapNumber"] != 3
    ]

    result = add_strategy_features(data)

    lap_four = result[
        result["LapNumber"] == 4
    ]

    assert lap_four[
        "PreviousTyreLife"
    ].isna().all()


def test_race_isolation():

    first = sample_data()

    second = sample_data().assign(
        RaceID="Race2"
    )

    combined = pd.concat(
        [first, second],
        ignore_index=True
    )

    result = add_strategy_features(combined)

    first_laps = result.groupby(
        ["RaceID", "Driver"]
    ).head(1)

    assert first_laps[
        "PreviousTyreLife"
    ].isna().all()
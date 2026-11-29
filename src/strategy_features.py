"""
Temporal race strategy features for PitStop IQ.

All features are calculated using information available
at or before the completion of the current lap.
"""

import numpy as np
import pandas as pd


STRATEGY_FEATURES = [
    "PositionChange",
    "PreviousTyreLife",
    "StintProgress",
    "StintChanged"
]

REQUIRED_COLUMNS = [
    "RaceID",
    "Driver",
    "LapNumber",
    "Position",
    "TyreLife",
    "Stint"
]


def add_strategy_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Generate temporal strategy features for each driver
    within each race.

    Parameters
    ----------
    data : pd.DataFrame
        Historical lap-level Formula 1 data.

    Returns
    -------
    pd.DataFrame
        Original data with four additional strategy
        features, sorted chronologically.
    """

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = data.copy()

    group_keys = ["RaceID", "Driver"]

    key_columns = group_keys + ["LapNumber"]

    if df[key_columns].isna().any().any():
        raise ValueError("Missing race, driver or lap identifiers")

    if df.duplicated(key_columns).any():
        raise ValueError(
            "Duplicate driver-lap records detected"
        )

    df = df.sort_values(
        key_columns
    ).reset_index(drop=True)

    lap_difference = (
        df.groupby(group_keys)["LapNumber"].diff()
    )

    df["_HistorySegment"] = (
        lap_difference.ne(1)
        .groupby([df[c] for c in group_keys])
        .cumsum()
    )

    history_keys = group_keys + [
        "_HistorySegment"
    ]

    history = df.groupby(history_keys)

    # Feature 1: Position gained or lost.
    previous_position = (
        history["Position"].shift(1)
    )

    df["PositionChange"] = (
        previous_position - df["Position"]
    )

    # Feature 2: Previous lap's tyre age.
    df["PreviousTyreLife"] = (
        history["TyreLife"].shift(1)
    )

    # Feature 3: Progress within observed stint.
    df["StintProgress"] = (
        df.groupby(
            history_keys + ["Stint"]
        ).cumcount() + 1
    )

    # Feature 4: Whether the stint has changed.
    previous_stint = history["Stint"].shift(1)

    df["StintChanged"] = np.where(
        previous_stint.isna(),
        np.nan,
        (
            df["Stint"] != previous_stint
        ).astype(int)
    )

    df[STRATEGY_FEATURES] = (
        df[STRATEGY_FEATURES].replace(
            [np.inf, -np.inf],
            np.nan
        )
    )

    return df.drop(columns=["_HistorySegment"])
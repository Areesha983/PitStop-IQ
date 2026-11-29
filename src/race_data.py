from functools import lru_cache
import numpy as np
import pandas as pd
import tif1


MODEL_FEATURES = [
    "LapNumber", "Stint", "TyreLife", "Position",
    "LapTimeSeconds", "Sector1Time", "Sector2Time", "Sector3Time",
    "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
    "AirTemp", "TrackTemp", "Humidity", "Pressure", "WindSpeed",
    "WindDirectionSin", "WindDirectionCos",
    "Compound", "FreshTyre", "Rainfall", "TrackStatus"
]

NUMERIC_FEATURES = [
    "LapNumber", "Stint", "TyreLife", "Position",
    "LapTimeSeconds", "Sector1Time", "Sector2Time", "Sector3Time",
    "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
    "AirTemp", "TrackTemp", "Humidity", "Pressure", "WindSpeed",
    "WindDirectionSin", "WindDirectionCos"
]

CATEGORICAL_FEATURES = [
    "Compound", "FreshTyre", "Rainfall", "TrackStatus"
]


@lru_cache(maxsize=8)
def get_events(year):
    """Return the event schedule for a season."""
    events = tif1.get_events(int(year))
    return events.copy()


@lru_cache(maxsize=32)
def get_sessions(year, grand_prix):
    """Return the sessions available for an event."""
    return tuple(tif1.get_sessions(int(year), grand_prix))


@lru_cache(maxsize=12)
def get_session(year, grand_prix, session_name):
    """Load and cache a completed historical session."""
    session = tif1.get_session(
        int(year),
        grand_prix,
        session_name
    )
    return session


def get_drivers(year, grand_prix, session_name):
    """Return driver codes and display names."""
    session = get_session(year, grand_prix, session_name)
    drivers = session.drivers_df.copy()

    drivers["DisplayName"] = (
        drivers["FirstName"].fillna("")
        + " "
        + drivers["LastName"].fillna("")
        + " ("
        + drivers["Driver"].astype(str)
        + ")"
    ).str.strip()

    return drivers[["Driver", "DisplayName"]].sort_values(
        "DisplayName"
    ).reset_index(drop=True)


def get_driver_laps(year, grand_prix, session_name, driver):
    """Return the selected driver's available laps."""
    session = get_session(year, grand_prix, session_name)
    laps = session.laps.copy()

    driver_laps = laps[
        laps["Driver"].astype(str) == str(driver)
    ].copy()

    driver_laps = driver_laps.sort_values("LapNumber")

    return driver_laps.reset_index(drop=True)


def _seconds(value):
    """Convert a pandas/Python timedelta to seconds."""
    if pd.isna(value):
        return np.nan

    if isinstance(value, (pd.Timedelta,)):
        return value.total_seconds()

    if hasattr(value, "total_seconds"):
        return value.total_seconds()

    return float(value)


def lap_to_model_input(lap):
    """
    Convert one TIF1 lap record into the exact 23 model features.
    Uses only information from the selected/current lap.
    """
    wind_direction = lap.get("WindDirection", np.nan)

    if pd.isna(wind_direction):
        wind_sin = np.nan
        wind_cos = np.nan
    else:
        wind_radians = np.deg2rad(float(wind_direction))
        wind_sin = float(np.sin(wind_radians))
        wind_cos = float(np.cos(wind_radians))

    input_data = {
        "LapNumber": lap.get("LapNumber"),
        "Stint": lap.get("Stint"),
        "TyreLife": lap.get("TyreLife"),
        "Position": lap.get("Position"),
        "LapTimeSeconds": lap.get("LapTimeSeconds"),

        "Sector1Time": _seconds(lap.get("Sector1Time")),
        "Sector2Time": _seconds(lap.get("Sector2Time")),
        "Sector3Time": _seconds(lap.get("Sector3Time")),

        "SpeedI1": lap.get("SpeedI1"),
        "SpeedI2": lap.get("SpeedI2"),
        "SpeedFL": lap.get("SpeedFL"),
        "SpeedST": lap.get("SpeedST"),

        "AirTemp": lap.get("AirTemp"),
        "TrackTemp": lap.get("TrackTemp"),
        "Humidity": lap.get("Humidity"),
        "Pressure": lap.get("Pressure"),
        "WindSpeed": lap.get("WindSpeed"),

        "WindDirectionSin": wind_sin,
        "WindDirectionCos": wind_cos,

        "Compound": lap.get("Compound"),
        "FreshTyre": lap.get("FreshTyre"),
        "Rainfall": lap.get("Rainfall"),
        "TrackStatus": lap.get("TrackStatus"),
    }

    return {
        feature: input_data.get(feature, np.nan)
        for feature in MODEL_FEATURES
    }


def get_predictable_laps(year, grand_prix, session_name, driver):
    """
    Return laps for which the same driver has a subsequent lap.
    The final available lap is excluded.
    """
    laps = get_driver_laps(
        year, grand_prix, session_name, driver
    )

    if laps.empty:
        return laps

    lap_numbers = pd.to_numeric(
        laps["LapNumber"], errors="coerce"
    )

    next_lap_numbers = lap_numbers.shift(-1)

    # Only allow consecutive laps, not gaps caused by missing records.
    valid = (
        lap_numbers.notna()
        & next_lap_numbers.notna()
        & (next_lap_numbers == lap_numbers + 1)
    )

    return laps.loc[valid].reset_index(drop=True)


def build_prediction_input(
    year, grand_prix, session_name, driver, lap_number
):
    """Build model input for a selected driver and current lap."""
    laps = get_predictable_laps(
        year, grand_prix, session_name, driver
    )

    selected = laps[
        pd.to_numeric(laps["LapNumber"], errors="coerce")
        == float(lap_number)
    ]

    if selected.empty:
        raise ValueError(
            "This lap is unavailable or has no consecutive next lap."
        )

    lap = selected.iloc[0]
    input_data = lap_to_model_input(lap)

    return input_data, int(lap["LapNumber"]), int(lap["LapNumber"]) + 1


def get_actual_outcome(
    year, grand_prix, session_name, driver, target_lap
):
    """
    Retrieve the actual pit-stop outcome on the target lap.

    This function is used only for post-prediction evaluation.
    Its output must never be passed to the model.
    """
    laps = get_driver_laps(
        year, grand_prix, session_name, driver
    )

    target = laps[
        pd.to_numeric(laps["LapNumber"], errors="coerce")
        == float(target_lap)
    ]

    if target.empty:
        raise ValueError(
            "The following lap could not be found in the race data."
        )

    target_record = target.iloc[0]
    pit_in_time = target_record.get("PitInTime")

    # A non-null PitInTime means the driver entered the pits
    # during the target lap.
    actually_pitted = pd.notna(pit_in_time)

    return {
        "target_lap": int(target_lap),
        "actually_pitted": bool(actually_pitted),
        "actual_outcome": (
            "Pit Stop" if actually_pitted else "No Pit Stop"
        ),
        "pit_in_time": (
            str(pit_in_time) if actually_pitted else None
        )
    }

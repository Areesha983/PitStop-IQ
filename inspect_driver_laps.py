import tif1
import pandas as pd

session = tif1.get_session(2025, "Australian Grand Prix", "Race")
laps = session.laps.copy()

driver = "VER"
driver_laps = laps[laps["Driver"] == driver].copy()

required_source_columns = [
    "LapNumber", "Stint", "TyreLife", "Position",
    "LapTimeSeconds", "Sector1Time", "Sector2Time", "Sector3Time",
    "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
    "AirTemp", "TrackTemp", "Humidity", "Pressure",
    "WindSpeed", "WindDirection", "Compound",
    "FreshTyre", "Rainfall", "TrackStatus"
]

print("Driver:", driver)
print("Available lap records:", len(driver_laps))

print("\nMissing-value percentage by source feature:")
print(
    (driver_laps[required_source_columns].isna().mean() * 100)
    .round(2)
    .sort_values(ascending=False)
    .to_string()
)

print("\nLap overview:")
print(
    driver_laps[
        ["LapNumber", "LapTimeSeconds", "PitInTime", "PitOutTime",
         "Compound", "TyreLife", "Stint", "TrackStatus"]
    ].to_string(index=False)
)

print("\nAvailable wind directions:")
print(driver_laps["WindDirection"].dropna().unique()[:10])

print("\nDriver lap-number range:")
print(driver_laps["LapNumber"].min(), "to", driver_laps["LapNumber"].max())

print("\nSession total laps:", session.total_laps)

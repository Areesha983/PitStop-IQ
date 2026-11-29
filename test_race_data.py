from src.race_data import (
    get_events,
    get_sessions,
    get_drivers,
    get_predictable_laps,
    build_prediction_input,
    MODEL_FEATURES
)

year = 2025
gp = "Australian Grand Prix"
session = "Race"
driver = "VER"

print("1. Events:")
events = get_events(year)
print(events[["RoundNumber", "EventName"]].head())

print("\n2. Sessions:")
print(get_sessions(year, gp))

print("\n3. Drivers:")
print(get_drivers(year, gp, session).head())

print("\n4. Predictable laps:")
laps = get_predictable_laps(year, gp, session, driver)
print(laps[["LapNumber", "Compound", "TyreLife"]].tail())
print("Selectable laps:", len(laps))

print("\n5. Build input from lap 10:")
input_data, current_lap, target_lap = build_prediction_input(
    year, gp, session, driver, 10
)

print("Current lap:", current_lap)
print("Prediction target lap:", target_lap)
print("Feature count:", len(input_data))
print("Feature names:", list(input_data.keys()))
print("\nInput values:")
for feature, value in input_data.items():
    print(f"{feature}: {value}")

assert len(input_data) == 23
assert list(input_data.keys()) == MODEL_FEATURES
assert target_lap == current_lap + 1

print("\nALL LOADER TESTS PASSED")

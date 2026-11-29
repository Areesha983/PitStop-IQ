import pandas as pd

df = pd.read_csv("data/raw/test_monza_2024.csv")

# Sort each driver's laps chronologically
df = df.sort_values(["Driver", "LapNumber"]).copy()

# Identify the next recorded lap for each driver
df["NextLapNumber"] = df.groupby("Driver")["LapNumber"].shift(-1)
df["NextPitInTime"] = df.groupby("Driver")["PitInTime"].shift(-1)

# Only label rows when the following lap is consecutive
valid_next_lap = df["NextLapNumber"] == df["LapNumber"] + 1

# Target: will the driver pit on the next lap?
df["PitNextLap"] = pd.NA

df.loc[valid_next_lap, "PitNextLap"] = (
    df.loc[valid_next_lap, "NextPitInTime"].notna().astype(int)
)

# Remove rows where the next lap is unavailable
df = df[df["PitNextLap"].notna()].copy()
df["PitNextLap"] = df["PitNextLap"].astype(int)

print("========== TARGET VALIDATION ==========")
print("Valid observations:", len(df))
print("\nTarget distribution:")
print(df["PitNextLap"].value_counts())
print("\nTarget percentages:")
print((df["PitNextLap"].value_counts(normalize=True) * 100).round(2))

print("\n========== POSITIVE EXAMPLES ==========")

positive = df[df["PitNextLap"] == 1]

print(
    positive[
        ["Driver", "LapNumber", "NextLapNumber",
         "Stint", "TyreLife", "Compound", "NextPitInTime",
         "PitNextLap"]
    ].to_string(index=False)
)

print("\n========== VALIDATION ==========")
print("All positive labels correspond to a next-lap pit-in:",
      positive["NextPitInTime"].notna().all())


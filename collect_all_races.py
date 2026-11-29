
import os
import re
import time
import traceback

import pandas as pd
import tif1


YEARS = range(2022, 2026)

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed/races"
LOG_DIR = "data/validation"

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def safe_filename(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def get_output_path(year, event_name):
    filename = f"{year}_{safe_filename(event_name)}.csv"
    return os.path.join(PROCESSED_DIR, str(year), filename)


def collect_race(year, event):
    event_name = event["EventName"]
    round_number = int(event["RoundNumber"])

    output_path = get_output_path(year, event_name)

    # Reuse existing processed race files.
    if os.path.exists(output_path):
        print(f"  SKIPPING (already exists): {event_name}")
        return "skipped", None

    print(f"  Downloading: {event_name}")

    session = tif1.get_session(year, event_name, "Race")
    laps = session.laps.copy()

    if laps.empty:
        raise ValueError("Race returned an empty lap dataset.")

    required = {"Driver", "LapNumber", "PitInTime"}

    missing = required - set(laps.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Preserve the raw lap data.
    raw_dir = os.path.join(RAW_DIR, str(year))
    os.makedirs(raw_dir, exist_ok=True)

    raw_path = os.path.join(
        raw_dir,
        f"{year}_{safe_filename(event_name)}.csv"
    )

    laps.to_csv(raw_path, index=False)

    # Construct target using the next consecutive lap.
    df = laps.copy()

    df = df.sort_values(
        ["Driver", "LapNumber"]
    ).reset_index(drop=True)

    grouped = df.groupby("Driver", sort=False)

    df["NextLapNumber"] = grouped["LapNumber"].shift(-1)
    df["NextPitInTime"] = grouped["PitInTime"].shift(-1)

    consecutive = (
        df["NextLapNumber"] == df["LapNumber"] + 1
    )

    df["PitNextLap"] = (
        consecutive & df["NextPitInTime"].notna()
    ).astype(int)

    # Add race metadata.
    df["Year"] = year
    df["EventName"] = event_name
    df["RoundNumber"] = round_number
    df["Country"] = event["Country"]
    df["Location"] = event["Location"]
    df["EventFormat"] = event["EventFormat"]

    # Remove temporary target-construction columns.
    df = df.drop(
        columns=["NextLapNumber", "NextPitInTime"]
    )

    # Only retain observations with a valid next consecutive lap.
    df = df.loc[consecutive].copy()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(
        f"    Raw laps: {len(laps)} | "
        f"Valid observations: {len(df)} | "
        f"PitNextLap positives: {df['PitNextLap'].sum()}"
    )

    return "collected", {
        "year": year,
        "event": event_name,
        "raw_laps": len(laps),
        "valid_rows": len(df),
        "positives": int(df["PitNextLap"].sum()),
    }


def main():
    results = []
    failures = []

    for year in YEARS:
        print("\n" + "=" * 65)
        print(f"COLLECTING {year} SEASON")
        print("=" * 65)

        events = tif1.get_events(year)

        races = events[
            (events["RoundNumber"] > 0) &
            (events["Session5"] == "Race")
        ]

        for _, event in races.iterrows():
            try:
                status, result = collect_race(year, event)

                if result:
                    results.append(result)

                time.sleep(1)

            except Exception as exc:
                print(f"    FAILED: {event['EventName']}")
                print(f"    Reason: {exc}")

                failures.append({
                    "year": year,
                    "event": event["EventName"],
                    "error": str(exc),
                })

                time.sleep(2)

    # Combine all successfully collected processed races.
    all_files = []

    for year in YEARS:
        year_dir = os.path.join(PROCESSED_DIR, str(year))

        if os.path.exists(year_dir):
            all_files.extend([
                os.path.join(year_dir, f)
                for f in os.listdir(year_dir)
                if f.endswith(".csv")
            ])

    if all_files:
        combined = pd.concat(
            [pd.read_csv(path) for path in all_files],
            ignore_index=True
        )

        combined_path = os.path.join(
            "data", "processed", "all_races.csv"
        )

        combined.to_csv(combined_path, index=False)

        print("\n" + "=" * 65)
        print("COLLECTION SUMMARY")
        print("=" * 65)

        print("Processed race files:", len(all_files))
        print("Combined observations:", len(combined))
        print("Positive labels:", int(combined["PitNextLap"].sum()))
        print("Negative labels:", int((combined["PitNextLap"] == 0).sum()))

    # Save collection logs.
    pd.DataFrame(results).to_csv(
        os.path.join(LOG_DIR, "collection_results.csv"),
        index=False
    )

    pd.DataFrame(failures).to_csv(
        os.path.join(LOG_DIR, "collection_failures.csv"),
        index=False
    )

    print("Failed races:", len(failures))

    if failures:
        print("\nFailed race list:")
        for failure in failures:
            print(
                f"  {failure['year']} - "
                f"{failure['event']}: {failure['error']}"
            )


if __name__ == "__main__":
    main()

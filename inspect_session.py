import tif1

year = 2025
grand_prix = "Australian Grand Prix"
session_name = "Race"

print("Available sessions:")
sessions = tif1.get_sessions(year, grand_prix)
print(sessions)

print("\nLoading race session...")
session = tif1.get_session(year, grand_prix, session_name)

print("\nSession object:")
print(type(session))

print("\nSession attributes:")
print([x for x in dir(session) if not x.startswith("_")])

print("\nLap data:")
laps = session.laps
print("Type:", type(laps))
print("Shape:", laps.shape)
print("\nColumns:")
print(laps.columns.tolist())

print("\nFirst 5 laps:")
print(laps.head().to_string())

print("\nDriver information:")
print(session.drivers_df.head().to_string())
print("\nDriver columns:")
print(session.drivers_df.columns.tolist())

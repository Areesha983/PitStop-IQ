import tif1
import inspect

print("TIF1 version:", getattr(tif1, "__version__", "Not exposed"))
print("\nAvailable functions:")
print("get_events:", inspect.signature(tif1.get_events))
print("get_sessions:", inspect.signature(tif1.get_sessions))
print("get_session:", inspect.signature(tif1.get_session))

print("\n2025 events:")
events = tif1.get_events(2025)
print(events.head())
print("\nEvent columns:")
print(events.columns.tolist())

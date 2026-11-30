"""Validation for complete, manually entered lap telemetry only."""
import math


def validate_manual_input(data):
    errors, warnings = [], []
    bounds = {
        'LapNumber': (1, 100), 'Stint': (1, 20), 'TyreLife': (1, 100),
        'Position': (1, 20), 'LapTimeSeconds': (1, None),
        'Sector1Time': (0, None), 'Sector2Time': (0, None), 'Sector3Time': (0, None),
        'SpeedI1': (0, None), 'SpeedI2': (0, None), 'SpeedFL': (0, None), 'SpeedST': (0, None),
        'AirTemp': (None, None), 'TrackTemp': (None, None), 'Humidity': (0, 100),
        'Pressure': (0, None), 'WindSpeed': (0, None),
        'WindDirectionSin': (-1, 1), 'WindDirectionCos': (-1, 1),
    }
    for name, (lo, hi) in bounds.items():
        try:
            value = float(data[name])
        except (KeyError, TypeError, ValueError, OverflowError):
            errors.append(f'{name}: a numeric value is required.')
            continue
        if not math.isfinite(value):
            errors.append(f'{name}: value must be finite.')
        elif (lo is not None and value < lo) or (hi is not None and value > hi):
            errors.append(f'{name}: value outside supported range.')
        elif name in {'LapNumber', 'Stint', 'Position'} and not value.is_integer():
            errors.append(f'{name}: a whole number is required.')
    if errors:
        return errors, warnings
    if float(data['Pressure']) <= 0:
        errors.append('Atmospheric pressure must be positive.')
    if float(data['Stint']) > float(data['LapNumber']):
        warnings.append('Stint number exceeds current lap. Verify the race context.')
    if float(data['TyreLife']) > float(data['LapNumber']):
        warnings.append('Tyre age exceeds race lap. This may occur with previously used tyres; verify the input.')
    lap = float(data['LapTimeSeconds'])
    total = sum(float(data[k]) for k in ('Sector1Time', 'Sector2Time', 'Sector3Time'))
    if abs(total - lap) > max(2.0, 0.02 * lap):
        warnings.append('Sector times differ substantially from total lap time. Check telemetry; prediction may be unreliable.')
    return errors, warnings

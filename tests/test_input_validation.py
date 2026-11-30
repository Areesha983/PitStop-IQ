import pytest
from src.input_validation import validate_manual_input

@pytest.fixture
def data():
    return dict(LapNumber=29, Stint=2, TyreLife=12, Position=10,
        LapTimeSeconds=90.058, Sector1Time=28.776, Sector2Time=33.714,
        Sector3Time=26.186, SpeedI1=273, SpeedI2=254, SpeedFL=273,
        SpeedST=301, AirTemp=24.1, TrackTemp=35.1, Humidity=54,
        Pressure=1006.4, WindSpeed=1.6, WindDirectionSin=.96, WindDirectionCos=-.28)

def test_default(data):
    assert validate_manual_input(data) == ([], [])

@pytest.mark.parametrize('key,value', [('LapNumber',0),('Stint',0),('TyreLife',-1),('Position',0),('Humidity',110),('SpeedFL',-50),('Pressure',0),('AirTemp',float('nan')),('LapNumber',2.5)])
def test_invalid(data,key,value):
    data[key] = value
    assert validate_manual_input(data)[0]

def test_sector_warning(data):
    data['Sector1Time'] = 5
    errors,warnings = validate_manual_input(data)
    assert not errors and warnings

def test_used_tyre_warning(data):
    data['TyreLife'] = 40
    errors,warnings = validate_manual_input(data)
    assert not errors and warnings

def test_missing_numeric(data):
    del data['Humidity']
    assert validate_manual_input(data)[0]

import streamlit as st
import pandas as pd
import sys
import math
import json
import numpy as np

from pathlib import Path

# Add the project src directory to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from prediction import load_model, predict_from_input

from src.explainability import explain_with_shap
from src.explainability_v2 import (
    load_resources, explain_with_lime_v2, calculate_agreement_v2,
    category_token, decode_category
)
from race_data import (
    get_events,
    get_sessions,
    get_drivers,
    get_predictable_laps,
    build_prediction_input,
    get_actual_outcome
)

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PitStop IQ | Race Intelligence",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PREMIUM UI STYLING
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800;900&family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #090c11;
    --panel: #111720;
    --panel2: #161f2b;
    --border: #293747;
    --muted: #8796a8;
    --white: #f5f7fa;
    --red: #e10600;
    --red-light: #ff3932;
    --green: #38d996;
}

.stApp {
    background:
        radial-gradient(ellipse at 85% 0%, rgba(225,6,0,.12), transparent 34%),
        linear-gradient(135deg, #090c11 0%, #0b1017 55%, #090c11 100%);
    color: var(--white);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111720, #0b1017);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

.block-container {
    max-width: 1450px;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
}

h1, h2, h3, p, label {
    font-family: 'DM Sans', sans-serif;
}

p {
    color: #a5b1bf;
}

.main-title {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 76px;
    font-weight: 900;
    line-height: .9;
    letter-spacing: 2px;
    color: #ffffff;
    text-transform: uppercase;
}

.main-title span {
    color: var(--red);
}

.top-label {
    color: #ff514a;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 13px;
}

.subtitle {
    color: #95a3b4;
    font-size: 12px;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 12px;
}

.hero-line {
    width: 85px;
    height: 3px;
    background: var(--red);
    margin-top: 20px;
    margin-bottom: 23px;
    box-shadow: 0 0 18px rgba(225,6,0,.7);
}

.status-pill {
    display: inline-block;
    border: 1px solid rgba(56,217,150,.35);
    background: rgba(56,217,150,.07);
    color: #51dfa5;
    border-radius: 30px;
    padding: 8px 14px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.section-heading {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 27px;
    font-weight: 800;
    letter-spacing: 1.2px;
    color: #f5f7fa;
    text-transform: uppercase;
    margin: 12px 0 18px 0;
}

.section-heading span {
    color: var(--red);
    margin-right: 10px;
}

.section-description {
    color: #8190a2;
    font-size: 12px;
    margin-top: -12px;
    margin-bottom: 20px;
}

.panel {
    background: linear-gradient(145deg, #161f2b, #101720);
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 19px 21px;
    box-shadow: 0 12px 30px rgba(0,0,0,.2);
}

.panel-label {
    color: #8796a8;
    font-size: 10px;
    letter-spacing: 1.7px;
    font-weight: 800;
    text-transform: uppercase;
}

.panel-value {
    color: white;
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 32px;
    font-weight: 800;
    margin-top: 7px;
}

.panel-note {
    color: #75869a;
    font-size: 11px;
    margin-top: 5px;
}

.prediction-panel {
    background:
        radial-gradient(circle at 90% 10%, rgba(225,6,0,.16), transparent 38%),
        linear-gradient(135deg, #171f2b, #101720);
    border: 1px solid #354456;
    border-radius: 16px;
    padding: 30px;
    margin: 20px 0;
    box-shadow: 0 15px 45px rgba(0,0,0,.28);
}

.prediction-kicker {
    color: #93a2b4;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 800;
    text-transform: uppercase;
}

.prediction-result {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 43px;
    font-weight: 900;
    letter-spacing: 1px;
    margin: 10px 0;
}

.prediction-description {
    color: #9baabd;
    font-size: 13px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #161f2b, #101720);
    border: 1px solid #293747;
    border-radius: 12px;
    padding: 18px 20px;
}

div[data-testid="stMetricLabel"] {
    color: #94a2b3;
    font-size: 11px;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: white;
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 32px;
    font-weight: 800;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(100deg, #e10600, #a90000);
    color: white;
    border: 1px solid #ff3029;
    border-radius: 7px;
    height: 52px;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 1.5px;
    transition: all .2s ease;
    box-shadow: 0 5px 18px rgba(225,6,0,.2);
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(100deg, #ff241d, #c40000);
    border-color: #ff514b;
    color: white;
    transform: translateY(-1px);
}

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background-color: #111a25;
    border: 1px solid #304052;
    border-radius: 7px;
}

div[data-baseweb="input"] input {
    color: white;
}

label {
    color: #aab6c4 !important;
    font-size: 12px !important;
}

hr {
    border-color: #293747;
    margin: 25px 0;
}

[data-testid="stCaptionContainer"] {
    color: #77879a;
}

[data-testid="stAlert"] {
    background: #151e29;
    border: 1px solid #344456;
    border-radius: 10px;
}

[data-testid="stForm"] {
    background: linear-gradient(145deg, rgba(21,30,41,.8), rgba(14,20,29,.8));
    border: 1px solid #293747;
    border-radius: 14px;
    padding: 24px;
}

.stProgress > div > div > div {
    background-color: var(--red);
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD MODEL AND EXPLAINERS
# ============================================================

@st.cache_resource
def get_model():
    return load_model()


@st.cache_resource
def get_explainability_resources():
    return load_resources()


@st.cache_data
def get_lime_configuration():
    with (PROJECT_ROOT / "results" / "lime_selected_config.json").open(
        encoding="utf-8"
    ) as file:
        return json.load(file)


def generate_plain_explanation(shap_result, lime_result, threshold):
    """Describe observed model contributions, not causal effects."""
    labels = {
        "LapNumber": "current race lap", "Stint": "tyre stint",
        "TyreLife": "tyre age", "Position": "race position",
        "Compound": "tyre compound", "FreshTyre": "tyre freshness",
        "TrackStatus": "track conditions", "LapTimeSeconds": "lap time",
        "Sector1Time": "sector one time", "Sector2Time": "sector two time",
        "Sector3Time": "sector three time", "SpeedI1": "first intermediate speed",
        "SpeedI2": "second intermediate speed", "SpeedFL": "finish-line speed",
        "SpeedST": "speed trap measurement", "AirTemp": "air temperature",
        "TrackTemp": "track temperature", "Humidity": "humidity",
        "Pressure": "air pressure", "WindSpeed": "wind speed",
        "WindDirectionSin": "wind direction (sine)",
        "WindDirectionCos": "wind direction (cosine)", "Rainfall": "rainfall"
    }
    probability = float(shap_result["actual_probability"])
    df = shap_result["contributions"]
    positive = df[df["SHAP Value"] > 0].nlargest(3, "SHAP Value")
    negative = df[df["SHAP Value"] < 0].nsmallest(3, "SHAP Value")
    def names(rows):
        return ", ".join(labels.get(f, f) for f in rows["Feature"])
    decision = "A pit-stop alert is generated" if probability >= threshold else "No pit-stop alert is generated"
    paragraphs = [
        f"The model estimates a {probability:.2%} chance of a pit stop on the next lap. "
        f"{decision} using the {threshold:.2%} decision threshold."
    ]
    if not positive.empty:
        paragraphs.append("Relative to the SHAP baseline, the observed values of " + names(positive) + " contributed most to increasing the estimated risk.")
    if not negative.empty:
        paragraphs.append("The observed values of " + names(negative) + " contributed most to decreasing the estimated risk.")
    if lime_result["fidelity"] < 0.5:
        paragraphs.append("LIME has limited local fidelity here; interpret its rule weights with caution.")
    paragraphs.append("These are explanations of model behavior, not causal effects or guarantees of future pit stops. The probability is not calibrated.")
    return "\n\n".join(paragraphs)



try:
    model, summary = get_model()

except Exception as e:
    st.error(f"Unable to load the prediction model: {e}")
    st.stop()


try:
    explainability_resources = get_explainability_resources()
    lime_config = get_lime_configuration()
    explainability_available = True

except Exception as e:
    explainability_resources = None
    explainability_available = False

    st.warning(
        f"Prediction is available, but explainability could not "
        f"be initialized: {e}"
    )


threshold = summary["classification_threshold"]


# ============================================================
# 4. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="font-family:'Barlow Condensed';font-size:30px;
        font-weight:900;letter-spacing:1px;color:white;">
        PITSTOP <span style="color:#e10600;">IQ</span>
        </div>
        <div style="font-size:10px;letter-spacing:2px;color:#8493a5;">
        RACE INTELLIGENCE SYSTEM
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    st.markdown(
        '<span class="status-pill">● MODEL ONLINE</span>',
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### MODEL CONFIGURATION")

    st.write("**Algorithm**")
    st.caption("Extreme Gradient Boosting (XGBoost)")

    st.write("**Development data**")
    st.caption("2022 – 2024 seasons")

    st.write("**Held-out test data**")
    st.caption("2025 season")

    st.write("**Input features**")
    st.caption("23 telemetry and race features")

    st.divider()

    st.markdown("### CLASSIFICATION")

    st.metric(
        "Decision threshold",
        f"{threshold * 100:.2f}%"
    )

    st.caption(
        "Selected by maximizing F1 on five-fold "
        "out-of-fold development predictions."
    )

    st.divider()

    st.markdown("### PROJECT INFORMATION")

    st.caption(
        "PitStop IQ uses explainable machine learning "
        "to estimate next-lap pit-stop behaviour."
    )

    st.caption(
        "Predictions are educational estimates, "
        "not actual Formula 1 team decisions."
    )


# ============================================================
# 5. HERO HEADER
# ============================================================

header_left, header_right = st.columns([3, 1])

with header_left:

    st.markdown(
        """
        <div class="top-label">
            RACE INTELLIGENCE SYSTEM / 01
        </div>

        <div class="main-title">
            PITSTOP <span>IQ</span>
        </div>

        <div class="subtitle">
            Explainable AI · Formula 1 Strategy Analytics
        </div>

        <div class="hero-line"></div>
        """,
        unsafe_allow_html=True
    )

with header_right:

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown(
        """
        <div style="text-align:right;">
            <span class="status-pill">● MODEL ONLINE</span>
            <p style="font-size:10px;letter-spacing:1.5px;
            color:#8493a5;margin-top:15px;">
                XGBOOST ENGINE · V1.0
            </p>
            <p style="font-size:10px;color:#596a7e;">
                2022 — 2025 DATA
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown(
    """
    <div style="color:#a5b1bf;font-size:14px;
    max-width:760px;line-height:1.9;">
        Analyze driver telemetry, tyre performance and race conditions
        to estimate the likelihood of a pit stop on the next lap.
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 6. INPUT SECTION HEADER
# ============================================================

st.markdown(
    """
    <div class="section-heading">
        <span>01</span> RACE TELEMETRY INPUT
    </div>
    <div class="section-description">
        Choose how you want to provide the current-lap race information.
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 7. INPUT MODE SELECTOR
# ============================================================

input_mode = st.radio(
    "INPUT METHOD",
    ["Manual input", "Load race data"],
    horizontal=True,
    key="input_mode"
)

submitted = False
input_data = None
race_context = None


# ============================================================
# 8. MANUAL INPUT FORM
# ============================================================

if input_mode == "Manual input":

    with st.form("prediction_form"):

        # DRIVER AND TYRE INFORMATION

        st.markdown(
            '<div class="section-heading"><span>01A</span> DRIVER & TYRE INTELLIGENCE</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            lap_number = st.number_input(
                "Current lap", min_value=1, max_value=100, value=29
            )

        with col2:
            stint = st.number_input(
                "Current stint", min_value=1, max_value=20, value=2
            )

        with col3:
            tyre_life = st.number_input(
                "Tyre age (laps)", min_value=1, max_value=100, value=12
            )

        with col4:
            position = st.number_input(
                "Driver position", min_value=1, max_value=20, value=10
            )

        col1, col2 = st.columns(2)

        with col1:
            compound = st.selectbox(
                "Tyre compound",
                ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
            )

        with col2:
            fresh_tyre = st.selectbox(
                "Fresh tyres?",
                [True, False],
                format_func=lambda x: "Yes" if x else "No"
            )

        st.divider()

        # LAP TELEMETRY

        st.markdown(
            '<div class="section-heading"><span>01B</span> LAP TELEMETRY</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            lap_time = st.number_input(
                "Lap time (seconds)",
                min_value=1.0, value=90.058, step=0.1
            )

            sector1 = st.number_input(
                "Sector 1 (seconds)",
                min_value=0.0, value=28.776, step=0.1
            )

        with col2:
            sector2 = st.number_input(
                "Sector 2 (seconds)",
                min_value=0.0, value=33.714, step=0.1
            )

            sector3 = st.number_input(
                "Sector 3 (seconds)",
                min_value=0.0, value=26.186, step=0.1
            )

        with col3:
            speed_i1 = st.number_input(
                "Intermediate 1 (km/h)", min_value=0.0, value=273.0
            )

            speed_i2 = st.number_input(
                "Intermediate 2 (km/h)", min_value=0.0, value=254.0
            )

        col1, col2 = st.columns(2)

        with col1:
            speed_fl = st.number_input(
                "Finish line speed (km/h)", min_value=0.0, value=273.0
            )

        with col2:
            speed_st = st.number_input(
                "Speed trap (km/h)", min_value=0.0, value=301.0
            )

        st.divider()

        # WEATHER AND TRACK CONDITIONS

        st.markdown(
            '<div class="section-heading"><span>01C</span> ENVIRONMENTAL CONDITIONS</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            air_temp = st.number_input(
                "Air temperature (°C)", value=24.1, step=0.1
            )

            track_temp = st.number_input(
                "Track temperature (°C)", value=35.1, step=0.1
            )

        with col2:
            humidity = st.number_input(
                "Humidity (%)",
                min_value=0.0, max_value=100.0, value=54.0
            )

            pressure = st.number_input(
                "Atmospheric pressure (hPa)", value=1006.4, step=0.1
            )

        with col3:
            wind_speed = st.number_input(
                "Wind speed", min_value=0.0, value=1.6, step=0.1
            )

            rainfall = st.selectbox(
                "Rainfall",
                [False, True],
                format_func=lambda x: "Yes" if x else "No"
            )

        st.divider()

        # WIND AND TRACK STATUS

        st.markdown(
            '<div class="section-heading"><span>01D</span> TRACK & WIND CONDITIONS</div>',
            unsafe_allow_html=True
        )

        wind_direction = st.number_input(
            "Wind direction (degrees)",
            min_value=0,
            max_value=359,
            value=106,
            step=1,
            help="0° = North, 90° = East, 180° = South, 270° = West."
        )

        track_status_options = [
            1, 2, 4, 6, 12, 14, 16, 21, 24, 26,
            41, 45, 51, 64, 65, 67, 71, 124, 125,
            126, 164, 167, 214, 216, 264, 265, 267,
            412, 451, 514, 651, 671, 712, 1254,
            1264, 1265, 1267, 2167, 2671
        ]

        track_status = st.selectbox(
            "Track status code",
            track_status_options,
            index=0
        )

        submitted = st.form_submit_button(
            "🏁  ANALYZE PIT-STOP PROBABILITY",
            use_container_width=True
        )

    # Convert wind direction to the two features used during training.
    if submitted:

        wind_radians = math.radians(wind_direction)

        input_data = {
            "LapNumber": lap_number,
            "Stint": stint,
            "TyreLife": tyre_life,
            "Position": position,
            "LapTimeSeconds": lap_time,
            "Sector1Time": sector1,
            "Sector2Time": sector2,
            "Sector3Time": sector3,
            "SpeedI1": speed_i1,
            "SpeedI2": speed_i2,
            "SpeedFL": speed_fl,
            "SpeedST": speed_st,
            "AirTemp": air_temp,
            "TrackTemp": track_temp,
            "Humidity": humidity,
            "Pressure": pressure,
            "WindSpeed": wind_speed,
            "WindDirectionSin": math.sin(wind_radians),
            "WindDirectionCos": math.cos(wind_radians),
            "Compound": compound,
            "FreshTyre": fresh_tyre,
            "Rainfall": rainfall,
            "TrackStatus": track_status
        }


# ============================================================
# 9. AUTOMATIC RACE DATA MODE
# ============================================================

else:

    st.markdown(
        """
        <div class="panel">
            <div class="panel-label">AUTOMATIC RACE DATA</div>
            <div class="panel-value">HISTORICAL RACE TELEMETRY</div>
            <div class="panel-note">
                Select a completed race session and driver.
                PitStop IQ will retrieve the selected lap's data
                and predict the pit-stop likelihood for the next lap.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading"><span>01</span> SELECT RACE SESSION</div>',
        unsafe_allow_html=True
    )

    try:

        # SEASON

        year = st.selectbox(
            "Season",
            [2025, 2024, 2023, 2022],
            key="race_year"
        )

        # GRAND PRIX

        events = get_events(year)

        grand_prix_options = (
            events["EventName"]
            .dropna()
            .astype(str)
            .tolist()
        )

        grand_prix = st.selectbox(
            "Grand Prix",
            grand_prix_options,
            key="race_grand_prix"
        )

        # SESSION

        # The model was trained on race laps only, so other session
        # types (practice, qualifying) are not offered.
        session_options = list(get_sessions(year, grand_prix))

        if "Race" not in session_options:
            st.warning("Race data is not available for this event.")
            st.stop()

        session_name = st.selectbox(
            "Session",
            ["Race"],
            key="race_session"
        )

        # DRIVER

        drivers = get_drivers(year, grand_prix, session_name)

        if drivers.empty:
            st.warning("No driver information is available for this session.")

        else:

            driver_labels = drivers["DisplayName"].tolist()

            selected_driver_label = st.selectbox(
                "Driver",
                driver_labels,
                key="race_driver"
            )

            selected_driver = drivers.loc[
                drivers["DisplayName"] == selected_driver_label,
                "Driver"
            ].iloc[0]

            # PREDICTABLE LAPS

            predictable_laps = get_predictable_laps(
                year,
                grand_prix,
                session_name,
                selected_driver
            )

            if predictable_laps.empty:

                st.warning(
                    "No predictable laps are available for this driver "
                    "in the selected session."
                )

            else:

                lap_options = (
                    pd.to_numeric(
                        predictable_laps["LapNumber"],
                        errors="coerce"
                    )
                    .dropna()
                    .astype(int)
                    .tolist()
                )

                selected_lap = st.selectbox(
                    "Current lap",
                    lap_options,
                    key="race_lap"
                )

                st.caption(
                    "The final lap is excluded because the model predicts "
                    "whether a pit stop will occur on the following lap."
                )

                st.divider()

                # LOAD AND ANALYZE

                if st.button(
                    "🏁  ANALYZE SELECTED RACE LAP",
                    use_container_width=True
                ):

                    input_data, current_lap, target_lap = (
                        build_prediction_input(
                            year,
                            grand_prix,
                            session_name,
                            selected_driver,
                            selected_lap
                        )
                    )

                    race_context = {
                        "year": year,
                        "grand_prix": grand_prix,
                        "session": session_name,
                        "driver": selected_driver_label,
                        "driver_code": selected_driver,
                        "current_lap": current_lap,
                        "target_lap": target_lap
                    }

                    submitted = True

    except Exception as error:

        st.error(
            f"Unable to load the selected race data: {error}"
        )

        st.info(
            "Check your internet connection or try another session. "
            "You can also switch to Manual Input."
        )


# ============================================================
# 10. PREDICTION RESULTS
# ============================================================

if submitted and input_data is not None:

    try:

        # Normalize historical and manual categories to their training types.
        input_data = dict(input_data)
        for feature in ("TrackStatus", "FreshTyre", "Rainfall", "Compound"):
            if feature in input_data:
                input_data[feature] = decode_category(
                    feature, category_token(feature, input_data[feature])
                )

        result, input_df = predict_from_input(
            model,
            input_data,
            summary
        )
        # Retrieve actual outcome separately for historical evaluation.
        # This information is NEVER passed to the prediction model.

        actual_outcome = None
        prediction_assessment = None

        if race_context is not None:

            actual_outcome = get_actual_outcome(
                race_context["year"],
                race_context["grand_prix"],
                race_context["session"],
                race_context["driver_code"],
                race_context["target_lap"]
            )

            predicted_pit = result["predicted_class"] == 1
            actual_pit = actual_outcome["actually_pitted"]

            if predicted_pit and actual_pit:
                prediction_assessment = "Correct prediction"
            elif predicted_pit and not actual_pit:
                prediction_assessment = "False positive"
            elif not predicted_pit and actual_pit:
                prediction_assessment = "Missed pit stop"
            else:
                prediction_assessment = "Correct no-pit prediction"

        if race_context is not None:

            st.success(
                f"Historical race data loaded: "
                f"{race_context['year']} {race_context['grand_prix']} "
                f"— {race_context['session']}"
            )

            st.caption(
                f"Driver: {race_context['driver']} | "
                f"Current lap: {race_context['current_lap']} | "
                f"Prediction target: lap {race_context['target_lap']}"
            )

        st.divider()

        st.markdown(
            """
            <div class="section-heading">
                <span>02</span> PREDICTION INTELLIGENCE
            </div>
            """,
            unsafe_allow_html=True
        )

        # METRIC CARDS

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "PIT-STOP PROBABILITY",
                f"{result['pit_probability'] * 100:.2f}%"
            )

        with col2:
            st.metric(
                "NO-PIT PROBABILITY",
                f"{result['no_pit_probability'] * 100:.2f}%"
            )

        with col3:
            st.metric(
                "DECISION THRESHOLD",
                f"{result['threshold'] * 100:.2f}%"
            )

        # DECISION PANEL

        if result["predicted_class"] == 1:

            result_title = "PIT STOP LIKELY"
            result_color = "#ff514b"
            result_icon = "🔴"

            result_description = (
                "The estimated pit-stop probability meets or exceeds "
                "the selected decision threshold."
            )

        else:

            result_title = "NO PIT STOP EXPECTED"
            result_color = "#38d996"
            result_icon = "🟢"

            result_description = (
                "The estimated pit-stop probability is below "
                "the selected decision threshold."
            )

        st.markdown(
            f"""<div class="prediction-panel">
<div class="prediction-kicker">
MODEL DECISION / NEXT LAP
</div>
<div class="prediction-result" style="color:{result_color};">
{result_icon} {result_title}
</div>
<div class="prediction-description">
{result_description}
</div>
</div>""",
            unsafe_allow_html=True
        )

        # PROBABILITY VISUALIZATION

        st.markdown(
            '<div class="section-heading"><span>03</span> PROBABILITY DISTRIBUTION</div>',
            unsafe_allow_html=True
        )

        probability_df = pd.DataFrame({
            "Outcome": ["Pit stop", "No pit stop"],
            "Probability": [
                result["pit_probability"],
                result["no_pit_probability"]
            ]
        }).set_index("Outcome")

        st.bar_chart(
            probability_df,
            horizontal=True
        )

        st.caption(
            "Probabilities are generated by the selected XGBoost model. "
            "The classification threshold determines the displayed decision."
        )

        st.info(
            "This prediction is a model estimate based on the supplied "
            "current-lap information. It should not be interpreted as "
            "an actual Formula 1 team's strategic decision."
        )
        # ========================================================
        # HISTORICAL OUTCOME COMPARISON
        # ========================================================

        if race_context is not None and actual_outcome is not None:

            st.divider()

            st.markdown(
                """
                <div class="section-heading">
                    <span>04</span> PREDICTION VS ACTUAL OUTCOME
                </div>
                """,
                unsafe_allow_html=True
            )

            actual_col, assessment_col = st.columns(2)

            with actual_col:

                st.markdown("### ACTUAL RACE OUTCOME")

                if actual_outcome["actually_pitted"]:
                    st.success(
                        f"Driver pitted on Lap "
                        f"{actual_outcome['target_lap']}."
                    )
                else:
                    st.info(
                        f"Driver did not pit on Lap "
                        f"{actual_outcome['target_lap']}."
                    )

                if actual_outcome["pit_in_time"] is not None:
                    st.caption(
                        f"Recorded pit-in time: "
                        f"{actual_outcome['pit_in_time']}"
                    )

            with assessment_col:

                st.markdown("### MODEL ASSESSMENT")

                if prediction_assessment in [
                    "Correct prediction",
                    "Correct no-pit prediction"
                ]:
                    st.success(prediction_assessment)

                elif prediction_assessment == "False positive":
                    st.warning(
                        "False positive — the model predicted a pit stop, "
                        "but the driver did not pit."
                    )

                else:
                    st.error(
                        "Missed pit stop — the model predicted no pit stop, "
                        "but the driver actually pitted."
                    )

            st.caption(
                "The actual outcome is retrieved from the following lap "
                "for retrospective evaluation only. It is not used to "
                "generate the model prediction."
            )

        # ========================================================
        # MODEL INPUT FEATURES
        # ========================================================

        st.divider()

        st.markdown(
            """
            <div class="section-heading">
                <span>05</span> LAP TELEMETRY / MODEL INPUTS
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            "These are the 23 features supplied to the model from the "
            "selected current lap. No information from the following "
            "lap is included."
        )

        feature_display = input_df.T.reset_index()
        feature_display.columns = ["Feature", "Value"]

        st.dataframe(
            feature_display,
            use_container_width=True,
            hide_index=True
        )

        # ========================================================
        # EXPLAINABLE AI — SHAP AND LIME
        # ========================================================

        st.divider()

        st.markdown(
            """
            <div class="section-heading">
                <span>04</span> EXPLAINABLE AI / MODEL INTERPRETATION
            </div>

            <div class="section-description">
                Understand which race and tyre conditions influenced
                the model's prediction for this observation.
            </div>
            """,
            unsafe_allow_html=True
        )

        if explainability_available:

            try:

                # Generate both explanations using the saved artifacts.
                shap_result = explain_with_shap(
                    explainability_resources,
                    input_df
                )

                lime_result = explain_with_lime_v2(
                    explainability_resources,
                    input_df,
                    seed=42,
                    num_samples=lime_config["num_samples"],
                    discretize=lime_config["discretize"],
                    kernel_width=lime_config["kernel_width"]
                )
                agreement = calculate_agreement_v2(shap_result, lime_result)
                if not np.allclose(
                    [lime_result["black_box_prediction"], shap_result["actual_probability"]],
                    result["pit_probability"], atol=1e-6, rtol=1e-6
                ):
                    raise ValueError("Explanations do not match the displayed model probability.")

                # ------------------------------------------------
                # EXPLANATION DIAGNOSTICS
                # ------------------------------------------------

                st.markdown("### EXPLANATION DIAGNOSTICS")

                diag1, diag2, diag3 = st.columns(3)

                with diag1:
                    st.metric(
                        "LIME FIDELITY (R²)",
                        f"{lime_result['fidelity']:.4f}"
                    )

                with diag2:
                    st.metric(
                        "SHAP RECONSTRUCTION ERROR",
                        f"{shap_result['reconstruction_error']:.2e}"
                    )

                with diag3:
                    st.metric(
                        "LIME PREDICTION DIFFERENCE",
                        f"{lime_result['prediction_difference']:.4f}"
                    )

                st.caption(
                    "LIME fidelity measures how well the local surrogate "
                    "approximates the black-box model around this input. "
                    "SHAP reconstruction error measures the difference "
                    "between the reconstructed and actual model output."
                )

                base_col, recon_col = st.columns(2)
                base_col.metric("SHAP EXPECTED BASELINE", f"{shap_result['base_value']:.6f}")
                recon_col.metric("SHAP RECONSTRUCTED OUTPUT", f"{shap_result['reconstructed_probability']:.6f}")
                st.caption("SHAP output scale: class-1 probability (0–1).")

                st.markdown("### EXPLANATION AGREEMENT")
                agree1, agree2 = st.columns(2)
                agree1.metric("TOP-3 FEATURE AGREEMENT", f"{agreement['top3_agreement']:.1%}")
                directional = agreement["directional_agreement"]
                agree2.metric("DIRECTIONAL SIGN AGREEMENT", f"{directional:.1%}" if np.isfinite(directional) else "N/A")
                st.write("**Shared important features:**", ", ".join(agreement["shared_features"]) or "None")
                st.caption("Top-3 agreement is the number of shared original features divided by three. Directional sign agreement is a heuristic for eligible shared discretized LIME rules; it does not imply equivalent or causal explanations.")
                if lime_result["fidelity"] < 0.5:
                    st.warning("Low LIME local fidelity (R² below 0.5, an application-defined warning threshold). Interpret rule weights with caution.")
                if not 0 <= lime_result["surrogate_prediction"] <= 1:
                    st.warning("The unconstrained LIME surrogate estimate is outside [0, 1]. It is not a valid probability and is shown without clipping.")
                if shap_result["reconstruction_error"] > 1e-5:
                    st.warning("SHAP reconstruction error exceeds the numerical tolerance.")
                if lime_result.get("unseen_categories"):
                    st.warning("Some input categories were absent from the LIME reference sample: " + ", ".join(lime_result["unseen_categories"]))
                st.caption("LIME perturbations may represent unrealistic combinations of racing conditions.")

                # ------------------------------------------------
                # SHAP AND LIME FEATURE CONTRIBUTIONS
                # ------------------------------------------------

                shap_col, lime_col = st.columns(2)

                # SHAP
                with shap_col:

                    st.markdown("### SHAP FEATURE CONTRIBUTIONS")

                    shap_df = (
                        shap_result["contributions"]
                        .head(10)
                        .copy()
                    )

                    shap_chart_df = (
                        shap_df
                        .sort_values("SHAP Value")
                        .set_index("Feature")[["SHAP Value"]]
                    )

                    st.bar_chart(
                        shap_chart_df,
                        horizontal=True
                    )

                    st.caption(
                        "SHAP values show each feature's contribution "
                        "to the predicted pit-stop probability relative "
                        "to the model's baseline output. Positive values "
                        "increase the prediction; negative values decrease it."
                    )

                # LIME
                with lime_col:

                    st.markdown("### LIME LOCAL EXPLANATION")

                    lime_df = (
                        lime_result["contributions"]
                        .head(10)
                        .copy()
                    )

                    lime_chart_df = (
                        lime_df
                        .sort_values("LIME Weight")
                        .set_index("Rule")[["LIME Weight"]]
                    )

                    st.bar_chart(
                        lime_chart_df,
                        horizontal=True
                    )

                    st.caption(
                        "LIME weights describe the direction and strength "
                        "of feature contributions in its local surrogate. "
                        "Positive and negative weights influence the "
                        "surrogate output in opposite directions."
                    )

                # ------------------------------------------------
                # LOCAL SURROGATE VS BLACK-BOX PREDICTION
                # ------------------------------------------------

                st.divider()

                st.markdown("### MODEL VS LOCAL SURROGATE")

                comparison_col1, comparison_col2 = st.columns(2)

                with comparison_col1:
                    st.metric(
                        "BLACK-BOX MODEL OUTPUT",
                        f"{lime_result['black_box_prediction'] * 100:.2f}%"
                    )

                with comparison_col2:
                    st.metric(
                        "LIME SURROGATE ESTIMATE (0–1 SCALE)",
                        f"{lime_result['surrogate_prediction']:.4f}"
                    )

                st.caption(
                    "The black-box output is the actual XGBoost probability. "
                    "The LIME surrogate output is a local approximation, "
                    "not a second model prediction or a calibrated probability."
                )

                st.divider()
                st.markdown("### WHAT DOES THIS PREDICTION MEAN?")
                st.write(generate_plain_explanation(shap_result, lime_result, threshold))

                # ------------------------------------------------
                # FULL FEATURE CONTRIBUTION TABLES
                # ------------------------------------------------

                with st.expander("View detailed SHAP contributions"):
                    st.dataframe(
                        shap_result["contributions"],
                        use_container_width=True,
                        hide_index=True
                    )

                with st.expander("View detailed LIME contributions"):
                    st.dataframe(
                        lime_result["contributions"],
                        use_container_width=True,
                        hide_index=True
                    )

            except Exception as e:

                st.warning(
                    f"The prediction was successful, but an explanation "
                    f"could not be generated: {e}"
                )

        else:

            st.warning(
                "SHAP and LIME explanations are currently unavailable. "
                "The prediction above is still valid."
            )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


elif input_mode == "Manual input":

    st.markdown(
        """
        <div class="panel">
            <div class="panel-label">AWAITING TELEMETRY INPUT</div>
            <div class="panel-value">SYSTEM READY</div>
            <div class="panel-note">
                Configure the race conditions above and run the analysis
                to generate a pit-stop prediction.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 11. FOOTER
# ============================================================

st.divider()

footer_left, footer_right = st.columns(2)

with footer_left:
    st.caption("PITSTOP IQ · EXPLAINABLE MACHINE LEARNING PROJECT")

with footer_right:
    st.markdown(
        '<div style="text-align:right;color:#657487;font-size:10px;'
        'letter-spacing:1.5px;">'
        'FORMULA 1 · RACE STRATEGY INTELLIGENCE'
        '</div>',
        unsafe_allow_html=True
    )
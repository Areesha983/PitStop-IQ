"""Historical model comparison for PitStop IQ (2025 evaluation data)."""
from pathlib import Path
import json
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

st.set_page_config(page_title='PitStop IQ | Race Strategy Explorer', page_icon='🏎️', layout='wide')
from src.ui_navigation import render_navigation
render_navigation()
st.markdown('''<style>
.stApp {background: radial-gradient(ellipse at 85% 0%, #281116, transparent 45%), #0b1017; color: #f5f7fa;}
[data-testid="stSidebar"] {background: #111720;}
.block-container {max-width: 1450px; padding-top: 2rem;}
[data-testid="stMetric"] {background: #111923; border: 1px solid #293747; border-radius: 8px; padding: 12px;}
</style>''', unsafe_allow_html=True)

COLORS = {'Original': '#64a9ee', 'Strategy': '#b39ddb', 'Temporal': '#38d996'}
KEYS = ['RaceID', 'Driver', 'LapNumber']

@st.cache_data
def load_explorer():
    data = pd.read_csv(ROOT / 'results' / 'race_explorer_predictions_2025.csv')
    with (ROOT / 'results' / 'race_explorer_config.json').open(encoding='utf-8') as f:
        config = json.load(f)
    required = set(KEYS + ['Year', 'Compound', 'Stint', 'TyreLife', 'Position', 'LapTimeSeconds', 'PitNextLap'])
    if set(config) != set(COLORS):
        raise ValueError('Expected Original, Strategy and Temporal model configurations.')
    for cfg in config.values():
        required.update([cfg['probability_column'], cfg['prediction_column']])
    if required - set(data):
        raise ValueError(f'Missing columns: {sorted(required - set(data))}')
    if data.empty or data[KEYS].isna().any().any() or data.duplicated(KEYS).any():
        raise ValueError('Empty dataset, missing identifiers or duplicate driver-lap records.')
    if not data['PitNextLap'].isin([0, 1]).all():
        raise ValueError('Invalid target values.')
    for cfg in config.values():
        p = data[cfg['probability_column']]
        t = float(cfg['threshold'])
        if not 0 <= t <= 1 or not p.between(0, 1).all():
            raise ValueError('Invalid probabilities or threshold.')
        if not (data[cfg['prediction_column']] == (p >= t).astype(int)).all():
            raise ValueError('Stored alerts do not match the configured threshold.')
    return data, config

@st.cache_data
def load_model_inputs():
    return pd.read_csv(ROOT / 'data' / 'processed' / 'modeling' / 'heldout_test_2025.csv')

@st.cache_resource
def load_explanation_resources():
    from src.explainability_v2 import load_resources
    return load_resources()

st.title('🏎️ Race Strategy Explorer')
st.caption('PITSTOP IQ / HISTORICAL RACE INTELLIGENCE')
st.info('Retrospective comparison on the previously evaluated 2025 season. Original model explanations are validated; Strategy and Temporal predictions are experimental and are not explained by the original model. Probabilities are uncalibrated.')
try:
    data, config = load_explorer()
except Exception as exc:
    st.error(f'Unable to load explorer data: {exc}')
    st.stop()

c1, c2, c3 = st.columns(3)
with c1:
    year = st.selectbox('Season', sorted(data.Year.unique()))
season = data[data.Year == year]
with c2:
    race = st.selectbox('Grand Prix', sorted(season.RaceID.unique()), format_func=lambda x: x.split('_', 1)[-1])
race_data = season[season.RaceID == race]
with c3:
    driver = st.selectbox('Driver', sorted(race_data.Driver.unique()))
laps = race_data[race_data.Driver == driver].sort_values('LapNumber').copy()
models = st.multiselect('Models to compare', list(COLORS), default=['Original', 'Temporal'])
if not models:
    st.warning('Choose at least one model.')
    st.stop()
actual = laps.PitNextLap.eq(1)
a, b, c = st.columns(3)
a.metric('Evaluated laps', len(laps))
b.metric('Observed next-lap pit events', int(actual.sum()))
c.metric('Models displayed', len(models))

st.subheader('01 / Next-lap pit-stop probability')
long = pd.concat([laps[['LapNumber', 'Compound', 'TyreLife', 'PitNextLap']].assign(Model=m, Probability=laps[config[m]['probability_column']]) for m in models], ignore_index=True)
thresholds = pd.DataFrame({'Model': models, 'Threshold': [config[m]['threshold'] for m in models]})
scale = alt.Scale(domain=list(COLORS), range=list(COLORS.values()))
x = alt.X('LapNumber:Q', title='Current completed lap', scale=alt.Scale(zero=False))
lines = alt.Chart(long).mark_line(point=True).encode(x=x, y=alt.Y('Probability:Q', title='Next-lap pit probability', axis=alt.Axis(format='%'), scale=alt.Scale(zero=True)), color=alt.Color('Model:N', scale=scale), tooltip=['Model:N', 'LapNumber:Q', alt.Tooltip('Probability:Q', format='.2%'), 'Compound:N', 'TyreLife:Q', 'PitNextLap:Q'])
# Threshold and event layers use fixed colors or the same model palette.
rules = alt.Chart(thresholds).mark_rule(strokeDash=[6, 4]).encode(y='Threshold:Q', color=alt.Color('Model:N', scale=scale), tooltip=['Model:N', alt.Tooltip('Threshold:Q', format='.2%')])
events = alt.Chart(laps[actual]).mark_rule(color='#ff514d', strokeDash=[2, 3], strokeWidth=2).encode(x=x, tooltip=[alt.Tooltip('LapNumber:Q', title='Current lap before actual pit')])
st.altair_chart((lines + rules + events).properties(height=380).interactive(), use_container_width=True)
st.caption('Solid lines: predicted risk. Dashed horizontal lines: model-specific thresholds. Red vertical lines: actual pit event on the following lap (not the pit lap itself). Lines connect available observations only; missing laps may exist.')

st.subheader('02 / Tyre strategy')
tyres = laps.assign(LapEnd=laps.LapNumber + 1, Compound=laps.Compound.fillna('Unknown'))
tyre_chart = alt.Chart(tyres).mark_bar().encode(x=alt.X('LapNumber:Q', title='Current lap', scale=alt.Scale(zero=False)), x2='LapEnd:Q', y=alt.Y('Stint:O', title='Stint'), color=alt.Color('Compound:N', scale=alt.Scale(domain=['SOFT','MEDIUM','HARD','INTERMEDIATE','WET','UNKNOWN','Unknown'], range=['#ef4444','#eab308','#e5e7eb','#22c55e','#3b82f6','#64748b','#64748b'])), tooltip=['LapNumber:Q','Compound:N','Stint:O','TyreLife:Q'])
st.altair_chart(tyre_chart.properties(height=130), use_container_width=True)

st.subheader('03 / Driver-level model performance')
rows=[]
for m in models:
    pred = laps[config[m]['prediction_column']].eq(1)
    tp, fp, fn = int((pred & actual).sum()), int((pred & ~actual).sum()), int((~pred & actual).sum())
    rows.append({'Model':m,'Alerts':int(pred.sum()),'Correct alerts':tp,'False alerts':fp,'Missed events':fn,'Precision': f'{tp/(tp+fp):.1%}' if tp+fp else 'N/A','Recall':f'{tp/(tp+fn):.1%}' if tp+fn else 'N/A'})
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
st.caption('Metrics count evaluated next-lap events, not necessarily every physical pit stop. N/A means the denominator is zero.')

st.subheader('04 / Inspect a lap')
lap = st.selectbox('Current lap', laps.LapNumber.tolist(), format_func=lambda v: str(int(v)))
row = laps[laps.LapNumber == lap].iloc[0]
for col, m in zip(st.columns(len(models)), models):
    cfg=config[m]
    col.metric(m, f"{row[cfg['probability_column']]:.2%}")
    col.caption(f"{'Pit alert' if row[cfg['prediction_column']] else 'No alert'} · Threshold {cfg['threshold']:.2%}")
st.write(f"**Actual pit on next lap:** {'Yes' if row.PitNextLap else 'No'} | **Compound:** {row.Compound} | **Tyre age:** {row.TyreLife} | **Position:** {row.Position}")
st.caption('The explanations below belong only to the original 23-feature XGBoost model, regardless of the comparison selection.')
if st.button('Explain selected lap — Original model', type='primary'):
    try:
        from src.explainability import explain_with_shap
        from src.explainability_v2 import explain_with_lime_v2, calculate_agreement_v2
        with st.spinner('Generating original-model explanations...'):
            resources = load_explanation_resources()
            inputs = load_model_inputs()
            selected = inputs[(inputs.RaceID == race) & (inputs.Driver == driver) & (inputs.LapNumber == lap)]
            if len(selected) != 1:
                raise ValueError('Expected exactly one matching model input.')
            x_input = selected[resources['feature_columns']]
            with (ROOT / 'results' / 'lime_selected_config.json').open(encoding='utf-8') as f:
                cfg = json.load(f)
            shap = explain_with_shap(resources, x_input)
            lime = explain_with_lime_v2(resources, x_input, seed=42, num_samples=cfg['num_samples'], discretize=cfg['discretize'], kernel_width=cfg['kernel_width'])
            agreement = calculate_agreement_v2(shap, lime)
            if not np.isclose(shap['actual_probability'], row.OriginalProbability, atol=1e-6, rtol=1e-6) or not np.isclose(lime['black_box_prediction'], shap['actual_probability'], atol=1e-6):
                raise ValueError('Explanation prediction does not match the exported original-model prediction.')
        st.markdown('**Original model explanation diagnostics**')
        a,b,c = st.columns(3)
        a.metric('LIME weighted R²', f"{lime['fidelity']:.4f}")
        b.metric('SHAP reconstruction error', f"{shap['reconstruction_error']:.2e}")
        c.metric('Top-3 agreement', f"{agreement['top3_agreement']:.1%}")
        a,b,c = st.columns(3)
        a.metric('SHAP baseline', f"{shap['base_value']:.6f}")
        b.metric('SHAP reconstructed', f"{shap['reconstructed_probability']:.6f}")
        c.metric('LIME surrogate error', f"{lime['prediction_difference']:.6f}")
        directional = agreement['directional_agreement']
        st.write(f"Directional sign agreement (heuristic): {directional:.1%}" if np.isfinite(directional) else 'Directional sign agreement: N/A')
        st.write(f"LIME surrogate estimate: {lime['surrogate_prediction']:.6f}")
        if lime['fidelity'] < .5:
            st.warning('Low LIME local fidelity (application warning threshold 0.5). Interpret cautiously.')
        if not 0 <= lime['surrogate_prediction'] <= 1:
            st.warning('LIME surrogate estimate is outside the probability range; it is not a valid probability.')
        if shap['reconstruction_error'] > 1e-5:
            st.warning('SHAP reconstruction exceeds numerical tolerance.')
        a,b=st.columns(2)
        for col, title, frame, label, weight in [(a,'SHAP contributions',shap['contributions'].head(10),'Feature','SHAP Value'),(b,'LIME rules',lime['contributions'].head(10),'Rule','LIME Weight')]:
            col.markdown(f'**{title}**')
            chart=alt.Chart(frame).mark_bar().encode(y=alt.Y(f'{label}:N',sort=None,title=None),x=alt.X(f'{weight}:Q'),color=alt.condition(alt.datum[weight]>0,alt.value('#38d996'),alt.value('#ff514d')),tooltip=[label,weight])
            col.altair_chart(chart.properties(height=300),use_container_width=True)
        st.caption('Explanations describe model behavior, not causal effects or explanations of the experimental models.')
    except Exception as exc:
        st.error(f'Could not generate a consistent explanation: {exc}')

with st.expander('View or export selected race data'):
    st.dataframe(laps, hide_index=True, use_container_width=True)
    st.download_button('Download selected driver laps', laps.to_csv(index=False).encode('utf-8'), file_name='driver_race_predictions.csv', mime='text/csv')

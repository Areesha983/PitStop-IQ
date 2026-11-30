"""Read-only experimental dashboard for PitStop IQ. No model fitting."""
from pathlib import Path
import json
import pandas as pd
import altair as alt
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results'
st.set_page_config(page_title='PitStop IQ | Model Insights', page_icon='🏎️', layout='wide')
import sys
sys.path.insert(0, str(ROOT))
from src.ui_navigation import render_navigation
render_navigation()
st.markdown('''<style>
.stApp {background: radial-gradient(ellipse at 85% 0%, #281116, transparent 45%), #0b1017; color: #f5f7fa;}
[data-testid="stSidebar"] {background: #111720;}
.block-container {max-width:1450px; padding-top:2rem;}
[data-testid="stMetric"] {background:#111923; border:1px solid #293747; border-radius:8px; padding:12px;}
</style>''', unsafe_allow_html=True)

@st.cache_data
def read_csv(path, modified):
    return pd.read_csv(path)

def load(name, required=()):
    path = RESULTS / name
    try:
        df = read_csv(str(path), path.stat().st_mtime_ns)
        missing = set(required) - set(df.columns)
        if missing or df.empty:
            raise ValueError(f'Empty data or missing columns: {sorted(missing)}')
        return df
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.warning(f'Cannot display {name}: {exc}. Regenerate the corresponding notebook export.')
        return None

def table(df):
    st.dataframe(df, hide_index=True, use_container_width=True)

def bars(df, category, metric, title, color='#64a9ee'):
    st.altair_chart(alt.Chart(df).mark_bar(color=color).encode(
        x=alt.X(f'{metric}:Q', title=title, scale=alt.Scale(zero=True)),
        y=alt.Y(f'{category}:N', sort=alt.SortField(field=metric, order='descending'), title=None),
        tooltip=[alt.Tooltip(f'{category}:N'), alt.Tooltip(f'{metric}:Q', format='.5f')]
    ).properties(height=max(150, 32*len(df))), use_container_width=True)

def source(name):
    st.caption(f'Source: results/{name}')

st.title('🏎️ Model Insights')
st.caption('PITSTOP IQ / RESEARCH & EXPERIMENTAL ANALYTICS')
st.info('Read-only research dashboard. The original 23-feature XGBoost powers single-lap predictions and validated explanations. The other models are experimental. The previously examined 2025 season provides retrospective evidence, not an independent confirmation.')

performance, development, explanation, stability, limits = st.tabs(['Model performance', 'Development experiments', 'Explainability', 'Case studies & stability', 'Methodology & limitations'])
with performance:
    st.header('01 / Model evolution — 2025')
    name = 'temporal_model_final_comparison.csv'
    df = load(name, ['Model','Average_Precision','ROC_AUC','Precision','Recall','F1','False_Positives','True_Positives'])
    if df is not None:
        orig = df[df.Model.eq('Original XGBoost')]
        temp = df[df.Model.eq('Temporal XGBoost')]
        if len(orig)==1 and len(temp)==1:
            a,b = orig.iloc[0],temp.iloc[0]
            c1,c2,c3,c4 = st.columns(4)
            c1.metric('Temporal average precision', f'{b.Average_Precision:.5f}', f'{(b.Average_Precision/a.Average_Precision-1):+.2%}' if a.Average_Precision else None)
            c2.metric('Temporal precision', f'{b.Precision:.2%}', f'{(b.Precision-a.Precision)*100:+.2f} pp')
            c3.metric('Temporal false alerts', f'{int(b.False_Positives):,}', f'{int(b.False_Positives-a.False_Positives):,}', delta_color='inverse')
            c4.metric('Temporal recall', f'{b.Recall:.2%}', f'{(b.Recall-a.Recall)*100:+.2f} pp')
        metric = st.selectbox('Compare metric', [c for c in ['Average_Precision','ROC_AUC','Precision','Recall','F1','Brier_Score','False_Positives','False_Negatives','Accuracy'] if c in df])
        bars(df,'Model',metric,metric.replace('_',' '))
        table(df)
        st.caption('Lower Brier score and fewer false positives/negatives are desirable. The models use different thresholds; fewer false alerts may come at the cost of missed events. Accuracy is misleading for rare events.')
        source(name)
    st.subheader('Forward-in-time validation')
    name = 'context_model_temporal_results.csv'
    df = load(name,['Model','Feature_Set','Validation_Year','Average_Precision'])
    if df is not None:
        df = df.assign(Experiment=df.Model+' | '+df.Feature_Set, Year=df.Validation_Year.astype(str))
        choices = sorted(df.Experiment.unique())
        selected = st.multiselect('Configurations', choices, default=[x for x in ['XGBoost | Original','XGBoost | Temporal Only'] if x in choices])
        if selected:
            chart = alt.Chart(df[df.Experiment.isin(selected)]).mark_bar().encode(x=alt.X('Year:N',title='Validation season'), xOffset='Experiment:N', y=alt.Y('Average_Precision:Q',scale=alt.Scale(zero=True)), color='Experiment:N', tooltip=['Experiment','Year',alt.Tooltip('Average_Precision:Q',format='.5f')]).properties(height=300)
            st.altair_chart(chart,use_container_width=True)
        else:
            st.caption('Select a configuration to compare.')
        table(df.drop(columns=['Experiment','Year']))
        source(name)

with development:
    st.header('02 / Feature engineering and model selection')
    for heading,name,key,metric in [
        ('Group feature ablation','advanced_feature_ablation.csv','Experiment','Mean_AP'),
        ('Individual strategy features','individual_strategy_features.csv','Feature','Mean_AP'),
        ('Class weighting','class_weight_experiments.csv','Scale_Pos_Weight','Mean_AP'),
        ('Best tuned configurations','tuned_model_comparison.csv','Feature_Set','Mean_AP'),
        ('Forward-validation model comparison','context_model_summary.csv','Feature_Set','Mean_AP')]:
        st.subheader(heading)
        df=load(name,[key,metric])
        if df is not None:
            if name=='context_model_summary.csv' and 'Model' in df:
                df=df.assign(Experiment=df.Model+' | '+df.Feature_Set); key='Experiment'
            bars(df,key,metric,'Mean average precision')
            table(df)
            source(name)
    st.caption('Grouped cross-validation and forward temporal validation are different protocols; their scores should not be treated as interchangeable.')

with explanation:
    st.header('03 / Explanation reliability — original model only')
    name='explanation_pipeline_comparison.csv'
    df=load(name,['Original_Mean','Improved_Mean'])
    if df is not None:
        df=df.rename(columns={df.columns[0]:'Metric'}) if 'Metric' not in df else df
        d=df.set_index('Metric')
        if {'LIME_Fidelity','LIME_Prediction_Error','Top3_Agreement'}.issubset(d.index):
            a,b,c=st.columns(3)
            error=d.loc['LIME_Prediction_Error']; fidelity=d.loc['LIME_Fidelity']; overlap=d.loc['Top3_Agreement']
            a.metric('Revised surrogate error',f'{error.Improved_Mean:.5f}',f'{(error.Improved_Mean/error.Original_Mean-1):+.2%}' if error.Original_Mean else None,delta_color='inverse')
            b.metric('Revised local weighted R²',f'{fidelity.Improved_Mean:.4f}',f'{fidelity.Improved_Mean-fidelity.Original_Mean:+.4f}')
            c.metric('Revised top-3 overlap',f'{overlap.Improved_Mean:.2%}')
        table(df)
        source(name)
        st.warning('The revised LIME surrogate can be closer at the selected observation while having lower neighborhood fidelity. Different kernels and encodings limit direct fidelity comparisons; old and revised directional agreement are not equivalent.')
    st.subheader('Development LIME configuration experiments')
    name='lime_configuration_comparison.csv'; df=load(name,['Configuration','Mean_Fidelity','Mean_Prediction_Error'])
    if df is not None:
        metric=st.radio('Configuration metric',['Mean_Fidelity','Mean_Prediction_Error','Mean_Runtime'],horizontal=True) if 'Mean_Runtime' in df else st.radio('Configuration metric',['Mean_Fidelity','Mean_Prediction_Error'],horizontal=True)
        bars(df,'Configuration',metric,metric.replace('_',' ')); table(df); source(name)
    try:
        config=json.loads((RESULTS/'lime_selected_config.json').read_text(encoding='utf-8'))
        with st.expander('Selected LIME configuration'):
            st.json(config)
    except (OSError,ValueError):
        st.caption('Selected configuration file unavailable.')
    n=st.radio('Evaluation sample size',[30,50],index=1,horizontal=True)
    name=f'enhanced_explanation_summary_{n}.csv'; df=load(name)
    if df is not None:
        table(df.rename(columns={df.columns[0]:'Metric'})); source(name)
    df=load('enhanced_explanation_validation.csv',['LIME_Surrogate','SHAP_Error'])
    if df is not None:
        a,b=st.columns(2)
        a.metric('Surrogate estimates outside [0, 1]',f'{int((~df.LIME_Surrogate.between(0,1)).sum())}/{len(df)}')
        b.metric('Maximum SHAP reconstruction error',f'{df.SHAP_Error.max():.2e}')
        st.caption('Surrogate estimates are unconstrained local approximations, not probabilities. SHAP reconstruction verifies numerical additivity, not prediction correctness.')

with stability:
    st.header('04 / Representative observations')
    name='representative_explanation_cases.csv'; df=load(name,['Case','Driver','RaceID','LapNumber','LIME_Fidelity','Top3_Agreement'])
    if df is not None:
        cols=[c for c in ['Case','RaceID','Driver','LapNumber','Actual_Target','Model_Probability','LIME_Surrogate','LIME_Fidelity','LIME_Prediction_Error','Top3_Agreement','LIME_Top3','SHAP_Top3'] if c in df]
        table(df[cols]); source(name)
    st.caption('These observations were selected to illustrate disagreement and fidelity limitations, not to estimate population-level performance.')
    st.subheader('Five-seed stability — one observation')
    name='lime_five_seed_stability.csv'; df=load(name,['Seed','LIME_Fidelity','Top_1','Top_2','Top_3'])
    if df is not None:
        bars(df,'Seed','LIME_Fidelity','Local weighted R²'); table(df); source(name)
    name='lime_seed_pairwise_agreement.csv'; df=load(name,['Top3_Overlap','Jaccard_Similarity'])
    if df is not None:
        a,b=st.columns(2); a.metric('Mean pairwise top-3 overlap',f'{df.Top3_Overlap.mean():.2%}'); b.metric('Mean Jaccard similarity',f'{df.Jaccard_Similarity.mean():.3f}'); table(df); source(name)
    name='lime_feature_stability_summary.csv'; df=load(name)
    if df is not None:
        table(df.rename(columns={df.columns[0]:'Feature'})); source(name)
    st.warning('Stable rankings across seeds for one observation do not establish global stability or faithful explanations.')

with limits:
    st.header('05 / Methodology and limitations')
    st.markdown('''- **Prediction target:** a pit event on the following lap, using information available at completion of the current lap.
- **Development:** 2022–2024; forward validation trains on 2022 and validates on 2023, then trains on 2022–2023 and validates on 2024.
- **Retrospective evaluation:** 2025 was examined during earlier experiments; independent future-season confirmation is needed.
- **Primary metric:** Average Precision, appropriate for rare positive events. Thresholds were selected on development predictions using F1.
- **Deployment:** original model for single-lap inference; experimental models are shown using saved predictions in Race Strategy Explorer.
- **Calibration:** assessed, not applied. Predicted probabilities are uncalibrated.
- **Explainability:** SHAP probability contributions and LIME local rule weights have different reference concepts. Neither establishes causality.
- **Feature limitations:** team decisions, competitor gaps and other strategic variables may not be fully represented in public telemetry.
- **Testing:** automated backend tests complement browser and deployment tests; passing them does not establish predictive accuracy.''')
    st.caption('For reproducibility, see notebooks 06–11 and the exported result tables in the repository.')

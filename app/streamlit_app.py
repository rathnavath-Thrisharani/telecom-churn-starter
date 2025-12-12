import streamlit as st
import joblib
import pandas as pd
import os

st.set_page_config(page_title='Telecom Churn', layout='wide')
st.title('Telecom Churn Dashboard (Starter)')

@st.cache_data
def load_model():
    path = os.path.join('..','models','best_model.pkl')
    if os.path.exists(path):
        return joblib.load(path)
    return None

model = load_model()

uploaded = st.file_uploader('Upload customer CSV (single row per customer)', type=['csv'])
if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.write(df.head())
    if model is not None and hasattr(model, 'predict_proba'):
        preds = model.predict_proba(df)[:,1]
        st.metric('Churn probability', f"{preds[0]:.2%}")
    else:
        st.info('No model found in models/best_model.pkl. Use src/train.py to train and save a model.')

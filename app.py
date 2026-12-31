import joblib
import pandas as pd
import streamlit as st

from pathlib import Path
saved = joblib.load(Path(__file__).parent / 'churn_model.joblib')

st.title('Customer Churn Predictor')

# input fields
customer = {
    'tenure': st.number_input('Months as customer', 0, 72, 12),
    'MonthlyCharges': st.number_input('Monthly charges', 0.0, 200.0, 70.0),
}
for name, choices in saved['options'].items():
    customer[name] = st.selectbox(name, choices)

if st.button('Predict'):
    # convert to the same columns used in training
    row = pd.get_dummies(pd.DataFrame([customer]))
    row = row.reindex(columns=saved['columns'], fill_value=0)

    prob = saved['model'].predict_proba(row)[0, 1]
    st.write(f'Churn probability: {prob:.0%}')
    if prob >= 0.3:
        st.warning('At risk of leaving')
    else:
        st.success('Likely to stay')
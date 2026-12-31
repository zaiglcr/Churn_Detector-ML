# Telecom Customer Churn Predictor

A web app that predicts whether a telecom customer is likely to leave,
built with Python, pandas, scikit-learn and Streamlit.

## Results (test set)
- Recall: 0.74
- Precision: 0.52
- Decision threshold: 0.3, chosen to catch more churners

## Run it
    pip install -r requirements.txt
    streamlit run app.py

## Limitations
Trained on IBM's sample Telco data (USD). Not validated for real
or Philippine customers.

Live app: https://churndetector-ml-axk73g7skhakyncqjk3rbr.streamlit.app/

![Factors linked to churn](churn_factors.png)

## App preview
![App screenshot](app_screenshot.png)
![App screenshot](app_screenshot1.png)
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 1. Configure the Web Page
st.set_page_config(page_title="Burnout Detector", layout="wide")
st.title("Predictive Biosignal & Burnout Detector")
st.markdown("Proactive wellness management using Unsupervised Machine Learning (Isolation Forests).")

# 2. Load the Data
# The @st.cache_data command tells Streamlit to only load the CSV once to keep the app fast
@st.cache_data
def load_data():
    df = pd.read_csv('final_burnout_dataset.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    return df

df = load_data()

# 3. Build the Top Dashboard Metrics
st.header("Latest Physiology Overview")
latest_day = df.iloc[-1] # Gets the very last row of data
col1, col2, col3, col4 = st.columns(4)

col1.metric("Latest Daily Strain", f"{latest_day['Daily_Strain']:.1f}")
col2.metric("Current ACWR", f"{latest_day['ACWR']:.2f}")
col3.metric("Current HRV", f"{latest_day['HRV']:.0f} ms")
col4.metric("Burnout Warning", latest_day['Burnout_Warning'])

st.divider() # Adds a nice visual line

# 4. Render the Plotly Chart from Week 5
st.subheader("Training Strain vs. Nervous System Recovery")

fig = make_subplots(specs=[[{"secondary_y": True}]])

# Strain Background Bar
fig.add_trace(
    go.Bar(x=df['Date'], y=df['Daily_Strain'], name="Daily Strain", opacity=0.3, marker_color='gray'),
    secondary_y=False,
)

# HRV Line
fig.add_trace(
    go.Scatter(x=df['Date'], y=df['HRV'], name="HRV (ms)", mode='lines', line=dict(color='royalblue', width=2)),
    secondary_y=True,
)

# Anomaly Dots
anomalies = df[df['Burnout_Warning'] == 'Yes']
fig.add_trace(
    go.Scatter(
        x=anomalies['Date'], y=anomalies['HRV'], name="Burnout Alert", 
        mode='markers', marker=dict(color='red', size=12, symbol='circle', line=dict(color='darkred', width=2)),
        hovertext=anomalies['Anomaly_Explanation'], hoverinfo="text+name"
    ),
    secondary_y=True,
)

fig.update_layout(hovermode="x unified", template="plotly_white", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
fig.update_yaxes(title_text="Daily Strain Load (0-21)", secondary_y=False)
fig.update_yaxes(title_text="Heart Rate Variability (ms)", secondary_y=True)

# Tell Streamlit to draw the Plotly chart
st.plotly_chart(fig, use_container_width=True)

# 5. Display the Explainable AI Log
st.subheader("⚠️ Critical Burnout Alerts Log")
st.markdown("The following days were flagged by the Isolation Forest model due to severe multi-dimensional deviations from physiological baselines.")

# Show a clean table of the warnings
display_cols = ['Date', 'Daily_Strain', 'ACWR', 'HRV_pct_dev', 'Anomaly_Explanation']
st.dataframe(anomalies[display_cols].sort_values('Date', ascending=False), use_container_width=True)
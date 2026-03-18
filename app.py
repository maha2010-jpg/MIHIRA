import streamlit as st
import pandas as pd
import numpy as np
import duckdb
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from textblob import TextBlob
from fpdf import FPDF
import tempfile
import os

# -------------------------------
# CONFIG & THEME
# -------------------------------
st.set_page_config(page_title="MIHIRA", layout="wide")
st.markdown("""
<style>
body {background-color: #fff0f5; font-family: 'Segoe UI', sans-serif;}
.stApp {color:#4B004B;}
.stButton>button {background-color:#FF69B4;color:white;border-radius:5px;}
.stTextInput>div>input {border-radius:5px;}
.metric-label {color:#555;}
.expander {background-color:#fff0f5;}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# AUTH
# -------------------------------
def login():
    st.title("🔐 MIHIRA Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if username=="admin" and password=="1234":
            st.session_state["user"]=username
            st.success("Login successful")
        else:
            st.error("Invalid credentials")

if "user" not in st.session_state:
    login()
    st.stop()

# -------------------------------
# LOAD DATA
# -------------------------------
@st.cache_data
def load_data(file):
    if file.name.endswith("csv"):
        return pd.read_csv(file)
    return pd.read_excel(file)

if "df" not in st.session_state:
    st.session_state["df"] = None

df = st.session_state.get("df")

# -------------------------------
# UTILITY FUNCTIONS
# -------------------------------
def calculate_performance(df, cols):
    data = df[cols].dropna()
    if data.empty:
        return pd.Series(dtype=float), pd.DataFrame()
    norm = (data - data.min()) / (data.max() - data.min())
    performance = norm.mean(axis=1)
    return performance, norm

def detect_anomalies(performance):
    if performance.empty:
        return pd.Series(dtype=int)
    model = IsolationForest(contamination=0.05, random_state=42)
    labels = model.fit_predict(performance.values.reshape(-1,1))
    return labels

def forecast_with_prophet(series, periods=30, freq='D'):
    if series.empty:
        return pd.DataFrame(), pd.DataFrame()
    df_perf = pd.DataFrame({"ds": pd.date_range(start="2020-01-01", periods=len(series), freq=freq), "y": series.values})
    model = Prophet()
    model.fit(df_perf)
    future = model.make_future_dataframe(periods=periods, freq=freq)
    forecast = model.predict(future)
    return df_perf, forecast

def detect_future_drops(forecast):
    if forecast.empty:
        return pd.DataFrame()
    forecast["drop"] = forecast["yhat"].diff()
    risky = forecast[forecast["drop"] < 0]
    return risky

def create_pdf(report_text):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Arial", size=10)
    for line in report_text.split("\n"):
        pdf.multi_cell(0,8,line)
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    pdf.output(temp_file.name)
    return temp_file.name

# -------------------------------
# SIDEBAR NAV
# -------------------------------
st.sidebar.title("🌸 MIHIRA")
st.sidebar.caption("THE NEW YOU VERSION")
modules = [
    "Upload","Dashboard","Forecasting","Performance","Future Predictions",
    "Text Analytics","AI Copilot","Business Report","SQL Query"
]
menu = st.sidebar.radio("Navigate MIHIRA", modules)

# -------------------------------
# UPLOAD MODULE
# -------------------------------
with st.expander("📂 Upload", expanded=True):
    st.title("📂 Upload Dataset")
    file = st.file_uploader("CSV / Excel", type=["csv","xlsx"])
    if file:
        df = load_data(file)
        st.session_state["df"] = df
        st.success("Data uploaded")
        st.dataframe(df.head())

# -------------------------------
# DASHBOARD MODULE
# -------------------------------
with st.expander("📊 Dashboard", expanded=True):
    st.header("Dashboard Overview")
    if df is None:
        st.info("Upload a dataset to start the dashboard")
    else:
        numeric_cols = df.select_dtypes(include=np.number).columns
        categorical_cols = df.select_dtypes(include="object").columns.tolist()

        st.sidebar.subheader("Filters & Slicers")
        filter_dict = {}
        for col in categorical_cols:
            options = df[col].dropna().unique().tolist()
            if options:
                selected = st.sidebar.multiselect(f"Filter {col}", options, default=options)
                filter_dict[col] = selected

        filtered_df = df.copy()
        for col, vals in filter_dict.items():
            filtered_df = filtered_df[filtered_df[col].isin(vals)]
        for col in numeric_cols:
            min_val, max_val = float(df[col].min()), float(df[col].max())
            selected_range = st.sidebar.slider(f"{col} Range", min_val, max_val, (min_val,max_val))
            filtered_df = filtered_df[(filtered_df[col]>=selected_range[0]) & (filtered_df[col]<=selected_range[1])]

        if filtered_df.empty:
            st.warning("No data matches the filters")
        else:
            with st.expander("Key Metrics 📌", expanded=True):
                col1,col2,col3,col4 = st.columns(4)
                col1.metric("Rows", filtered_df.shape[0])
                col2.metric("Columns", filtered_df.shape[1])
                col3.metric("Missing Values", filtered_df.isnull().sum().sum())
                col4.metric("Avg Performance", round(filtered_df[numeric_cols].mean().mean(),3) if len(numeric_cols)>0 else 0)

            st.subheader("Interactive Charts 📊")
            chart_type = st.selectbox("Chart Type", ["Line","Bar","Histogram","Scatter","Pie"])
            chart_cols = st.multiselect("Select Columns", numeric_cols.tolist())
            fig=None
            if chart_cols:
                if chart_type=="Line":
                    fig = px.line(filtered_df, y=chart_cols)
                elif chart_type=="Bar":
                    avg = filtered_df[chart_cols].mean().reset_index()
                    avg.columns=["Column","Average"]
                    fig = px.bar(avg, x="Column", y="Average", text="Average")
                elif chart_type=="Histogram":
                    fig = px.histogram(filtered_df, x=chart_cols[0])
                elif chart_type=="Scatter" and len(chart_cols)>=2:
                    fig = px.scatter(filtered_df, x=chart_cols[0], y=chart_cols[1], color=categorical_cols[0] if categorical_cols else None)
                elif chart_type=="Pie" and categorical_cols:
                    fig = px.pie(filtered_df, names=categorical_cols[0])
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                    if st.button("Download Chart as HTML"):
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as f:
                            fig.write_html(f.name)
                            st.download_button("📥 Download", f.name, "chart.html")

            # About Us
            st.markdown("---")
            st.subheader("ℹ️ About MIHIRA")
            col_icon,col_text = st.columns([1,5])
            with col_icon:
                st.image("https://img.icons8.com/color/96/000000/artificial-intelligence.png", width=60)
            with col_text:
                st.markdown("""
                **MIHIRA** is a next-generation, AI-powered data analytics platform.
                It combines **Power BI–style dashboards, forecasting, anomaly detection, text analytics,
                AI Copilot, and SQL query capabilities** in one platform.
                Designed to be faster, smarter, and more interactive than traditional tools.
                """)
            st.markdown("**Why MIHIRA is Better:**")
            comparison_data = {
                "Features": [
                    "AI Insights & Recommendations","Interactive KPI Dashboard","Forecasting & ML Predictions",
                    "Anomaly Detection","Text Analytics","SQL Query Engine","Downloadable Reports","Interactive Visuals"
                ],
                "MIHIRA":["✅"]*8,
                "Excel":["❌","✅","❌","❌","❌","❌","✅","❌"],
                "Google Sheets":["❌","✅","❌","❌","❌","❌","✅","❌"],
                "Tableau":["❌","✅","✅","❌","❌","❌","✅","✅"]
            }
            comp_df = pd.DataFrame(comparison_data)
            st.dataframe(comp_df, use_container_width=True)

# -------------------------------
# FORECASTING MODULE
# -------------------------------
with st.expander("🔮 Forecasting", expanded=False):
    st.header("Forecasting & Predictions")
    if df is not None and len(df.select_dtypes(include=np.number).columns)>0:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        forecast_col = st.selectbox("Select numeric column for forecasting", numeric_cols)
        periods = st.slider("Forecast Periods", 5, 365, 30)
        series = df[forecast_col].dropna()
        hist_df, forecast_df = forecast_with_prophet(series, periods=periods)
        if not forecast_df.empty:
            st.subheader("Forecast Plot")
            fig = px.line(forecast_df, x='ds', y=['yhat','yhat_lower','yhat_upper'])
            st.plotly_chart(fig, use_container_width=True)
            risky = detect_future_drops(forecast_df)
            with st.expander("Forecast KPIs"):
                col1,col2 = st.columns(2)
                col1.metric("Forecast Max", round(forecast_df['yhat'].max(),2))
                col2.metric("Forecast Min", round(forecast_df['yhat'].min(),2))
            if not risky.empty:
                st.warning(f"{len(risky)} potential drop points detected in forecast")
    else:
        st.info("Upload numeric data to use Forecasting module")

# -------------------------------
# PERFORMANCE MODULE
# -------------------------------
with st.expander("📈 Performance", expanded=False):
    st.header("Performance Analysis & Anomaly Detection")
    if df is not None and len(df.select_dtypes(include=np.number).columns)>0:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        perf_cols = st.multiselect("Select columns for performance", numeric_cols, default=numeric_cols)
        performance, norm = calculate_performance(df, perf_cols)
        anomalies = detect_anomalies(performance)
        if not performance.empty:
            with st.expander("Performance KPIs"):
                col1,col2 = st.columns(2)
                col1.metric("Avg Performance", round(performance.mean(),3))
                col2.metric("Anomalies Detected", int((anomalies==-1).sum()))
            fig = px.line(pd.DataFrame({"Performance":performance}), y="Performance")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Upload numeric data to use Performance module")

# -------------------------------
# FUTURE PREDICTIONS MODULE
# -------------------------------
with st.expander("📊 Future Predictions", expanded=False):
    st.header("Future Predictions Analysis")
    if df is not None and len(df.select_dtypes(include=np.number).columns)>0:
        future_col = st.selectbox("Select numeric column for future drop detection", df.select_dtypes(include=np.number).columns)
        _, forecast_df = forecast_with_prophet(df[future_col].dropna())
        risky = detect_future_drops(forecast_df)
        if not risky.empty:
            st.warning(f"{len(risky)} risky future points detected")
            st.dataframe(risky)
        else:
            st.info("No risky points detected")
    else:
        st.info("Upload numeric data to use Future Predictions module")

# -------------------------------
# TEXT ANALYTICS MODULE
# -------------------------------
with st.expander("🧠 Text Analytics", expanded=False):
    st.header("Sentiment & Text Analysis")
    text_cols = df.select_dtypes(include="object").columns.tolist() if df is not None else []
    if text_cols:
        txt_col = st.selectbox("Select text column", text_cols)
        sample_text = df[txt_col].dropna().tolist()
        sentiments = [TextBlob(t).sentiment.polarity for t in sample_text]
        if sentiments:
            st.subheader("Text Sentiment Distribution")
            fig = px.histogram(sentiments, nbins=20)
            st.plotly_chart(fig, use_container_width=True)
            with st.expander("Text KPIs"):
                col1,col2 = st.columns(2)
                col1.metric("Avg Sentiment", round(np.mean(sentiments),3))
                col2.metric("Positive Count", sum([1 for s in sentiments if s>0]))
    else:
        st.info("Upload text data to use Text Analytics module")

# -------------------------------
# AI COPILOT MODULE
# -------------------------------
with st.expander("🤖 AI Copilot", expanded=False):
    st.header("GPT-style Explanations (Offline / Dummy)")
    st.info("This module can generate insights locally without external API calls")
    if df is not None:
        st.write("Sample Copilot Insight: Column summary and stats")
        st.dataframe(df.describe())
    else:
        st.info("Upload data to activate AI Copilot")

# -------------------------------
# BUSINESS REPORT MODULE
# -------------------------------
with st.expander("📄 Business Report", expanded=False):
    st.header("Generate PDF Business Report")
    if df is not None:
        report_text = "MIHIRA Business Report\n\n" + str(df.describe())
        st.text_area("Report Preview", report_text, height=200)
        if st.button("Download PDF Report"):
            pdf_file = create_pdf(report_text)
            st.download_button("📥 Download PDF", pdf_file, "MIHIRA_Business_Report.pdf")
    else:
        st.info("Upload data to generate report")

# -------------------------------
# SQL QUERY MODULE
# -------------------------------
with st.expander("🧾 SQL Query", expanded=False):
    st.header("DuckDB SQL Query Engine")
    if df is not None:
        st.info("Use SQL queries on your uploaded dataset")
        sql_query = st.text_area("Enter SQL Query", "SELECT * FROM df LIMIT 10")
        try:
            result = duckdb.query(sql_query).to_df()
            st.dataframe(result)
        except Exception as e:
            st.error(f"SQL Error: {e}")
    else:
        st.info("Upload data to use SQL engine")

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
st.markdown("🌸 MIHIRA • THE NEW YOU VERSION • Built by Maha 🚀")
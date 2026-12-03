"""
app.py
------
Purpose: the Streamlit dashboard (main file). Connects all other modules.

Run with:   streamlit run app.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sentiment_analysis import analyze_sentiment, overall_sentiment, get_sentiment_score, classify_sentiment, USE_TEXTBLOB
from engagement_score import calculate_engagement
from attrition_prediction import predict_attrition, DISCLAIMER
from data_analysis import (load_and_clean, sentiment_distribution, department_summary,
                           extract_keywords, topic_modeling, sentiment_trend,
                           low_engagement_alerts)
from report_generation import generate_report, report_to_csv

PURPLE, LIGHT_PURPLE, PALE = "#6C3FC5", "#9B72E8", "#E9DFFB"
SENTIMENT_COLORS = {"Positive": "#6C3FC5", "Neutral": "#C9B3F5", "Negative": "#E0457B"}
RISK_COLORS = {"Low": "#9B72E8", "Medium": "#F2A93B", "High": "#E0457B"}
DATASET_PATH = "dataset/employee_feedback.csv"

st.set_page_config(page_title="AI Employee Engagement Analyzer", page_icon="💜", layout="wide")
sns.set_theme(style="whitegrid")

# ---------- Styling (purple and white theme) ----------
st.markdown(f"""
<style>
.stApp {{ background-color: #FFFFFF; }}
[data-testid="stSidebar"] {{ background-color: {PALE}; }}
h1, h2, h3 {{ color: {PURPLE}; }}
.kpi-card {{ background: linear-gradient(135deg, {PURPLE}, {LIGHT_PURPLE}); color: white;
            padding: 18px; border-radius: 14px; text-align: center; margin-bottom: 10px; }}
.kpi-value {{ font-size: 30px; font-weight: 700; }}
.kpi-label {{ font-size: 14px; opacity: 0.9; }}
.stButton>button, .stDownloadButton>button {{ background-color: {PURPLE}; color: white; border-radius: 8px; border: none; }}
</style>
""", unsafe_allow_html=True)


# ---------- Helper functions ----------
def kpi_card(label, value):
    st.markdown(f'<div class="kpi-card"><div class="kpi-value">{value}</div>'
                f'<div class="kpi-label">{label}</div></div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def run_analysis(raw_df):
    """Full pipeline: clean -> sentiment -> engagement -> attrition."""
    df = load_and_clean(raw_df)
    df = analyze_sentiment(df)
    df = calculate_engagement(df)
    return predict_attrition(df)


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


# ---------- Load data into session ----------
if "raw_df" not in st.session_state:
    st.session_state.raw_df = pd.read_csv(DATASET_PATH)
    st.session_state.source = "Sample dataset"

try:
    data = run_analysis(st.session_state.raw_df)
except ValueError as error:
    st.error(str(error))
    st.stop()

# ---------- Sidebar navigation ----------
st.sidebar.title("💜 Engagement Analyzer")
page = st.sidebar.radio("Navigation", [
    "Dashboard", "Upload / Add Data", "Sentiment Analysis", "Department Analysis",
    "Attrition Risk", "Topics & Keywords", "Trends & Alerts", "Report"])
st.sidebar.caption(f"Data source: {st.session_state.source}")
st.sidebar.caption(f"Sentiment engine: {'TextBlob' if USE_TEXTBLOB else 'Built-in word list'}")

departments = ["All"] + sorted(data["Department"].unique())
selected = st.sidebar.selectbox("Filter by department", departments)
view = data if selected == "All" else data[data["Department"] == selected]
if view.empty:
    st.warning("No data for this filter.")
    st.stop()

# ====================== PAGES ======================
if page == "Dashboard":
    st.title("AI Employee Engagement Analyzer")
    st.caption("Understand employee opinions, engagement drivers and attrition risk.")
    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Employees Analyzed", len(view))
    with c2: kpi_card("Avg Engagement (0-100)", f"{view['Engagement_Score'].mean():.1f}")
    with c3: kpi_card("Overall Sentiment", overall_sentiment(view))
    with c4: kpi_card("High Attrition Risk", int((view['Attrition_Risk'] == 'High').sum()))

    left, right = st.columns(2)
    with left:
        st.subheader("Sentiment Distribution")
        dist = sentiment_distribution(view)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(dist.index, dist.values, color=[SENTIMENT_COLORS[i] for i in dist.index])
        ax.set_ylabel("Employees")
        show_fig(fig)
    with right:
        st.subheader("Engagement Score Distribution")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.histplot(view["Engagement_Score"], bins=10, color=PURPLE, ax=ax)
        ax.set_xlabel("Engagement score")
        show_fig(fig)

    st.subheader("Employee Feedback Table")
    cols = ["Employee_ID", "Department", "Feedback", "Satisfaction_Rating",
            "Sentiment", "Engagement_Score", "Attrition_Risk"]
    st.dataframe(view[cols], use_container_width=True, hide_index=True)

elif page == "Upload / Add Data":
    st.title("Upload / Add Feedback")
    st.subheader("Upload a CSV file")
    st.write("Required columns: " + ", ".join(
        ["Employee_ID", "Department", "Feedback", "Satisfaction_Rating",
         "Work_Life_Balance", "Years_At_Company", "Date"]))
    uploaded = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded is not None:
        try:
            new_df = pd.read_csv(uploaded)
            load_and_clean(new_df)  # validation only
            st.session_state.raw_df = new_df
            st.session_state.source = uploaded.name
            st.success(f"Loaded {len(new_df)} records from {uploaded.name}.")
            st.rerun()
        except ValueError as error:
            st.error(str(error))
    if st.button("Reset to sample dataset"):
        st.session_state.raw_df = pd.read_csv(DATASET_PATH)
        st.session_state.source = "Sample dataset"
        st.rerun()

    st.divider()
    st.subheader("Enter feedback manually")
    with st.form("manual_form", clear_on_submit=True):
        a, b = st.columns(2)
        emp_id = a.text_input("Employee ID")
        dept = b.text_input("Department")
        feedback = st.text_area("Feedback")
        c, d, e, f = st.columns(4)
        sat = c.slider("Satisfaction (1-5)", 1, 5, 3)
        wlb = d.slider("Work-life balance (1-5)", 1, 5, 3)
        years = e.number_input("Years at company", 0.0, 50.0, 1.0)
        date = f.date_input("Date")
        submitted = st.form_submit_button("Add feedback")
    if submitted:
        if not (emp_id.strip() and dept.strip() and feedback.strip()):
            st.error("Please fill Employee ID, Department and Feedback.")
        else:
            row = pd.DataFrame([{"Employee_ID": emp_id.strip(), "Department": dept.strip(),
                                 "Feedback": feedback.strip(), "Satisfaction_Rating": sat,
                                 "Work_Life_Balance": wlb, "Years_At_Company": years,
                                 "Date": str(date)}])
            st.session_state.raw_df = pd.concat([st.session_state.raw_df, row], ignore_index=True)
            st.session_state.source += " + manual entries" if "manual" not in st.session_state.source else ""
            score = get_sentiment_score(feedback)
            st.success(f"Added. Sentiment: {classify_sentiment(score)} (score {score}).")

elif page == "Sentiment Analysis":
    st.title("Sentiment Analysis")
    avg = view["Sentiment_Score"].mean()
    st.metric("Overall employee sentiment", f"{overall_sentiment(view)} ({avg:.2f})")
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 4))
        dist = sentiment_distribution(view)
        ax.pie(dist.values, labels=dist.index, autopct="%1.0f%%", startangle=90,
               colors=[SENTIMENT_COLORS[i] for i in dist.index])
        show_fig(fig)
    with right:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.histplot(view["Sentiment_Score"], bins=10, color=LIGHT_PURPLE, ax=ax)
        ax.set_xlabel("Sentiment score (-1 to +1)")
        show_fig(fig)
    st.dataframe(view[["Employee_ID", "Department", "Feedback", "Sentiment_Score", "Sentiment"]],
                 use_container_width=True, hide_index=True)

elif page == "Department Analysis":
    st.title("Department-wise Analysis")
    dept = department_summary(data)
    st.dataframe(dept, use_container_width=True, hide_index=True)
    st.success(f"Highest engagement: {dept.iloc[0]['Department']} ({dept.iloc[0]['Avg_Engagement']})")
    st.error(f"Lowest engagement: {dept.iloc[-1]['Department']} ({dept.iloc[-1]['Avg_Engagement']})")
    left, right = st.columns(2)
    with left:
        st.subheader("Average Engagement")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.barplot(data=dept, x="Avg_Engagement", y="Department", color=PURPLE, ax=ax)
        show_fig(fig)
    with right:
        st.subheader("Sentiment by Department")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.countplot(data=data, y="Department", hue="Sentiment", hue_order=["Positive", "Neutral", "Negative"],
                      palette=SENTIMENT_COLORS, ax=ax)
        show_fig(fig)

elif page == "Attrition Risk":
    st.title("Attrition Risk Prediction")
    st.info(DISCLAIMER)
    left, right = st.columns(2)
    with left:
        counts = view["Attrition_Risk"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(counts.index, counts.values, color=[RISK_COLORS[i] for i in counts.index])
        ax.set_ylabel("Employees")
        show_fig(fig)
    with right:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.boxplot(data=view, x="Attrition_Risk", y="Engagement_Score",
                    order=["Low", "Medium", "High"], palette=RISK_COLORS, ax=ax)
        show_fig(fig)
    st.subheader("High-risk employees")
    high = view[view["Attrition_Risk"] == "High"].sort_values("Risk_Score", ascending=False)
    st.dataframe(high[["Employee_ID", "Department", "Engagement_Score", "Risk_Score", "Feedback"]],
                 use_container_width=True, hide_index=True)

elif page == "Topics & Keywords":
    st.title("Topics & Keywords")
    left, right = st.columns(2)
    for col, label in [(left, "Positive"), (right, "Negative")]:
        with col:
            st.subheader(f"Top keywords: {label} feedback")
            kw = extract_keywords(view, sentiment=label, top_n=8)
            if kw.empty:
                st.write("Not enough data.")
            else:
                fig, ax = plt.subplots(figsize=(5, 3.5))
                sns.barplot(data=kw, x="Count", y="Keyword", color=SENTIMENT_COLORS[label], ax=ax)
                show_fig(fig)
    st.subheader("Hidden topics (LDA)")
    n_topics = st.slider("Number of topics", 2, 5, 3)
    topics = topic_modeling(view, n_topics=n_topics)
    if not topics:
        st.write("Not enough feedback to find topics.")
    for name, words in topics.items():
        st.markdown(f"**{name}:** " + ", ".join(words))

elif page == "Trends & Alerts":
    st.title("Sentiment Trend & Alerts")
    trend = sentiment_trend(view)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(trend["Month"], trend["Avg_Sentiment"], marker="o", color=PURPLE)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_ylabel("Average sentiment")
    show_fig(fig)
    st.subheader("Low Engagement Alerts")
    threshold = st.slider("Alert when engagement is below", 20, 70, 40)
    alerts = low_engagement_alerts(view, threshold)
    if alerts.empty:
        st.success("No employees below the threshold.")
    else:
        st.warning(f"{len(alerts)} employee(s) have engagement below {threshold}.")
        st.dataframe(alerts, use_container_width=True, hide_index=True)

elif page == "Report":
    st.title("Engagement Report")
    report = generate_report(view)
    st.dataframe(report, use_container_width=True, hide_index=True)
    st.download_button("Download report as CSV", report_to_csv(report),
                       file_name="engagement_report.csv", mime="text/csv")
    st.download_button("Download analyzed data as CSV", view.to_csv(index=False).encode("utf-8"),
                       file_name="analyzed_employees.csv", mime="text/csv")

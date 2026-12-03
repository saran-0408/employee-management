"""
data_analysis.py
----------------
Purpose: analysis helpers used by the dashboard and the report.
Contains: data loading/cleaning, department analysis, keyword extraction,
topic modeling (LDA), sentiment trend over time, and low-engagement alerts.
"""

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

REQUIRED_COLUMNS = ["Employee_ID", "Department", "Feedback", "Satisfaction_Rating",
                    "Work_Life_Balance", "Years_At_Company", "Date"]

EXTRA_STOP_WORDS = ["work", "like", "feel", "really", "just", "company", "team",
                    "job", "workplace", "month", "time", "make", "does"]


def load_and_clean(df):
    """Check required columns, fix data types and fill missing values."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))

    df = df.copy()
    df["Feedback"] = df["Feedback"].fillna("").astype(str)
    df["Department"] = df["Department"].fillna("Unknown").astype(str).str.strip()
    for col in ["Satisfaction_Rating", "Work_Life_Balance", "Years_At_Company"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median() if df[col].notna().any() else 3)
    df["Satisfaction_Rating"] = df["Satisfaction_Rating"].clip(1, 5)
    df["Work_Life_Balance"] = df["Work_Life_Balance"].clip(1, 5)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Date"] = df["Date"].fillna(pd.Timestamp.today().normalize())
    return df.drop_duplicates(subset="Employee_ID", keep="last").reset_index(drop=True)


def sentiment_distribution(df):
    """Count of Positive / Neutral / Negative feedback."""
    counts = df["Sentiment"].value_counts()
    return counts.reindex(["Positive", "Neutral", "Negative"], fill_value=0)


def department_summary(df):
    """Engagement, satisfaction and sentiment statistics per department."""
    summary = df.groupby("Department").agg(
        Employees=("Employee_ID", "count"),
        Avg_Satisfaction=("Satisfaction_Rating", "mean"),
        Avg_Sentiment=("Sentiment_Score", "mean"),
        Avg_Engagement=("Engagement_Score", "mean"),
        High_Risk=("Attrition_Risk", lambda s: (s == "High").sum()),
    ).round(2).reset_index()

    overall = df["Satisfaction_Rating"].mean()
    summary["Satisfaction_Status"] = summary["Avg_Satisfaction"].apply(
        lambda x: "High" if x >= overall + 0.3 else ("Low" if x <= overall - 0.3 else "Average"))
    return summary.sort_values("Avg_Engagement", ascending=False).reset_index(drop=True)


def extract_keywords(df, sentiment=None, top_n=10):
    """Most frequent meaningful words (optionally only for one sentiment)."""
    data = df[df["Sentiment"] == sentiment] if sentiment else df
    if data.empty:
        return pd.DataFrame(columns=["Keyword", "Count"])
    stop = list(CountVectorizer(stop_words="english").get_stop_words()) + EXTRA_STOP_WORDS
    try:
        vec = CountVectorizer(stop_words=stop, token_pattern=r"[a-zA-Z]{3,}")
        matrix = vec.fit_transform(data["Feedback"])
    except ValueError:
        return pd.DataFrame(columns=["Keyword", "Count"])
    counts = matrix.sum(axis=0).A1
    result = pd.DataFrame({"Keyword": vec.get_feature_names_out(), "Count": counts})
    return result.sort_values("Count", ascending=False).head(top_n).reset_index(drop=True)


def topic_modeling(df, n_topics=3, n_words=6):
    """Find hidden themes in feedback using LDA. Returns {topic name: [words]}."""
    stop = list(CountVectorizer(stop_words="english").get_stop_words()) + EXTRA_STOP_WORDS
    try:
        vec = CountVectorizer(stop_words=stop, token_pattern=r"[a-zA-Z]{3,}", min_df=2)
        matrix = vec.fit_transform(df["Feedback"])
        if matrix.shape[0] < n_topics or matrix.shape[1] < n_words:
            return {}
        lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
        lda.fit(matrix)
    except ValueError:
        return {}
    words = vec.get_feature_names_out()
    return {f"Topic {i + 1}": [words[j] for j in comp.argsort()[-n_words:][::-1]]
            for i, comp in enumerate(lda.components_)}


def sentiment_trend(df):
    """Average sentiment and engagement per month."""
    temp = df.copy()
    temp["Month"] = temp["Date"].dt.to_period("M").dt.to_timestamp()
    return (temp.groupby("Month")
            .agg(Avg_Sentiment=("Sentiment_Score", "mean"),
                 Avg_Engagement=("Engagement_Score", "mean"),
                 Responses=("Employee_ID", "count"))
            .round(2).reset_index())


def low_engagement_alerts(df, threshold=50):
    """Employees whose engagement score is below the threshold."""
    cols = ["Employee_ID", "Department", "Engagement_Score", "Attrition_Risk", "Feedback"]
    return df[df["Engagement_Score"] < threshold][cols].sort_values("Engagement_Score")


if __name__ == "__main__":
    from sentiment_analysis import analyze_sentiment
    from engagement_score import calculate_engagement
    from attrition_prediction import predict_attrition
    raw = load_and_clean(pd.read_csv("dataset/employee_feedback.csv"))
    data = predict_attrition(calculate_engagement(analyze_sentiment(raw)))
    print(department_summary(data))
    print(extract_keywords(data))
    print(topic_modeling(data))
    print(sentiment_trend(data))
    print("Alerts:", len(low_engagement_alerts(data)))

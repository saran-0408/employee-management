"""
report_generation.py
--------------------
Purpose: build the HR Engagement Report (as a table) and export it as CSV.

Run this file directly to create sample files inside sample_output/:
    python report_generation.py
"""

import os
import pandas as pd
from data_analysis import (department_summary, sentiment_distribution,
                           extract_keywords, topic_modeling)


def key_insights(df):
    """Return a list of plain-English insights."""
    dept = department_summary(df)
    best, worst = dept.iloc[0], dept.iloc[-1]
    insights = [
        f"Highest engagement: {best['Department']} ({best['Avg_Engagement']:.1f}/100).",
        f"Lowest engagement: {worst['Department']} ({worst['Avg_Engagement']:.1f}/100).",
    ]
    neg = extract_keywords(df, sentiment="Negative", top_n=3)
    pos = extract_keywords(df, sentiment="Positive", top_n=3)
    if not neg.empty:
        insights.append("Common words in negative feedback: " + ", ".join(neg["Keyword"]) + ".")
    if not pos.empty:
        insights.append("Common words in positive feedback: " + ", ".join(pos["Keyword"]) + ".")
    low_wlb = (df["Work_Life_Balance"] <= 2).mean() * 100
    insights.append(f"{low_wlb:.0f}% of employees report poor work-life balance (rating 2 or below).")
    return insights


def generate_report(df):
    """Create the report as a DataFrame with columns: Section, Item, Value."""
    rows = []
    dist = sentiment_distribution(df)
    dept = department_summary(df)

    rows.append(("Summary", "Total employees analyzed", len(df)))
    rows.append(("Summary", "Average engagement score", round(df["Engagement_Score"].mean(), 1)))
    rows.append(("Summary", "Average satisfaction rating", round(df["Satisfaction_Rating"].mean(), 2)))

    for label, count in dist.items():
        rows.append(("Sentiment distribution", label, f"{count} ({count / len(df) * 100:.0f}%)"))

    for _, r in dept.iterrows():
        rows.append(("Department engagement", r["Department"], r["Avg_Engagement"]))

    for label in ["High", "Medium", "Low"]:
        rows.append(("Attrition risk (estimate)", label, int((df["Attrition_Risk"] == label).sum())))

    high = df[df["Attrition_Risk"] == "High"].sort_values("Risk_Score", ascending=False)
    for _, r in high.iterrows():
        rows.append(("High attrition-risk employees", r["Employee_ID"],
                     f"{r['Department']} | engagement {r['Engagement_Score']} | risk score {r['Risk_Score']}"))

    for i, text in enumerate(key_insights(df), start=1):
        rows.append(("Key feedback insights", f"Insight {i}", text))

    rows.append(("Note", "Disclaimer", "Attrition risk values are estimates, not guaranteed outcomes."))
    return pd.DataFrame(rows, columns=["Section", "Item", "Value"])


def report_to_csv(report_df):
    """Convert the report to CSV bytes (used by the download button)."""
    return report_df.to_csv(index=False).encode("utf-8")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from data_analysis import load_and_clean
    from sentiment_analysis import analyze_sentiment
    from engagement_score import calculate_engagement
    from attrition_prediction import predict_attrition

    os.makedirs("sample_output", exist_ok=True)
    raw = load_and_clean(pd.read_csv("dataset/employee_feedback.csv"))
    data = predict_attrition(calculate_engagement(analyze_sentiment(raw)))

    report = generate_report(data)
    report.to_csv("sample_output/engagement_report.csv", index=False)
    data.to_csv("sample_output/analyzed_employees.csv", index=False)

    purple = ["#6C3FC5", "#9B72E8", "#C9B3F5"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    dist = sentiment_distribution(data)
    axes[0].bar(dist.index, dist.values, color=["#6C3FC5", "#C9B3F5", "#E0457B"])
    axes[0].set_title("Sentiment Distribution")
    sns.histplot(data["Engagement_Score"], bins=10, color="#6C3FC5", ax=axes[1])
    axes[1].set_title("Engagement Score Distribution")
    dept = department_summary(data)
    sns.barplot(data=dept, x="Avg_Engagement", y="Department", color="#9B72E8", ax=axes[2])
    axes[2].set_title("Engagement by Department")
    plt.tight_layout()
    plt.savefig("sample_output/charts_overview.png", dpi=120)

    print(report.to_string(index=False))
    print("\nSaved files to sample_output/")

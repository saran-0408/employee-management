"""
engagement_score.py
-------------------
Purpose: calculate an Engagement Score (0-100) for every employee.

Formula (weights add up to 100%):
    40%  Satisfaction rating   (1-5  -> 0-100)
    30%  Feedback sentiment    (-1..1 -> 0-100)
    20%  Work-life balance     (1-5  -> 0-100)
    10%  Years at company      (0-10+ years -> 0-100)
"""

import pandas as pd

WEIGHTS = {"satisfaction": 0.40, "sentiment": 0.30,
           "work_life": 0.20, "tenure": 0.10}


def scale_1_to_5(series):
    """Convert a 1-5 rating into a 0-100 value."""
    return (series - 1) / 4 * 100


def calculate_engagement(df):
    """Add Engagement_Score and Engagement_Level columns."""
    df = df.copy()
    satisfaction = scale_1_to_5(df["Satisfaction_Rating"])
    sentiment = (df["Sentiment_Score"] + 1) / 2 * 100
    work_life = scale_1_to_5(df["Work_Life_Balance"])
    tenure = df["Years_At_Company"].clip(0, 10) / 10 * 100

    score = (WEIGHTS["satisfaction"] * satisfaction
             + WEIGHTS["sentiment"] * sentiment
             + WEIGHTS["work_life"] * work_life
             + WEIGHTS["tenure"] * tenure)

    df["Engagement_Score"] = score.clip(0, 100).round(1)
    df["Engagement_Level"] = df["Engagement_Score"].apply(engagement_level)
    return df


def engagement_level(score):
    """High (70+), Medium (50-70), Low (below 50)."""
    if score >= 70:
        return "High"
    if score >= 50:
        return "Medium"
    return "Low"


if __name__ == "__main__":
    from sentiment_analysis import analyze_sentiment
    data = analyze_sentiment(pd.read_csv("dataset/employee_feedback.csv"))
    result = calculate_engagement(data)
    print(result[["Employee_ID", "Engagement_Score", "Engagement_Level"]].head(10))
    print("Average engagement:", round(result["Engagement_Score"].mean(), 1))

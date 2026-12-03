"""
attrition_prediction.py
-----------------------
Purpose: estimate each employee's attrition (leaving) risk: Low / Medium / High.

How it works:
1. The sample dataset has no real "employee left" column, so starting labels
   come from a simple, explainable rule-based Risk_Score (0-100).
   (If your CSV has an 'Attrition' column with Yes/No, that is used instead.)
2. A Random Forest model learns from these labels and predicts the risk level.

IMPORTANT: results are ESTIMATES, not guaranteed outcomes.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

FEATURES = ["Satisfaction_Rating", "Work_Life_Balance", "Years_At_Company",
            "Sentiment_Score", "Engagement_Score"]

DISCLAIMER = ("Attrition risk is a statistical ESTIMATE based on available data. "
              "It is not a guaranteed outcome and should support, not replace, "
              "human judgement and conversations with employees.")


def calculate_risk_score(df):
    """Rule-based risk score: lower engagement and negative signals = higher risk."""
    risk = 100 - df["Engagement_Score"]
    risk = risk + (df["Sentiment_Score"] < -0.1) * 10
    risk = risk + (df["Satisfaction_Rating"] <= 2) * 10
    risk = risk + (df["Work_Life_Balance"] <= 2) * 5
    return risk.clip(0, 100).round(1)


def risk_label(score):
    """Convert a 0-100 risk score into Low / Medium / High."""
    if score >= 55:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


def predict_attrition(df):
    """Add Risk_Score and Attrition_Risk columns to the DataFrame."""
    df = df.copy()
    df["Risk_Score"] = calculate_risk_score(df)

    if "Attrition" in df.columns and df["Attrition"].astype(str).str.lower().isin(["yes", "no"]).all():
        # Real labels supplied: learn probability of leaving, then bin it
        target = (df["Attrition"].astype(str).str.lower() == "yes").astype(int)
        if target.nunique() > 1:
            model = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
            model.fit(df[FEATURES], target)
            prob = model.predict_proba(df[FEATURES])[:, 1]
            df["Attrition_Risk"] = pd.cut(prob, [-0.01, 0.33, 0.66, 1.0],
                                          labels=["Low", "Medium", "High"]).astype(str)
            return df

    labels = df["Risk_Score"].apply(risk_label)
    if labels.nunique() < 2:          # too little variety to train a model
        df["Attrition_Risk"] = labels
        return df

    model = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
    model.fit(df[FEATURES], labels)
    df["Attrition_Risk"] = model.predict(df[FEATURES])
    return df


if __name__ == "__main__":
    from sentiment_analysis import analyze_sentiment
    from engagement_score import calculate_engagement
    data = calculate_engagement(analyze_sentiment(pd.read_csv("dataset/employee_feedback.csv")))
    result = predict_attrition(data)
    print(result[["Employee_ID", "Risk_Score", "Attrition_Risk"]].head(10))
    print(result["Attrition_Risk"].value_counts())
    print(DISCLAIMER)

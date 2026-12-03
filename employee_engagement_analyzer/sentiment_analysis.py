"""
sentiment_analysis.py
---------------------
Purpose: turn employee feedback text into a sentiment score and label.

Score range : -1.0 (very negative) to +1.0 (very positive)
Labels      : Positive (> 0.10), Negative (< -0.10), Neutral (in between)

If TextBlob is installed it is used. If not, a simple word-list method
(built into this file) is used so the project still works.
"""

import re
import pandas as pd

try:
    from textblob import TextBlob
    USE_TEXTBLOB = True
except ImportError:
    USE_TEXTBLOB = False

POSITIVE_WORDS = {
    "love", "great", "good", "excellent", "happy", "supportive", "helpful",
    "friendly", "wonderful", "fantastic", "nice", "enjoy", "enjoying",
    "exciting", "inspiring", "proud", "satisfied", "appreciate", "appreciated",
    "valued", "fair", "respectful", "motivated", "motivating", "confident",
    "positive", "comfortable", "safe", "stable", "flexible", "flexibility",
    "creative", "growth", "learning", "opportunities", "collaboration",
    "useful", "best", "amazing", "awesome", "rewards", "incentives",
}

NEGATIVE_WORDS = {
    "poor", "bad", "terrible", "stressed", "stress", "exhausted", "tiring",
    "overwhelming", "frustrated", "frustrating", "disappointed",
    "disappointing", "unhappy", "angry", "ignored", "ignores", "unappreciated",
    "unfair", "unrealistic", "pressure", "burned", "quit", "boring", "dull",
    "stuck", "unmotivated", "low", "difficult", "outdated", "understaffed",
    "overtime", "heavy", "slow", "unclear", "worst", "hate", "toxic",
    "underpaid", "late", "constant", "endless",
}

NEGATIONS = {"not", "no", "never", "without", "don't", "doesn't", "isn't",
             "wasn't", "can't", "won't", "aren't", "hardly"}


def get_sentiment_score(text):
    """Return a sentiment score between -1 and +1 for one feedback text."""
    if not isinstance(text, str) or not text.strip():
        return 0.0

    if USE_TEXTBLOB:
        return round(TextBlob(text).sentiment.polarity, 3)

    # Fallback: count positive and negative words (flip if negated)
    words = re.findall(r"[a-z']+", text.lower())
    pos, neg = 0, 0
    for i, word in enumerate(words):
        negated = i > 0 and words[i - 1] in NEGATIONS
        if word in POSITIVE_WORDS:
            neg, pos = (neg + 1, pos) if negated else (neg, pos + 1)
        elif word in NEGATIVE_WORDS:
            pos, neg = (pos + 1, neg) if negated else (pos, neg + 1)
    return round((pos - neg) / (pos + neg + 1), 3)


def classify_sentiment(score):
    """Convert a numeric score into Positive / Negative / Neutral."""
    if score > 0.10:
        return "Positive"
    if score < -0.10:
        return "Negative"
    return "Neutral"


def analyze_sentiment(df):
    """Add Sentiment_Score and Sentiment columns to the DataFrame."""
    df = df.copy()
    df["Sentiment_Score"] = df["Feedback"].apply(get_sentiment_score)
    df["Sentiment"] = df["Sentiment_Score"].apply(classify_sentiment)
    return df


def overall_sentiment(df):
    """Return the overall mood of all employees as a text label."""
    return classify_sentiment(df["Sentiment_Score"].mean())


if __name__ == "__main__":
    data = pd.read_csv("dataset/employee_feedback.csv")
    result = analyze_sentiment(data)
    print("Using TextBlob:", USE_TEXTBLOB)
    print(result[["Employee_ID", "Sentiment_Score", "Sentiment"]].head(10))
    print("Overall sentiment:", overall_sentiment(result))

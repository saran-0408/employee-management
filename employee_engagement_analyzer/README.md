# AI Employee Engagement Analyzer

An HR analytics tool that reads employee feedback, measures sentiment, calculates engagement scores, estimates attrition risk, and shows everything in a purple-and-white Streamlit dashboard.

## 1. Architecture

```
                    +----------------------------+
                    |   dataset/employee_        |
                    |   feedback.csv  (or upload |
                    |   / manual entry in app)   |
                    +-------------+--------------+
                                  |
                                  v
                    +----------------------------+
                    | data_analysis.load_and_    |   clean + validate
                    | clean()                    |
                    +-------------+--------------+
                                  v
                    +----------------------------+
                    | sentiment_analysis.py      |   score (-1..1) + label
                    +-------------+--------------+
                                  v
                    +----------------------------+
                    | engagement_score.py        |   score 0-100
                    +-------------+--------------+
                                  v
                    +----------------------------+
                    | attrition_prediction.py    |   Low / Medium / High
                    +-------------+--------------+
                                  v
          +-----------------------+-----------------------+
          |                                               |
+---------v-----------+                        +----------v-----------+
| data_analysis.py    |                        | report_generation.py |
| departments, topics |                        | summary report (CSV) |
| keywords, trends    |                        +----------+-----------+
+---------+-----------+                                   |
          +-----------------------+-----------------------+
                                  v
                    +----------------------------+
                    | app.py  (Streamlit UI)     |
                    +----------------------------+
```

## 2. Workflow

```mermaid
flowchart TD
    A[Upload CSV / manual entry / sample data] --> B[Clean and validate]
    B --> C[Sentiment analysis]
    C --> D[Engagement score 0-100]
    D --> E[Attrition risk prediction]
    E --> F[Department analysis, keywords, LDA topics, trends, alerts]
    F --> G[Dashboard charts and tables]
    G --> H[Download CSV report]
```

## 3. Install

Requires Python 3.9 or newer.

```bash
cd employee_engagement_analyzer
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac / Linux
pip install -r requirements.txt
```

## 4. Run

Dashboard:

```bash
streamlit run app.py
```

It opens at http://localhost:8501.

Test each module on its own (prints results in the terminal):

```bash
python sentiment_analysis.py
python engagement_score.py
python attrition_prediction.py
python data_analysis.py
python report_generation.py     # also writes files to sample_output/
```

## 5. Modules

| File | Role |
|---|---|
| `app.py` | Streamlit dashboard; connects all modules |
| `sentiment_analysis.py` | TextBlob sentiment (built-in word list used if TextBlob is not installed) |
| `engagement_score.py` | Engagement score: 40% satisfaction, 30% sentiment, 20% work-life balance, 10% tenure |
| `attrition_prediction.py` | Rule-based risk score, then a Random Forest predicts Low / Medium / High |
| `data_analysis.py` | Cleaning, department stats, keywords, LDA topics, monthly trend, alerts |
| `report_generation.py` | Builds the summary report and CSV download |

## 6. Dashboard pages

- **Dashboard**: KPI cards (employees, average engagement, overall sentiment, high-risk count), sentiment chart, engagement histogram, feedback table
- **Upload / Add Data**: CSV upload and manual feedback form
- **Sentiment Analysis**: pie chart, score histogram, per-employee scores
- **Department Analysis**: comparison table and charts, highest and lowest departments
- **Attrition Risk**: risk bar chart, engagement-by-risk boxplot, high-risk employee list, disclaimer
- **Topics & Keywords**: top positive and negative words, LDA topics
- **Trends & Alerts**: monthly sentiment trend, low-engagement alerts with adjustable threshold
- **Report**: summary report table with CSV download

## 7. CSV format

Required columns: `Employee_ID, Department, Feedback, Satisfaction_Rating (1-5), Work_Life_Balance (1-5), Years_At_Company, Date (YYYY-MM-DD)`.
Optional: an `Attrition` column (Yes/No) trains the model on real outcomes instead of rule-based labels.

## 8. Sample results (36 records)

- Average engagement: 53.8 / 100; sentiment: 17 positive, 5 neutral, 14 negative
- Lowest department: Sales (42.0); highest: Finance (59.0)
- 14 employees flagged High attrition risk

## 9. Important notes

- The sample dataset has no real "employee left" data, so attrition labels come from a transparent rule-based score. The model mostly reproduces those rules. With real historical data (an `Attrition` column) it becomes a true predictor.
- Attrition predictions are **estimates, not guaranteed outcomes** and should support human judgement.

## 10. Conclusion and future enhancements

The project shows an end-to-end NLP and ML pipeline for HR analytics using simple, readable code.

Future ideas: real attrition data and model evaluation (accuracy, precision, recall), BERT-based sentiment, multilingual feedback, email alerts, PDF reports, login for HR users, and a database for storage.

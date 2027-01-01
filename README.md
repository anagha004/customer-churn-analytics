# Customer Retention Intelligence | AI-Powered Churn Analytics

An end-to-end customer analytics and machine learning project
designed to identify churn patterns, predict customer retention
risk, and support data-driven business decisions.

## Project Overview

- Dataset: 7,043 telecom customer records
- Tools: Python, SQL (SQLite), Pandas, Scikit-learn,
  Matplotlib, Seaborn, Plotly and Streamlit
- Models: Logistic Regression and Random Forest
- Final model: Random Forest Classifier
- Application: Interactive customer analytics and churn prediction

## Business Objectives

- Identify customer segments associated with elevated churn.
- Understand the factors influencing model predictions.
- Predict customer-level churn risk using machine learning.
- Recommend targeted customer retention strategies.

## Key Business Insights

| Metric | Result |
|---|---:|
| Total Customers | 7,043 |
| Retained Customers | 5,174 |
| Churned Customers | 1,869 |
| Observed Churn Rate | 26.54% |

Customers with shorter tenure, month-to-month contracts,
fiber-optic internet and electronic check payments exhibited
higher observed churn rates.

## Machine Learning Methodology

1. Data cleaning and quality validation
2. SQL-based exploratory analysis
3. Numerical scaling and one-hot encoding
4. Stratified 80:20 train-test split
5. Five-fold cross-validation
6. Logistic Regression and Random Forest comparison
7. Classification threshold optimization using training predictions
8. Held-out test evaluation
9. Permutation feature importance

## Final Model Performance

| Evaluation Metric | Random Forest |
|---|---:|
| ROC-AUC | 0.8412 |
| Accuracy | 75.30% |
| Precision | 52.37% |
| Recall | 76.74% |
| F1-score | 62.26% |
| Classification Threshold | 29.37% |

Threshold optimization improved held-out recall from 51.87%
to 76.74%, identifying 93 additional churned customers at
the cost of 168 additional false positives.

## Dashboard Preview

### Business Overview

![Business Overview](Screenshots/01_Business_Overview.png)

### Model Performance and Explainability

![Model Performance](Screenshots/02_Model_Performance.png)

### Interactive Churn Predictor

![Churn Predictor](Screenshots/03_Churn_Predictor.png)

### AI Prediction Results

![Prediction Result](Screenshots/04_Prediction_Result.png)

## Project Structure

```text
customer-churn-analytics/
├── 01_Data_Preparation.ipynb
├── 02_SQL_Analysis.ipynb
├── 03_Machine_Learning.ipynb
├── app.py
├── BUSINESS_INSIGHTS.md
├── requirements.txt
├── Results/
├── Screenshots/
├── churn_analysis.png
├── confusion_matrix.png
└── feature_importance.png
```

## How to Run Locally

### 1. Install the dependencies

Python 3.14.7 was used for development.

```bash
python -m venv venv
```

Activate on Windows:

```cmd
venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### 2. Prepare the dataset

Create a Data folder and download the original Telco Customer
Churn CSV from the dataset source linked below.

### 3. Execute the notebooks

Open the notebooks in VS Code with the Python and Jupyter
extensions installed. Select the virtual environment kernel
and execute all cells in the following order:

1. 01_Data_Preparation.ipynb
2. 02_SQL_Analysis.ipynb
3. 03_Machine_Learning.ipynb

This generates the cleaned dataset, SQLite database,
trained model and analytical results locally.

### 4. Launch the application

```bash
python -m streamlit run app.py
```

## Business Recommendations

- Strengthen first-year customer onboarding.
- Explore suitable long-term subscription incentives.
- Investigate fiber-optic customer satisfaction.
- Evaluate automatic payment adoption strategies.
- Prioritize elevated-risk customers for retention outreach.

Additional recommendations are documented in
[BUSINESS_INSIGHTS.md](BUSINESS_INSIGHTS.md).

## Limitations

This is an analytical portfolio prototype. Observed associations
do not establish causation. Probabilities have not been separately
calibrated, and production use would require temporal validation,
fairness assessment and retention campaign testing.

## Dataset Source

IBM Telco Customer Churn sample dataset, accessed through Kaggle:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The original dataset and generated model files are excluded
from this repository. They can be recreated locally using
the supplied notebooks.
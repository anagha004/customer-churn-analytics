# Customer Churn — Business Insights & Recommendations

## Executive Summary

This project analyzed 7,043 telecom customer records to identify
churn patterns and develop a predictive customer retention system.

The dataset contains 1,869 churned customers, representing an
observed churn proportion of 26.54%.

## Key Business Findings

| Customer Segment | Observed Churn Rate |
|---|---:|
| First-year customers | 47.44% |
| Electronic check users | 45.29% |
| Month-to-month subscribers | 42.71% |
| Fiber-optic subscribers | 41.89% |
| Two-year contract subscribers | 2.83% |

## Recommended Retention Strategies

1. Improve onboarding and customer support during the first year.
2. Test incentives for suitable longer-term subscription plans.
3. Investigate service quality among fiber-optic customers.
4. Explore billing friction and automatic payment adoption.
5. Prioritize elevated-risk customers for personalized outreach.

## Predictive Model Performance

The selected Random Forest model achieved:

- ROC-AUC: 0.8412
- Accuracy: 75.30%
- Recall: 76.74%
- Precision: 52.37%
- F1-score: 62.26%

Optimizing the classification threshold to 29.37% increased
test recall from 51.87% to 76.74%, identifying 93 additional
churned customers at the cost of 168 additional false positives.

## Business Application

The Streamlit application allows users to input customer
characteristics, estimate churn probability, identify elevated
risk, and explore potential retention actions.

## Limitations

- Observed relationships do not establish causation.
- Retention campaign effectiveness has not been experimentally tested.
- Predicted probabilities have not been separately calibrated.
- Model performance needs validation on future customer data.
- Fairness across demographic groups requires further evaluation.
- This is a portfolio prototype, not a production deployment.
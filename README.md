# Customer churn prediction (guided project)

Which telecom customers are likely to leave? Data: IBM Telco Customer Churn (7,043 customers, 26.5% churned).

## Results
- Logistic regression and random forest tied in 5-fold cross-validation (ROC-AUC 0.846; baseline 0.500).
- Logistic regression on the held-out test set: ROC-AUC 0.842.
- Lowering the decision threshold from 0.5 to 0.3 raises the share of churners caught from 55.9% to 75.4%, at the cost of more false alarms. The thresholds are illustrative and were not tuned on separate validation data.
- Churn by contract: month-to-month 43%, one year 11%, two year 3%.

## Business suggestion
Test offers that move month-to-month customers to longer contracts. This is a correlation, not proof that contracts prevent churn.

## Run it
    pip install -r requirements.txt
    python train.py

Built with AI assistance.

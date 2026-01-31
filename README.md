# Credit Default Risk Prediction — Taiwan UCI

This repository contains an end-to-end machine learning project for predicting whether a credit card client will default on their payment next month.  
The dataset is the well-known **UCI Taiwan Credit Card dataset**.

The goal is to build a **robust scoring model** with a full ML pipeline:  
EDA → Feature Engineering → Preprocessing Pipeline → Modeling → Evaluation → Interpretation.

---

## Project Overview

**Problem type:** Binary Classification  
**Business context:**  
Banks need to estimate the probability that a client will **fail to pay their bill next month**.  
Good scoring models help reduce financial losses and optimize credit decisions.

**Target:**  
`default.payment.next.month` — whether the client defaulted (1 = default, 0 = no default)

**Dataset size:** 30,000 rows × ~25 columns

---

## Dataset Description

The dataset includes customer demographic information and a 6-month history of credit behavior:

| Feature | Meaning |
|---------|---------|
| ID | Client identifier |
| LIMIT_BAL | Credit limit (NT dollars) |
| SEX | Gender (1 = male, 2 = female) |
| EDUCATION | Education level |
| MARRIAGE | Marital status |
| AGE | Client’s age |
| PAY_0 … PAY_6 | Monthly repayment status |
| BILL_AMT1 … BILL_AMT6 | Monthly bill amounts |
| PAY_AMT1 … PAY_AMT6 | Monthly payment amounts |
| default.payment.next.month | Default indicator (target) |

---

## Exploratory Data Analysis (EDA)

We examined:

- Target class imbalance (~22% defaults)  
- Credit limit distributions by default class  
- Age distributions vs default  
- Repayment status counts  
- Correlation structure of numeric features  

Key insights:

- Payment delay history is strongly correlated with default risk  
- Clients with lower credit limits tend to default more often  
- Age is not a strong differentiator on its own

---

## Feature Engineering

We created **behavioral features** from raw monthly data:

| Engineered Feature | Description |
|-------------------|-------------|
| avg_delay | Average repayment delay over 6 months |
| max_delay | Maximum repayment delay |
| num_delays | Count of months with delays |
| avg_bill | Average monthly debt |
| bill_trend | Change in debt over 6 months |
| avg_payment | Average monthly payment |
| total_payment | Total payment over 6 months |
| payment_ratio | Payment coverage relative to debt |

These features help capture **risk behavior** more robustly than raw monthly columns.

---

## Machine Learning Pipeline

We built a **production-ready ML pipeline** using Scikit-Learn:

- Train/Test split with stratification  
- ColumnTransformer with:
  - `StandardScaler` for numeric features  
  - `OneHotEncoder` for categorical features  
- Baseline model: Logistic Regression (interpretable)
- Stronger model: Gradient Boosting (non-linear)

---

## Evaluation Metrics

We evaluated models using:

- **ROC-AUC** — main ranking metric (important for imbalanced classification)
- **Accuracy, Precision, Recall, F1**
- **Confusion matrices**
- **ROC curves**
- **Threshold tuning (Youden’s J)**

| Model | ROC-AUC (CV) | ROC-AUC (Test) |
|-------|--------------|----------------|
| Logistic Regression | ~0.758 | ~0.745 |
| Gradient Boosting | ~0.776 | ~0.769 |

Tuning the decision threshold (Youden’s method) improved recall (catching more defaults), which is crucial for real-world credit risk systems.

---

## Feature Importance

For the Gradient Boosting model, top predictive features include:

- Behavioral delay features (e.g., `avg_delay`, `num_delays`)
- Debt trends (e.g., `avg_bill`, `bill_trend`)
- Payment ratio

These align with real banking intuition:  
clients who frequently delay payments or have rising debt are more likely to default.

Egor Volokitin.

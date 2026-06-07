# E-Commerce Customer Churn Prediction

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Predictive%20Modeling-orange)]()
[![Data Science](https://img.shields.io/badge/Data%20Science-Analysis-green)]()

## 📌 Project Overview
This repository contains an end-to-end Machine Learning project focused on predicting **Customer Churn** for an e-commerce platform. Customer churn occurs when a customer stops doing business with a company[cite: 7]. Identifying at-risk customers allows businesses to implement targeted retention strategies, optimize marketing spend, and improve customer satisfaction scores[cite: 7].

The project performs Exploratory Data Analysis (EDA), addresses severe class imbalances, handles missing values, and builds multiple optimized classification pipelines to accurately flag churning users[cite: 7].

---

## 📊 Dataset Profile & Attributes
The model is trained on an E-Commerce Dataset containing **5,630 customer records** with 20 distinct features[cite: 7]:

| Variable | Description |
| :--- | :--- |
| `CustomerID` | Unique customer identifier[cite: 7] |
| `Churn` | **Target Variable** (1 = Churned, 0 = Retained)[cite: 7] |
| `Tenure` | Tenure of the customer in the organization[cite: 7] |
| `PreferredLoginDevice` | Customer's preferred login device (e.g., Mobile, Phone, Computer)[cite: 7] |
| `CityTier` | City tier classification (1, 2, or 3)[cite: 7] |
| `WarehouseToHome` | Distance between the warehouse and the customer's home[cite: 7] |
| `PreferredPaymentMode` | Preferred payment method of the customer[cite: 7] |
| `Gender` | Gender of the customer[cite: 7] |
| `HourSpendOnApp` | Number of hours spent on the mobile app or website[cite: 7] |
| `NumberOfDeviceRegistered` | Total number of devices registered to the account[cite: 7] |
| `PreferedOrderCat` | Preferred order category in the last month[cite: 7] |
| `SatisfactionScore` | Customer satisfaction score on service (1-5)[cite: 7] |
| `MaritalStatus` | Marital status of the customer[cite: 7] |
| `NumberOfAddress` | Total number of addresses added to the profile[cite: 7] |
| `Complain` | Any complaint raised in the last month (1 = Yes, 0 = No)[cite: 7] |
| `OrderAmountHikeFromlastYear` | Percentage increase in orders from last year[cite: 7] |
| `CouponUsed` | Total number of coupons used in the last month[cite: 7] |
| `OrderCount` | Total number of orders placed in the last month[cite: 7] |
| `DaySinceLastOrder` | Days elapsed since the last order was placed[cite: 7] |
| `CashbackAmount` | Average cashback earned in the last month[cite: 7] |

### Key EDA Insight: Class Imbalance
An analysis of the target feature reveals a significant class imbalance[cite: 7]:
* **Retained (Class 0):** 4,682 customers (~83.2%)[cite: 7]
* **Churned (Class 1):** 948 customers (~16.8%)[cite: 7]

<img width="280" height="273" alt="Screenshot 2026-06-06 at 16 40 37" src="https://github.com/user-attachments/assets/856a5545-800b-42f3-b780-4f48de030297" />

<img width="842" height="312" alt="Screenshot 2026-06-06 at 16 38 10" src="https://github.com/user-attachments/assets/d59ed619-81af-465f-a3b9-64f96e1de039" />

<img width="834" height="316" alt="Screenshot 2026-06-06 at 16 37 56" src="https://github.com/user-attachments/assets/95467354-018e-439a-9958-e61977084313" />

<img width="1174" height="501" alt="Screenshot 2026-06-06 at 22 47 51" src="https://github.com/user-attachments/assets/f0a3bcf8-81fe-4be4-a405-53d71925cc4e" />





---

## 🛠️ Tech Stack & Dependencies
The data pipeline is fully implemented using the following core library ecosystem[cite: 7]:

* **Data Manipulation:** `pandas`, `numpy`[cite: 7]
* **Data Visualization:** `matplotlib`, `seaborn`[cite: 7]
* **Machine Learning Ecosystem (`scikit-learn`):**
  * Preprocessing: `StandardScaler`[cite: 7]
  * Model Selection: `train_test_split`, `Pipeline`[cite: 7]
  * Classifiers: `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `SVC`[cite: 7]
  * Advanced Boosting: `xgboost (XGBClassifier)`[cite: 7]
  * Metrics Evaluation: `confusion_matrix`, `classification_report`, `accuracy_score`[cite: 7]

---

## ⚙️ Model Pipeline Architecture & Evaluation
The workflow follows standard production-grade machine learning patterns:

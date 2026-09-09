Telecom Customer Churn Prediction

📌 Project Overview

Customer churn is a major challenge for telecom companies because losing existing customers can directly affect revenue and longterm business growth.

This project develops a machine learningbased telecom customer churn prediction system to identify highvalue customers who are likely to churn based on their historical usage, recharge, revenue, calling, and datarelated behavior.

The project uses a large telecom dataset containing 99,999 customers and 226 features. The workflow includes data cleaning, churn definition, feature engineering, highvalue customer identification, missingvalue treatment, feature scaling, model training, evaluation, and featureimportance analysis.



🎯 Problem Statement

The objective is to predict whether a highvalue telecom customer is likely to churn.

The project focuses on:

 Identifying highvalue customers
 Defining customer churn using customer activity
 Preparing highdimensional telecom data for machine learning
 Training classification models
 Handling class imbalance
 Evaluating model performance
 Identifying important factors associated with churn



📊 Dataset

Dataset: Telecom Churn Data Set for the South Asian Market

The dataset contains telecom customer information such as:

 Customer usage
 Recharge amounts
 Recharge frequency
 Average revenue per user (ARPU)
 Incoming and outgoing call minutes
 Local and roaming usage
 2G and 3G data usage
 Customer tenure
 Other telecom servicerelated attributes

The original dataset contains:

 99,999 rows
 226 columns

The dataset includes monthly information for different periods, including months 6, 7, 8, and 9.

 Dataset Source

The dataset is publicly available on Kaggle:

Telecom Churn Data Set for the South Asian Market



 🔍 Churn Definition

A customer is considered to have churned when both their outgoing and incoming usage during month 9 are zero:

text
total_og_mou_9 == 0
AND
total_ic_mou_9 == 0


These customers are assigned:

text
churn = 1


All other customers are assigned:

text
churn = 0


The resulting target distribution in the original dataset was:
```
| Churn Status | Customers |
|  | : |
| NonChurn    |    89,110 |
| Churn        |    10,889 |
```
After defining the target, month9 features are removed so that the model uses earlier customer behavior to predict churn rather than using the information that directly defines the target.



 ⭐ HighValue Customer Identification

The project focuses on customers who generate relatively high revenue for the telecom company.

A new feature was created:

python
avg_rech_amt_6_7 =(total_rech_amt_6 + total_rech_amt_7) / 2


Customers at or above the 70th percentile of this average recharge amount were selected as highvalue customers.

This reduced the dataset to approximately:

30,011 customers and 164 columns.



 🧹 Data Preprocessing

The following preprocessing steps were performed:

1. Loaded the telecom dataset.
2. Removed the mobile_number identifier.
3. Removed monthly date columns.
4. Created the churn target.
5. Removed month9 features after defining the target.
6. Created the average recharge feature.
7. Selected highvalue customers using the 70th percentile.
8. Kept numeric features for modeling.
9. Removed completely null columns.
10. Split the data into training and testing sets.
11. Applied median imputation to remaining missing values.
12. Applied standard scaling.

The traintest split used:

text
Training data: 80%
Testing data: 20%
random_state: 42


Median imputation was performed using SimpleImputer, followed by StandardScaler for feature scaling.



 🤖 Machine Learning Models

Two classification algorithms were explored.

 1. Logistic Regression

Logistic Regression was trained using class balancing:

python
LogisticRegression(
    max_iter=1000,
    class_weight=balanced
)


The model achieved approximately:

 Accuracy: 85%
 Churn Recall: 82%
 Churn F1score: 0.51

The relatively strong recall for the churn class is useful because identifying potential churners is an important objective of the project.

 2. Random Forest

A Random Forest classifier was trained with:

python
RandomForestClassifier(
    n_estimators=200,
    class_weight=balanced,
    random_state=42
)


The model was evaluated using both the default probability threshold and a custom threshold.



 🎚️ Custom Prediction Threshold

Instead of using the default classification threshold of 0.50, the Random Forest model was also evaluated using a 0.30 probability threshold.

python
y_prob = rf.predict_proba(X_test)[:, 1]

y_pred_custom = np.where(
    y_prob > 0.30,
    1,
    0
)


The lower threshold makes the model more sensitive to potential churners, which can be useful when the business cost of missing a potential churn customer is high.



 📈 Model Performance

The Random Forest model achieved:

 ROCAUC

0.9279

This indicates strong ability to distinguish between customers predicted to churn and customers predicted not to churn.

 Confusion Matrix

Using the 0.30 probability threshold:

text
```
[[5257  173]
 [ 215  358]]
```


This corresponds to:
```
|                      | Predicted NonChurn | Predicted Churn |
|  | : | : |
| Actual NonChurn |               5,257 |             173 |
| Actual Churn     |                 215 |             358 |
```

The model successfully identified a substantial portion of the churn cases while keeping false positives relatively limited.



 🔑 Top Feature Importances

The Random Forest model identified the following features as the most important:
```
| Rank | Feature              | Importance |
| : |  | : |
|    1 | total_og_mou_8     |     0.0621 |
|    2 | total_ic_mou_8     |     0.0592 |
|    3 | arpu_8             |     0.0431 |
|    4 | last_day_rch_amt_8 |     0.0405 |
|    5 | total_rech_amt_8   |     0.0403 |
|    6 | loc_ic_mou_8       |     0.0357 |
|    7 | loc_ic_t2m_mou_8   |     0.0345 |
|    8 | roam_og_mou_8      |     0.0345 |
|    9 | roam_ic_mou_8      |     0.0298 |
|   10 | loc_og_t2m_mou_8   |     0.0239 |
```

These features primarily represent customer calling activity, revenue, recharge behavior, and roaming usage during the later observation period.



 💼 Business Insights

The project demonstrates how telecom companies can use historical customer behavior to identify customers who may be at risk of leaving.

Potential business applications include:

 Identifying highvalue customers at risk of churn
 Prioritizing customers for retention campaigns
 Offering targeted recharge or service incentives
 Monitoring changes in customer usage behavior
 Supporting datadriven customer retention strategies

A churn prediction model can help a telecom company focus retention efforts on customers who are more likely to leave instead of applying the same strategy to every customer.



 🗂️ Project Structure
```
   text
TelecomChurnPrediction/
│
├── churn_analysis.ipynb
├── telecom_churn_data.csv
├── Data Dictionary.xlsx
│
├── churn_model.pkl
├── imputer.pkl
├── scaler.pkl
├── features.pkl
│
└── README.md
```

 Model Files
```
| File              | Purpose                           |
|  |  |
| churn_model.pkl | Saved trained Random Forest model |
| imputer.pkl     | Saved medianvalue imputer        |
| scaler.pkl      | Saved feature scaler              |
| features.pkl    | Saved list of model features      |
```
These artifacts allow the preprocessing and trained model to be reused for future predictions.



 🛠️ Technologies Used

 Python
 Pandas
 NumPy
 Matplotlib
 Seaborn
 Scikitlearn
 Joblib
 Jupyter Notebook



 🔄 Machine Learning Workflow
```
text
Raw Telecom Data
       ↓
Data Cleaning
       ↓
Define Churn
       ↓
Remove Month9 Features
       ↓
Feature Engineering
       ↓
Identify HighValue Customers
       ↓
Select Numeric Features
       ↓
TrainTest Split
       ↓
Missing Value Imputation
       ↓
Feature Scaling
       ↓
Model Training
       ↓
Logistic Regression
       ↓
Random Forest
       ↓
Threshold Optimization
       ↓
Model Evaluation
       ↓
Feature Importance Analysis
```



⚠️ Limitations

 The project uses a publicly available historical dataset.
 The churn label is derived from customer activity rather than an explicitly recorded churn event.
 The model is designed for this particular dataset and preprocessing pipeline.
 A 0.30 probability threshold was selected for evaluation, but the optimal threshold can vary depending on the business cost of false positives and false negatives.
 Further validation on newer or realworld telecom data would be required before production deployment.



🚀 Future Improvements

Possible improvements include:

 Hyperparameter tuning for Random Forest
 Testing XGBoost or other advanced ensemble models
 Crossvalidation
 More systematic threshold optimization
 Feature selection and dimensionality reduction
 Explainable AI using SHAP
 Deployment as a web application or API
 Monitoring model performance on new customer data


📚 Dataset Source

The project uses the publicly available Telecom Churn Data Set for the South Asian Market from Kaggle.



 👩‍💻 Project Type
```
Machine Learning | Classification | Customer Churn Prediction | Telecom Analytics
```
This project demonstrates an endtoend machine learning workflow, from raw telecom data preprocessing to model training, evaluation, interpretation, and saving reusable model artifacts.

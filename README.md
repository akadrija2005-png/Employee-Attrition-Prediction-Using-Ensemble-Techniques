# 👥 Employee Attrition Prediction Using Ensemble Techniques

**By:** Adrija Kundu, B.Tech CSE, 5th Semester  


**Group project component:** the Random Forest notebook, by team **DS Enthusiasts**

(👥 Team :
🧑‍💻 Arghyadeep Datta
🧑‍💻 Adrija Kundu
🧑‍💻 Rahul Chatterjee
🧑‍💻 Soumen Modak)

---

## Problem Description
Employee turnover is costly: the organisation spends on recruitment and onboarding, and loses experience and knowledge. This project predicts whether an employee is likely to leave, so that HR can move from **reacting** to resignations to **preventing** them.

It is a **supervised binary classification** problem:

| Class | Attrition | Meaning |
|---|---|---|
| 1 (positive) | Yes | Employee left |
| 0 (negative) | No | Employee stayed |

## Objectives
- Explore the data and find the factors linked with attrition
- Build and compare tree-based ensemble models
- Handle class imbalance and tune the models
- Explain the predictions and suggest retention actions

---

## 📁 Repository Structure
```
Employee-Attrition-Prediction/
│
├── Employee_Attrition_AdaBoost.ipynb            # AdaBoost
├── GradientBoosting_Employee_Attrition.ipynb    # Gradient Boosting
├── DS__ENTHUSIASTS(RandomForest).ipynb                        # Random Forest (group project)
├── XGBoost_Employee_Attrition.ipynb             # XGBoost
│
├── HR_Employee_Attrition.csv                    # Dataset
└── README.md                                    # Project documentation
```

---

## 📊 Dataset
- **Size:** 1,470 employees, 35 columns (26 numeric, 9 text)
- **Quality:** no missing values, no duplicate rows
- **Target:** `Attrition`, with 1,233 stayed (83.9%) and 237 left (16.1%), so the classes are **imbalanced**

| Group | Columns |
|---|---|
| Demographics | Age, Gender, MaritalStatus, Education, EducationField, DistanceFromHome |
| Job and tenure | Department, JobRole, JobLevel, JobInvolvement, OverTime, BusinessTravel, TotalWorkingYears, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager, NumCompaniesWorked, TrainingTimesLastYear |
| Satisfaction | EnvironmentSatisfaction, JobSatisfaction, RelationshipSatisfaction, WorkLifeBalance |
| Pay and performance | MonthlyIncome, DailyRate, HourlyRate, MonthlyRate, PercentSalaryHike, PerformanceRating, StockOptionLevel |
| No predictive value | EmployeeCount, EmployeeNumber, StandardHours, Over18 |

---

## 🔄 Project Workflow
```
Problem Understanding
        ↓
Data Loading and Quality Checks
        ↓
Exploratory Data Analysis
        ↓
Preprocessing and Feature Engineering
        ↓
Stratified Train-Test Split
        ↓
Class Imbalance Handling (SMOTE / SMOTENC, training data only)
        ↓
Model Building and Hyperparameter Tuning
        ↓
Evaluation and Comparison
        ↓
Explainability and HR Recommendations
```

1. **Data checks:** shape, data types, missing values, duplicates and constant columns
2. **EDA:** univariate, bivariate, multivariate, correlation and tenure analysis
3. **Preprocessing:** removing uninformative columns, encoding the target and categorical columns
4. **Splitting:** stratified, so both sets keep a similar attrition rate
5. **Balancing:** synthetic "left" records are added to training data only
6. **Modelling:** baseline models followed by tuning
7. **Evaluation:** Accuracy, Precision, Recall, F1-score, ROC-AUC and confusion matrix
8. **Explainability:** feature importance and, where used, SHAP

The exact steps differ a little between notebooks.

---

## Algorithms Used
| Algorithm | How it works |
|---|---|
| **Random Forest** | Builds many independent trees on random samples and combines their votes |
| **AdaBoost** | Adds weak learners one by one, giving more weight to earlier mistakes |
| **Gradient Boosting** | Adds trees one by one, each fitting the errors left by the previous ones |
| **XGBoost** | An optimised form of gradient boosting with built-in regularisation |

---

## 🏆 Results
Test-set scores for the "Left" class.

**AdaBoost**  
Accuracy 0.875 | Precision 0.68 | Recall 0.42 | F1 0.52 | ROC-AUC 0.844

**Gradient Boosting** (tuned, threshold 0.29)  
Accuracy 0.853 | Precision 0.55 | Recall 0.49 | F1 0.52 | ROC-AUC 0.820

**Random Forest** (group project, tuned)  
Accuracy 0.821 | Precision 0.43 | Recall 0.37 | F1 0.40 | ROC-AUC 0.768

**XGBoost** (threshold 0.29)  
Accuracy 0.842 | Precision 0.51 | Recall 0.53 | F1 0.52 | ROC-AUC 0.787

---

## 💡 Key Findings
- **Overtime:** 30.5% of overtime workers left, against 10.4% of others
- **Early tenure:** 29.8% of those with 0 to 2 years at the company left
- **Job role:** Sales Representatives have the highest attrition (39.8%)
- **Pay:** leavers have a median monthly income of 3,202, against 5,204 for stayers
- **Stock options:** 24.4% attrition with none, under 10% at levels 1 and 2
- **Combined risk:** 49.6% of single employees working overtime left

These are associations in this dataset, not proof of cause.

## Recommendations
1. Monitor and limit overtime
2. Review entry-level pay
3. Consider stock options for employees who have none
4. Strengthen onboarding and mentoring in the first two years
5. Give extra support to Sales Representatives and Laboratory Technicians
6. Use risk scores to start supportive conversations, never to penalise anyone

---

## 🛠️ Tech Stack
- **Language:** Python
- **Data:** pandas, NumPy
- **Visualisation:** Matplotlib, Seaborn, Plotly
- **Modelling:** scikit-learn, XGBoost, imbalanced-learn
- **Explainability and statistics:** SHAP, SciPy
- **Environment:** Jupyter Notebook / Google Colab

## ▶️ How to Run
```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn imbalanced-learn xgboost shap plotly jupyter
jupyter notebook
```
1. Keep the CSV in the same folder as the notebooks
2. Open a notebook and choose **Run All**
3. In Google Colab, upload the CSV first

The Grid Search cell in the Gradient Boosting notebook runs 3,645 fits and took about 20 minutes on 2 CPU cores.

---

## Limitations and Future Work
- The dataset is small (237 leavers), so scores can change with a different split
- Features such as age, gender and marital status need a fairness review before real use
- Compare all four models with the same split and preprocessing
- Calibrate probabilities and choose thresholds based on the cost of a missed leaver

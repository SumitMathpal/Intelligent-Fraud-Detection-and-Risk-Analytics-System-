
# Intelligent Fraud Detection & Risk Analytics System

An end-to-end machine learning project for detecting fraudulent credit card transactions using Python and Scikit-learn. The system focuses on handling imbalanced transaction data, comparing classification approaches, and analysing the trade-off between detecting fraud and generating false alerts.

## Project Overview

Credit card fraud detection is a challenging classification problem because fraudulent transactions represent a very small proportion of total transactions.

This project explores machine learning techniques to identify potentially fraudulent transactions while evaluating model performance using metrics suitable for imbalanced datasets.

### Objectives

- Analyse and understand transaction data.
- Perform data cleaning and feature engineering.
- Handle class imbalance using class weighting and SMOTE.
- Train and compare machine learning models.
- Evaluate models using Precision, Recall, F1-score, PR-AUC and ROC-AUC.
- Explore classification threshold tuning.
- Save the trained model for reuse and prediction.

## Dataset

**Dataset:** Credit Card Fraud Detection  
**Source:** [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains anonymised credit card transactions.

| Property | Value |
|---|---:|
| Original transactions | 284,807 |
| Transactions after duplicate removal | 283,726 |
| Features | 31 |
| Target column | Class |
| Legitimate transactions | 283,253 |
| Fraudulent transactions | 473 |

### Dataset Features

- `Time`: Seconds elapsed between each transaction and the first transaction.
- `Amount`: Transaction amount.
- `V1` to `V28`: Anonymised features obtained through PCA transformation.
- `Class`: Target variable (0 = Legitimate, 1 = Fraud).

**Note:** The dataset is highly imbalanced, with fraudulent transactions representing approximately 0.17% of the cleaned data.

## Project Structure

```text
Intelligent-Fraud-Detection/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   └── 03_Model_Saving.ipynb
│
├── models/
│   └── fraud_detection_model.pkl
│
├── reports/
│   └── figures/
│       ├── confusion_matrix.png
│       ├── precision_recall_curve.png
│       └── roc_curve.png
│
├── src/
├── requirements.txt
└── README.md
```

## Methodology

### 1. Exploratory Data Analysis (EDA)

- Analysed dataset structure and feature distributions.
- Checked missing values and duplicate records.
- Removed 1,081 duplicate records.
- Examined fraud and legitimate transaction distributions.
- Analysed transaction amounts and time-related patterns.
- Studied feature distributions and correlations.

### 2. Data Preprocessing

- Separated independent features and target variable.
- Applied an 80:20 train-test split.
- Used stratified sampling to preserve class distribution.
- Applied StandardScaler to `Time` and `Amount`.
- Used a Scikit-learn Pipeline to keep preprocessing and model training together.

### 3. Model Experiments

The following approaches were evaluated:

1. Logistic Regression (Baseline)
2. Class-Weighted Logistic Regression
3. SMOTE + Logistic Regression

SMOTE was applied within the training pipeline to avoid introducing synthetic samples into the test set.

### 4. Threshold Tuning

Different classification thresholds were evaluated to understand their impact on Precision, Recall and F1-score.

A lower threshold generally identifies more fraudulent transactions but can also generate more false alerts.

## Model Evaluation

The models were evaluated using:

- **Precision:** How many transactions predicted as fraud were actually fraudulent.
- **Recall:** How many actual fraudulent transactions were detected.
- **F1-score:** Harmonic mean of Precision and Recall.
- **PR-AUC:** Measures performance across precision-recall thresholds.
- **ROC-AUC:** Measures the model's ability to distinguish between the two classes.
- **Confusion Matrix:** Shows correct and incorrect predictions.

### Model Comparison

| Model | Threshold | Precision | Recall | F1-score | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.5 | 0.85 | 0.59 | 0.70 | 0.6924 |
| Balanced Logistic Regression | 0.9 | 0.23 | 0.83 | 0.36 | 0.6702 |
| SMOTE + Logistic Regression | 0.9 | 0.20 | 0.82 | 0.32 | 0.6763 |

The baseline Logistic Regression model achieved the highest Precision and F1-score among the evaluated configurations. The class-weighted model provided higher fraud Recall at the selected threshold, with more false-positive predictions.

### Selected Model

The baseline Logistic Regression model was selected as the primary model based on its test-set performance.

- Precision: 0.85
- Recall: 0.59
- F1-score: 0.70
- PR-AUC: 0.6924
- ROC-AUC: 0.9581

The final model was saved using Joblib for reuse.

## Performance Visualizations

### Confusion Matrix

![Confusion Matrix](reports/figures/confusion_matrix.png)

### Precision-Recall Curve

![Precision-Recall Curve](reports/figures/precision_recall_curve.png)

### ROC Curve

![ROC Curve](reports/figures/roc_curve.png)

## Model Prediction

The trained model supports single and batch transaction predictions through reusable prediction functions.

The prediction output includes:

- Transaction status: FRAUD or LEGITIMATE.
- Fraud probability: Estimated probability of a transaction being fraudulent.

**Important limitation:** The `V1`–`V28` features are anonymised PCA-transformed values. Real-world transaction details cannot be directly entered into this model without the compatible upstream transformation process. Sample predictions are therefore intended for pipeline testing, not real-world financial decisions.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Joblib
- Jupyter Notebook

## Current Status

**Machine Learning Pipeline:** Completed

- [x] Dataset exploration and cleaning
- [x] Exploratory Data Analysis
- [x] Data preprocessing
- [x] Model training and comparison
- [x] Class imbalance experiments
- [x] Threshold tuning
- [x] Model evaluation
- [x] Model saving and loading
- [x] Single transaction prediction
- [x] Batch transaction prediction
- [x] Performance visualizations
- [ ] sql Database
- [ ] FastAPI backend integration
- [ ] Next.js dashboard
- [ ] End-to-end application deployment

## Future Improvements

- Build a FastAPI backend for model inference.
- Develop an interactive Next.js dashboard.
- Add CSV upload and batch prediction interface.
- Store prediction history and analytics.
- Explore advanced models such as Random Forest and XGBoost.
- Evaluate the system using additional fraud detection datasets.

## Disclaimer

This project is developed for educational and machine learning experimentation purposes. It is not a production-ready financial fraud detection system.

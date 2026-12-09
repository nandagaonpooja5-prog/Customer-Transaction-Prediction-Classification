
# Customer Transaction Prediction

## Project Overview
Developed a machine learning classification model to predict whether a customer will perform a transaction in the future using 200 anonymized numerical features. The project focuses on handling class imbalance, comparing classification algorithms, and evaluating model performance to identify potential transacting customers.

## Project Objective
To build and evaluate machine learning models that identify customers likely to perform future transactions. The objective is to support banks in improving customer targeting, optimizing marketing campaigns, and making data-driven business decisions.

## Dataset Description
- **Total Records:** 200,000
- **Total Columns:** 202
- **Predictor Features:** 200 anonymized numerical features (`var_0` to `var_199`)
- **Target Variable:** `target` (0 = No Transaction, 1 = Transaction)
- **Class Distribution:** Approximately 90% negative and 10% positive.
- **Missing Values:** None

## Technologies & Libraries
- **Programming Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Imbalanced Data Handling:** Imbalanced-learn (SMOTE)
- **Visualization:** Matplotlib

## Project Workflow

1. **Data Understanding:** Examined dataset structure, dimensions, data types, and statistical summaries.
2. **Data Preprocessing:** Checked missing values, separated independent and target variables, and performed stratified train-test splitting.
3. **Class Imbalance Handling:** Applied SMOTE to balance the training dataset while keeping the test data unchanged.
4. **Model Building:** Implemented and compared Logistic Regression and Random Forest classifiers.
5. **Threshold Optimization:** Evaluated different classification thresholds to improve minority-class recall and F1-score.
6. **Model Evaluation:** Compared models using Precision, Recall, F1-score, ROC-AUC, and confusion matrices.

## Model Performance

| Evaluation Metric | Logistic Regression | Optimized Random Forest |
|---|---:|---:|
| Precision | 68.2% | 15.9% |
| Recall | 25.9% | 52.6% |
| F1-Score | 0.375 | 0.244 |
| ROC-AUC | 0.860 | 0.651 |

## Key Findings

- Logistic Regression achieved the highest ROC-AUC of 0.860 and an F1-score of 0.375, demonstrating better overall classification performance.
- Optimized Random Forest achieved 52.6% recall, identifying more potential transacting customers.
- Threshold optimization improved Random Forest recall from 40.8% to 52.6% and F1-score from 0.238 to 0.244.
- Logistic Regression provided higher precision (68.2%), while Random Forest prioritized identifying more positive cases.

## Business Insights

- **Logistic Regression:** Suitable for targeted marketing campaigns where prediction reliability and reducing unnecessary promotional costs are priorities.
- **Random Forest:** Useful for campaigns focused on reaching more potential transacting customers, although its lower precision may increase marketing costs.
- **Business Decision:** Model selection depends on whether the bank prioritizes cost-efficient customer targeting or maximizing customer reach.

## Challenges Faced

- **Anonymized Features:** Understanding domain-specific relationships was challenging because all 200 predictor variables lacked meaningful descriptions.
- **Class Imbalance:** The minority class represented only approximately 10% of the dataset.
- **Model Performance:** Balancing precision and recall required experimenting with SMOTE and classification threshold optimization.

## Conclusion

The project demonstrates the application of machine learning techniques to customer transaction prediction using highly imbalanced data. Logistic Regression achieved better overall performance, while optimized Random Forest provided higher minority-class recall. The findings highlight the importance of selecting classification models based on business objectives rather than accuracy alone.

**Note:** Further hyperparameter tuning, probability calibration, and business cost analysis would be required before deploying either model in a real banking environment.

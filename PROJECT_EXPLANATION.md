# Loan Approval Prediction

## 1. Project Name

**Loan Approval Prediction System**

An end-to-end machine learning application that predicts whether a loan application should be approved or rejected based on applicant information.

---

## 2. Problem Statement

Financial institutions receive a large number of loan applications and must evaluate applicant creditworthiness consistently. Manual review can be slow and may vary between reviewers.

The objective of this project is to build a binary classification system that predicts:

- **Approved** — the loan application is likely to be approved
- **Rejected** — the loan application is likely to be rejected

The trained model is deployed through a Streamlit web application for real-time predictions.

---

## 3. Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Web Interface | Streamlit |
| Model Persistence | Joblib |
| Visualization | Matplotlib |
| Development Tools | Jupyter Notebook, VS Code |
| Models Tested | SVM, KNN, Naive Bayes, Decision Tree |

---

## 4. Architecture / Workflow

```text
Loan Dataset
     │
     ▼
Data Preprocessing
     │
     ├── Missing numerical values → Median imputation
     ├── Missing categorical values → Most-frequent imputation
     ├── Numerical values → Standard scaling
     └── Categorical values → One-hot encoding
     │
     ▼
Model Training
     │
     ├── Support Vector Machine
     ├── K-Nearest Neighbors
     ├── Naive Bayes
     └── Decision Tree
     │
     ▼
Best Model Selection
     │
     ▼
Save Preprocessing + Model Pipeline
     │
     ▼
Streamlit Web Application
     │
     ▼
Approved / Rejected Prediction
```

![Loan Approval Prediction Architecture](architecture_workflow.png)

### Workflow Steps

1. Load the loan approval dataset.
2. Separate numerical and categorical features.
3. Apply median imputation to missing numerical values.
4. Apply most-frequent imputation to missing categorical values.
5. Scale numerical features and encode categorical features.
6. Train and compare SVM, KNN, Naive Bayes, and Decision Tree models.
7. Select the best model using accuracy, precision, recall, F1 score, and cross-validation F1.
8. Save the complete preprocessing and model pipeline as `models/best_model.pkl`.
9. Accept applicant information through the Streamlit interface.
10. Return the prediction and prediction probabilities.

---

## 5. Key Features

- User-friendly Streamlit loan application form
- Support for numerical and categorical applicant details
- Automatic preprocessing using a saved Scikit-learn pipeline
- Comparison of four machine learning algorithms
- Approved/rejected prediction output
- Prediction probabilities for both classes
- Expandable customer details table
- Organized folders for data, notebooks, source code, models, and reports

---

## 6. Your Contribution

- Designed and organized the project folder structure
- Prepared preprocessing for numerical and categorical features
- Trained and compared multiple machine learning algorithms
- Selected and serialized the final model pipeline
- Built the interactive Streamlit application
- Created model evaluation reports and project documentation

---

## 7. Challenges Faced

| Challenge | Solution |
|---|---|
| Mixed numerical and categorical data | Used separate preprocessing pipelines inside a `ColumnTransformer` |
| Missing values | Used median imputation for numerical columns and most-frequent imputation for categorical columns |
| Consistent training and prediction | Saved preprocessing and model together in one sklearn pipeline |
| Model selection | Compared four algorithms using multiple evaluation metrics |
| Unknown categories | Configured One-Hot Encoding with `handle_unknown="ignore"` |
| Deployment packaging | Serialized the complete pipeline as `best_model.pkl` |

---

## 8. Outcomes / Result

The dataset contains **3,192 records** and **14 columns**, with a balanced target containing 1,596 approved and 1,596 rejected applications.

| Model | CV F1 | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| SVM | 0.9894 | 0.989045 | 1.000000 | 0.978056 | 0.988906 |
| KNN | 0.9861 | 0.974961 | 1.000000 | 0.949843 | 0.974277 |
| Naive Bayes | 0.9845 | 0.973396 | 1.000000 | 0.946708 | 0.972625 |
| Decision Tree | 0.9845 | 0.973396 | 1.000000 | 0.946708 | 0.972625 |

The final SVM pipeline achieved:

- **Accuracy:** 98.9045%
- **Precision:** 100%
- **Recall:** 97.8056%
- **F1 score:** 98.8906%

The application successfully converts the trained model into an accessible real-time loan prediction interface.

---

## 9. Future Enhancements

- Add model explainability using feature importance or SHAP
- Add model monitoring and automated retraining
- Add authentication and role-based access
- Store prediction history in a database
- Improve results with confidence explanations
- Deploy using Docker and a cloud platform
- Evaluate fairness and bias across demographic groups
- Add automated tests for preprocessing and prediction
- Add automated hyperparameter tuning

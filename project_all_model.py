import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score
import os
import pickle

# Load the data
file_path = 'loan_data.csv'
data = pd.read_csv(file_path)

# Show basic information about the dataset
print(data.info())

# Show some statistics for numeric columns
print(data.describe())

# Check for missing values
print(data.isnull().sum())


# Visualize the distribution of numeric features
num_features = ["person_age", "person_income", "loan_amnt", "loan_int_rate", "loan_percent_income",
                "cb_person_cred_hist_length", "credit_score"]

data[num_features].hist(figsize=(10, 8), bins=20)
plt.show()

# Visualize the distribution of target variable
sns.countplot(x='loan_status', data=data)
plt.title("Loan Status Distribution")
plt.show()

# Correlation heatmap for numeric features
correlation_matrix = data[num_features].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap of Numeric Features", fontsize=16)
plt.show()

# Check the distribution of categorical features
cat_features = ["person_gender", "person_home_ownership", "loan_intent", "person_education", "previous_loan_defaults_on_file"]
for feature in cat_features:
    sns.countplot(x=feature, data=data)
    plt.title(f"Distribution of {feature}")
    plt.xticks(rotation=45)
    plt.show()

# Điều tra mối quan hệ giữa các đặc trưng phân loại và biến mục tiêu
for feature in cat_features:
    plt.figure(figsize=(6, 4))
    sns.countplot(x=feature, hue='loan_status', data=data)
    plt.title(f"{feature} vs Loan Status")
    plt.xticks(rotation=45)
    plt.show()

# Separate target variable and features
target = "loan_status"
x = data.drop(target, axis=1)
y = data[target]

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Define numerical and categorical features
num_features = ["person_age", "person_income", "loan_amnt", "loan_int_rate", "loan_percent_income",
                "cb_person_cred_hist_length", "credit_score"]
cat_features_nom = ["person_gender", "person_home_ownership", "loan_intent", "previous_loan_defaults_on_file"]
cat_features_ord = ["person_education"]

# Preprocessing pipelines
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

ord_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(categories=[
        ["High School", "Associate", "Bachelor", "Master", "Doctorate"]
    ], handle_unknown='use_encoded_value', unknown_value=-1))
])

nom_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(sparse_output=False, handle_unknown="ignore"))
])

# Preprocessing column transformer
preprocessor = ColumnTransformer(transformers=[
    ("num_features", num_transformer, num_features),
    ("nom_features", nom_transformer, cat_features_nom),
    ("ord_features", ord_transformer, cat_features_ord),
])

# Fit the preprocessor and apply it to training data
x_train_preprocessed = preprocessor.fit_transform(x_train)

# Save the preprocessor
os.makedirs('model', exist_ok=True)
with open('model/preprocessor.pkl', 'wb') as f:
    pickle.dump(preprocessor, f)

# Oversample minority class using SMOTE
smote = SMOTE(random_state=42)
x_train_resampled, y_train_resampled = smote.fit_resample(x_train_preprocessed, y_train)

# Train Random Forest model
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(x_train_resampled, y_train_resampled)

# Optionally, you can also train a Logistic Regression model
lr_model = LogisticRegression(random_state=42)
lr_model.fit(x_train_resampled, y_train_resampled)

# Support Vector Machine (SVM) model
svm_model = SVC(random_state=42, probability=True)  # probability=True to get predict_proba
svm_model.fit(x_train_resampled, y_train_resampled)

# K-Nearest Neighbors (KNN) model
knn_model = KNeighborsClassifier()
knn_model.fit(x_train_resampled, y_train_resampled)

# Gaussian Naive Bayes (GaussianNB) model
gnb_model = GaussianNB()
gnb_model.fit(x_train_resampled, y_train_resampled)

# Preprocess the test data using the saved preprocessor
x_test_preprocessed = preprocessor.transform(x_test)

# Evaluate the Random Forest model
y_pred_rf = rf_model.predict(x_test_preprocessed)
y_prob_rf = rf_model.predict_proba(x_test_preprocessed)[:, 1]

# Random Forest evaluation
print("Random Forest Model Evaluation:")
print(classification_report(y_test, y_pred_rf))
print("ROC AUC Score:", roc_auc_score(y_test, y_prob_rf))

# Evaluate the Logistic Regression model
y_pred_lr = lr_model.predict(x_test_preprocessed)
y_prob_lr = lr_model.predict_proba(x_test_preprocessed)[:, 1]

# Logistic Regression evaluation
print("\nLogistic Regression Model Evaluation:")
print(classification_report(y_test, y_pred_lr))
print("ROC AUC Score:", roc_auc_score(y_test, y_prob_lr))

# Evaluate the Support Vector Machine (SVM) model
y_pred_svm = svm_model.predict(x_test_preprocessed)
y_prob_svm = svm_model.predict_proba(x_test_preprocessed)[:, 1]

# SVM evaluation
print("\nSupport Vector Machine (SVM) Model Evaluation:")
print(classification_report(y_test, y_pred_svm))
print("ROC AUC Score:", roc_auc_score(y_test, y_prob_svm))

# Evaluate the K-Nearest Neighbors (KNN) model
y_pred_knn = knn_model.predict(x_test_preprocessed)
y_prob_knn = knn_model.predict_proba(x_test_preprocessed)[:, 1]

# KNN evaluation
print("\nK-Nearest Neighbors (KNN) Model Evaluation:")
print(classification_report(y_test, y_pred_knn))
print("ROC AUC Score:", roc_auc_score(y_test, y_prob_knn))

# Evaluate the Gaussian Naive Bayes (GaussianNB) model
y_pred_gnb = gnb_model.predict(x_test_preprocessed)
y_prob_gnb = gnb_model.predict_proba(x_test_preprocessed)[:, 1]

# Gaussian Naive Bayes evaluation
print("\nGaussian Naive Bayes (GaussianNB) Model Evaluation:")
print(classification_report(y_test, y_pred_gnb))
print("ROC AUC Score:", roc_auc_score(y_test, y_prob_gnb))

# Create a DataFrame for models and their accuracy scores
rf_acc = accuracy_score(y_test, y_pred_rf)
lr_acc = accuracy_score(y_test, y_pred_lr)
svm_acc = accuracy_score(y_test, y_pred_svm)
knn_acc = accuracy_score(y_test, y_pred_knn)
gnb_acc = accuracy_score(y_test, y_pred_gnb)

models = pd.DataFrame({
    'Model': ['Random Forest', 'Logistic Regression', 'Support Vector Machine', 'K-Nearest Neighbors', 'Gaussian Naive Bayes'],
    'Accuracy_score': [rf_acc, lr_acc, svm_acc, knn_acc, gnb_acc]
})

# Plot the comparison of accuracy scores
plt.figure(figsize=(10, 6))
sns.barplot(x='Accuracy_score', y='Model', data=models)
plt.title("Model Comparison based on Accuracy Score")
plt.show()

# Sort the models by accuracy score
models_sorted = models.sort_values(by='Accuracy_score', ascending=False)
print("\nSorted models by accuracy score:")
print(models_sorted)

# Save the Random Forest model
with open('model/rf_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)

print("Models saved successfully!")

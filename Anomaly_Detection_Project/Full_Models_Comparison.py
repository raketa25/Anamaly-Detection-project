# (a) Load packages
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor, KNeighborsClassifier
from sklearn.covariance import EllipticEnvelope
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef, roc_curve, average_precision_score, classification_report

# (b) Import data
df = pd.read_csv('fraud_data.csv', index_col=0)

# (c) Explore dataframe - confirm anomaly detection problem
print("Dataset shape:", df.shape)
print("Dataset columns:", list(df.columns))
print("\nTarget distribution:")
fraud_counts = df['isFraud'].value_counts()
fraud_percentage = df['isFraud'].mean() * 100
print(f"Non-fraud: {fraud_counts[0]}, Fraud: {fraud_counts[1]}")
print(f"Fraud percentage: {fraud_percentage:.2f}%")
print(f"Class imbalance ratio: {fraud_counts[0]/fraud_counts[1]:.1f}:1")

# (d) Preprocessing
# Encode categorical variable
le = LabelEncoder()
df['type_encoded'] = le.fit_transform(df['type'])

# Create balance difference features
df['balance_diff_orig'] = df['oldbalanceOrg'] - df['newbalanceOrig']
df['balance_diff_dest'] = df['newbalanceDest'] - df['oldbalanceDest']

# Select features and target
features = ['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig',
           'oldbalanceDest', 'newbalanceDest', 'type_encoded',
           'balance_diff_orig', 'balance_diff_dest']
X = df[features]
y = df['isFraud']

# Train-test split and scaling
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# (e) Implement algorithms
results = {}

# 1. Isolation Forest
iso_forest = IsolationForest(contamination=fraud_percentage/100, random_state=42)
iso_pred = np.where(iso_forest.fit_predict(X_test_scaled) == -1, 1, 0)
results['Isolation Forest'] = {
    'predictions': iso_pred,
    'accuracy': accuracy_score(y_test, iso_pred),
    'precision': precision_score(y_test, iso_pred),
    'recall': recall_score(y_test, iso_pred),
    'f1': f1_score(y_test, iso_pred),
    'roc_auc': roc_auc_score(y_test, iso_pred),
    'matthews_corr': matthews_corrcoef(y_test, iso_pred),
    'avg_precision': average_precision_score(y_test, iso_pred)
}
print("Isolation Forest Classification Report:")
print(classification_report(y_test, iso_pred))

# 2. One-Class SVM
oc_svm = OneClassSVM(nu=fraud_percentage/100)
oc_svm.fit(X_train_scaled)
oc_svm_pred = np.where(oc_svm.predict(X_test_scaled) == -1, 1, 0)
results['One-Class SVM'] = {
    'predictions': oc_svm_pred,
    'accuracy': accuracy_score(y_test, oc_svm_pred),
    'precision': precision_score(y_test, oc_svm_pred),
    'recall': recall_score(y_test, oc_svm_pred),
    'f1': f1_score(y_test, oc_svm_pred),
    'roc_auc': roc_auc_score(y_test, oc_svm_pred),
    'matthews_corr': matthews_corrcoef(y_test, oc_svm_pred),
    'avg_precision': average_precision_score(y_test, oc_svm_pred)
}
print("\nOne-Class SVM Classification Report:")
print(classification_report(y_test, oc_svm_pred))

# 3. Local Outlier Factor
lof = LocalOutlierFactor(contamination=fraud_percentage/100)
lof_pred = np.where(lof.fit_predict(X_test_scaled) == -1, 1, 0)
results['LOF'] = {
    'predictions': lof_pred,
    'accuracy': accuracy_score(y_test, lof_pred),
    'precision': precision_score(y_test, lof_pred),
    'recall': recall_score(y_test, lof_pred),
    'f1': f1_score(y_test, lof_pred),
    'roc_auc': roc_auc_score(y_test, lof_pred),
    'matthews_corr': matthews_corrcoef(y_test, lof_pred),
    'avg_precision': average_precision_score(y_test, lof_pred)
}
print("\nLOF Classification Report:")
print(classification_report(y_test, lof_pred))

# 4. Robust Covariance (Elliptic Envelope)
robust_cov = EllipticEnvelope(contamination=fraud_percentage/100, random_state=42)
robust_pred = np.where(robust_cov.fit_predict(X_test_scaled) == -1, 1, 0)
results['Robust Covariance'] = {
    'predictions': robust_pred,
    'accuracy': accuracy_score(y_test, robust_pred),
    'precision': precision_score(y_test, robust_pred),
    'recall': recall_score(y_test, robust_pred),
    'f1': f1_score(y_test, robust_pred),
    'roc_auc': roc_auc_score(y_test, robust_pred),
    'matthews_corr': matthews_corrcoef(y_test, robust_pred),
    'avg_precision': average_precision_score(y_test, robust_pred)
}
print("\nRobust Covariance Classification Report:")
print(classification_report(y_test, robust_pred))

# 5. KNN (Supervised)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
knn_pred = knn.predict(X_test_scaled)
results['KNN'] = {
    'predictions': knn_pred,
    'accuracy': accuracy_score(y_test, knn_pred),
    'precision': precision_score(y_test, knn_pred),
    'recall': recall_score(y_test, knn_pred),
    'f1': f1_score(y_test, knn_pred),
    'roc_auc': roc_auc_score(y_test, knn_pred),
    'matthews_corr': matthews_corrcoef(y_test, knn_pred),
    'avg_precision': average_precision_score(y_test, knn_pred)
}
print("\nKNN Classification Report:")
print(classification_report(y_test, knn_pred))

# (f) Compare results
comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[model]['accuracy'] for model in results.keys()],
    'Precision': [results[model]['precision'] for model in results.keys()],
    'Recall': [results[model]['recall'] for model in results.keys()],
    'F1-Score': [results[model]['f1'] for model in results.keys()],
    'ROC-AUC': [results[model]['roc_auc'] for model in results.keys()],
    'Matthews Corr': [results[model]['matthews_corr'] for model in results.keys()],
    'Avg Precision': [results[model]['avg_precision'] for model in results.keys()]
})
print("\nResults Comparison:")
print(comparison_df.round(4))

# (g) Best model and detected frauds
best_model = comparison_df.loc[comparison_df['F1-Score'].idxmax(), 'Model']
best_f1 = comparison_df['F1-Score'].max()
print(f"\nBest model: {best_model} (F1-Score: {best_f1:.4f})")

best_predictions = results[best_model]['predictions']
detected_fraud_indices = X_test.index[best_predictions == 1]
detected_frauds = df.loc[detected_fraud_indices]

print(f"Detected frauds: {len(detected_frauds)}")
print(f"Actual frauds: {y_test.sum()}")
print(f"True positives: {sum((best_predictions == 1) & (y_test == 1))}")
print("\nSample detected fraudulent transactions:")
print(detected_frauds[['step', 'type', 'amount', 'isFraud']].head())

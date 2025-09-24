# ✅ Heart Attack Risk Predictor - Fully Corrected Version

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------
# 1. Load Dataset
# -------------------------
data_path = r"D:\New folder\heart_disease_cleaned.csv"  # Update path if needed
data = pd.read_csv(data_path)

print("Dataset Head:\n", data.head())

# -------------------------
# 2. Target Value Counts
# -------------------------
print("\nTarget Value Counts:\n", data['num'].value_counts())

# -------------------------
# 3. Encode Categorical Columns
# -------------------------
categorical_cols = ['sex', 'dataset', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']
data_encoded = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

# -------------------------
# 4. Features and Target
# -------------------------
X = data_encoded.drop(['id', 'num'], axis=1)
y = data_encoded['num']

# -------------------------
# 5. Train/Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# 6. Train Model
# -------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# -------------------------
# 7. Predictions on Test Set
# -------------------------
y_pred = model.predict(X_test)

# -------------------------
# 8. Evaluation
# -------------------------
print("\nAccuracy Score:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# -------------------------
# 9. Predict New Patient
# -------------------------
# Example input (replace with actual patient data)
new_patient = pd.DataFrame({
    'age': [55],
    'trestbps': [140],
    'chol': [250],
    'thalch': [150],
    'oldpeak': [1.2],
    'ca': [0.0],
    # One-hot encoding columns (must match training)
    'sex_Male': [1],
    'dataset_Cleveland': [1],
    'cp_atypical angina': [0],
    'cp_non-anginal': [0],
    'cp_typical angina': [1],
    'fbs_True': [0],
    'restecg_lv hypertrophy': [0],
    'restecg_normal': [1],
    'exang_True': [0],
    'slope_flat': [0],
    'slope_upsloping': [1],
    'thal_fixed defect': [0],
    'thal_normal': [1],
    'thal_reversable defect': [0]
})

# Align new_patient columns with X_train
for col in X_train.columns:
    if col not in new_patient.columns:
        new_patient[col] = 0

# Reorder columns to match training set
new_patient = new_patient[X_train.columns]

# Predict
prediction = model.predict(new_patient)
print("\nPredicted Heart Disease Risk Class for New Patient:", prediction[0])

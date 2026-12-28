
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =====================================
# 1. LOAD PLACEMENT DATASET
# =====================================

data = pd.read_csv("dataset/Placement_Data_Full_Class.csv")

print("Placement dataset loaded successfully!")
print("Dataset shape:", data.shape)

# =====================================
# 2. PREPARE INPUT AND OUTPUT
# =====================================

# Remove ID and salary because they are not
# appropriate input features for this prediction.
data = data.drop(columns=["sl_no", "salary"], errors="ignore")

# Target column
X = data.drop(columns=["status"])
y = data["status"].astype(str).str.strip()

print("\nPlacement distribution:")
print(y.value_counts())

# =====================================
# 3. IDENTIFY DATA TYPES
# =====================================

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

# =====================================
# 4. PREPROCESS DATA
# =====================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_columns)
    ]
)

# =====================================
# 5. SPLIT DATASET
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# =====================================
# 6. BUILD MODEL
# =====================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ]
)

# =====================================
# 7. TRAIN MODEL
# =====================================

model.fit(X_train, y_train)

print("\nPlacement model training completed!")

# =====================================
# 8. PREDICTIONS
# =====================================

y_pred = model.predict(X_test)

# =====================================
# 9. MODEL EVALUATION
# =====================================

accuracy = accuracy_score(y_test, y_pred)

print("\n===== PLACEMENT MODEL RESULTS =====")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =====================================
# 10. SAVE MODEL
# =====================================

os.makedirs("model", exist_ok=True)

joblib.dump(
    model,
    "model/placement_prediction_model.pkl"
)

print("\nPlacement model saved successfully!")
print("Placement prediction training completed!")
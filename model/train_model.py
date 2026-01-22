import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Load dataset (adjust if your file is inside model/)
df = pd.read_csv("model/data.csv")  # if FileNotFoundError, change to "model/data.csv"

# Keep only required columns
df = df[['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean', 'diagnosis']].copy()

# Target: M=1, B=0
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

features = ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean']
X = df[features]
y = df["diagnosis"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Pipeline (scaling inside)
clf = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

clf.fit(X_train, y_train)

pred = clf.predict(X_test)
print(classification_report(y_test, pred))

# Save ONE model file
os.makedirs("model", exist_ok=True)
joblib.dump(clf, "model/breast_cancer_model.pkl")
print("Saved model to model/breast_cancer_model.pkl")

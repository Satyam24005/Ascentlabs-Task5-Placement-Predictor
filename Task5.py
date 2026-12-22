
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load Dataset
df = pd.read_csv("placement_profiles.csv")

print("Dataset Loaded Successfully!")
print(df.head())

print("\nDataset Shape:", df.shape)

# Clean Column Names
df.columns = df.columns.str.strip()

# Required Columns
required_columns = [
    "student_id",
    "branch",
    "cgpa",
    "internships",
    "projects",
    "communication_score",
    "backlogs",
    "hostel_resident",
    "placed"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing Columns: {missing_columns}")

df = df[required_columns].copy()

# Remove Duplicate Records
df.drop_duplicates(inplace=True)

# Convert Numeric Columns
numeric_columns = [
    "cgpa",
    "internships",
    "projects",
    "communication_score",
    "backlogs"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Clean Categorical Columns
df["branch"] = df["branch"].astype("string").str.strip()

df["hostel_resident"] = (
    df["hostel_resident"]
    .astype("string")
    .str.strip()
    .str.title()
)

df["placed"] = (
    df["placed"]
    .astype("string")
    .str.strip()
    .str.title()
)

# Remove Invalid Target Values
df = df[df["placed"].isin(["Yes", "No"])].copy()

df.dropna(subset=["placed"], inplace=True)

# Display Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

print("\nCleaned Dataset Shape:", df.shape)

# Placement Distribution
print("\nPlacement Distribution:")
print(df["placed"].value_counts())

# Placement Visualization
plt.figure(figsize=(7, 5))

sns.countplot(
    x="placed",
    data=df,
    hue="placed",
    palette="Set2",
    legend=False
)

plt.title("Student Placement Distribution")
plt.xlabel("Placement Status")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.show()

# Branch-wise Placement Analysis
plt.figure(figsize=(10, 5))

sns.countplot(
    x="branch",
    hue="placed",
    data=df,
    palette="Set2"
)

plt.title("Branch-wise Placement Distribution")
plt.xlabel("Branch")
plt.ylabel("Number of Students")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# Correlation Heatmap
plt.figure(figsize=(9, 6))

sns.heatmap(
    df[numeric_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Between Student Features")
plt.tight_layout()
plt.show()

# Prepare Features and Target
X = df[
    [
        "branch",
        "cgpa",
        "internships",
        "projects",
        "communication_score",
        "backlogs",
        "hostel_resident"
    ]
].copy()

y = df["placed"].map({
    "No": 0,
    "Yes": 1
})

# Feature Categories
numerical_features = [
    "cgpa",
    "internships",
    "projects",
    "communication_score",
    "backlogs"
]

categorical_features = [
    "branch",
    "hostel_resident"
]

# Preprocessing
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Machine Learning Model
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ))
    ]
)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Train Model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Predictions
y_pred = model.predict(X_test)

# Model Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Not Placed", "Placed"],
        zero_division=0
    )
)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Placed", "Placed"],
    yticklabels=["Not Placed", "Placed"]
)

plt.title("Placement Prediction Confusion Matrix")
plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")
plt.tight_layout()
plt.show()

# Feature Importance
preprocessor_fitted = model.named_steps["preprocessor"]

feature_names = (
    numerical_features +
    list(
        preprocessor_fitted
        .named_transformers_["cat"]
        .named_steps["encoder"]
        .get_feature_names_out(categorical_features)
    )
)

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.named_steps[
        "classifier"
    ].feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)

plt.figure(figsize=(10, 6))

sns.barplot(
    x="Importance",
    y="Feature",
    data=importance,
    hue="Feature",
    palette="viridis",
    legend=False
)

plt.title("Important Factors Affecting Student Placement")
plt.xlabel("Feature Importance")
plt.ylabel("Student Features")
plt.tight_layout()
plt.show()

# Predict New Student Placement
print("\n========== NEW STUDENT DETAILS ==========")

branch = input(
    "Enter Branch: "
).strip()

cgpa = float(input("Enter CGPA: "))

internships = int(
    input("Enter Number of Internships: ")
)

projects = int(
    input("Enter Number of Projects: ")
)

communication = float(
    input("Enter Communication Score: ")
)

backlogs = int(
    input("Enter Number of Backlogs: ")
)

hostel = input(
    "Hostel Resident (Yes/No): "
).strip().title()

# Input Validation
if branch not in df["branch"].dropna().unique():
    raise ValueError("Enter a valid branch from the dataset.")

if not 4.5 <= cgpa <= 9.8:
    raise ValueError("CGPA must be between 4.5 and 9.8.")

if not 0 <= internships <= 4:
    raise ValueError("Internships must be between 0 and 4.")

if not 0 <= projects <= 6:
    raise ValueError("Projects must be between 0 and 6.")

if not 1 <= communication <= 10:
    raise ValueError("Communication score must be between 1 and 10.")

if not 0 <= backlogs <= 5:
    raise ValueError("Backlogs must be between 0 and 5.")

if hostel not in ["Yes", "No"]:
    raise ValueError("Hostel Resident must be Yes or No.")

# Create New Student Data
new_student = pd.DataFrame({
    "branch": [branch],
    "cgpa": [cgpa],
    "internships": [internships],
    "projects": [projects],
    "communication_score": [communication],
    "backlogs": [backlogs],
    "hostel_resident": [hostel]
})

# Prediction
prediction = model.predict(new_student)

probability = model.predict_proba(new_student)

print("\n========== PLACEMENT RESULT ==========")

if prediction[0] == 1:
    print("Student is likely to be PLACED")
else:
    print("Student is likely NOT TO BE PLACED")

print(
    "Placement Probability:",
    round(probability[0][1] * 100, 2),
    "%"
)

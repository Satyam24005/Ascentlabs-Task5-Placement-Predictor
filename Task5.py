
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

df = pd.read_csv("placement_data.csv")

print("Dataset Loaded Successfully!")
print(df.head())
print("\nDataset Shape:", df.shape)

df.columns = df.columns.str.strip()

required_columns = [
    "College_ID",
    "IQ",
    "Prev_Sem_Result",
    "CGPA",
    "Academic_Performance",
    "Internship_Experience",
    "Extra_Curricular_Score",
    "Communication_Skills",
    "Projects_Completed",
    "Placement"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df = df[required_columns].copy()

numeric_columns = [
    "IQ",
    "Prev_Sem_Result",
    "CGPA",
    "Academic_Performance",
    "Extra_Curricular_Score",
    "Communication_Skills",
    "Projects_Completed"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["Internship_Experience"] = (
    df["Internship_Experience"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"yes": 1, "no": 0})
)

df["Placement"] = (
    df["Placement"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"yes": 1, "no": 0})
)

df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nCleaned Dataset Shape:", df.shape)

print("\nPlacement Distribution:")
print(df["Placement"].value_counts())

sns.countplot(x="Placement", data=df)
plt.title("Student Placement Distribution")
plt.xticks([0, 1], ["Not Placed", "Placed"])
plt.show()

plt.figure(figsize=(10, 7))

sns.heatmap(
    df[numeric_columns + [
        "Internship_Experience", "Placement"
    ]].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Between Student Features")
plt.show()

X = df[
    [
        "IQ",
        "Prev_Sem_Result",
        "CGPA",
        "Academic_Performance",
        "Internship_Experience",
        "Extra_Curricular_Score",
        "Communication_Skills",
        "Projects_Completed"
    ]
]

y = df["Placement"].astype(int)

if y.nunique() != 2:
    raise ValueError("Dataset must contain both Yes and No placement records.")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

y_pred = model.predict(X_test)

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

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Placed", "Placed"],
    yticklabels=["Not Placed", "Placed"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")
plt.show()

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)

plt.figure(figsize=(9, 5))

sns.barplot(
    x="Importance",
    y="Feature",
    data=importance
)

plt.title("Important Factors Affecting Placement")
plt.xlabel("Feature Importance")
plt.ylabel("Student Features")
plt.show()

print("\nEnter New Student Details")

iq = float(input("Enter IQ Score: "))
prev_result = float(input("Enter Previous Semester Result: "))
cgpa = float(input("Enter CGPA: "))
academic = float(input("Enter Academic Performance: "))

internship = input(
    "Internship Experience (Yes/No): "
).strip().lower()

extra = float(input("Enter Extra Curricular Score: "))

communication = float(
    input("Enter Communication Skills Score: ")
)

projects = int(input("Enter Projects Completed: "))

if internship not in ["yes", "no"]:
    raise ValueError("Internship must be Yes or No.")

if not (0 <= cgpa <= 10):
    raise ValueError("CGPA must be between 0 and 10.")

if not (0 <= prev_result <= 10):
    raise ValueError("Previous semester result must be between 0 and 10.")

if not (0 <= academic <= 10):
    raise ValueError("Academic performance must be between 0 and 10.")

if not (0 <= extra <= 10 and 0 <= communication <= 10):
    raise ValueError("Scores must be between 0 and 10.")

if not (0 <= iq <= 200):
    raise ValueError("Enter a valid IQ score.")

if projects < 0:
    raise ValueError("Projects cannot be negative.")

internship_value = 1 if internship == "yes" else 0

new_student = pd.DataFrame(
    [[
        iq,
        prev_result,
        cgpa,
        academic,
        internship_value,
        extra,
        communication,
        projects
    ]],
    columns=X.columns
)

prediction = model.predict(new_student)
probability = model.predict_proba(new_student)

print("\n========== PLACEMENT RESULT ==========")

if prediction[0] == 1:
    print("Student is likely to be PLACED")
else:
    print("Student is likely NOT TO BE PLACED")

print(
    "Placement Probability:",
    round(probability[0][1] * 100, 2), "%"
)

print("======================================")

# Student Placement Prediction – Capstone Project

## Project Overview
This project focuses on exploring student profiles, analyzing placement-related factors, building a machine learning model, and interpreting the results through data visualization.

The project uses a **Random Forest Classifier** to predict whether a student is likely to get placed based on academic performance, internships, projects, communication skills, backlogs, branch, and hostel residency.

## Dataset
**Dataset Name:** `placement_profiles.csv`

The dataset contains student placement information with the following features:

- `student_id` – Unique student identification
- `branch` – Engineering branch
- `cgpa` – Student CGPA
- `internships` – Number of internships completed
- `projects` – Number of projects completed
- `communication_score` – Communication skills score
- `backlogs` – Number of academic backlogs
- `hostel_resident` – Hostel residency status
- `placed` – Final placement status (Yes/No)

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Machine Learning Algorithm
**Random Forest Classifier**

The model uses student profile information to classify placement outcomes into:
- Placed
- Not Placed

## Project Workflow

1. Dataset loading and exploration
2. Data cleaning and preprocessing
3. Handling missing values
4. Exploratory Data Analysis (EDA)
5. Data visualization
6. Feature encoding
7. Training and testing data splitting
8. Random Forest model training
9. Model evaluation
10. Feature importance analysis
11. New student placement prediction

## Visualizations
The project generates the following visualizations:

- Student Placement Distribution
- Branch-wise Placement Distribution
- Correlation Heatmap
- Confusion Matrix
- Important Factors Affecting Student Placement

## Model Evaluation
The model is evaluated using:

- Accuracy Score
- Classification Report
- Precision
- Recall
- F1-Score
- Confusion Matrix

## How to Run the Project

**Step 1: Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

**Step 2: Navigate to the project folder**

```bash
cd AscentLabs-Task5-Placement-Predictor
```

**Step 3: Install required libraries**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

**Step 4: Run the Python file**

```bash
python Task5.py
```

Make sure `placement_profiles.csv` and `Task5.py` are in the same folder.

## Prediction Feature
The project also allows users to enter new student details, including CGPA, branch, internships, projects, communication score, backlogs, and hostel residency.

The trained model predicts the student's placement status and displays the estimated placement probability.

## Learning Outcomes

- Understanding real-world student placement data
- Performing exploratory data analysis
- Applying machine learning classification
- Understanding feature importance
- Evaluating predictive models
- Communicating data-driven insights

## Conclusion
This capstone project demonstrates how data analysis and machine learning can be used to explore student placement profiles, identify important factors, and predict placement outcomes.

**Developed as part of the Ascent Labs Internship Program.**

**Author:** Satyam Mishra

**Domain:** Data Science & Machine Learning

import pandas as pd


df = pd.read_csv("dataset/WA_Fn-UseC_-HR-Employee-Attrition.csv")

print("==========================================")
print("EMPLOYEE PERFORMANCE PREDICTION PROJECT")
print("==========================================")

# First 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
df.info()




# Check missing values
print("\n==========================================")
print("MISSING VALUES")
print("==========================================")

print(df.isnull().sum())

# Check duplicate rows
print("\n==========================================")
print("DUPLICATE ROWS")
print("==========================================")

print("Number of duplicate rows:", df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

print("\nDataset Shape After Cleaning:")
print(df.shape)


print("\n==========================================")
print("BASIC STATISTICS")
print("==========================================")

print(df.describe())

import matplotlib.pyplot as plt
import seaborn as sns

# Performance Rating distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="PerformanceRating")
plt.title("Employee Performance Rating Distribution")
plt.xlabel("Performance Rating")
plt.ylabel("Number of Employees")
plt.tight_layout()
plt.savefig("graphs/performance_rating_distribution.png")
plt.show()


# Department distribution
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x="Department")
plt.title("Employees by Department")
plt.xlabel("Department")
plt.ylabel("Number of Employees")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("graphs/department_distribution.png")
plt.show()


# Job Satisfaction distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="JobSatisfaction")
plt.title("Job Satisfaction Distribution")
plt.xlabel("Job Satisfaction")
plt.ylabel("Number of Employees")
plt.tight_layout()
plt.savefig("graphs/job_satisfaction.png")
plt.show()


# Monthly Income vs Performance Rating
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="PerformanceRating", y="MonthlyIncome")
plt.title("Monthly Income vs Performance Rating")
plt.xlabel("Performance Rating")
plt.ylabel("Monthly Income")
plt.tight_layout()
plt.savefig("graphs/income_vs_performance.png")
plt.show()

print("\nEDA graphs created successfully!")


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

print("\n==========================================")
print("MACHINE LEARNING")
print("==========================================")

# Make a copy of the dataset
ml_df = df.copy()



label_encoders = {}

for column in ml_df.select_dtypes(include=["object"]).columns:
    encoder = LabelEncoder()
    ml_df[column] = encoder.fit_transform(ml_df[column].astype(str))
    label_encoders[column] = encoder


X = ml_df.drop("PerformanceRating", axis=1)
y = ml_df["PerformanceRating"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


logistic_model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

logistic_model.fit(X_train, y_train)

logistic_prediction = logistic_model.predict(X_test)

logistic_accuracy = accuracy_score(
    y_test,
    logistic_prediction
)

print("\nLogistic Regression Accuracy:",
      round(logistic_accuracy * 100, 2), "%")



decision_tree_model = DecisionTreeClassifier(
    random_state=42
)

decision_tree_model.fit(X_train, y_train)

decision_tree_prediction = decision_tree_model.predict(X_test)

decision_tree_accuracy = accuracy_score(
    y_test,
    decision_tree_prediction
)

print("Decision Tree Accuracy:",
      round(decision_tree_accuracy * 100, 2), "%")




random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest_model.fit(X_train, y_train)

random_forest_prediction = random_forest_model.predict(X_test)

random_forest_accuracy = accuracy_score(
    y_test,
    random_forest_prediction
)

print("Random Forest Accuracy:",
      round(random_forest_accuracy * 100, 2), "%")




print("\n==========================================")
print("MODEL COMPARISON")
print("==========================================")

print("Logistic Regression:",
      round(logistic_accuracy * 100, 2), "%")

print("Decision Tree:",
      round(decision_tree_accuracy * 100, 2), "%")

print("Random Forest:",
      round(random_forest_accuracy * 100, 2), "%")




accuracies = {
    "Logistic Regression": logistic_accuracy,
    "Decision Tree": decision_tree_accuracy,
    "Random Forest": random_forest_accuracy
}

best_model_name = max(accuracies, key=accuracies.get)

print("\nBest Model:", best_model_name)
print("Best Accuracy:",
      round(accuracies[best_model_name] * 100, 2), "%")


print("\nClassification Report - Random Forest:")
print(classification_report(
    y_test,
    random_forest_prediction,
    zero_division=0
))


import matplotlib.pyplot as plt

model_names = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest"
]

model_accuracies = [
    logistic_accuracy * 100,
    decision_tree_accuracy * 100,
    random_forest_accuracy * 100
]

plt.figure(figsize=(9, 5))

plt.bar(model_names, model_accuracies)

plt.title("ML Model Accuracy Comparison")
plt.xlabel("Machine Learning Model")
plt.ylabel("Accuracy (%)")

plt.ylim(0, 100)

for i, accuracy in enumerate(model_accuracies):
    plt.text(
        i,
        accuracy + 1,
        f"{accuracy:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig("graphs/model_accuracy_comparison.png")

plt.show()

print("\nModel comparison graph created successfully!")


print("\n==========================================")
print("EMPLOYEE PERFORMANCE PREDICTION SYSTEM")
print("==========================================")

# Take an existing employee from the test dataset
sample_employee = X_test.iloc[[0]]

# Predict performance using Random Forest
predicted_performance = random_forest_model.predict(sample_employee)[0]

print("\nEmployee Performance Prediction:")
print("Predicted Performance Rating:", predicted_performance)


if "PerformanceRating" in label_encoders:
    original_prediction = label_encoders["PerformanceRating"].inverse_transform(
        [predicted_performance]
    )[0]

    print("Predicted Performance Rating (Original):", original_prediction)

print("\nPrediction System completed successfully.")


print("\n==========================================")
print("CONCLUSION")
print("==========================================")

print("Employee Performance Prediction project completed successfully.")
print("Three machine learning algorithms were implemented:")
print("1. Logistic Regression")
print("2. Decision Tree")
print("3. Random Forest")

print("\nThe models were compared based on accuracy.")
print("The best performing model was:", best_model_name)
print("Best Accuracy:", round(accuracies[best_model_name] * 100, 2), "%")

print("\nThe prediction system successfully predicted employee performance.")

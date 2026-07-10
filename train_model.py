import pandas as pd
import numpy as np
import os
import joblib


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, r2_score



# ===============================
# Dataset Path
# ===============================

file_path = "dataset/StudentsPerformance.csv"



# ===============================
# Load Dataset
# ===============================

data = pd.read_csv(file_path)


print("\nOriginal Data:")
print(data.head())



# ===============================
# Data Preprocessing
# ===============================


df = data.copy()



# Create encoder folder

os.makedirs(
    "models",
    exist_ok=True
)



# Encode categorical columns

categorical_columns = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course"
]


encoders = {}


for column in categorical_columns:

    encoder = LabelEncoder()

    df[column] = encoder.fit_transform(
        df[column]
    )

    encoders[column] = encoder



print("\nAfter Encoding:")
print(df.head())



# Save encoders

joblib.dump(
    encoders,
    "models/encoders.pkl"
)



# ===============================
# Feature Selection
# ===============================


X = df.drop(
    "math score",
    axis=1
)


y = df["math score"]



# ===============================
# Train Test Split
# ===============================


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



# ===============================
# Linear Regression Model
# ===============================


linear_model = LinearRegression()


linear_model.fit(
    X_train,
    y_train
)



linear_prediction = linear_model.predict(
    X_test
)



linear_mae = mean_absolute_error(
    y_test,
    linear_prediction
)


linear_r2 = r2_score(
    y_test,
    linear_prediction
)



print("\nLinear Regression Results")

print(
    "MAE:",
    linear_mae
)


print(
    "R2 Score:",
    linear_r2
)



# ===============================
# Random Forest Model
# ===============================


random_forest = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)



random_forest.fit(
    X_train,
    y_train
)



rf_prediction = random_forest.predict(
    X_test
)



rf_mae = mean_absolute_error(
    y_test,
    rf_prediction
)


rf_r2 = r2_score(
    y_test,
    rf_prediction
)



print("\nRandom Forest Results")

print(
    "MAE:",
    rf_mae
)


print(
    "R2 Score:",
    rf_r2
)



# ===============================
# Select Best Model
# ===============================


if rf_r2 > linear_r2:

    best_model = random_forest

    print(
        "\nRandom Forest Selected"
    )


else:

    best_model = linear_model

    print(
        "\nLinear Regression Selected"
    )



# ===============================
# Save Model
# ===============================


joblib.dump(
    best_model,
    "models/student_performance_model.pkl"
)



print(
    "\nModel Saved Successfully"
)


print(
    "\nSaved Files:"
)

print(
    "models/student_performance_model.pkl"
)

print(
    "models/encoders.pkl"
)
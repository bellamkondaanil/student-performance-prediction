import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Dataset path
file_path = "dataset/StudentsPerformance.csv"


# Load dataset
data = pd.read_csv(file_path)


# Display first 5 rows
print("First 5 Rows:")
print(data.head())


# Dataset information
print("\nDataset Information:")
print(data.info())


# Dataset shape
print("\nDataset Shape:")
print(data.shape)


# Column names
print("\nColumns:")
print(data.columns)


# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())


# Statistical analysis
print("\nStatistical Summary:")
print(data.describe())


# Check unique values in categorical columns

print("\nGender Values:")
print(data["gender"].unique())


print("\nEducation Values:")
print(data["parental level of education"].unique())


# Average scores

print("\nAverage Scores:")

print(
    "Math Average:",
    data["math score"].mean()
)

print(
    "Reading Average:",
    data["reading score"].mean()
)

print(
    "Writing Average:",
    data["writing score"].mean()
)


# Visualization 1
plt.figure(figsize=(8,5))

sns.histplot(
    data["math score"],
    bins=20,
    kde=True
)

plt.title(
    "Math Score Distribution"
)

plt.xlabel(
    "Math Score"
)

plt.ylabel(
    "Number of Students"
)

plt.show()



# Visualization 2

plt.figure(figsize=(8,5))

sns.scatterplot(
    data=data,
    x="reading score",
    y="math score"
)


plt.title(
    "Reading Score vs Math Score"
)

plt.xlabel(
    "Reading Score"
)

plt.ylabel(
    "Math Score"
)

plt.show()
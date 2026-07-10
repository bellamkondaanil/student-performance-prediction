import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# -----------------------------
# Page Configuration
# -----------------------------

st.set_page_config(
    page_title="Data Analysis",
    page_icon="📊",
    layout="wide"
)


# -----------------------------
# Title
# -----------------------------

st.title("📊 Student Performance Data Analysis")

st.write(
    "Exploratory Data Analysis of Student Performance Dataset"
)


# -----------------------------
# Load Dataset
# -----------------------------

# -----------------------------
# Load Dataset
# -----------------------------

data = pd.read_csv(
    "dataset/StudentsPerformance.csv"
)



# -----------------------------
# Dataset Preview
# -----------------------------

st.subheader("📁 Dataset Preview")

st.dataframe(
    data.head(),
    use_container_width=True
)



# -----------------------------
# Average Scores
# -----------------------------

st.subheader("📈 Average Student Scores")


math_avg = round(
    data["math score"].mean(),
    2
)

reading_avg = round(
    data["reading score"].mean(),
    2
)

writing_avg = round(
    data["writing score"].mean(),
    2
)



col1, col2, col3 = st.columns(3)


with col1:
    st.metric(
        "Math Average",
        math_avg
    )


with col2:
    st.metric(
        "Reading Average",
        reading_avg
    )


with col3:
    st.metric(
        "Writing Average",
        writing_avg
    )



# -----------------------------
# Gender Analysis
# -----------------------------

st.subheader(
    "👨‍🎓 Average Score Comparison by Gender"
)


gender_score = data.groupby(
    "gender"
)[
    [
        "math score",
        "reading score",
        "writing score"
    ]
].mean()



fig, ax = plt.subplots(
    figsize=(8,5)
)


gender_score.plot(
    kind="bar",
    ax=ax
)


ax.set_xlabel(
    "Gender"
)

ax.set_ylabel(
    "Average Score"
)

ax.set_title(
    "Performance Based on Gender"
)


plt.xticks(
    rotation=0
)


st.pyplot(fig)



# -----------------------------
# Education Analysis
# -----------------------------

st.subheader(
    "🎓 Education Level vs Math Performance"
)



education_score = data.groupby(
    "parental level of education"
)[
    "math score"
].mean().sort_values()



fig, ax = plt.subplots(
    figsize=(9,5)
)


sns.barplot(
    x=education_score.values,
    y=education_score.index,
    ax=ax
)


ax.set_xlabel(
    "Average Math Score"
)


ax.set_ylabel(
    "Parent Education"
)


ax.set_title(
    "Impact of Parent Education on Student Performance"
)


st.pyplot(fig)



# -----------------------------
# Correlation Analysis
# -----------------------------

st.subheader(
    "🔥 Score Correlation Heatmap"
)



correlation = data[
    [
        "math score",
        "reading score",
        "writing score"
    ]
].corr()



fig, ax = plt.subplots(
    figsize=(6,4)
)


sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    ax=ax
)


ax.set_title(
    "Relationship Between Scores"
)


st.pyplot(fig)



# -----------------------------
# Conclusion
# -----------------------------

st.subheader(
    "📌 Insights"
)


st.write(
"""
- Reading and Writing scores have a strong relationship.
- Students who perform well in reading usually perform well in writing.
- Parental education level influences student performance.
- Average student marks are around 65-70 range.
"""
)
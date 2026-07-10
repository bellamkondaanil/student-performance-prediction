import streamlit as st
import pandas as pd
import joblib


# Load model and encoders

model = joblib.load(
    "models/student_performance_model.pkl"
)

encoders = joblib.load(
    "models/encoders.pkl"
)



st.title("🎓 Student Performance Prediction")

st.write(
    "Machine Learning Model to Predict Student Math Score"
)



# User Input

gender = st.selectbox(
    "Gender",
    encoders["gender"].classes_
)


race = st.selectbox(
    "Race/Ethnicity",
    encoders["race/ethnicity"].classes_
)


education = st.selectbox(
    "Parental Education",
    encoders["parental level of education"].classes_
)


lunch = st.selectbox(
    "Lunch Type",
    encoders["lunch"].classes_
)


test = st.selectbox(
    "Test Preparation Course",
    encoders["test preparation course"].classes_
)


reading = st.number_input(
    "Reading Score",
    min_value=0,
    max_value=100,
    value=70
)


writing = st.number_input(
    "Writing Score",
    min_value=0,
    max_value=100,
    value=70
)



# Prediction

if st.button("Predict Math Score"):


    input_data = pd.DataFrame(
        {
            "gender":[gender],
            "race/ethnicity":[race],
            "parental level of education":[education],
            "lunch":[lunch],
            "test preparation course":[test],
            "reading score":[reading],
            "writing score":[writing]
        }
    )


    # Encoding

    for column, encoder in encoders.items():

        input_data[column] = encoder.transform(
            input_data[column]
        )


    prediction = model.predict(
        input_data
    )


    st.success(
        f"Predicted Math Score: {prediction[0]:.2f}"
    )
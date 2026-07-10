import pandas as pd
import joblib


# Load model

model = joblib.load(
    "models/student_performance_model.pkl"
)


# Load encoders

encoders = joblib.load(
    "models/encoders.pkl"
)



print("\n===== Student Performance Prediction =====\n")



# User Input


gender = input(
    "Gender (male/female): "
)


race = input(
    "Race/Ethnicity (group A/group B/group C/group D/group E): "
)


education = input(
    "Parental Education: "
)


lunch = input(
    "Lunch Type (standard/free): "
)


test = input(
    "Test Preparation (completed/none): "
)


reading = int(
    input(
        "Reading Score: "
    )
)


writing = int(
    input(
        "Writing Score: "
    )
)



# Create dataframe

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



# Encoding input

for column, encoder in encoders.items():

    input_data[column] = encoder.transform(
        input_data[column]
    )



# Prediction

prediction = model.predict(
    input_data
)


print(
    "\nPredicted Math Score:",
    round(prediction[0],2)
)
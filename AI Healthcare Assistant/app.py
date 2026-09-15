import streamlit as st
import pandas as pd
import joblib


# Load the trained ML model
model = joblib.load("model/healthcare_model.pkl")


# General healthcare information
health_info = {

    "Flu": {
        "description": "A viral illness that can commonly cause fever, cough, fatigue and body aches.",
        "advice": "Rest, drink adequate fluids and monitor your symptoms."
    },

    "Common Cold": {
        "description": "A common respiratory infection that may cause cough, sore throat and fatigue.",
        "advice": "Rest, stay hydrated and monitor your symptoms."
    },

    "Migraine": {
        "description": "A condition that can involve headache and may be associated with nausea.",
        "advice": "Rest in a quiet environment and monitor your symptoms."
    },

    "Stomach Infection": {
        "description": "A condition that may involve nausea, vomiting and diarrhea.",
        "advice": "Maintain hydration and seek medical advice if symptoms are severe or persistent."
    },

    "Pneumonia": {
        "description": "A lung infection that can be associated with cough, fever and breathing difficulty.",
        "advice": "Breathing difficulty can be serious. Seek professional medical evaluation."
    }
}


# Page configuration
st.set_page_config(
    page_title="AI Healthcare Assistant",
    page_icon="🏥"
)


# Title
st.title("🏥 AI Healthcare Assistant")

st.write(
    "Select the symptoms you are experiencing "
    "and click the Predict button."
)


# Medical safety warning
st.warning(
    "⚠️ Educational demonstration only. "
    "This application is not a medical diagnostic tool "
    "and does not replace a qualified healthcare professional."
)


# Symptoms
st.subheader("Select Your Symptoms")


fever = st.checkbox("Fever")

cough = st.checkbox("Cough")

headache = st.checkbox("Headache")

fatigue = st.checkbox("Fatigue")

sore_throat = st.checkbox("Sore throat")

body_pain = st.checkbox("Body pain")

nausea = st.checkbox("Nausea")

vomiting = st.checkbox("Vomiting")

diarrhea = st.checkbox("Diarrhea")

breathing_problem = st.checkbox("Breathing problem")


# Prediction button
if st.button("🔍 Predict"):

    # Convert selected symptoms to numbers
    symptoms = pd.DataFrame([{

        "fever": int(fever),

        "cough": int(cough),

        "headache": int(headache),

        "fatigue": int(fatigue),

        "sore_throat": int(sore_throat),

        "body_pain": int(body_pain),

        "nausea": int(nausea),

        "vomiting": int(vomiting),

        "diarrhea": int(diarrhea),

        "breathing_problem": int(breathing_problem)

    }])


    # Check if at least one symptom was selected
    if symptoms.sum(axis=1).iloc[0] == 0:

        st.error("Please select at least one symptom.")

    else:

        # Make prediction
        prediction = model.predict(symptoms)

        result = prediction[0]


        # Display prediction
        st.success(
            f"Possible condition: {result}"
        )


        # Display general information
        if result in health_info:

            st.subheader("General Information")

            st.write(
                health_info[result]["description"]
            )


            st.subheader("General Advice")

            st.info(
                health_info[result]["advice"]
            )


        # Safety message
        st.warning(
            "If symptoms are severe, worsening, "
            "or you have difficulty breathing, "
            "seek professional medical attention."
        )
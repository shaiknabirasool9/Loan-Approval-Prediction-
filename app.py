
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path



st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)



MODEL_PATH = Path(__file__).parent / "models" / "best_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


st.title("🏦 Loan Approval Prediction System")

st.write(
    "Enter customer information to predict "
    "whether the loan will be approved or rejected."
)

st.divider()



with st.form("loan_prediction_form"):

    st.subheader("Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        married = st.selectbox(
            "Married",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            [0, 1, 2, 3]
        )

        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"]
        )

    with col2:

        employment_status = st.selectbox(
            "Employment Status",
            ["Yes", "No"]
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=30
        )

        property_area = st.selectbox(
            "Property Area",
            ["Urban", "Semiurban", "Rural"]
        )

    with col3:

        credit_history = st.selectbox(
            "Credit History",
            [0, 1]
        )

    st.divider()

    st.subheader("Financial Information")

    col4, col5 = st.columns(2)

    with col4:

        applicant_income = st.number_input(
            "Applicant Income",
            min_value=0.0,
            value=50000.0,
            step=1000.0
        )

        coapplicant_income = st.number_input(
            "Coapplicant Income",
            min_value=0.0,
            value=0.0,
            step=1000.0
        )

    with col5:

        loan_amount = st.number_input(
            "Loan Amount",
            min_value=0.0,
            value=200000.0,
            step=1000.0
        )

        loan_term = st.selectbox(
            "Loan Term (Months)",
            [60, 120, 180, 240, 300, 360],
            index=5
        )

    st.divider()

    submit = st.form_submit_button(
        "🔍 Predict Loan Status",
        use_container_width=True
    )



if submit:

    
    new_customer = pd.DataFrame([{

        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Employment_Status": employment_status,
        "Applicant_Income": applicant_income,
        "Coapplicant_Income": coapplicant_income,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area,
        "Age": age

    }])

    st.divider()

    st.subheader("Prediction Result")

    try:

        # Predict using trained model
        prediction = model.predict(new_customer)

        if prediction[0] == 1:

            st.success("✅ LOAN APPROVED")
            st.balloons()

        else:

            st.error("❌ LOAN REJECTED")

       
        with st.expander("View Customer Details"):

            st.dataframe(
                new_customer,
                use_container_width=True
            )

        
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(new_customer)[0]

            st.subheader("Prediction Probabilities")

            probability_df = pd.DataFrame({
                "Status": ["Rejected", "Approved"],
                "Probability": probabilities
            })

            st.dataframe(
                probability_df,
                use_container_width=True
            )

    except Exception as e:

        st.error(f"Prediction Error: {e}")

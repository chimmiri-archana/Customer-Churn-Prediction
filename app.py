import streamlit as st
from src.predict import predict_churn

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction Dashboard")
st.caption("Machine Learning Based Customer Retention Intelligence System")

# ---------------- METRICS ----------------

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric("Dataset", "7043 Customers")

with m2:
    st.metric("Features", "19")

with m3:
    st.metric("Best Model", "Random Forest")

with m4:
    st.metric("Accuracy", "80.4%")

st.divider()

# ---------------- INPUTS ----------------

st.header("🔍 Predict Customer Churn")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior = st.selectbox(
        "Senior Citizen (0 = No, 1 = Yes)",
        ["0", "1"],
        help="0 = Not a Senior Citizen | 1 = Senior Citizen (65 years or older)"
    )

    #st.caption("ℹ️ 0 = No • 1 = Yes")

    tenure = st.slider(
        "Tenure (Months)",
        0,
        72,
        12
    )

    contract = st.selectbox(
        "Contract Type",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

with col2:
    internet_service = st.selectbox(
        "Internet Service",
        [
            "DSL",
            "Fiber optic",
            "No"
        ]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly_charges = st.slider(
        "Monthly Charges",
        0.0,
        150.0,
        70.0
    )

    paperless = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

st.write("")

# ---------------- PREDICTION ----------------

if st.button("🚀 Predict Churn Risk", use_container_width=True):

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": "No",
        "Dependents": "No",
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": internet_service,
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": tenure * monthly_charges
    }

    prediction, probability = predict_churn(customer_data)

    st.divider()

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

    with c2:
        if probability < 0.30:
            risk = "🟢 Low Risk"
        elif probability < 0.60:
            risk = "🟡 Medium Risk"
        else:
            risk = "🔴 High Risk"

        st.metric("Risk Level", risk)

    st.progress(float(probability))

    if prediction == 1:
        st.error("Customer is likely to churn.")
    else:
        st.success("Customer is likely to stay.")

    st.subheader("Business Recommendations")

    recommendations = []

    if contract == "Month-to-month":
        recommendations.append(
            "Offer annual contract discounts."
        )

    if monthly_charges > 80:
        recommendations.append(
            "Provide retention offers for high-value customers."
        )

    if tenure < 12:
        recommendations.append(
            "Introduce loyalty benefits for new customers."
        )

    if internet_service == "Fiber optic":
        recommendations.append(
            "Improve customer support experience."
        )

    if len(recommendations) == 0:
        recommendations.append(
            "Customer appears stable. Continue engagement programs."
        )

    for rec in recommendations:
        st.write(f"✅ {rec}")

st.divider()

# ---------------- EDA CARDS ----------------

st.header("📈 Dataset Insights")

with st.expander("📊 Churn Analysis"):
    g1, g2 = st.columns(2)

    with g1:
        st.image(
            "images/churn_distribution.png",
            use_container_width=True
        )

    with g2:
        st.image(
            "images/gender_vs_churn.png",
            use_container_width=True
        )

with st.expander("📑 Contract Analysis"):
    g1, g2 = st.columns(2)

    with g1:
        st.image(
            "images/contract_vs_churn.png",
            use_container_width=True
        )

    with g2:
        st.image(
            "images/payment_method.png",
            use_container_width=True
        )

with st.expander("🌐 Service Analysis"):
    g1, g2 = st.columns(2)

    with g1:
        st.image(
            "images/internet_service.png",
            use_container_width=True
        )

    with g2:
        st.image(
            "images/feature_importance.png",
            use_container_width=True
        )

with st.expander("💰 Revenue Analysis"):
    g1, g2 = st.columns(2)

    with g1:
        st.image(
            "images/monthly_charges.png",
            use_container_width=True
        )

    with g2:
        st.image(
            "images/tenure_distribution.png",
            use_container_width=True
        )

with st.expander("🔥 Correlation Analysis"):
    st.image(
        "images/correlation_heatmap.png",
        use_container_width=True
    )

# ---------------- MODEL SECTION ----------------

st.divider()

st.header("🤖 Model Selection")

left, right = st.columns([2, 1])

with left:
    st.image(
        "images/model_comparison.png",
        use_container_width=True
    )

with right:
    st.success("""
### Why Random Forest?

✅ Highest Accuracy

✅ Handles Non-linear Relationships

✅ Reduces Overfitting

✅ Provides Feature Importance

✅ Works well with mixed feature types
""")

st.caption(
    "Built using Python, Pandas, Scikit-learn, Streamlit and Machine Learning."
)
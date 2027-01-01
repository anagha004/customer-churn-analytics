import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Customer Retention Intelligence",
    page_icon="📊",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

# Load data and the saved model
@st.cache_data
def load_data():
    return pd.read_csv(BASE / "Data/customer_churn_cleaned.csv")

@st.cache_resource
def load_model():
    return joblib.load(BASE / "Models/churn_model.joblib")

df = load_data()
package = load_model()

# Dashboard header
st.title("Customer Retention Intelligence")
st.caption("Predictive Analytics | Customer Insights | Machine Learning")

overview_tab, model_tab, predictor_tab = st.tabs([
    "Business Overview",
    "Model Performance",
    "Churn Predictor"
])

# BUSINESS OVERVIEW
with overview_tab:

    total = len(df)
    churned = int(df["ChurnFlag"].sum())
    retained = total - churned
    churn_rate = df["ChurnFlag"].mean() * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Retained Customers", f"{retained:,}")
    c3.metric("Churned Customers", f"{churned:,}")
    c4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    def churn_chart(column, title):
        summary = (
            df.groupby(column)["ChurnFlag"]
            .mean()
            .mul(100)
            .reset_index(name="Churn Rate")
            .sort_values("Churn Rate")
        )

        fig = px.bar(
            summary,
            x="Churn Rate",
            y=column,
            orientation="h",
            text_auto=".2f",
            title=title,
            color_discrete_sequence=["#2563EB"]
        )

        fig.update_layout(
            xaxis_title="Churn Rate (%)",
            yaxis_title=None
        )

        return fig

    left, right = st.columns(2)

    left.plotly_chart(
        churn_chart("Contract", "Churn by Contract Type")
    )
    right.plotly_chart(
        churn_chart("InternetService", "Churn by Internet Service")
    )

    left, right = st.columns(2)

    left.plotly_chart(
        churn_chart("PaymentMethod", "Churn by Payment Method")
    )

    fig = px.histogram(
        df,
        x="tenure",
        color="Churn",
        title="Customer Tenure Distribution",
        barmode="group",
        color_discrete_map={
            "Yes": "#EF4444",
            "No": "#14B8A6"
        }
    )

    right.plotly_chart(fig)

# MODEL PERFORMANCE
with model_tab:

    st.subheader(package["model_name"])

    metrics = package["metrics"]

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    c2.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    c3.metric("Precision", f"{metrics['precision']:.2%}")
    c4.metric("Recall", f"{metrics['recall']:.2%}")
    c5.metric("F1-Score", f"{metrics['f1']:.2%}")

    st.info(
        f"Optimized classification threshold: "
        f"{package['threshold']:.2%}"
    )

    st.subheader("Model Comparison")

    comparison = pd.read_csv(
        BASE / "Results/model_comparison.csv"
    )

    st.dataframe(comparison.round(4), hide_index=True)

    st.subheader("Predictive Feature Importance")

    importance = pd.read_csv(
        BASE / "Results/feature_importance.csv"
    ).head(10)

    fig = px.bar(
        importance.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        color_discrete_sequence=["#2563EB"]
    )

    fig.update_layout(
        xaxis_title="Mean Decrease in ROC-AUC",
        yaxis_title=None
    )

    st.plotly_chart(fig)

    st.caption(
        "Feature importance measures predictive relevance, "
        "not causal effects."
    )
    # AI CHURN PREDICTOR
with predictor_tab:

    st.subheader("Predict Customer Churn")
    st.caption("Enter a customer profile to assess potential churn risk.")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### Customer Profile")

        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])

        tenure = st.slider(
            "Customer Tenure (Months)", 0, 72, 6
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

    with c2:
        st.markdown("### Subscribed Services")

        phone = st.selectbox("Phone Service", ["Yes", "No"])

        if phone == "Yes":
            multiple = st.selectbox("Multiple Lines", ["No", "Yes"])
        else:
            multiple = "No phone service"

        internet = st.selectbox(
            "Internet Service",
            ["Fiber optic", "DSL", "No"]
        )

        services = {}

        for service in [
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies"
        ]:
            if internet == "No":
                services[service] = "No internet service"
            else:
                services[service] = st.selectbox(
                    service, ["No", "Yes"]
                )

    with c3:
        st.markdown("### Billing Information")

        billing = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=90.0
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=540.0,
            disabled=(tenure == 0)
        )

    st.divider()

    if st.button("Generate Churn Prediction", type="primary"):

        # Create customer profile
        customer = {
            "gender": gender,
            "SeniorCitizen": int(senior == "Yes"),
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "Contract": contract,
            "PaperlessBilling": billing,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total_charges if tenure > 0 else 0.0,
            **services
        }

        # Match the model's feature columns
        customer_df = pd.DataFrame(
            [customer],
            columns=package["features"]
        )

        # Generate a prediction
        probability = float(
            package["model"].predict_proba(customer_df)[0, 1]
        )

        threshold = package["threshold"]

        st.subheader("Prediction Results")

        r1, r2 = st.columns(2)

        r1.metric("Estimated Churn Probability", f"{probability:.2%}")
        r2.metric("Classification Threshold", f"{threshold:.2%}")

        st.progress(probability)

        if probability >= threshold:
            st.error("Elevated Churn Risk — Prioritize for Review")
        else:
            st.success("Lower Predicted Churn Risk")

        st.subheader("Suggested Retention Actions")

        if probability >= threshold:

            if contract == "Month-to-month":
                st.write("• Explore suitable long-term contract offers.")

            if tenure <= 12:
                st.write("• Strengthen onboarding and early customer support.")

            if internet == "Fiber optic":
                st.write("• Review service quality and customer satisfaction.")

            if payment == "Electronic check":
                st.write("• Explore convenient alternative payment options.")

            st.write("• Review customer feedback before offering incentives.")

        else:
            st.write("• Maintain service quality and monitor satisfaction.")

        st.caption(
            "Predictions are model-based estimates, not guaranteed outcomes. "
            "Probabilities have not been separately calibrated. "
            "Suggested actions are general business rules, not individual "
            "causal explanations."
        )
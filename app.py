
import streamlit as st

from inference.predict_freight import predict_freight
from inference.predict_invoice_flag import predict_invoice_flag


# Page configuration
st.set_page_config(
    page_title="Invoice Intelligence Portal",
    layout="wide"
)

# Application heading
st.title("Vendor Invoice Intelligence Portal")

st.markdown(
    "Freight Cost Prediction and Invoice Risk Detection"
)

st.divider()

# Sidebar
st.sidebar.title("Module Selection")

selected_model = st.sidebar.radio(
    "Choose Prediction Module",
    [
        "Freight Cost Prediction",
        "Invoice Risk Detection"
    ]
)


# Freight Cost Prediction
if selected_model == "Freight Cost Prediction":

    st.header("Freight Cost Prediction")

    st.write(
        "Predict expected freight cost based on invoice amount."
    )

    with st.form("freight_form"):

        dollars = st.number_input(
            "Invoice Amount ($)",
            min_value=0.0,
            value=10000.0
        )

        submit = st.form_submit_button("Predict Freight Cost")

    if submit:

        prediction = predict_freight(dollars)

        st.success("Prediction completed successfully.")

        st.metric(
            "Predicted Freight Cost",
            f"${prediction:,.2f}"
        )


# Invoice Risk Detection
else:

    st.header("Invoice Risk Detection")

    st.write(
        "Check invoice amount discrepancies and receiving delays."
    )

    with st.form("invoice_form"):

        col1, col2 = st.columns(2)

        with col1:

            invoice_dollars = st.number_input(
                "Invoice Amount ($)",
                min_value=0.0,
                value=5000.0
            )

            total_item_dollars = st.number_input(
                "Total Purchase Amount ($)",
                min_value=0.0,
                value=5000.0
            )

        with col2:

            avg_receiving_delay = st.number_input(
                "Average Receiving Delay (Days)",
                min_value=0.0,
                value=12.0
            )

        submit = st.form_submit_button("Analyze Invoice Risk")

    if submit:

        result = predict_invoice_flag(
            invoice_dollars,
            total_item_dollars,
            avg_receiving_delay
        )

        if result["status"] == "Suspicious Invoice":

            st.error("Suspicious Invoice - Manual Review Required")

            st.write("Reasons for flagging:")

            for reason in result["risk_reasons"]:
                st.write(f"- {reason}")

        else:

            st.success("Normal Invoice")
            st.write("No risk conditions detected.")

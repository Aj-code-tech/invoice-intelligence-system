
def predict_invoice_flag(
    invoice_dollars,
    total_item_dollars,
    avg_receiving_delay
):
    amount_difference = abs(invoice_dollars - total_item_dollars)

    risk_reasons = []

    if amount_difference > 5:
        risk_reasons.append("Invoice amount mismatch exceeds $5")

    if avg_receiving_delay > 10:
        risk_reasons.append("Average receiving delay exceeds 10 days")

    if risk_reasons:
        return {
            "status": "Suspicious Invoice",
            "risk_reasons": risk_reasons
        }

    return {
        "status": "Normal Invoice",
        "risk_reasons": []
    }


if __name__ == "__main__":

    result = predict_invoice_flag(
        invoice_dollars=5000,
        total_item_dollars=5000,
        avg_receiving_delay=12
    )

    print("Invoice Prediction:", result["status"])
    print("Risk Reasons:", result["risk_reasons"])

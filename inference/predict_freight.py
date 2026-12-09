import pandas as pd
import joblib
import os

# Load the trained freight prediction model
model_path = os.path.join(
    os.path.dirname(__file__),
    "..",
    "models",
    "predict_freight_model.pkl"
)

model = joblib.load(model_path)

import pandas as pd

def predict_freight(dollars):
    input_data = pd.DataFrame({
        "Dollars": [dollars]
    })

    predicted_freight = model.predict(input_data)

    return predicted_freight[0]


if __name__ == "__main__":
    invoice_dollars = 10000

    prediction = predict_freight(invoice_dollars)

    print(f"Invoice Amount: ${invoice_dollars}")
    print(f"Predicted Freight Cost: ${prediction:.2f}")


def prepare_data(df):

    # Features used during invoice classification
    features = [
        "invoice_quantity",
        "invoice_dollars",
        "Freight",
        "total_item_quantity",
        "total_item_dollars"
    ]

    # Input features
    X = df[features]

    # Target variable
    y = df["flag_invoice"]

    return X, y

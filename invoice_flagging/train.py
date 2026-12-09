
import os
import joblib
import pandas as pd

from getpass import getpass
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data_preprocessing import prepare_data
from modeling_evaluation import evaluate_models


# 1. Connect to PostgreSQL
password = getpass("Enter PostgreSQL password: ")

url = URL.create(
    drivername="postgresql+psycopg2",
    username="postgres",
    password=password,
    host="localhost",
    port=5432,
    database="inventory_intelligence"
)

engine = create_engine(url)

with engine.connect() as connection:
    result = connection.execute(text("SELECT current_database()"))
    print("Connected database:", result.scalar())


# 2. Load data using original SQL query
query = """
WITH purchase_agg AS (
    SELECT
        p."PONumber",
        COUNT(DISTINCT p."Brand") AS total_brands,
        SUM(p."Quantity") AS total_item_quantity,
        SUM(p."Dollars") AS total_item_dollars,

        AVG(
            CAST(p."ReceivingDate" AS DATE) -
            CAST(p."PODate" AS DATE)
        ) AS avg_receiving_delay

    FROM purchases p
    GROUP BY p."PONumber"
)

SELECT
    vi."PONumber",
    vi."Quantity" AS invoice_quantity,
    vi."Dollars" AS invoice_dollars,
    vi."Freight",

    CAST(vi."InvoiceDate" AS DATE) -
    CAST(vi."PODate" AS DATE) AS days_po_to_invoice,

    CAST(vi."PayDate" AS DATE) -
    CAST(vi."InvoiceDate" AS DATE) AS days_to_pay,

    pa.total_brands,
    pa.total_item_quantity,
    pa.total_item_dollars,
    pa.avg_receiving_delay

FROM vendor_invoice vi

LEFT JOIN purchase_agg pa
    ON vi."PONumber" = pa."PONumber"
"""

df = pd.read_sql_query(query, engine)

print("Rows loaded:", len(df))
print("Columns loaded:", len(df.columns))


# 3. Create invoice risk labels
def create_invoice_risk_label(row):

    if abs(row["invoice_dollars"] - row["total_item_dollars"]) > 5:
        return 1

    if row["avg_receiving_delay"] > 10:
        return 1

    return 0


df["flag_invoice"] = df.apply(create_invoice_risk_label, axis=1)


# 4. Prepare features and target
X, y = prepare_data(df)


# 5. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# 6. Scale features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 7. Train and evaluate model
best_model, grid_search = evaluate_models(
    X_train_scaled,
    X_test_scaled,
    y_train,
    y_test
)


# 8. Save model and scaler
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(
    best_model,
    os.path.join(MODEL_DIR, "predict_flag_invoice.pkl")
)

joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "scaler.pkl")
)

print("Model and scaler saved successfully!")

engine.dispose()

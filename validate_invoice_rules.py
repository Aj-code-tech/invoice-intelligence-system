
import pandas as pd
from getpass import getpass
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

from inference.predict_invoice_flag import predict_invoice_flag


# PostgreSQL connection
password = getpass("Enter PostgreSQL password: ")

connection_url = URL.create(
    drivername="postgresql+psycopg2",
    username="postgres",
    password=password,
    host="localhost",
    port=5432,
    database="inventory_intelligence"
)

engine = create_engine(connection_url)


# Load actual invoice records
query = """
SELECT
    vi."PONumber",
    vi."Dollars" AS invoice_dollars,
    pa.total_item_dollars,
    pa.avg_receiving_delay
FROM vendor_invoice vi
JOIN (
    SELECT
        "PONumber",
        SUM("Dollars") AS total_item_dollars,
        AVG(
            CAST("ReceivingDate" AS DATE) -
            CAST("PODate" AS DATE)
        ) AS avg_receiving_delay
    FROM purchases
    GROUP BY "PONumber"
) pa
ON vi."PONumber" = pa."PONumber"
"""

df = pd.read_sql_query(query, engine)


# Validate predictions against business rules
df["actual_rule_flag"] = (
    (
        abs(df["invoice_dollars"] - df["total_item_dollars"]) > 5
    )
    |
    (df["avg_receiving_delay"] > 10)
).astype(int)

df["predicted_status"] = df.apply(
    lambda row: predict_invoice_flag(
        row["invoice_dollars"],
        row["total_item_dollars"],
        row["avg_receiving_delay"]
    )["status"],
    axis=1
)

df["predicted_flag"] = (
    df["predicted_status"] == "Suspicious Invoice"
).astype(int)


# Display validation results
print("\nTotal records tested:", len(df))

print("\nRule-based validation accuracy:")
print(
    (df["actual_rule_flag"] == df["predicted_flag"]).mean() * 100,
    "%"
)

print("\nPrediction distribution:")
print(df["predicted_status"].value_counts())

print("\nSample predictions:")
print(df.head(10)[[
    "PONumber",
    "invoice_dollars",
    "total_item_dollars",
    "avg_receiving_delay",
    "predicted_status"
]])

engine.dispose()

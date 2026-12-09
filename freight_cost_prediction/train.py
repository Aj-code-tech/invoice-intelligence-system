
import os
import joblib
import pandas as pd

from getpass import getpass
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sklearn.model_selection import train_test_split

from data_preprocessing import prepare_data
from modeling_evaluation import evaluate_models


# Connect to PostgreSQL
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

# Load vendor invoice data
df = pd.read_sql_query(
    "SELECT * FROM vendor_invoice",
    engine
)

print("Data loaded successfully:", df.shape)

# Prepare data
X, y = prepare_data(df)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train and evaluate models
best_model, results = evaluate_models(
    X_train, X_test, y_train, y_test
)

# Save the best model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

model_path = os.path.join(
    MODEL_DIR,
    "predict_freight_model.pkl"
)

joblib.dump(best_model, model_path)

print("\nBest model saved successfully!")
print("Model path:", model_path)

engine.dispose()

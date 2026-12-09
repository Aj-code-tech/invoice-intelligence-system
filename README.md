
# Vendor Invoice Intelligence System 

Live Link - https://invoice-intelligence-system-vs4rjvhgdx6oo8ckb4nrwv.streamlit.app/

An intelligent invoice analysis application that combines Machine Learning-based freight cost prediction with rule-based invoice risk detection to help identify potential billing discrepancies and receiving delays.

## Project Overview

The Vendor Invoice Intelligence System analyzes vendor invoice and purchase data stored in PostgreSQL.

It provides two main functionalities:

1. **Freight Cost Prediction:** Uses a trained Linear Regression model to estimate freight costs based on invoice amounts.
2. **Invoice Risk Detection:** Applies business rules to identify potentially suspicious invoices based on purchase amount discrepancies and average receiving delays.

## Key Features

- PostgreSQL database integration.
- Invoice data preprocessing and analysis.
- Freight cost prediction using Linear Regression.
- Invoice risk detection using business rules.
- Explanation of risk conditions for flagged invoices.
- Interactive Streamlit dashboard.
- Validation against 5,543 invoice records.

## Technology Stack

- Python
- PostgreSQL
- Pandas
- NumPy
- Scikit-learn
- SQLAlchemy
- Joblib
- Streamlit
- Matplotlib
- Seaborn

## Invoice Risk Detection Rules

An invoice is flagged for manual review if either condition is satisfied:

- Invoice amount differs from the total purchase amount by more than $5.
- Average receiving delay exceeds 10 days.

Otherwise, the invoice is classified as normal.

## Project Results

### Freight Cost Prediction

Three regression algorithms were evaluated:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Linear Regression achieved the best performance:

| Metric | Result |
|---|---:|
| MAE | 24.11 |
| RMSE | 124.72 |
| R² Score | 0.9699 |

### Invoice Risk Detection

The rule-based detection system was validated against 5,543 invoice records.

| Result | Count |
|---|---:|
| Total invoices | 5,543 |
| Normal invoices | 3,693 |
| Suspicious invoices | 1,850 |
| Rule agreement | 100% |

**Note:** The 100% agreement measures consistency with the defined business rules, not independently verified fraud-detection accuracy.

## Project Structure

```text
invoice intelligence system/
│
├── data/
│   └── inventory.db
│
├── freight_cost_prediction/
│   ├── data_preprocessing.py
│   ├── modeling_evaluation.py
│   └── train.py
│
├── invoice_flagging/
│   ├── data_preprocessing.py
│   ├── modeling_evaluation.py
│   └── train.py
│
├── inference/
│   ├── predict_freight.py
│   └── predict_invoice_flag.py
│
├── models/
│   ├── predict_freight_model.pkl
│   ├── predict_flag_invoice.pkl
│   └── scaler.pkl
│
├── notebooks/
│   ├── 01_Database_Migration.ipynb
│   ├── data_cleaning.ipynb
│   ├── freight_cost_prediction.ipynb
│   └── Invoice Flagging.ipynb
│
├── images/
│
├── app.py
├── validate_invoice_rules.py
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd "invoice intelligence system"
```

### 2. Install dependencies

```bash
pip install pandas numpy scipy scikit-learn sqlalchemy psycopg2-binary matplotlib seaborn joblib streamlit
```

### 3. Configure PostgreSQL

Create a PostgreSQL database named:

```text
inventory_intelligence
```

Import the required tables:

- purchases
- purchase_prices
- vendor_invoice
- begin_inventory
- end_inventory

Update database connection details in the relevant scripts if necessary.

### 4. Run the application

```bash
python -m streamlit run app.py
```

### 5. Validate invoice risk rules

```bash
python validate_invoice_rules.py
```

## Future Improvements

- Integration of verified historical invoice audit labels.
- Advanced invoice anomaly detection.
- Vendor-level risk analysis.
- Automated invoice monitoring and reporting.
- Deployment to a cloud platform.

## Disclaimer

This application identifies potential invoice risks using predefined business rules. A flagged invoice requires manual review and should not automatically be considered fraudulent.


import pandas as pd


def prepare_data(df):
    """
    Prepare invoice data for freight cost prediction.
    """

    # Select input feature and target variable
    df = df[['Dollars', 'Freight']].dropna()

    X = df[['Dollars']]
    y = df['Freight']

    return X, y

import pandas as pd

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    mapping = {'Yes':1, 'No':0}
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].replace(mapping)
    return df

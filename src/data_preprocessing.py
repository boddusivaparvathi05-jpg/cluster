import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess_data(filepath):
    df = pd.read_csv(filepath)

    le = LabelEncoder()
    df["Gender"] = le.fit_transform(df["Gender"])

    features = df[["Age","Annual Income (k$)","Spending Score (1-100)"]]

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(features)

    return df, scaled_data
import os
import joblib
import pandas as pd

from preprocess import build_preprocessor

from sklearn.model_selection import train_test_split

df = pd.read_csv("../data/sample_data.csv")

X = df.drop("Purchased", axis=1)
y = df["Purchased"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

preprocessor = build_preprocessor()

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

os.makedirs("../models", exist_ok=True)

joblib.dump(
    preprocessor,
    "../models/preprocessor.pkl"
)

print("Preprocessor saved successfully")
print("Train Shape :", X_train_processed.shape)
print("Test Shape :", X_test_processed.shape)
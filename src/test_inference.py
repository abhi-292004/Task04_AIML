import joblib
import pandas as pd

preprocessor = joblib.load("../models/preprocessor.pkl")

sample = pd.DataFrame({
    "Age":[29],
    "Salary":[48000],
    "City":["Nagpur"]
})

result = preprocessor.transform(sample)

print(result)
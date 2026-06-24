import pandas as pd
import joblib

preprocessor = joblib.load("../models/preprocessor.pkl")

sample = pd.DataFrame({
    "Pclass": [3],
    "Sex": ["male"],
    "Age": [28],
    "SibSp": [0],
    "Parch": [0],
    "Fare": [15.5],
    "Embarked": ["S"]
})

result = preprocessor.transform(sample)

print("Transformed Data:")
print(result)
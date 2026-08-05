import joblib
import numpy as np

# Load Model
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Example Input
sample = np.array([[5000,1,0,1,2]])

sample = scaler.transform(sample)

prediction = model.predict(sample)

if prediction[0] == 1:
    print("Fraud Transaction")
else:
    print("Safe Transaction")
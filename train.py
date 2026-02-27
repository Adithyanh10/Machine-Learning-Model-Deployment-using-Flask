from sklearn.linear_model import LogisticRegression
import numpy as np
import joblib

# Sample data
cgpa = np.array([[5],[6],[7],[8],[9]])
placement = [0,0,1,1,1]

model = LogisticRegression()
model.fit(cgpa, placement)

joblib.dump(model,"model.pkl")

print("Model trained & saved")
from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return "Server Running ✅"

@app.route("/predict")
def predict():
    cgpa = float(request.args.get("cgpa"))
    result = model.predict([[cgpa]])[0]

    if result == 1:
        status = "Placed"
    else:
        status = "Not Placed"

    return jsonify({"Result": status})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
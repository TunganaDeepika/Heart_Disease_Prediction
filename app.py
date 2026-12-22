from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model & scaler
model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_data = [
            float(request.form['age']),
            float(request.form['sex']),
            float(request.form['cp']),
            float(request.form['trestbps']),
            float(request.form['chol']),
            float(request.form['fbs']),
            float(request.form['restecg']),
            float(request.form['thalach']),
            float(request.form['exang']),
            float(request.form['oldpeak']),
            float(request.form['slope']),
            float(request.form['ca']),
            float(request.form['thal'])
        ]

        input_array = np.array(input_data).reshape(1, -1)
        input_scaled = scaler.transform(input_array)

        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        # Final Logic
        if prediction == 1:
            disease = "YES"

            if probability < 0.3:
                risk = "Low Risk"
            elif probability < 0.6:
                risk = "Medium Risk"
            else:
                risk = "High Risk"
        else:
            disease = "NO"
            risk = "No Risk"

        return render_template("result.html",
                               disease=disease,
                               risk=risk)

    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)
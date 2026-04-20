from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Save the trained model and column structure
model = joblib.load('car_price_model.pkl')
model_columns = joblib.load('model_columns.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from form
        year = int(request.form['year'])
        kms = int(request.form['kms'])
        company = request.form['company']
        car_model = request.form['model']
        fuel = request.form['fuel']

        # Create DataFrame with all columns as training
        input_data = pd.DataFrame([[year, kms, company, car_model, fuel]], columns=['Year', 'Kms_Driven', 'Company', 'model' , 'Fuel_Type'])
         # One-hot encode
        input_data = pd.get_dummies(input_data)
        input_data = input_data.reindex(columns=model_columns, fill_value=0)
         # Predict
        prediction = model.predict(input_data)[0]

        return render_template('index.html', prediction_text=f"Predicted Car Price: ₹{prediction:,.2f}")

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {e}")

if __name__ == '__main__':
    app.run(debug=True, port=5050)

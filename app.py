from flask import Flask, request, render_template
import pickle
import pandas as pd
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load the trained model and preprocessor
model = pickle.load(open('model/rf_model.pkl', 'rb'))
preprocessor = pickle.load(open('model/preprocessor.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract input values from form
        input_data = {
            'person_age': float(request.form['person_age']),
            'person_income': float(request.form['person_income']),
            'person_emp_exp': float(request.form['person_emp_exp']),
            'loan_amnt': float(request.form['loan_amnt']),
            'loan_int_rate': float(request.form['loan_int_rate']),
            'loan_percent_income': float(request.form['loan_percent_income']),
            'cb_person_cred_hist_length': float(request.form['cb_person_cred_hist_length']),
            'credit_score': float(request.form['credit_score']),
            'person_gender': request.form['person_gender'].lower(),
            'person_education': request.form['person_education'],
            'previous_loan_defaults_on_file': request.form['previous_loan_defaults_on_file'].lower(),
            'person_home_ownership': request.form['person_home_ownership'].lower(),
            'loan_intent': request.form['loan_intent'].lower()
        }

        # Create a DataFrame for input data
        input_df = pd.DataFrame([input_data])

        # Ensure all categories match preprocessor expectations
        input_df.replace({
            'person_gender': {'male': 'male', 'female': 'female'},
            'person_education': {
                'high school': 'High School',
                'associate': 'Associate',
                'bachelor': 'Bachelor',
                'master': 'Master',
                'doctorate': 'Doctorate'
            },
            'previous_loan_defaults_on_file': {'yes': 'Yes', 'no': 'No'},
            'person_home_ownership': {'rent': 'RENT', 'own': 'OWN', 'mortgage': 'MORTGAGE', 'other': 'OTHER'},
            'loan_intent': {
                'personal': 'PERSONAL',
                'education': 'EDUCATION',
                'medical': 'MEDICAL',
                'venture': 'VENTURE',
                'home improvement': 'HOMEIMPROVEMENT',
                'debt consolidation': 'DEBTCONSOLIDATION'
            }
        }, inplace=True)

        # Preprocess input data
        input_transformed = preprocessor.transform(input_df)

        # Make prediction
        prediction = model.predict(input_transformed)[0]
        result = 'YES' if prediction == 1 else 'NO'

        return render_template('index.html', prediction_text=f'Prediction: {result}')
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)

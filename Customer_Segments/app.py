from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        annual_income = float(request.form['annual_income'])
        spending_score = float(request.form['spending_score'])
        features = np.array([[annual_income, spending_score]])
        prediction = model.predict(features)[0]
        return render_template('index.html',
                               prediction_text=f'Customer belongs to Cluster {prediction + 1}')
    except Exception as e:
        return render_template('index.html',
                               prediction_text=f'Error: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True)

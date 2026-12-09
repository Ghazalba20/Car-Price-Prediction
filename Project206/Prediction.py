from joblib import load
import pandas as pd

# Load model and preprocessor
loaded_model = load('Bama_Model.joblib')
loaded_preprocessor = load('Bama_Preprocessor.joblib')

# Get user inputs
karkard = float(input('Karkard (km): '))
year = int(input('Year: '))

model = input('Model: ')
title = input('Title: ')
rang = input('Rang: ')
location = input('Location: ')

# Create new data
new_data = pd.DataFrame([{
    'karkard': karkard,
    'year': year,
    'model': model,
    'title': title,
    'rang': rang,
    'location': location
}])

# Preprocessing
new_data_scaled = loaded_preprocessor.transform(new_data)

# Prediction
result = loaded_model.predict(new_data_scaled)

print('Predicted Price:', result[0], 'Toman')
from joblib import load
import pandas as pd

# Load model and preprocessor
path=r'C:\Users\Lenovo\PycharmProjects\Project206\Bama_Model_Final.joblib'
loaded_model = load(path)
path2=r"C:\Users\Lenovo\PycharmProjects\Project206\Bama_Preprocessor.joblib"
loaded_preprocessor = load(path2)

# Get user inputs
karkard = float(input('Karkard (km): '))
year = int(input('Year: '))

model = input('Model (e.g. تیپ 2): ')
title = input('Title (e.g. پژو، 206): ')
rang = input('Rang badane (e.g. سفید, مشکی, نوک مدادی): ')
rang_khodro = input('Rang khodro/dakhel (e.g. مشکی) [Enter = نامشخص]: ')

if rang_khodro.strip() == '':
    rang_khodro = 'نامشخص'

# Create new data
new_data = pd.DataFrame([{
    'karkard': karkard,
    'year': year,
    'model': model,
    'title': title,
    'rang': rang,
    'rang_khodro': rang_khodro
}])

# Preprocessing
new_data_scaled = loaded_preprocessor.transform(new_data)

# Prediction
result = loaded_model.predict(new_data_scaled)

print('Predicted Price:', round(result[0]), 'Toman')
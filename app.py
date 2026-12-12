import joblib
import numpy as np
import pandas as pd
import streamlit as st

saved = joblib.load('model.pkl')
model = saved['model']
scaler = saved['scaler']
city_encoder = saved['city_encoder']
posted_encoder = saved['posted_encoder']

st.title('House Price Prediction')

city = st.selectbox('City', city_encoder.classes_)
posted_by = st.selectbox('Posted By', posted_encoder.classes_)
bhk_type = st.selectbox('Type', ['BHK', 'RK'])
bhk = st.number_input('Number of Rooms (BHK)', min_value=1, max_value=4, value=2)
area = st.number_input('Area (sq ft)', min_value=375, max_value=5400, value=1200)
under_construction = st.checkbox('Under Construction')
rera = st.checkbox('RERA Approved')
resale = st.checkbox('Resale', value=True)

if st.button('Predict Price'):
    city_code = city_encoder.transform([city])[0]
    location = saved['city_location'].loc[city_code]

    row = pd.DataFrame([{
        'POSTED_BY': posted_encoder.transform([posted_by])[0],
        'UNDER_CONSTRUCTION': int(under_construction),
        'RERA': int(rera),
        'BHK_NO.': bhk,
        'BHK_OR_RK': 1 if bhk_type == 'BHK' else 0,
        'SQUARE_FT': np.log1p(area),
        'RESALE': int(resale),
        'LATITUDE': location['LATITUDE'],
        'LONGITUDE': location['LONGITUDE'],
        'CITY': city_code
    }])[saved['columns']]

    log_price = model.predict(scaler.transform(row))[0]
    st.success(f'Estimated Price: ₹ {np.expm1(log_price):.2f} Lakhs')
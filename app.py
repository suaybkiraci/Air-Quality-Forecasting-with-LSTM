import streamlit as st
import numpy as np
import requests

st.title("Air Quality Prediction")
st.markdown("This application predicts the nitrogen dioxide (NO2) levels in cities based on environmental factors using a pre-trained LSTM model.")

if st.button("Predict with sample Data"):
    # sample input data: 72 time steps x 7 features
    try:
        X_test = np.load('X_test.npy')  # shape (72, 7)
        sample = X_test[0].tolist()

        response = requests.post("http://localhost:8000/predict", json={"sequence": sample})

        if response.status_code == 200:
            result = response.json()
            st.success(f"Predicted NO2 Level: {result['predicted_NO2']:.2f} µg/m³")

        else:
            st.error(f"Failed to get prediction from the server. Status code: {response.status_code}")
    except Exception as e:
        st.error(f"An error occurred: {e}")

with st.expander("Generate your own input data"):
    st.markdown("You can input your own sequence of environmental factors to get a NO2 level prediction. The input should be a 72x7 matrix representing 72 time steps and 7 features.")

    custom_input = st.text_area("Input your sequence in json format:")

    if st.button("Predict with custom Data"):
        try:
            seq = eval(custom_input)
            response = requests.post("http://localhost:8000/predict", json={"sequence": seq})

            if response.status_code == 200:
                result = response.json()
                st.success(f"Predicted NO2 Level: {result['predicted_NO2']:.2f} µg/m³")

            else:
                st.error(f"Failed to get prediction from the server. Status code: {response.status_code}")
        except Exception as e:
            st.error(f"An error occurred: {e}")

with st.expander("Generate Data Template"):
    st.markdown("Here is a sample template for the input data (72 time steps x 7 features):")
    sample_template = np.random.rand(72, 7).tolist()
    st.code(sample_template, language='json')

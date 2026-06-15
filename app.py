import streamlit as st
import pandas as pd
import numpy as np
import joblib

from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="Tesla Stock Prediction",
    page_icon="📈"
)

@st.cache_resource
def load_files():

    model = load_model(
        "models/gru_stock_model.keras"
    )

    scaler = joblib.load(
        "models/scaler.pkl"
    )

    return model, scaler

model, scaler = load_files()

st.title(
    "📈 Tesla Stock Price Prediction using GRU"
)

uploaded_file = st.file_uploader(
    "Upload Tesla Stock CSV",
    type=["csv"]
)

if uploaded_file:

    df = pd.read_csv(
        uploaded_file
    )

    st.subheader(
        "Dataset Preview"
    )

    st.dataframe(
        df.head()
    )

    close_data = df["Close"].values

    close_data = close_data.reshape(
        -1,
        1
    )

    scaled_data = scaler.fit_transform(
        close_data
    )

    window_size = 60

    X = []

    for i in range(
        window_size,
        len(scaled_data)
    ):

        X.append(
            scaled_data[
                i-window_size:i
            ]
        )

    X = np.array(X)

    prediction = model.predict(
        X[-1:]
    )

    prediction = scaler.inverse_transform(
        prediction
    )

    st.success(

        f"Predicted Next Closing Price: ${prediction[0][0]:.2f}"

    )

    st.line_chart(
        df["Close"]
    )
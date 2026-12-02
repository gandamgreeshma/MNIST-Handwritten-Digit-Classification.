
import streamlit as st
import numpy as np
import joblib
from PIL import Image

model = joblib.load("mnist_digit_classifier.pkl")

st.set_page_config(page_title="MNIST Digit Recognition", page_icon="🔢")

st.title("MNIST Handwritten Digit Classification")
st.write("Upload a handwritten digit image (0–9)")

def preprocess_image(image):
    image = image.convert("L")
    img_array = np.array(image)

    if np.mean(img_array) > 127:
        img_array = 255 - img_array

    image = Image.fromarray(img_array)
    image = image.resize((28, 28))

    img_array = np.array(image).astype("float32") / 255.0
    img_array = img_array.reshape(1, 784)

    return img_array, image

uploaded_file = st.file_uploader(
    "Choose a handwritten digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width=250)

    processed_data, processed_image = preprocess_image(image)

    st.image(processed_image, caption="Preprocessed Image", width=200)

    if st.button("Predict Digit"):
        prediction = model.predict(processed_data)
        st.success(f"Predicted Digit: {prediction[0]}")

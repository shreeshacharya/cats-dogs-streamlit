import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("cats_vs_dogs_cnn.h5")

st.title("🐱🐶 Cat vs Dog Image Classifier")
st.write("Upload an image and the model will predict whether it is a cat or a dog.")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

def predict_image(img):
    img = img.resize((64, 64))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    score = model.predict(img_array)[0][0]
    label = "Dog" if score > 0.5 else "Cat"
    confidence = score if label == "Dog" else 1 - score

    return label, confidence

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    label, confidence = predict_image(image)

    st.subheader(f"Prediction: {label}")
    st.write(f"Confidence: {confidence:.2f}")

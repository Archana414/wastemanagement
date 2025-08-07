import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the saved model
model = tf.keras.models.load_model("waste_classifier_model.h5")

# Set image size consistent with training
IMZ_SIZE = 128

# Define class labels (update as per your dataset)
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'plastic']

# Streamlit UI
st.title("Waste Classification App ♻")
st.write("Upload an image and let the AI predict the waste type.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Uploaded Image', use_column_width=True)

    # Preprocess image
    img_array = np.array(image.resize((IMZ_SIZE, IMZ_SIZE))) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(predictions)]
    confidence = np.max(predictions)

    st.markdown(f"### Prediction: {predicted_class}")
    st.markdown(f"*Confidence:* {confidence:.2f}")
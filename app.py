import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np

# Load the trained model
model = tf.keras.models.load_model("models/handwritten_model.keras")

# Page settings
st.set_page_config(page_title="Handwritten Character Recognition", page_icon="✍️")

st.title("✍️ Handwritten Character Recognition")
st.write("Upload a handwritten digit image (0-9) and the model will predict it.")

# Upload image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")
    image = ImageOps.invert(image)
    image = image.resize((28, 28))

    st.image(image, caption="Uploaded Image", width=200)

    img = np.array(image).astype("float32") / 255.0
    img = img.reshape(1, 28, 28)

    prediction = model.predict(img)
    digit = np.argmax(prediction)

    st.success(f"Predicted Digit: {digit}")

    st.write("Prediction Confidence")
    st.bar_chart(prediction[0])
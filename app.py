import streamlit as st
import numpy as np
from keras.models import load_model
from PIL import Image, ImageOps
# Load model
model = load_model('mnist_ann_model.h5')
st.title("Handwritten Digit Recognition using ANN")
st.write("Upload an image of a handwritten digit (0–9) to see the prediction.")
uploaded_file = st.file_uploader(
    "Upload Digit Image...", type=["png", "jpg", "jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('L')  # Convert to grayscale
    st.image(image, caption='Uploaded Digit', use_column_width=True)
# Resize to 28x28
    image = ImageOps.fit(image, (28, 28), Image.Resampling.LANCZOS)
# Normalize
    img_array = np.array(image) / 255.0
    img_array = img_array.reshape(1, 28, 28)
# Predict
    prediction = model.predict(img_array)
    result = np.argmax(prediction)
    st.write(f"### Predicted Digit: {result}")
# Show confidence for each digit
    st.subheader("Model Confidence:")
    st.bar_chart(prediction[0])

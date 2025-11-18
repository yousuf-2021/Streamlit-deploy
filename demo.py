import streamlit as st
from PIL import Image, ImageOps
import numpy as np
from tensorflow.keras.models import load_model

st.title("Handwritten Digit Recognition (MNIST)")

# Load your trained Dense model (flattened 28x28)
model = load_model("mnist_model.keras")

# File uploader
uploaded_file = st.file_uploader("Upload a 28x28 handwritten digit image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Open and display the uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_container_width=True)

    
    # Preprocess the image
    img = img.convert("L")  # convert to grayscale
    img = ImageOps.fit(img, (28, 28), method=Image.LANCZOS)
    arr = np.array(img).astype("float32")
    
    # Invert colors if background is white
    if arr.mean() > 127:
        arr = 255 - arr
    
    # Normalize to [0,1]
    arr = arr / 255.0
    
    # Flatten for Dense model
    img_array = arr.reshape(1, 784)
    
    # Predict
    pred = model.predict(img_array)
    digit = np.argmax(pred)
    confidence = np.max(pred)
    
    st.success(f"Predicted Digit: {digit}")
    st.info(f"Confidence: {confidence*100:.2f}%")
from tensorflow.keras.models import load_model

# Load the saved model
model = load_model("mnist_model.keras")

# Check model summary (optional)
model.summary()

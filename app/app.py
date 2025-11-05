import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

st.title("🧠 Brain Tumor Detection App")

model = load_model("../model/brain_tumor_model.h5")

uploaded = st.file_uploader("Upload MRI Image", type=["jpg","jpeg","png"])

if uploaded:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    
    st.image(img, caption="Uploaded MRI", width=300)
    
    img_resized = cv2.resize(img, (128,128))
    img_resized = img_resized.reshape(1,128,128,1) / 255.0

    pred = model.predict(img_resized)

    if pred > 0.5:
        st.error("🧠 Tumor Detected")
    else:
        st.success("✅ No Tumor Detected")

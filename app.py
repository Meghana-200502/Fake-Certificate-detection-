import os
import cv2
import streamlit as st
from tensorflow.keras.models import load_model

from utils import (
    preprocess_image,
    find_last_conv_layer,
    make_gradcam_heatmap,
    overlay_heatmap,
    draw_suspicious_region
)

MODEL_PATH = "model/mobilenet_model.h5"

st.set_page_config(page_title="Fake Certificate Detector", layout="wide")
st.title("Fake Certificate Detection")
st.write("Upload a certificate image to check whether it is Real or Fake and highlight the suspicious region.")

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)

model = get_model()

try:
    LAST_CONV_LAYER = find_last_conv_layer(model)
except Exception as e:
    st.error(f"Could not find convolution layer: {e}")
    st.stop()

uploaded_file = st.file_uploader("Upload Certificate Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    original_img, input_arr = preprocess_image(uploaded_file)

    pred = model.predict(input_arr)[0][0]

    # For alphabetical folders:
    # fake -> 0
    # real -> 1
    if pred >= 0.5:
        label = "Real"
        confidence = pred
    else:
        label = "Fake"
        confidence = 1 - pred

    heatmap = make_gradcam_heatmap(input_arr, model, LAST_CONV_LAYER)
    overlay_img, resized_heatmap = overlay_heatmap(original_img, heatmap)
    boxed_img, mask = draw_suspicious_region(original_img, resized_heatmap)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(original_img, use_container_width=True)

    with col2:
        st.subheader("Prediction")
        if label == "Fake":
            st.error(f"Certificate is {label}")
        else:
            st.success(f"Certificate is {label}")

        st.write(f"Confidence: {confidence:.2%}")

    st.subheader("Tampering Heatmap")
    st.image(cv2.cvtColor(overlay_img, cv2.COLOR_BGR2RGB), use_container_width=True)

    st.subheader("Highlighted Suspicious Region")
    st.image(cv2.cvtColor(boxed_img, cv2.COLOR_BGR2RGB), use_container_width=True)

    with st.expander("View Mask"):
        st.image(mask, clamp=True, use_container_width=True)
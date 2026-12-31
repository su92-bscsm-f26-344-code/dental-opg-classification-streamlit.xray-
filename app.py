import json
import os
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Dental OPG X-Ray AI", page_icon="🦷", layout="wide")
st.markdown('''
<style>
.stApp {
    background: radial-gradient(circle at top, #0f172a 0%, #050811 75%);
    color: #e2e8f0;
}
.hero {
    padding: 22px;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(14,165,233,0.22), rgba(168,85,247,0.18));
    border: 1px solid rgba(56,189,248,0.4);
    box-shadow: 0 0 28px rgba(14,165,233,0.2);
    margin-bottom: 18px;
}
.badge {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 999px;
    background: rgba(56,189,248,0.16);
    border: 1px solid rgba(56,189,248,0.5);
    color: #7dd3fc;
    font-weight: 600;
    font-size: 0.85rem;
}
.card {
    padding: 18px;
    border-radius: 16px;
    background: rgba(15,23,42,0.88);
    border: 1px solid rgba(148,163,184,0.22);
}
</style>
''', unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    with open("class_names.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    class_names = meta["class_names"]
    img_size = tuple(meta["img_size"])

    if os.path.exists("dental_opg_cnn_model.keras"):
        model = tf.keras.models.load_model("dental_opg_cnn_model.keras")
    elif os.path.exists("model_arch.json") and os.path.exists("dental_opg_weights_fp16.weights.h5"):
        with open("model_arch.json", "r", encoding="utf-8") as f:
            model = tf.keras.models.model_from_json(f.read())
        model.load_weights("dental_opg_weights_fp16.weights.h5")
    else:
        raise FileNotFoundError("Model file nahi mili. Repo root mein .keras ya model_arch.json + weights rakhein.")
    return model, class_names, img_size

model, class_names, img_size = load_artifacts()

with st.sidebar:
    st.markdown("### 🦷 Model Info")
    st.write("Dataset: Dental OPG XRAY Dataset")
    st.write("Split: 70% Train / 10% Val / 20% Test")
    st.write("Classes:", ", ".join(class_names))

st.markdown('''
<div class="hero">
  <span class="badge">DENTAL OPG CNN SUITE</span>
  <h1 style="margin:10px 0 4px 0;">Dental OPG X-Ray Classification</h1>
  <p style="margin:0;color:#cbd5e1;">Live CNN inference with exact training labels and zero default fallbacks.</p>
</div>
''', unsafe_allow_html=True)

col1, col2 = st.columns([1, 1.15], gap="large")
with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload Dental OPG X-Ray", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded OPG Radiograph", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    if uploaded is not None:
        arr = np.expand_dims(np.array(image.resize(img_size), dtype=np.float32) / 255.0, axis=0)
        probs = model.predict(arr, verbose=0)[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx]) * 100.0
        st.metric("Predicted Class", class_names[idx], f"{conf:.2f}% confidence")
        st.progress(min(max(conf / 100.0, 0.0), 1.0))
        prob_df = pd.DataFrame({
            "Class": class_names,
            "Probability (%)": [round(float(p) * 100, 2) for p in probs]
        }).sort_values("Probability (%)", ascending=False)
        st.dataframe(prob_df, use_container_width=True, hide_index=True)
        st.bar_chart(prob_df.set_index("Class"))
    else:
        st.info("Left side se Dental OPG X-ray image upload karein.")
    st.markdown("</div>", unsafe_allow_html=True)

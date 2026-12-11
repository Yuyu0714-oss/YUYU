
import streamlit as st
import numpy as np
import joblib
import time

from pathlib import Path
from PIL import Image
from skimage.feature import hog
from skimage.color import rgb2hsv, rgb2gray

BASE = Path(__file__).resolve().parent
OUTPUT = BASE

st.set_page_config(
    page_title="SVM Plant Disease Detection",
    page_icon="🌿"
)

@st.cache_resource
def load_model():
    model_path = OUTPUT / "svm_model.joblib"

    with open(model_path, "wb") as f:
        for i in range(6):
            part = OUTPUT / f"model_part_{i:02d}"
            f.write(part.read_bytes())

    model = joblib.load(model_path)
    classes = np.load(OUTPUT / "classes.npy")

    return model, classes

model, classes = load_model()

# HSV + HOG 特徵提取
def extract_features(image):

    image = image.convert("RGB")

    rgb = np.asarray(
        image.resize((256, 256))
    ) / 255.0

    hsv = rgb2hsv(rgb)

    hist, _ = np.histogramdd(
        hsv.reshape(-1, 3),
        bins=(8, 8, 8),
        range=((0, 1), (0, 1), (0, 1))
    )

    hist = hist.flatten()
    hist = hist / (hist.sum() + 1e-8)

    small = np.asarray(
        image.resize((64, 64))
    ) / 255.0

    gray = rgb2gray(small)

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return np.concatenate(
        [hist, hog_features]
    ).astype(np.float32)


st.title("🌿 Plant Disease Detection")
st.subheader("RBF SVM Model")

st.write(
    "HSV + HOG + StandardScaler + PCA + SVM"
)

st.metric("Test Accuracy", "93.52%")

uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        width=300
    )

    if st.button("Predict"):

        start = time.perf_counter()

        features = extract_features(image)
        features = features.reshape(1, -1)

        prediction = model.predict(features)[0]

        elapsed = time.perf_counter() - start

        result = str(classes[int(prediction)])

        st.success("Prediction completed!")

        st.subheader("Prediction Result")

        st.write(
            result.replace("___", " — ")
                  .replace("_", " ")
        )

        st.metric(
            "Processing Time",
            f"{elapsed * 1000:.2f} ms"
        )

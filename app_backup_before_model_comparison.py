import io
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from gtts import gTTS

from src.features import extract_raw_hand_landmarks
from src.model_loader import SignModelLoader
from src.hand_crop import crop_hand_for_asl

st.set_page_config(
    page_title="Global AI Sign Language Translator",
    page_icon="🤟",
    layout="wide"
)

@st.cache_resource
def load_models():
    return SignModelLoader()

models = load_models()

st.title("🤟 Global AI Sign Language Translator")
st.caption("BdSL + ASL | AI Sign Recognition MVP")

language = st.selectbox("Choose Sign Language", ["BdSL", "ASL"])

mode = "alphabet"
if language == "BdSL":
    mode = st.radio(
        "Recognition Mode",
        ["alphabet", "digits"],
        format_func=lambda x: "Alphabet" if x == "alphabet" else "Digits",
        horizontal=True
    )

st.divider()

picture = st.camera_input("Show your hand sign and capture")

if "sentence" not in st.session_state:
    st.session_state.sentence = ""

if picture:
    image = Image.open(picture).convert("RGB")

    if language == "ASL":
        image.save("debug_camera_original.jpg")
        hand_image = crop_hand_for_asl(image)

        if hand_image is None:
            st.error("No hand detected. Keep your hand clearly visible.")
            result = None
        else:
            hand_image.save("debug_hand_crop.jpg")
            st.image(hand_image, caption="Detected Hand Crop", width=250)
            result = models.predict_asl_image(hand_image)
    else:
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        raw_landmarks = extract_raw_hand_landmarks(frame)

        if raw_landmarks is None:
            st.error("No hand detected. Improve lighting and try again.")
            result = None
        else:
            result = models.predict_bdsl(raw_landmarks, mode)

    if result is not None:
        label = result["label"]
        confidence = result["confidence"]

        digit_map = {
            "sign00": "০", "sign01": "১",
            "sign02": "২", "sign03": "৩",
            "sign04": "৪", "sign05": "৫",
            "sign06": "৬", "sign07": "৭",
            "sign08": "৮", "sign09": "৯"
        }

        display_label = (
            digit_map.get(label, label)
            if language == "BdSL" and mode == "digits"
            else label
        )

        st.subheader("Prediction")
        st.title(display_label)
        st.metric("Model Confidence", f"{confidence:.1%}")

        if st.button("Add to Sentence"):
            st.session_state.sentence += display_label
            st.rerun()

st.divider()
st.subheader("Sentence Builder")

st.text_area(
    "Your translated sentence",
    key="sentence",
    height=120
)

col1, col2 = st.columns(2)

with col1:
    if st.button("Speak Sentence"):
        if st.session_state.sentence.strip():
            try:
                speech_language = "bn" if language == "BdSL" else "en"
                audio = gTTS(
                    text=st.session_state.sentence,
                    lang=speech_language
                )
                buffer = io.BytesIO()
                audio.write_to_fp(buffer)
                st.audio(buffer.getvalue(), format="audio/mp3")
            except Exception as exc:
                st.error(f"Speech error: {exc}")
        else:
            st.warning("Add signs to your sentence first.")

with col2:
    if st.button("Clear Sentence"):
        st.session_state.sentence = ""
        st.rerun()

st.caption(
    "Current version: single-image sign recognition. "
    "Continuous video translation and sentence-level AI translation "
    "are not yet integrated."
)

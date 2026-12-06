
import io
import base64

import cv2
import numpy as np
import streamlit as st

from PIL import Image
from gtts import gTTS

from src.features import extract_raw_hand_landmarks
from src.model_loader import SignModelLoader
from src.asl_experiment_predictor import ASLExperimentPredictor


st.set_page_config(
    page_title="Global AI Sign Language Translator",
    page_icon="🤟",
    layout="wide"
)


@st.cache_resource
def load_models():
    return SignModelLoader()


@st.cache_resource
def load_experiment_model():
    return ASLExperimentPredictor()


models = load_models()


st.title("🤟 Global AI Sign Language Translator")
st.caption("BdSL + ASL | AI Sign Recognition MVP")


language = st.selectbox(
    "Choose Sign Language",
    ["BdSL", "ASL"]
)

mode = "alphabet"

if language == "BdSL":
    mode = st.radio(
        "Recognition Mode",
        ["alphabet", "digits"],
        format_func=lambda x: (
            "Alphabet" if x == "alphabet" else "Digits"
        ),
        horizontal=True
    )


st.divider()


picture = st.camera_input(
    "Show your hand sign and capture"
)


if "sentence" not in st.session_state:
    st.session_state.sentence = ""


if picture:

    image = Image.open(picture).convert("RGB")

    if language == "ASL":

        image.save("debug_camera_original.jpg")

        st.image(
            image,
            caption="Original Webcam Image",
            width=400
        )

        st.subheader("ASL Model Comparison")

        try:

            old_result = models.predict_asl_image(image)

            new_model = load_experiment_model()
            new_result = new_model.predict(image)

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### Original Model")
                st.title(old_result["label"])

                st.metric(
                    "Confidence",
                    f'{old_result["confidence"]:.2%}'
                )

            with col2:

                st.markdown("### Experimental Model")
                st.title(new_result["label"])

                st.metric(
                    "Confidence",
                    f'{new_result["confidence"]:.2%}'
                )

            st.markdown("### Experimental Model Top 5")

            for item in new_result.get("top5", []):

                st.write(
                    f'{item["label"]}: '
                    f'{item["confidence"]:.2%}'
                )

            if old_result["label"] == new_result["label"]:

                st.success(
                    "Both models predict the same sign."
                )

            else:

                st.warning(
                    "Models disagree. More testing is needed."
                )

            result = old_result

        except Exception as exc:

            st.error(f"ASL prediction error: {exc}")
            result = None

    else:

        frame = cv2.cvtColor(
            np.array(image),
            cv2.COLOR_RGB2BGR
        )

        raw_landmarks = extract_raw_hand_landmarks(frame)

        if raw_landmarks is None:

            st.error(
                "No hand detected. Improve lighting and try again."
            )

            result = None

        else:

            result = models.predict_bdsl(
                raw_landmarks,
                mode
            )


    if result is not None:

        label = result["label"]
        confidence = result["confidence"]

        digit_map = {
            "sign00": "০",
            "sign01": "১",
            "sign02": "২",
            "sign03": "৩",
            "sign04": "৪",
            "sign05": "৫",
            "sign06": "৬",
            "sign07": "৭",
            "sign08": "৮",
            "sign09": "৯"
        }

        display_label = (
            digit_map.get(label, label)
            if language == "BdSL" and mode == "digits"
            else label
        )

        st.subheader("Default Prediction")
        st.title(display_label)

        st.metric(
            "Model Confidence",
            f"{confidence:.1%}"
        )

        if st.button("Add to Sentence"):

            st.session_state.sentence += display_label
            st.rerun()


st.divider()


# Sentence Builder

st.subheader("Sentence Builder")

st.text_area(
    "Your translated sentence",
    key="sentence",
    height=120
)


col1, col2 = st.columns(2)


# Text to Speech

with col1:

    if st.button("Speak Sentence"):

        sentence_text = st.session_state.sentence.strip()

        if sentence_text:

            try:

                speech_language = (
                    "bn" if language == "BdSL" else "en"
                )

                audio = gTTS(
                    text=sentence_text,
                    lang=speech_language
                )

                buffer = io.BytesIO()
                audio.write_to_fp(buffer)

                audio_bytes = buffer.getvalue()

                if not audio_bytes:
                    st.error("Audio file is empty.")

                else:

                    audio_base64 = base64.b64encode(
                        audio_bytes
                    ).decode("utf-8")

                    audio_html = f"""
                    <audio controls>
                        <source
                            src="data:audio/mpeg;base64,{audio_base64}"
                            type="audio/mpeg"
                        >
                        Your browser does not support audio.
                    </audio>
                    """

                    st.markdown(
                        audio_html,
                        unsafe_allow_html=True
                    )

                    st.success(
                        "Audio generated successfully!"
                    )

                    st.caption(
                        f"Audio size: {len(audio_bytes)} bytes"
                    )

            except Exception as exc:

                st.error(
                    f"Speech error: {exc}"
                )

        else:

            st.warning(
                "Add signs to your sentence first."
            )


# Clear Sentence

with col2:

    if st.button("Clear Sentence"):

        st.session_state.sentence = ""
        st.rerun()


st.divider()


st.caption(
    "Current version: single-image sign recognition. "
    "Continuous video translation and sentence-level AI "
    "translation are not yet integrated."
)

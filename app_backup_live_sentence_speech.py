import io
import base64
import threading
import time
from collections import deque

import av
import cv2
import numpy as np
import streamlit as st

from PIL import Image
from gtts import gTTS

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    WebRtcMode
)

from src.features import (
    extract_raw_hand_landmarks,
    LiveHandLandmarkExtractor
)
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


# -------------------------------
# Live Camera Processor
# -------------------------------

class LiveSignProcessor(VideoProcessorBase):

    def __init__(self, language, mode, models, asl_model):

        self.language = language
        self.mode = mode
        self.models = models
        self.asl_model = asl_model

        self.extractor = LiveHandLandmarkExtractor()

        self.lock = threading.Lock()
        self.frame_count = 0

        self.recent_predictions = deque(maxlen=7)

        self.latest_label = None
        self.latest_confidence = 0.0
        self.stable_label = None
        self.stable_confidence = 0.0
        self.error = None

    def recv(self, frame):

        image_bgr = frame.to_ndarray(format="bgr24")

        self.frame_count += 1

        # Process every fifth frame to reduce CPU usage.
        if self.frame_count % 10 != 0:
            return frame

        try:

            raw_landmarks = self.extractor.extract(image_bgr)

            if raw_landmarks is None:

                self.recent_predictions.clear()

                with self.lock:
                    self.latest_label = None
                    self.latest_confidence = 0.0
                    self.stable_label = None
                    self.stable_confidence = 0.0
                    self.error = None

                return frame

            if self.language == "BdSL":

                result = self.models.predict_bdsl(
                    raw_landmarks,
                    self.mode
                )

            else:

                image_rgb = cv2.cvtColor(
                    image_bgr,
                    cv2.COLOR_BGR2RGB
                )

                pil_image = Image.fromarray(image_rgb)

                result = self.asl_model.predict(pil_image)

            label = result["label"]
            confidence = result["confidence"]

            self.recent_predictions.append(label)

            stable_label = label
            stable_confidence = confidence

            with self.lock:

                self.latest_label = label
                self.latest_confidence = confidence

                self.stable_label = stable_label
                self.stable_confidence = stable_confidence

                self.error = None

        except Exception as exc:

            with self.lock:
                self.error = str(exc)

        return frame

    def close(self):
        self.extractor.close()


# -------------------------------
# Live Prediction Display
# -------------------------------

@st.fragment(run_every="1s")
def show_live_prediction(ctx, language, mode):

    processor = ctx.video_processor

    if processor is None:
        st.info("Start the camera to see live predictions.")
        return

    with processor.lock:

        label = processor.latest_label
        confidence = processor.latest_confidence

        stable_label = processor.stable_label
        stable_confidence = processor.stable_confidence

        error = processor.error

    # Speak the accumulated sentence 2 seconds after the last sign
    last_sign_time = st.session_state.get("last_sign_time")
    pending_text = st.session_state.get("pending_speech_text", "")
    last_spoken = st.session_state.get("last_auto_spoken_sentence", "")

    if (
        last_sign_time is not None
        and time.time() - last_sign_time >= 2
        and pending_text
        and pending_text != last_spoken
    ):
        try:
            speech_language = "bn" if language == "BdSL" else "en"
            audio = gTTS(text=pending_text, lang=speech_language)
            buffer = io.BytesIO()
            audio.write_to_fp(buffer)
            audio_bytes = buffer.getvalue()

            audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")
            audio_html = f"""
            <audio controls autoplay>
                <source src="data:audio/mpeg;base64,{audio_base64}" type="audio/mpeg">
            </audio>
            """
            st.markdown(audio_html, unsafe_allow_html=True)
            st.session_state.last_auto_spoken_sentence = pending_text
        except Exception as exc:
            st.warning(f"Automatic speech error: {exc}")

    if error:
        st.error(f"Live prediction error: {error}")
        return

    if label is None:
        st.session_state.last_auto_added_sign = None
        st.info("Show your hand clearly to the camera.")
        return

    st.subheader("Live Prediction")

    digit_map = {
        "sign00": "sign00", "sign01": "sign01", "sign02": "sign02",
        "sign03": "sign03", "sign04": "sign04", "sign05": "sign05",
        "sign06": "sign06", "sign07": "sign07", "sign08": "sign08",
        "sign09": "sign09"
    }

    display_label = (
        digit_map.get(label, label)
        if language == "BdSL" and mode == "digits"
        else label
    )

    st.title(display_label)

    st.metric(
        "Confidence",
        f"{confidence:.1%}"
    )

    if stable_label is not None:

        st.success(
            f"Stable sign detected: {stable_label} "
            f"({stable_confidence:.1%})"
        )

        if "last_auto_added_sign" not in st.session_state:
            st.session_state.last_auto_added_sign = None

        if stable_label != st.session_state.last_auto_added_sign:

            st.session_state.sentence += stable_label
            st.session_state.last_auto_added_sign = stable_label
            st.session_state.last_sign_time = time.time()
            st.session_state.pending_speech_text = st.session_state.sentence.strip()

            st.success(f"Automatically added: {stable_label}")
            st.rerun(scope="app")

        else:
            st.caption("This sign was already added.")

    else:
        st.warning("Waiting for a stable prediction...")


# -------------------------------
# Main Application
# -------------------------------

st.title("🤟 Global AI Sign Language Translator")

st.caption(
    "BdSL + ASL | Live Camera Recognition MVP"
)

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


if "sentence" not in st.session_state:
    st.session_state.sentence = ""


live_tab, image_tab = st.tabs([
    "Live Camera",
    "Single Image"
])


# -------------------------------
# Live Camera Tab
# -------------------------------

with live_tab:

    st.subheader("Continuous Sign Recognition")

    st.write(
        "Show one hand sign at a time. "
        "Keep it steady until a stable prediction appears."
    )

    asl_live_model = (
        load_experiment_model()
        if language == "ASL"
        else None
    )

    ctx = webrtc_streamer(
        key="global-sign-live-camera",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: LiveSignProcessor(
            language,
            mode,
            models,
            asl_live_model
        ),
        media_stream_constraints={
            "video": {"width": {"ideal": 320}, "height": {"ideal": 240}, "frameRate": {"ideal": 15}},
            "audio": False
        },
        async_processing=False
    )

    show_live_prediction(
        ctx,
        language,
        mode
    )


# -------------------------------
# Single Image Tab
# -------------------------------

with image_tab:

    st.subheader("Single Image Recognition")

    picture = st.camera_input(
        "Capture a hand sign"
    )

    if picture:

        image = Image.open(picture).convert("RGB")

        if language == "ASL":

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


# -------------------------------
# Sentence Builder
# -------------------------------

st.divider()

st.subheader("Sentence Builder")

st.text_area(
    "Your translated sentence",
    key="sentence",
    height=120
)


col1, col2 = st.columns(2)


# -------------------------------
# Text to Speech
# -------------------------------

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

                st.error(f"Speech error: {exc}")

        else:

            st.warning(
                "Add signs to your sentence first."
            )


# -------------------------------
# Clear Sentence
# -------------------------------

with col2:

    if st.button("Clear Sentence"):

        st.session_state.sentence = ""
        st.rerun()


st.divider()

st.caption(
    "Live mode recognizes repeated static hand signs. "
    "Full sign-language grammar and sentence-level "
    "translation require a separate sequence model."
)

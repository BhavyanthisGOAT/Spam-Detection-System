import streamlit as st
import numpy as np
from PIL import Image
from langdetect import detect, LangDetectException
from deep_translator import GoogleTranslator
import joblib
import re
from datetime import datetime
import hashlib


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Bhavyanth's Spam Protection",
    page_icon="🛡️",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main-title {
    font-size: 42px;
    font-weight: 800;
}

.subtitle {
    font-size: 18px;
    opacity: 0.75;
    margin-bottom: 25px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "processed_ids" not in st.session_state:
    st.session_state.processed_ids = set()


# ============================================================
# LOAD SPAM MODEL
# ============================================================

@st.cache_resource
def load_spam_model():

    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")

    return model, vectorizer


try:

    model, vectorizer = load_spam_model()

except Exception as e:

    st.error("❌ Could not load spam_model.pkl or vectorizer.pkl")
    st.code(str(e))
    st.stop()


# ============================================================
# LOAD EASYOCR
# ============================================================

@st.cache_resource
def load_ocr():
    import easyocr

    return easyocr.Reader(
        ["en", "te"],
        gpu=False
    )




# ============================================================
# LOAD VISUAL AI
# ============================================================

@st.cache_resource
def load_visual_ai():
    from transformers import pipeline

    classifier = pipeline(
        "zero-shot-image-classification",
        model="openai/clip-vit-base-patch32"
    )

    return classifier




# ============================================================
# LANGUAGES
# ============================================================

LANGUAGE_NAMES = {

    "en": "English",
    "te": "Telugu",
    "hi": "Hindi",
    "ta": "Tamil",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "bn": "Bengali",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ur": "Urdu"

}


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🛡️ Bhavyanth\'s Spam Protection'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Multimodal AI spam and threat detection'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🛡️ Security Center")
    st.checkbox("Allow external translation (sends message text to Google)", key="allow_translation")
    st.caption("Educational prototype. Do not upload confidential messages or credentials. Predictions are not proof of safety.")

    st.write(
        "Analyze screenshots or messages using "
        "multiple AI signals."
    )

    st.divider()

    total = len(
        st.session_state.history
    )

    spam_count = sum(
        1
        for item in st.session_state.history
        if item["result"] == "SPAM"
    )

    safe_count = sum(
        1
        for item in st.session_state.history
        if item["result"] == "NOT SPAM"
    )

    st.metric(
        "📨 Messages",
        total
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "🚨 Spam",
            spam_count
        )

    with col2:

        st.metric(
            "✅ Safe",
            safe_count
        )

    st.divider()

    if st.button(
        "🗑️ Clear History",
        use_container_width=True
    ):

        st.session_state.history = []
        st.session_state.processed_ids = set()

        st.rerun()


# ============================================================
# OCR
# ============================================================

def extract_text(image):

    try:

        image = image.convert("RGB")

        image_array = np.array(image)

        results = load_ocr().readtext(
            image_array,
            detail=0,
            paragraph=True
        )

        if not results:

            return ""

        return " ".join(results).strip()

    except Exception as e:

        st.error("❌ OCR failed")
        st.code(str(e))

        return ""


# ============================================================
# VISUAL AI
# ============================================================

def analyze_image_visually(image):

    labels = [

        "a normal personal message screenshot",

        "a spam message screenshot",

        "a prize or lottery message",

        "a promotional advertisement",

        "a banking or payment screenshot",

        "a suspicious message containing a QR code",

        "a login or account verification screen",

        "a normal social media screenshot"

    ]

    try:

        results = load_visual_ai()(
            image,
            candidate_labels=labels
        )

        return results

    except Exception as e:

        st.error(
            "❌ Visual analysis failed"
        )

        st.code(str(e))

        return []


# ============================================================
# VISUAL RISK
# ============================================================

def calculate_visual_risk(results):

    if not results:

        return 0.0

    risk_weights = {

        "a spam message screenshot": 100,

        "a prize or lottery message": 90,

        "a suspicious message containing a QR code": 85,

        "a banking or payment screenshot": 65,

        "a login or account verification screen": 60,

        "a promotional advertisement": 35,

        "a normal social media screenshot": 10,

        "a normal personal message screenshot": 5

    }

    risk = 0.0

    for result in results:

        label = result["label"]

        probability = result["score"]

        weight = risk_weights.get(
            label,
            0
        )

        risk += (
            probability * weight
        )

    return min(
        risk,
        100
    )


# ============================================================
# LANGUAGE DETECTION
# ============================================================

def detect_language(text):

    if not text or len(text.strip()) < 3:

        return "unknown"

    try:

        return detect(text)

    except LangDetectException:

        return "unknown"

    except Exception:

        return "unknown"


# ============================================================
# TRANSLATION
# ============================================================

def translate_to_english(
    text,
    language
):

    if not st.session_state.get("allow_translation", False):
        return text

    if language in [
        "en",
        "unknown"
    ]:

        return text

    try:

        return GoogleTranslator(
            source=language,
            target="en"
        ).translate(text)

    except Exception:

        return text


# ============================================================
# TEXT SPAM MODEL
# ============================================================

def predict_spam(text):

    if not text or not text.strip():

        return None, 0.0, 100.0

    try:

        text_vector = vectorizer.transform(
            [text]
        )

        prediction = model.predict(
            text_vector
        )[0]

        probabilities = model.predict_proba(
            text_vector
        )[0]

        spam_probability = 0.0

        safe_probability = 0.0

        for class_name, probability in zip(
            model.classes_,
            probabilities
        ):

            class_name = str(
                class_name
            ).lower()

            if class_name in ("spam", "1"):

                spam_probability = (
                    probability * 100
                )

            else:

                safe_probability = (
                    probability * 100
                )

        return (
            str(prediction),
            spam_probability,
            safe_probability
        )

    except Exception as e:

        st.error(
            "❌ Spam model failed"
        )

        st.code(str(e))

        return None, 0.0, 0.0


# ============================================================
# THREAT INDICATORS
# ============================================================

def analyze_threats(text):

    text_lower = text.lower()

    threats = []

    score = 0


    # MONEY
    money_words = [
        "money",
        "cash",
        "payment",
        "prize",
        "reward",
        "winner",
        "won",
        "lottery",
        "jackpot",
        "bonus",
        "cashback",
        "rupees",
        "₹",
        "$"
    ]

    if any(
        word in text_lower
        for word in money_words
    ):

        threats.append(
            "💰 Financial or reward-related language detected"
        )

        score += 20


    # URGENCY
    urgency_words = [
        "urgent",
        "immediately",
        "act now",
        "hurry",
        "limited time",
        "expires",
        "expire",
        "last chance",
        "today",
        "within 24 hours",
        "do not wait"
    ]

    if any(
        word in text_lower
        for word in urgency_words
    ):

        threats.append(
            "⚡ Urgency or pressure language detected"
        )

        score += 20


    # SENSITIVE DATA
    sensitive_words = [
        "password",
        "otp",
        "one time password",
        "pin",
        "cvv",
        "credit card",
        "debit card",
        "bank account",
        "account number",
        "verify your account",
        "login",
        "username"
    ]

    if any(
        word in text_lower
        for word in sensitive_words
    ):

        threats.append(
            "🔐 Sensitive information request detected"
        )

        score += 30


    # URL
    urls = re.findall(
        r"(https?://[^\s]+|www\.[^\s]+)",
        text_lower
    )

    if urls:

        threats.append(
            f"🔗 {len(urls)} web link(s) detected"
        )

        score += 20


    # SHORT URL
    short_urls = [
        "bit.ly",
        "tinyurl",
        "t.co",
        "goo.gl",
        "ow.ly"
    ]

    if any(
        word in text_lower
        for word in short_urls
    ):

        threats.append(
            "⚠️ URL shortening service detected"
        )

        score += 15


    # PHONE
    phone_numbers = re.findall(
        r"\b\d{10}\b",
        text
    )

    if phone_numbers:

        threats.append(
            "📞 Phone number detected"
        )

        score += 5


    # EXCLAMATIONS
    if text.count("!") >= 3:

        threats.append(
            "❗ Excessive exclamation marks detected"
        )

        score += 5


    if not threats:

        threats.append(
            "🟢 No obvious text-based threat indicators detected"
        )


    return threats, min(
        score,
        100
    )


# ============================================================
# COMBINED RISK
# ============================================================

def calculate_final_risk(
    spam_probability,
    visual_risk,
    threat_score,
    has_text
):

    if has_text and visual_risk == 0:
        return min(spam_probability * 0.75 + threat_score * 0.25, 100)

    if has_text:

        final_score = (
            spam_probability * 0.60
            + visual_risk * 0.20
            + threat_score * 0.20
        )

    else:

        final_score = (
            visual_risk * 0.70
            + threat_score * 0.30
        )

    return min(
        final_score,
        100
    )


# ============================================================
# RISK LEVEL
# ============================================================

def get_risk_level(
    final_score
):

    if final_score >= 85:

        return "CRITICAL"

    elif final_score >= 65:

        return "HIGH"

    elif final_score >= 40:

        return "MEDIUM"

    else:

        return "LOW"


# ============================================================
# DISPLAY VISUAL RESULTS
# ============================================================

def show_visual_analysis(
    results,
    visual_risk
):

    st.subheader(
        "👁️ Visual AI Analysis"
    )

    if not results:

        st.warning(
            "Visual analysis unavailable."
        )

        return


    # Top visual prediction
    top_result = results[0]

    top_label = top_result["label"]

    top_score = (
        top_result["score"] * 100
    )


    st.info(
        f"👁️ Visual AI sees: **{top_label}** "
        f"({top_score:.2f}%)"
    )


    st.metric(
        "Visual Risk Score",
        f"{visual_risk:.2f}/100"
    )


    st.write(
        "Visual classifications:"
    )


    for result in results:

        label = result["label"]

        score = (
            result["score"] * 100
        )

        st.write(
            f"**{label}** — "
            f"{score:.2f}%"
        )


# ============================================================
# DISPLAY FINAL RESULT
# ============================================================

def display_analysis(
    original_text,
    english_text,
    language,
    source,
    message_id,
    image=None
):

    # --------------------------------------------------------
    # TEXT MODEL
    # --------------------------------------------------------

    prediction, spam_probability, safe_probability = (
        predict_spam(
            english_text
        )
    )


    has_text = bool(
        english_text.strip()
    )


    # --------------------------------------------------------
    # THREAT ANALYSIS
    # --------------------------------------------------------

    if has_text:

        threats, threat_score = (
            analyze_threats(
                english_text
            )
        )

    else:

        threats = [
            "ℹ️ No readable text was available for text analysis"
        ]

        threat_score = 0


    # --------------------------------------------------------
    # VISUAL ANALYSIS
    # --------------------------------------------------------

    visual_results = []

    visual_risk = 0.0


    if image is not None:

        with st.spinner(
            "👁️ Analyzing image visually..."
        ):

            visual_results = (
                analyze_image_visually(
                    image
                )
            )

        visual_risk = calculate_visual_risk(
            visual_results
        )


    # --------------------------------------------------------
    # FINAL RISK
    # --------------------------------------------------------

    final_score = calculate_final_risk(
        spam_probability,
        visual_risk,
        threat_score,
        has_text
    )


    risk_level = get_risk_level(
        final_score
    )


    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    if not has_text and not visual_results:
        result = "SUSPICIOUS"
        st.warning("Analysis unavailable; do not treat this as safe.")
    elif has_text and prediction:

        result = (
            "SPAM"
            if str(prediction).lower() in ("spam", "1")
            else "NOT SPAM"
        )

    else:

        if final_score >= 65:

            result = "SPAM"

        elif final_score >= 40:

            result = "SUSPICIOUS"

        else:

            result = "NOT SPAM"


    if result == "NOT SPAM" and final_score >= 40:
        result = "SUSPICIOUS"

    st.divider()

    st.subheader(
        "🎯 Final AI Verdict"
    )


    if result == "SPAM":

        st.error(
            "🚨 SPAM MESSAGE"
        )

    elif result == "SUSPICIOUS":

        st.warning(
            "⚠️ SUSPICIOUS MESSAGE"
        )

    else:

        st.success(
            "✅ NOT SPAM"
        )


    # --------------------------------------------------------
    # RISK LEVEL
    # --------------------------------------------------------

    if risk_level == "CRITICAL":

        st.error(
            f"🔴 CRITICAL RISK — "
            f"{final_score:.1f}/100"
        )

    elif risk_level == "HIGH":

        st.error(
            f"🟠 HIGH RISK — "
            f"{final_score:.1f}/100"
        )

    elif risk_level == "MEDIUM":

        st.warning(
            f"🟡 MEDIUM RISK — "
            f"{final_score:.1f}/100"
        )

    else:

        st.success(
            f"🟢 LOW RISK — "
            f"{final_score:.1f}/100"
        )


    # --------------------------------------------------------
    # SCORES
    # --------------------------------------------------------

    st.subheader(
        "📊 AI Risk Breakdown"
    )


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "🤖 Text AI",
            f"{spam_probability:.2f}%"
        )


    with col2:

        st.metric(
            "👁️ Visual AI",
            f"{visual_risk:.2f}"
        )


    with col3:

        st.metric(
            "🔐 Threat Signals",
            f"{threat_score}/100"
        )


    with col4:

        st.metric(
            "🎯 Final Risk",
            f"{final_score:.2f}"
        )


    st.progress(
        min(
            int(final_score),
            100
        )
    )


    # --------------------------------------------------------
    # VISUAL ANALYSIS
    # --------------------------------------------------------

    if image is not None:

        show_visual_analysis(
            visual_results,
            visual_risk
        )


    # --------------------------------------------------------
    # LANGUAGE
    # --------------------------------------------------------

    language_name = LANGUAGE_NAMES.get(
        language,
        language.upper()
    )


    st.subheader(
        "🌍 Language"
    )

    st.info(
        f"Detected language: **{language_name}**"
    )


    # --------------------------------------------------------
    # OCR TEXT
    # --------------------------------------------------------

    if original_text:

        st.subheader(
            "📄 Extracted Text"
        )

        st.text_area(
            "OCR Result",
            original_text,
            height=150
        )


    # --------------------------------------------------------
    # TRANSLATION
    # --------------------------------------------------------

    if (
        english_text
        and english_text != original_text
    ):

        st.subheader(
            "🔄 English Translation"
        )

        st.text_area(
            "Translated message",
            english_text,
            height=150
        )


    # --------------------------------------------------------
    # THREAT ANALYSIS
    # --------------------------------------------------------

    st.subheader(
        "🧠 Threat Indicators"
    )

    for threat in threats:

        st.write(
            threat
        )


    # --------------------------------------------------------
    # RECOMMENDATION
    # --------------------------------------------------------

    st.subheader(
        "🛡️ Recommendation"
    )


    if result == "SPAM":

        st.warning(
            "⚠️ Treat this message as suspicious. "
            "Avoid clicking links or sharing "
            "personal or financial information."
        )

    elif result == "SUSPICIOUS":

        st.warning(
            "⚠️ Some suspicious characteristics "
            "were detected. Verify the sender "
            "through an independent channel."
        )

    else:

        st.success(
            "✅ No strong spam indicators were detected."
        )


    # --------------------------------------------------------
    # SAVE HISTORY
    # --------------------------------------------------------

    if message_id not in st.session_state.processed_ids:

        st.session_state.processed_ids.add(
            message_id
        )

        st.session_state.history.append({

            "time": datetime.now().strftime(
                "%H:%M:%S"
            ),

            "source": source,

            "language": language_name,

            "result": result,

            "risk": risk_level,

            "final_score": round(
                final_score,
                2
            ),

            "spam": round(
                spam_probability,
                2
            ),

            "visual": round(
                visual_risk,
                2
            ),

            "threat": round(
                threat_score,
                2
            ),

            "text": original_text[:120]

        })


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3 = st.tabs(
    [
        "📷 Image Detection",
        "⌨️ Text Detection",
        "📊 Security Dashboard"
    ]
)


# ============================================================
# IMAGE DETECTION
# ============================================================

with tab1:

    st.header(
        "📷 Multimodal Image Analysis"
    )

    st.write(
        "The system analyzes both what is written "
        "and what is visually present in the image."
    )


    uploaded_file = st.file_uploader(
        "Upload a screenshot",
        type=[
            "png",
            "jpg",
            "jpeg"
        ],
        key="image_upload"
    )


    if uploaded_file:

        image = Image.open(
            uploaded_file
        )


        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )


        if st.button("Analyze screenshot", key="scan_image"):
            image.thumbnail((1600, 1600))
            with st.spinner(
                "🔍 Extracting text..."
            ):

                extracted_text = extract_text(
                    image
                )


            language = detect_language(
                extracted_text
            )


            if extracted_text:

                with st.spinner(
                    "🔄 Translating if required..."
                ):

                    english_text = (
                        translate_to_english(
                            extracted_text,
                            language
                        )
                    )

            else:

                english_text = ""


            message_id = hashlib.md5(
                (
                    str(
                        uploaded_file.name
                    )
                    + extracted_text
                ).encode()
            ).hexdigest()


            display_analysis(
                extracted_text,
                english_text,
                language,
                "Image",
                message_id,
                image
            )


# ============================================================
# TEXT DETECTION
# ============================================================

with tab2:

    st.header(
        "⌨️ Text Spam Detection"
    )

    text_input = st.text_area(
        "Paste or type a message",
        height=200,
        placeholder=(
            "Paste an SMS, WhatsApp message, "
            "email or other text here..."
        )
    )


    if st.button(
        "🔍 Analyze Message",
        type="primary",
        use_container_width=True
    ):

        if not text_input.strip():

            st.warning(
                "⚠️ Please enter a message."
            )

        else:

            language = detect_language(
                text_input
            )

            english_text = (
                translate_to_english(
                    text_input,
                    language
                )
            )

            message_id = hashlib.md5(
                (
                    text_input
                    + datetime.now().strftime(
                        "%Y%m%d%H%M"
                    )
                ).encode()
            ).hexdigest()


            display_analysis(
                text_input,
                english_text,
                language,
                "Text",
                message_id
            )


# ============================================================
# DASHBOARD
# ============================================================

with tab3:

    st.header(
        "📊 Security Dashboard"
    )


    history = st.session_state.history


    if not history:

        st.info(
            "No messages analyzed yet."
        )

    else:

        total = len(history)

        spam_count = sum(
            1
            for item in history
            if item["result"] == "SPAM"
        )

        suspicious_count = sum(
            1
            for item in history
            if item["result"] == "SUSPICIOUS"
        )

        safe_count = sum(
            1
            for item in history
            if item["result"] == "NOT SPAM"
        )


        col1, col2, col3, col4 = st.columns(4)


        with col1:

            st.metric(
                "📨 Total",
                total
            )


        with col2:

            st.metric(
                "🚨 Spam",
                spam_count
            )


        with col3:

            st.metric(
                "⚠️ Suspicious",
                suspicious_count
            )


        with col4:

            st.metric(
                "✅ Safe",
                safe_count
            )


        st.divider()


        st.subheader(
            "🕒 Detection History"
        )


        for item in reversed(history):

            icon = (
                "🚨"
                if item["result"] == "SPAM"
                else
                "⚠️"
                if item["result"] == "SUSPICIOUS"
                else
                "✅"
            )


            with st.expander(
                f"{icon} "
                f"{item['time']} | "
                f"{item['result']} | "
                f"{item['risk']}"
            ):

                col1, col2, col3, col4 = st.columns(4)


                with col1:

                    st.write(
                        f"**Language:** "
                        f"{item['language']}"
                    )


                with col2:

                    st.write(
                        f"**Text AI:** "
                        f"{item['spam']}%"
                    )


                with col3:

                    st.write(
                        f"**Visual AI:** "
                        f"{item['visual']}"
                    )


                with col4:

                    st.write(
                        f"**Final Risk:** "
                        f"{item['final_score']}"
                    )


                st.write(
                    f"**Source:** "
                    f"{item['source']}"
                )


                st.write(
                    f"**Message:** "
                    f"{item['text']}"
                )
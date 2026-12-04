from pathlib import Path

import streamlit as st
from transformers import pipeline

BASE_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
CUSTOM_MODEL = Path(__file__).resolve().parent / "fine_tuned_sentiment_model"

st.set_page_config(page_title="Sentiment Analyzer", page_icon="🎬", layout="centered")

@st.cache_resource
def load_model(model_name):
    return pipeline("sentiment-analysis", model=model_name, tokenizer=model_name)

def select_example(review):
    st.session_state["review"] = review
    st.session_state.pop("prediction", None)

def clear_prediction():
    st.session_state.pop("prediction", None)

st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Enter a movie review to classify its sentiment.")

models = {"Pretrained DistilBERT (SST-2)": BASE_MODEL}
if (CUSTOM_MODEL / "config.json").is_file():
    models["Local fine-tuned model"] = str(CUSTOM_MODEL)

selected = st.sidebar.selectbox("Model", list(models), on_change=clear_prediction)
st.sidebar.header("Try these examples")
examples = [
    "I absolutely loved this movie! The acting was phenomenal and the story was captivating.",
    "This film was a complete waste of time. The plot was predictable and the characters were uninteresting.",
    "An average movie with some good moments, but overall it didn't leave a lasting impression.",
    "The cinematography was stunning, but the storyline was lacking depth and coherence.",
    "A heartwarming tale that left me in tears. Truly a masterpiece!",
]
for i, example in enumerate(examples):
    st.sidebar.button(example[:50] + "...", key=f"example_{i}",
                      on_click=select_example, args=(example,))

user_input = st.text_area("Your Movie Review:", key="review", height=150,
                          on_change=clear_prediction)

if st.button("Analyze Sentiment", type="primary"):
    clear_prediction()
    if not user_input.strip():
        st.warning("Please enter some text first.")
    else:
        try:
            with st.spinner("Analyzing..."):
                classifier = load_model(models[selected])
                st.session_state["prediction"] = classifier(
                    user_input.strip(), truncation=True, max_length=512
                )[0]
        except Exception:
            st.error("Prediction failed. Check the model files, dependencies and internet connection.")

if "prediction" in st.session_state:
    result = st.session_state["prediction"]
    label = result["label"]
    if label.upper() == "POSITIVE":
        st.success(f"Sentiment: {label}")
    elif label.upper() == "NEGATIVE":
        st.error(f"Sentiment: {label}")
    else:
        st.info(f"Model label: {label} (check the custom model label mapping)")
    st.metric("Confidence", f"{result['score']:.2%}")
    st.progress(float(result["score"]))

st.caption("Binary classification; long reviews are truncated. Confidence is not a guarantee of correctness.")

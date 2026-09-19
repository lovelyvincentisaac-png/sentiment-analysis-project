import streamlit as st
from transformers import pipeline

# Page config
st.set_page_config(page_title="Sentiment Analyzer", page_icon="🎬", layout="centered")

# Load model (with coaching so it only loads once)
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

classifier = load_model()

# Title and description
st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Enter a movie review below to analyze its sentiment!")

# Input text area
user_input = st.text_area("Your Movie Review:", placeholder="Type your review here...", height=150)

# Analyze button
if st.button("Analyze Sentiment", type="primary"):
    if user_input:
        # Make prediction
        with st.spinner("Analyzing..."):
            result = classifier(user_input)[0]

        # Display results
        st.divider()

        # Sentiment with color
        if result['label'] == 'POSITIVE':
            st.success(f"**Sentiment:** {result['label']} 😊")
        else:
            st.error(f"**Sentiment:** {result['label']} 😞")

        # Confidence
        st.metric("Confidence", f"{result['score']:.2%}")

        # Progress bar for confidence
        st.progress(result['score'])

    else:
        st.warning("Please enter some text first!")

# Sidebar with instructions
st.sidebar.header("Try These Examples:")
st.sidebar.write("Click to copy to clipboard:")

examples = [
    "I absolutely loved this movie! The acting was phenomenal and the story was captivating.",
    "This film was a complete waste of time. The plot was predictable and the characters were uninteresting.",
    "An average movie with some good moments, but overall it didn't leave a lasting impression.",
    "The cinematography was stunning, but the storyline was lacking depth and coherence.",
    "A heartwarming tale that left me in tears. Truly a masterpiece!"
]

for example in examples:
    if st.sidebar.button(example[:50] + "...", key=example):
        st.rerun() # this would set the text (simplyfied here)

# Footer 
st.divider()
st.caption("Built with Streamlit and Hugging Face Transformers")
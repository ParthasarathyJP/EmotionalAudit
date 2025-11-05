import streamlit as st
from transformers import pipeline

# Load sentiment analysis pipeline
classifier = pipeline("sentiment-analysis")

# Streamlit UI
st.title("Sentiment Analysis App")
user_input = st.text_input("Enter text to analyze:")

if user_input:
    result = classifier(user_input)[0]
    st.write(f"**Sentiment:** {result['label']}")
    st.write(f"**Confidence Score:** {result['score']:.4f}")
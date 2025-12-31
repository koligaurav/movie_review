import os
import streamlit as st
import numpy as np

# Attempt to import TensorFlow/Keras components
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.datasets import imdb
except Exception as e:
    st.error("TensorFlow is required to run this app. Install with: pip install tensorflow")
    raise

MODEL_PATH = os.path.join(os.path.dirname(__file__), "simple_rnn_imdb.h5")
MAX_LEN = 500
NUM_WORDS = 10000

@st.cache_resource
def load_imdb_index():
    # Load IMDB word index used during training
    word_index = imdb.get_word_index()
    return word_index

@st.cache_resource
def load_sentiment_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    model = load_model(MODEL_PATH)
    return model


def text_to_sequence(text, word_index, num_words=NUM_WORDS):
    # Basic preprocessing: lowercase and split on whitespace
    tokens = str(text).lower().split()
    seq = []
    for t in tokens:
        idx = word_index.get(t)
        if idx is None:
            # unknown token -> 2 (as in Keras IMDB convention)
            seq.append(2)
        else:
            # shift by 3 because Keras reserves 0,1,2 indices
            idx = idx + 3
            if idx < num_words:
                seq.append(idx)
            else:
                seq.append(2)
    return seq


def predict_review(text):
    model = load_sentiment_model()
    widx = load_imdb_index()
    seq = text_to_sequence(text, widx)
    padded = pad_sequences([seq], maxlen=MAX_LEN)
    prob = model.predict(padded, verbose=0)[0][0]
    label = "Positive" if prob >= 0.5 else "Negative"
    return prob, label


def main():
    st.set_page_config(page_title="IMDB Sentiment (SimpleRNN)", layout="centered")
    st.title("IMDB Movie Review Sentiment")
    st.write("Enter a movie review and the RNN model will predict its sentiment.")

    default_text = "This movie was fantastic with great acting and a compelling plot."
    review = st.text_area("Write a review", value=default_text, height=150)

    if st.button("Predict"):
        with st.spinner("Predicting..."):
            try:
                prob, label = predict_review(review)
                st.metric("Sentiment", label, delta=f"{prob*100:.2f}% confidence")
                st.write(f"Probability: {prob:.4f}")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

    st.divider()
    st.write("Model file:", MODEL_PATH)
    st.write("Notes: The app expects the `simple_rnn_imdb.h5` file in the project root.")


if __name__ == "__main__":
    main()

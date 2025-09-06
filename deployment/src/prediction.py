import streamlit as st
import tensorflow as tf
import pandas as pd
import numpy as np
import pickle
import json
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from PIL import Image
from io import BytesIO
import base64

# --- NLTK Data Downloads ---
# This block ensures all required NLTK data is downloaded and the path is
# set correctly before any other part of the script attempts to use NLTK.
import os
nltk_data_path = "/tmp/nltk_data"
if not os.path.exists(nltk_data_path):
    os.makedirs(nltk_data_path, exist_ok=True)
nltk.data.path.append(nltk_data_path)

# Download necessary NLTK corpora to prevent LookupErrors.
# `stopwords` and `wordnet` are still required.
nltk.download('stopwords', download_dir=nltk_data_path)
nltk.download('wordnet', download_dir=nltk_data_path)
# --- End NLTK Data Downloads ---

@st.cache_resource
def load_model_artifacts():
    """
    Loads the machine learning model, tokenizer, and label mapping.
    Uses st.cache_resource to cache the loaded artifacts to avoid
    re-loading them on every rerun.
    """
    try:
        print("Loading model...")
        model = tf.keras.models.load_model('./src/gru_simple_glove_model.keras')
        print("Model loaded.")
        with open('./src/tokenizer.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
        print("Tokenizer loaded.")
        with open('./src/label_mapping.json', 'r') as f:
            label_mapping = json.load(f)
        print("Label mapping loaded.")
        try:
            y_train_aug = np.load('./src/y_train_aug.npy')
            print("y_train_aug loaded.")
        except Exception:
            y_train_aug = None
        return model, tokenizer, label_mapping, y_train_aug
    except Exception as e:
        print("Error:", e)
        st.error(f"Gagal memuat model/tokenizer/mapping: {e}")
        st.stop()

def show_centered_logo(image_path: str, width: int = 300):
    """
    A helper function to display a logo image in the center of the page.
    Handles potential file loading issues gracefully.
    """
    try:
        img = Image.open(image_path)
        buffered = BytesIO()
        img.save(buffered, format="PNG")
        img_bytes = buffered.getvalue()
        img_base64 = base64.b64encode(img_bytes).decode()
        st.markdown(
            f"""
            <div style='text-align: center;'>
                <img src='data:image/png;base64,{img_base64}' width='{width}'/>
            </div>
            """,
            unsafe_allow_html=True
        )
    except Exception as e:
        st.warning(f"⚠️ Failed to load image: {e}")


def main():
    """
    Main function to run the Streamlit application.
    Sets up the UI, handles user input, and displays predictions.
    """
    show_centered_logo("./src/logo.jpg", width=400)

    st.markdown("<h1 style='text-align: center;'>FORD ESCAPE MAINTENANCE PREDICTION WITH NLP ANN</h1>", unsafe_allow_html=True)
    st.markdown("<h5 style='text-align: center;'><em>Classify problematic car components from customer complaints using NLP and GRU-BiLSTM</em></h5>", unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)

    model, tokenizer, label_mapping, y_train_aug = load_model_artifacts()

    # Determine the mapping from prediction index to label.
    num_model_classes = model.output_shape[-1]
    num_label_mapping = len(label_mapping)
    if num_model_classes != num_label_mapping:
        sorted_label = sorted(label_mapping.items(), key=lambda x: x[1])
        index_to_label = {i: k for i, (k, v) in enumerate(sorted_label[:num_model_classes])}
    else:
        index_to_label = {v: k for k, v in label_mapping.items()}

    # Define stopwords and lemmatizer after the NLTK downloads are confirmed.
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    negation_words = set(['not', 'no', 'never', "n't"])

    # User-defined lists from the original code.
    custom_stopwords = set([
        'ford', 'escape', 'car', 'vehicle', 'dealer', 'manufacturer',
        'contact', 'stated', 'needed', 'owns', 'informed', 'notified', 'said',
        'dealership', 'customer', 'satisfaction', 'taken', 'aware', 'local', 'told', 'time',
        'nhsta', 'hotline', 'assistance', 'independent', 'mechanic', 'recall', 'campaign',
        'program', 'undisclosed', 'front', 'back', 'side', 'started', 'came',
        'known', 'refer', 'related', 'made'
    ])
    otomotif_keywords = set([
        'engine', 'brake', 'transmission', 'coolant', 'airbag', 'sensor', 'battery', 'abs', 'powertrain',
        'steering', 'door', 'window', 'light', 'warning', 'leak', 'stall', 'failure', 'fire', 'crash',
        'seatbelt', 'fuel', 'pump', 'switch', 'module', 'control', 'lock', 'mirror', 'panel', 'axle',
        'esc', 'parking', 'handle', 'tread', 'windshield', 'adjustment', 'vibration', 'cracked',
        'stuck', 'noisy', 'bump', 'bushings', 'alignment', 'rotation', 'defroster', 'alternator',
        'pedal', 'clutch', 'dashboard', 'rattle', 'buckle', 'mirrors', 'refueling', 'fluid',
        'gear', 'pressure', 'slope', 'puddle', 'bushing', 'unevenly', 'kmh', 'diagnostic',
        'scan', 'fault', 'noise', 'performance', 'decrease', 'tested', 'working', 'engage',
        'roll', 'stopping', 'struggled', 'accelerate', 'towed', 'jerky', 'hesitation',
        'balancing', 'replaced', 'remains', 'persist', 'recommend', 'replacing',
        'clunking', 'suspect', 'worn', 'making', 'difficult', 'proper', 'clear',
        'illuminated', 'starting', 'stays', 'stopped', 'suddenly', 'soft', 'quickly',
        'quick', 'slowly', 'slightly', 'slip', 'lines', 'air', 'rain', 'heavy', 'over',
        'under', 'driver', 'passenger'
    ])
    all_stopwords = (stop_words.union(custom_stopwords)) - otomotif_keywords

    def preprocess_text(text):
        """Preprocesses the input text for the model."""
        text = str(text).lower()
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'[^a-z ]', '', text)
        # Use regex to split words, bypassing the problematic nltk.word_tokenize
        tokens = re.findall(r'\b\w+\b', text)
        
        tokens_neg = []
        skip = False
        for i, word in enumerate(tokens):
            if skip:
                skip = False
                continue
            if word in negation_words and i+1 < len(tokens):
                tokens_neg.append(word + '_' + tokens[i+1])
                skip = True
            else:
                tokens_neg.append(word)
        tokens_clean = [
            word for word in tokens_neg
            if (word not in all_stopwords or word in otomotif_keywords) and len(word) > 2
        ]
        tokens_clean = [
            word if word in otomotif_keywords else lemmatizer.lemmatize(word)
            for word in tokens_clean
        ]
        return ' '.join(tokens_clean)
    
    st.subheader("Complaint Prediction Example")
    st.markdown("**Complaint:** Engine warning light illuminated and lost power.")
    st.markdown("**Complaint:** Airbag warning light stays on after starting the vehicle. Diagnostic scan shows a fault in the airbag module.")

    st.subheader("Single Input Component Prediction")
    user_input = st.text_area("Enter customer complaint here (max 180 words):")
    if st.button("Predict Problematic Component", key="single_pred"):
        if user_input:
            word_count = len(user_input.split())
            if word_count > 180:
                st.warning(f"Input is too long: {word_count} words (max 180 words). Please shorten your complaint.")
            else:
                with st.spinner('Predicting...'):
                    # Preprocess the input
                    cleaned = preprocess_text(user_input)
                    # Convert text to sequence of numbers
                    seq = tokenizer.texts_to_sequences([cleaned])
                    # Pad the sequence to a fixed length
                    pad = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=80, padding='post')
                    # Make the prediction
                    prob = model.predict(pad)
                    pred_idx = np.argmax(prob, axis=1)[0]
                    pred_label = index_to_label[int(pred_idx)]
                    confidence = float(np.max(prob))
                    
                    st.markdown("### 🔍 Prediction Result")
                    st.write(f"**Problematic Component:** {pred_label}")
                    st.write(f"**Probability:** {confidence:.3f}")
                    st.write(f"**Preprocessed Sentence:** `{cleaned}`")
                    st.write(f"**Sequence:** {seq[0]}")
        else:
            st.warning("Please enter a complaint first.")

if __name__ == "__main__":
    main()

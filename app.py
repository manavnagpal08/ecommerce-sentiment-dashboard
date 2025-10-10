import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np 
from sklearn.feature_extraction.text import TfidfVectorizer # Only for type reference

# --- NLTK Downloads and Initialization (Essential for Preprocessing) ---
try:
    # Attempt to load NLTK resources
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
except LookupError:
    # Download if not found (required for Streamlit deployment)
    nltk.download('stopwords')
    nltk.download('wordnet')
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()


# ==============================================================================
# 1. Model Loading (Uses Streamlit Caching for efficiency)
# ==============================================================================

@st.cache_resource
def load_assets():
    """Loads the pickled model and vectorizer."""
    try:
        # Load the model (LinearSVC)
        with open('sentiment_model_optimized.pkl', 'rb') as f:
            model = pickle.load(f)

        # Load the vectorizer (TfidfVectorizer)
        with open('tfidf_vectorizer_optimized.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
            
        return model, vectorizer
    
    except FileNotFoundError as e:
        st.error(f"Required file not found: {e.filename}. Please ensure 'sentiment_model_optimized.pkl' and 'tfidf_vectorizer_optimized.pkl' are in the same folder as app.py.")
        return None, None
    except Exception as e:
        st.error(f"Error loading model assets: {e}")
        return None, None

model, vectorizer = load_assets()


# ==============================================================================
# 2. Preprocessing Function (Must match the training pipeline)
# ==============================================================================

def clean_text(text):
    """
    Cleans and tokenizes text, removing URLs/HTML, keeping only letters,
    removing stopwords, and performing lemmatization. (Matches original logic)
    """
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|<.*?>', '', text)    # remove URLs/HTML
    text = re.sub(r'[^a-z\s]', '', text)               # keep only letters
    text = re.sub(r'\s+', ' ', text).strip()           # remove extra spaces
    
    # Process words: remove stopwords and lemmatize
    words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    
    return ' '.join(words)


# ==============================================================================
# 3. Core Sentiment Analysis Function (Local Model Prediction)
# ==============================================================================

def analyze_sentiment(review_text):
    """
    Analyzes sentiment using the locally loaded SVM model.
    """
    if not model or not vectorizer:
        # Assets failed to load, error already displayed.
        return None 

    if not review_text.strip():
        st.error("Please enter a review to analyze.")
        return None
    
    try:
        # 1. Preprocess the input text
        cleaned_text = clean_text(review_text)

        # 2. Vectorize the cleaned text (The vectorizer expects a list)
        X_vec = vectorizer.transform([cleaned_text])

        # 3. Predict the sentiment
        prediction = model.predict(X_vec)
        score = int(prediction[0]) # Convert prediction to standard Python int

        # 4. Generate a simple reasoning message based on the classification
        if score == 1:
            reasoning = "The model identified positive features, suggesting a favorable review."
        elif score == -1:
            reasoning = "The model detected negative indicators, suggesting a critical review."
        else:
            reasoning = "The input lacked strong positive or negative signals, resulting in a neutral classification."


        return {
            "sentimentScore": score,
            "reasoning": reasoning
        }
        
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None


# ==============================================================================
# 4. Streamlit UI
# ==============================================================================

st.set_page_config(
    page_title="Local Review Sentiment Analyzer (SVM)", 
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.title("🛍️ E-commerce Review Sentiment Analyzer (Local SVM)")
st.markdown("This tool uses a local TF-IDF + Linear SVM model to classify reviews.")

# Ensure model assets are loaded before proceeding
if model and vectorizer:
    # Input area for the user review
    review_input = st.text_area(
        "Enter a Customer Review:",
        placeholder="e.g., The coffee was bitter and the shipping took three weeks. Very disappointing!",
        height=150
    )

    # Button to trigger the analysis
    if st.button("Analyze Sentiment", type="primary"):
        with st.spinner('Running prediction on local SVM model...'):
            analysis_result = analyze_sentiment(review_input)
        
        if analysis_result:
            score = analysis_result.get("sentimentScore")
            reasoning = analysis_result.get("reasoning", "No detailed reasoning provided.")

            st.header("Analysis Result")
            
            # Determine display style based on the score
            if score == 1:
                st.success("✅ Positive Review (Score: +1)")
                sentiment_text = "Positive"
                color = "green"
            elif score == -1:
                st.error("💔 Negative Review (Score: -1)")
                sentiment_text = "Negative"
                color = "red"
            elif score == 0:
                st.info("🟡 Neutral Review (Score: 0)")
                sentiment_text = "Neutral"
                color = "orange"
            else:
                st.warning(f"❓ Unknown Score: {score}")
                sentiment_text = "Uncertain"
                color = "gray"

            st.markdown(f"**Overall Sentiment:** <span style='color:{color}; font-size: 1.25em;'>{sentiment_text}</span>", unsafe_allow_html=True)
            
            st.subheader("Model Reasoning:")
            st.markdown(f"*{reasoning}*")

# Information footer
st.markdown("---")
st.caption("Using Local Model Files: sentiment_model_optimized.pkl and tfidf_vectorizer_optimized.pkl.")

import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np 
from sklearn.feature_extraction.text import TfidfVectorizer # Only for type reference
from datetime import datetime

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
        return None 

    if not review_text.strip():
        # This error is usually handled by the calling function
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
# 4. Product Data and Streamlit UI
# ==============================================================================

PRODUCTS = [
    {
        "id": "coffee_001",
        "name": "Premium Organic Coffee Blend",
        "description": "A rich, dark roast sourced from sustainable farms. Notes of chocolate, caramel, and a smooth finish. Perfect for daily brewing.",
        "image_url": "https://placehold.co/600x400/ef4444/ffffff?text=Premium+Coffee"
    },
    {
        "id": "tea_002",
        "name": "Lavender Earl Grey Tea",
        "description": "A calming black tea blended with French lavender and bergamot. Ideal for evening relaxation.",
        "image_url": "https://placehold.co/600x400/60a5fa/ffffff?text=Earl+Grey+Tea"
    },
    {
        "id": "snack_003",
        "name": "Artisan Sea Salt Crackers",
        "description": "Hand-baked, crispy crackers lightly dusted with sea salt. Great with cheese or dips.",
        "image_url": "https://placehold.co/600x400/22c55e/ffffff?text=Crackers"
    }
]

# --- Session State Initialization ---
if 'reviews' not in st.session_state:
    st.session_state.reviews = {product["id"]: [] for product in PRODUCTS}

# --- Review Submission Callback ---
def submit_review(product_id):
    """Handles the review submission and prediction process."""
    # Get the review from the session state key specific to this product
    review_text = st.session_state[f"review_input_{product_id}"]
    
    if not review_text:
        st.error("Review cannot be empty!")
        return

    with st.spinner(f'Analyzing sentiment for {product_id}...'):
        analysis_result = analyze_sentiment(review_text)

    if analysis_result:
        new_review = {
            "text": review_text,
            "score": analysis_result["sentimentScore"],
            "reasoning": analysis_result["reasoning"],
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Add review to the session state for the specific product
        st.session_state.reviews[product_id].insert(0, new_review)
        st.success(f"Review submitted! Sentiment classified as: {get_sentiment_text(new_review['score'])}")
        
        # Clear the input box after submission
        st.session_state[f"review_input_{product_id}"] = ""

# --- Utility Function ---
def get_sentiment_text(score):
    """Maps score to display text and color."""
    if score == 1:
        return "Positive"
    elif score == -1:
        return "Negative"
    else:
        return "Neutral"

# --- Main UI Setup ---

st.set_page_config(
    page_title="Local E-commerce Sentiment Analyzer", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.title("🛍️ E-commerce Product Review Simulator")
st.markdown("Select a product below to view its details, submit a review, and see the real-time sentiment analysis provided by the **Local SVM Model**.")

if not model or not vectorizer:
    st.warning("Model assets are not loaded. Cannot run predictions.")
else:
    # Create tabs for each product
    product_tabs = st.tabs([p["name"] for p in PRODUCTS])

    for i, product in enumerate(PRODUCTS):
        with product_tabs[i]:
            st.header(product["name"])
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.image(product["image_url"], caption=product["name"], use_column_width=True)
                st.markdown(f"**Product ID:** `{product['id']}`")
                
            with col2:
                st.subheader("Description")
                st.write(product["description"])
                st.markdown("---")
                
                # Review Submission Form
                with st.form(key=f"form_{product['id']}"):
                    st.subheader("Submit Your Review")
                    
                    # Use a unique key for the text area for the submission callback
                    review_input = st.text_area(
                        "Your Feedback:",
                        placeholder=f"Tell us what you think about the {product['name']}...",
                        key=f"review_input_{product['id']}",
                        height=100
                    )
                    
                    submit_button = st.form_submit_button(
                        "Analyze & Submit Review",
                        type="primary",
                        on_click=submit_review,
                        args=(product["id"],)
                    )
            
            st.markdown("---")
            st.subheader("Customer Reviews")
            
            # Display Existing Reviews
            current_reviews = st.session_state.reviews[product["id"]]
            
            if current_reviews:
                for review in current_reviews:
                    score = review["score"]
                    sentiment_text = get_sentiment_text(score)
                    
                    # Custom styling based on score
                    if score == 1:
                        icon, color = "✅", "green"
                    elif score == -1:
                        icon, color = "💔", "red"
                    else:
                        icon, color = "🟡", "orange"
                    
                    st.markdown(f"""
                    <div style="border: 1px solid #ddd; padding: 15px; margin-bottom: 10px; border-radius: 8px;">
                        <p style="font-size: 1.1em; font-weight: bold; color: {color};">{icon} {sentiment_text} Review</p>
                        <p>"{review['text']}"</p>
                        <p style="font-size: 0.9em; color: #666;">
                            **Model Reasoning:** *{review['reasoning']}*
                        </p>
                        <p style="font-size: 0.8em; color: #999; text-align: right;">
                            Submitted: {review['date']}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No reviews yet. Be the first to leave one!")


# Information footer
st.markdown("---")
st.caption("Using Local Model Files: sentiment_model_optimized.pkl and tfidf_vectorizer_optimized.pkl.")

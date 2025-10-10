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
        # Updated placeholder image for better styling
        "image_url": "https://placehold.co/400x400/583626/ffffff?text=Coffee+Beans" 
    },
    {
        "id": "tea_002",
        "name": "Lavender Earl Grey Tea",
        "description": "A calming black tea blended with French lavender and bergamot. Ideal for evening relaxation.",
        "image_url": "https://placehold.co/400x400/6A5ACD/ffffff?text=Luxury+Tea"
    },
    {
        "id": "snack_003",
        "name": "Artisan Sea Salt Crackers",
        "description": "Hand-baked, crispy crackers lightly dusted with sea salt. Great with cheese or dips.",
        "image_url": "https://placehold.co/400x400/DAA520/ffffff?text=Crackers+Snack"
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
        st.toast(f"Review submitted! Sentiment: {get_sentiment_text(new_review['score'])}")
        
        # Clear the input box after submission
        st.session_state[f"review_input_{product_id}"] = ""

# --- Utility Functions for UI ---
def get_sentiment_text(score):
    """Maps score to display text and color."""
    if score == 1:
        return "Positive"
    elif score == -1:
        return "Negative"
    else:
        return "Neutral"

def get_star_rating(score):
    """Maps score to a 5-star visual rating."""
    if score == 1: # Positive
        stars = "★★★★★"
        color = "text-yellow-500"
        rating_text = "5.0 out of 5 stars"
    elif score == 0: # Neutral
        stars = "★★★☆☆"
        color = "text-gray-400"
        rating_text = "3.0 out of 5 stars"
    else: # Negative (-1)
        stars = "★☆☆☆☆"
        color = "text-red-500"
        rating_text = "1.0 out of 5 stars"
    
    # Using inline HTML/Tailwind-like classes for visual presentation
    return f'<span class="{color} text-2xl font-extrabold">{stars}</span> <span class="text-sm text-gray-600">({rating_text})</span>'

# --- Main UI Setup ---

st.set_page_config(
    page_title="E-commerce Sentiment Demo", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Apply a thin shadow to the entire app content for a 'web page' feel
st.markdown("""
    <style>
    /* Custom CSS to inject a modern look */
    .stApp {
        background-color: #f7f7f7; /* Light gray background */
        padding: 20px;
    }
    .product-details {
        border: 1px solid #e0e0e0;
        border-radius: 12px;
        padding: 20px;
        background-color: #ffffff;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
    }
    .review-card {
        border: 1px solid #f0f0f0;
        border-radius: 8px;
        padding: 15px;
        margin-bottom: 15px;
        background-color: #ffffff;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.03);
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p{
        font-size: 1.25rem; /* Larger tab names */
    }
    </style>
    """, unsafe_allow_html=True)


st.title("🛒 Product Review Sentiment Platform")
st.markdown("A simulation of an e-commerce site where product reviews are classified by a **Local SVM Model**.")

if not model or not vectorizer:
    st.warning("Model assets are not loaded. Cannot run predictions.")
else:
    # Create tabs for each product
    product_tabs = st.tabs([p["name"] for p in PRODUCTS])

    for i, product in enumerate(PRODUCTS):
        with product_tabs[i]:
            
            # Use a container with a class for the product details card effect
            st.markdown('<div class="product-details">', unsafe_allow_html=True)
            st.header(product["name"])
            st.markdown(f'<p style="color: #B12704; font-size: 1.5em; font-weight: bold;">$19.99</p>', unsafe_allow_html=True)

            col_img, col_desc_form = st.columns([1, 2])
            
            with col_img:
                st.image(product["image_url"], caption=product["name"], use_column_width=True)
                st.markdown(f"**Item ID:** `{product['id']}`")
                
            with col_desc_form:
                st.subheader("Product Details")
                st.write(product["description"])
                st.markdown("---")
                
                # Review Submission Form
                with st.form(key=f"form_{product['id']}", clear_on_submit=False):
                    st.subheader("Write a Customer Review")
                    
                    # Use a unique key for the text area for the submission callback
                    review_input = st.text_area(
                        "Your Feedback (Required):",
                        placeholder=f"What did you like or dislike about the {product['name']}?",
                        key=f"review_input_{product['id']}",
                        height=100
                    )
                    
                    st.form_submit_button(
                        "Submit & Analyze Review",
                        type="primary",
                        on_click=submit_review,
                        args=(product["id"],)
                    )
            
            st.markdown('</div>', unsafe_allow_html=True) # Close product-details container
            
            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader("Customer Reviews")
            st.markdown("---")
            
            # Display Existing Reviews
            current_reviews = st.session_state.reviews[product["id"]]
            
            if current_reviews:
                for review in current_reviews:
                    score = review["score"]
                    sentiment_text = get_sentiment_text(score)
                    
                    star_html = get_star_rating(score)
                    
                    # Custom styling based on score
                    if score == 1:
                        icon, color_class = "✅", "text-green-600"
                    elif score == -1:
                        icon, color_class = "💔", "text-red-600"
                    else:
                        icon, color_class = "🟡", "text-orange-600"
                    
                    # Enhanced Review Card HTML
                    st.markdown(f"""
                    <div class="review-card">
                        <p style="margin-bottom: 5px;">{star_html}</p>
                        <p style="font-size: 1.1em; font-weight: 500; margin-bottom: 5px;">
                            <span class="{color_class}">{icon} **{sentiment_text}**</span>
                        </p>
                        <p style="font-style: italic; margin-bottom: 10px;">"{review['text']}"</p>
                        <div style="border-top: 1px dashed #eee; padding-top: 10px;">
                            <p style="font-size: 0.9em; color: #333;">
                                **Model Analysis:** *{review['reasoning']}*
                            </p>
                            <p style="font-size: 0.75em; color: #999; text-align: right; margin-top: 5px;">
                                Reviewed on: {review['date']}
                            </p>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No customer reviews for this product yet. Submit your feedback above!")


# Information footer
st.markdown("---")
st.caption("Model Powered By: Local TF-IDF + Linear SVM Model. (Requires 'sentiment_model_optimized.pkl' and 'tfidf_vectorizer_optimized.pkl' in the application folder.)")

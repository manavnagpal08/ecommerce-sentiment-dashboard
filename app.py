import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np 
from sklearn.feature_extraction.text import TfidfVectorizer # Only for type reference
from datetime import datetime
import pandas as pd # Needed for visualization data structure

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
        "price": 19.99,
        "description": "A rich, dark roast sourced from sustainable farms. Notes of chocolate, caramel, and a smooth finish. Perfect for daily brewing.",
        "image_url": "https://placehold.co/400x400/583626/ffffff?text=Coffee+Beans" 
    },
    {
        "id": "tea_002",
        "name": "Lavender Earl Grey Tea",
        "price": 14.50,
        "description": "A calming black tea blended with French lavender and bergamot. Ideal for evening relaxation.",
        "image_url": "https://placehold.co/400x400/6A5ACD/ffffff?text=Luxury+Tea"
    },
    {
        "id": "snack_003",
        "name": "Artisan Sea Salt Crackers",
        "price": 8.75,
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
    # Get the review text and user-selected rating
    review_text = st.session_state[f"review_input_{product_id}"]
    user_rating = st.session_state[f"rating_select_{product_id}"]
    
    if not review_text or not user_rating:
        st.error("Please provide both a star rating and review text!")
        return

    with st.spinner(f'Analyzing sentiment for {product_id}...'):
        analysis_result = analyze_sentiment(review_text)

    if analysis_result:
        new_review = {
            "text": review_text,
            "user_rating": int(user_rating.split(' ')[0]), # Extract integer from "5 Stars"
            "model_score": analysis_result["sentimentScore"], # Model's prediction (-1, 0, 1)
            "reasoning": analysis_result["reasoning"],
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Add review to the session state for the specific product
        st.session_state.reviews[product_id].insert(0, new_review)
        st.toast(f"Review submitted! Model classified: {get_sentiment_text(new_review['model_score'])}")
        
        # Clear the input box after submission
        st.session_state[f"review_input_{product_id}"] = ""
        st.session_state[f"rating_select_{product_id}"] = "5 Stars" # Reset rating


# --- Utility Functions for UI ---
def get_sentiment_text(score):
    """Maps model score to display text."""
    if score == 1:
        return "Positive"
    elif score == -1:
        return "Negative"
    else:
        return "Neutral"

def get_star_html(rating, size="1.5rem"):
    """Generates visual star rating based on an integer (1-5)."""
    full_stars = "★" * rating
    empty_stars = "☆" * (5 - rating)
    # Using orange for a vibrant, review-like color
    return f'<span style="color: orange; font-size: {size};">{full_stars}</span><span style="color: #ccc; font-size: {size};">{empty_stars}</span>'

def display_product_summary(product_id):
    """Calculates and displays key data science metrics for the product."""
    reviews = st.session_state.reviews[product_id]
    total_reviews = len(reviews)
    
    # Calculate average user rating and sentiment breakdown
    if total_reviews == 0:
        avg_rating = 0.0
        sentiment_counts = {'Positive': 0, 'Neutral': 0, 'Negative': 0}
    else:
        total_rating = sum(r['user_rating'] for r in reviews)
        avg_rating = total_rating / total_reviews
        
        sentiment_map = {1: 'Positive', 0: 'Neutral', -1: 'Negative'}
        sentiment_data = [sentiment_map[r['model_score']] for r in reviews]
        sentiment_counts = pd.Series(sentiment_data).value_counts().reindex(['Positive', 'Neutral', 'Negative'], fill_value=0).to_dict()

    st.subheader("Data Science Analysis Dashboard")
    
    col_total, col_avg, col_pos, col_neg = st.columns(4)

    # 1. Total Reviews Metric
    col_total.metric(label="Total Reviews", value=total_reviews)

    # 2. Average Rating Metric
    col_avg.metric(
        label="Average User Rating", 
        value=f"{avg_rating:.2f} / 5.0", 
        delta=f"({get_sentiment_text(1)}) Model Score Avg" if total_reviews > 0 else None,
        delta_color="off"
    )
    
    # 3. Sentiment Breakdown
    col_pos.metric(label="Model Positive", value=sentiment_counts['Positive'])
    col_neg.metric(label="Model Negative", value=sentiment_counts['Negative'])
    
    # Optional: Display a simple bar chart of sentiment distribution
    st.markdown("---")
    
    # Prepare data for a simple chart
    chart_data = pd.DataFrame(
        list(sentiment_counts.items()),
        columns=['Sentiment', 'Count']
    )
    st.bar_chart(chart_data, x='Sentiment', y='Count', color='Sentiment')
    
    st.markdown("---")


# --- Main UI Setup ---

st.set_page_config(
    page_title="E-commerce Sentiment Project", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for a clean, data science aesthetic (deep blue/white/gray)
st.markdown("""
    <style>
    /* Professional look */
    .stApp {
        background-color: #f0f2f6; /* Very light gray background */
        padding: 20px;
        font-family: 'Arial', sans-serif;
    }
    .product-details {
        border: 1px solid #d4d4d4;
        border-radius: 12px;
        padding: 25px;
        background-color: #ffffff;
        box-shadow: 0 6px 15px rgba(0, 0, 0, 0.08); /* More pronounced shadow */
    }
    .review-card {
        border: 1px solid #e5e5e5;
        border-left: 5px solid #007bff; /* Accent color on the left */
        border-radius: 8px;
        padding: 15px;
        margin-bottom: 15px;
        background-color: #fefefe;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p{
        font-size: 1.2rem; /* Larger tab names */
        font-weight: 600;
        color: #007bff;
    }
    /* Price styling */
    .product-price {
        color: #B12704; 
        font-size: 1.8em; 
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)


st.title("🔬 E-commerce Sentiment Analysis Project Demo")
st.markdown("This platform demonstrates the integration of a **Local SVM Sentiment Model** into an e-commerce environment to provide immediate, data-driven insights from user reviews.")
st.markdown("---")


if not model or not vectorizer:
    st.warning("Model assets are not loaded. Cannot run predictions.")
else:
    # Create tabs for each product
    product_tabs = st.tabs([p["name"] for p in PRODUCTS])

    for i, product in enumerate(PRODUCTS):
        with product_tabs[i]:
            
            # Use a container with a class for the product details card effect
            st.markdown('<div class="product-details">', unsafe_allow_html=True)
            
            # --- Product Header ---
            st.header(product["name"])
            st.markdown(f'<p class="product-price">${product["price"]:.2f}</p>', unsafe_allow_html=True)

            col_img, col_desc_form = st.columns([1, 2])
            
            with col_img:
                st.image(product["image_url"], caption=product["name"], use_column_width=True)
                st.caption(f"Item ID: {product['id']}")
                
            with col_desc_form:
                st.subheader("Product Information")
                st.write(product["description"])
                st.markdown("---")
                
                # --- Review Submission Form ---
                with st.form(key=f"form_{product['id']}", clear_on_submit=False):
                    st.subheader("Submit Your Review")
                    
                    col_rating, col_review = st.columns([1, 3])
                    
                    with col_rating:
                        user_rating_select = st.selectbox(
                            "Select Star Rating:",
                            options=["5 Stars", "4 Stars", "3 Stars", "2 Stars", "1 Star"],
                            key=f"rating_select_{product['id']}"
                        )

                    with col_review:
                        review_input = st.text_area(
                            "Review Text (Required):",
                            placeholder=f"What did you like or dislike about the {product['name']}?",
                            key=f"review_input_{product['id']}",
                            height=100,
                            label_visibility="collapsed"
                        )
                    
                    st.form_submit_button(
                        "Submit & Run Sentiment Model",
                        type="primary",
                        on_click=submit_review,
                        args=(product["id"],)
                    )
            
            st.markdown('</div>', unsafe_allow_html=True) # Close product-details container
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # --- Data Science Dashboard ---
            display_product_summary(product["id"])
            
            # --- Customer Reviews Section ---
            st.subheader(f"Customer Reviews ({len(st.session_state.reviews[product['id']])})")
            st.markdown("---")
            
            # Display Existing Reviews
            current_reviews = st.session_state.reviews[product["id"]]
            
            if current_reviews:
                for review in current_reviews:
                    model_score = review["model_score"]
                    user_rating = review["user_rating"]
                    sentiment_text = get_sentiment_text(model_score)
                    
                    # Custom styling based on model score
                    if model_score == 1:
                        icon, color = "✅", "green"
                    elif model_score == -1:
                        icon, color = "💔", "red"
                    else:
                        icon, color = "🟡", "orange"
                    
                    # Enhanced Review Card HTML
                    st.markdown(f"""
                    <div class="review-card">
                        <p style="margin-bottom: 5px; font-weight: bold;">
                            User Rating: {get_star_html(user_rating)}
                        </p>
                        <p style="font-size: 1.1em; font-weight: 500; margin-bottom: 5px; color: {color};">
                            Model Classification: {icon} **{sentiment_text}**
                        </p>
                        <p style="font-style: italic; margin-bottom: 10px;">"{review['text']}"</p>
                        <div style="border-top: 1px solid #eee; padding-top: 10px;">
                            <p style="font-size: 0.9em; color: #333;">
                                **Model Reasoning:** *{review['reasoning']}*
                            </p>
                            <p style="font-size: 0.75em; color: #999; text-align: right; margin-top: 5px;">
                                Reviewed on: {review['date']}
                            </p>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No customer reviews for this product yet. Submit your feedback to see the model in action!")


# Information footer
st.markdown("---")
st.caption("Data Science Project Details: Uses TF-IDF (1,2-grams) + Linear SVM model trained on Amazon data for sentiment classification.")

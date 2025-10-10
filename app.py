import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np 
from sklearn.feature_extraction.text import TfidfVectorizer # Only for type reference
from datetime import datetime
import pandas as pd 
import plotly.express as px # Added for interactive charting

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
        "image_url": "https://placehold.co/400x400/583626/ffffff?text=Coffee+Beans",
        "features": ["Dark Roast", "Organic", "Smooth Finish", "Chocolate/Caramel Notes"] # NEW FEATURE LIST
    },
    {
        "id": "tea_002",
        "name": "Lavender Earl Grey Tea",
        "price": 14.50,
        "description": "A calming black tea blended with French lavender and bergamot. Ideal for evening relaxation.",
        "image_url": "https://placehold.co/400x400/6A5ACD/ffffff?text=Luxury+Tea",
        "features": ["Aromatic Blend", "French Lavender", "Caffeine Low", "Calming"] # NEW FEATURE LIST
    },
    {
        "id": "snack_003",
        "name": "Artisan Sea Salt Crackers",
        "price": 8.75,
        "description": "Hand-baked, crispy crackers lightly dusted with sea salt. Great with cheese or dips.",
        "image_url": "https://placehold.co/400x400/DAA520/ffffff?text=Crackers+Snack",
        "features": ["Hand-Baked", "Crispy Texture", "Sea Salt", "Versatile Pairing"] # NEW FEATURE LIST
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
    return f'<span style="color: #FFC300; font-size: {size};">{full_stars}</span><span style="color: #ccc; font-size: {size};">{empty_stars}</span>'


def display_product_summary(product_id):
    """Calculates and displays key data science metrics and charts for the product."""
    reviews = st.session_state.reviews[product_id]
    total_reviews = len(reviews)
    
    # Calculate average user rating and sentiment breakdown
    if total_reviews == 0:
        avg_rating = 0.0
        sentiment_counts = {'Positive': 0, 'Neutral': 0, 'Negative': 0}
        agreement_rate = 0.0 # NEW
    else:
        total_rating = sum(r['user_rating'] for r in reviews)
        avg_rating = total_rating / total_reviews
        
        sentiment_map = {1: 'Positive', 0: 'Neutral', -1: 'Negative'}
        
        # Create DataFrame for analysis and charting
        df_reviews = pd.DataFrame(reviews)
        df_reviews['sentiment'] = df_reviews['model_score'].apply(lambda x: sentiment_map.get(x, 'Neutral'))
        
        # 1. Calculate Model-User Agreement (NEW INSIGHT)
        # Alignment: User High (4/5) + Model Positive (1) OR User Low (1/2) + Model Negative (-1)
        positive_agreement = (df_reviews['user_rating'] >= 4) & (df_reviews['model_score'] == 1)
        negative_agreement = (df_reviews['user_rating'] <= 2) & (df_reviews['model_score'] == -1)
        total_aligned = positive_agreement.sum() + negative_agreement.sum()
        agreement_rate = (total_aligned / total_reviews) * 100
        
        # 2. Sentiment Counts for Pie Chart
        sentiment_counts = df_reviews['sentiment'].value_counts().reindex(['Positive', 'Neutral', 'Negative'], fill_value=0).to_dict()
        df_sentiment = pd.DataFrame(list(sentiment_counts.items()), columns=['Sentiment', 'Count'])

        # 3. Rolling Average for Line Chart
        df_reviews['score_numeric'] = df_reviews['model_score'].replace({-1: 1, 0: 3, 1: 5}) # Map model score to 1-5 scale for better visualization
        df_reviews['rolling_avg'] = df_reviews['score_numeric'].expanding().mean().round(2)
        df_analysis = df_reviews[['date', 'rolling_avg']]


    st.subheader("Data Science Analysis Dashboard")
    st.caption("Insights based on the model's classification of submitted reviews.")
    
    # Increased columns to include Model-User Agreement metric
    col_total, col_avg, col_pos, col_neg, col_agree = st.columns(5) 

    # 1. Total Reviews Metric
    col_total.metric(label="Total Reviews", value=total_reviews)

    # 2. Average Rating Metric
    col_avg.metric(
        label="Avg User Rating", 
        value=f"{avg_rating:.2f} / 5.0", 
    )
    
    # 3. Sentiment Breakdown Metrics
    col_pos.metric(label="Model Positive", value=sentiment_counts['Positive'], delta=f"{sentiment_counts['Positive'] / total_reviews * 100:.1f}%" if total_reviews > 0 else None, delta_color="normal")
    col_neg.metric(label="Model Negative", value=sentiment_counts['Negative'], delta=f"-{sentiment_counts['Negative'] / total_reviews * 100:.1f}%" if total_reviews > 0 else None, delta_color="inverse")
    
    # 4. NEW Model-User Agreement Metric
    col_agree.metric(
        label="Model-User Agreement",
        value=f"{agreement_rate:.1f}%",
        help="Percentage of reviews where a 4/5 star rating aligns with a Positive model score, OR a 1/2 star rating aligns with a Negative model score."
    )
    
    st.markdown("---")
    
    chart_col_1, chart_col_2 = st.columns(2)

    with chart_col_1:
        st.markdown("**Model Sentiment Distribution**")
        if total_reviews > 0:
            color_map = {'Positive': 'green', 'Neutral': 'orange', 'Negative': 'red'}
            fig = px.pie(
                df_sentiment, 
                values='Count', 
                names='Sentiment', 
                title='Percentage of Model Classification',
                color='Sentiment',
                color_discrete_map=color_map
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(showlegend=False, margin=dict(t=30, b=0, l=0, r=0))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Submit reviews to see the sentiment distribution chart.")

    with chart_col_2:
        st.markdown("**Average Sentiment Trend Over Time**")
        if total_reviews > 1:
            # Map sentiment score for better line chart visualization
            fig_line = px.line(
                df_analysis,
                x=df_analysis.index, # Use index as review number
                y='rolling_avg',
                title='Rolling Average Model Score (1=Bad, 5=Great)',
                markers=True
            )
            fig_line.update_traces(line_color='#1a75ff') # Use new primary color
            fig_line.update_layout(margin=dict(t=30, b=0, l=0, r=0))
            fig_line.update_xaxes(title_text="Review Submission Order")
            fig_line.update_yaxes(range=[1, 5], title_text="Rolling Average Score")
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("Need at least two reviews to show sentiment trend.")

    st.markdown("---")

def display_overall_dashboard():
    """Displays aggregated metrics across all products."""
    all_reviews = []
    for product_id, reviews in st.session_state.reviews.items():
        product_name = next(p["name"] for p in PRODUCTS if p["id"] == product_id)
        for review in reviews:
            review_copy = review.copy()
            review_copy['product'] = product_name
            all_reviews.append(review_copy)
            
    st.title("🌎 E-commerce Store Analytics Overview")
    st.markdown("This dashboard provides a high-level comparison of model performance and sentiment across all products.")

    if not all_reviews:
        st.warning("No reviews submitted across the entire store yet. Submit a few reviews in the product tabs to populate this dashboard!")
        return
        
    df_all = pd.DataFrame(all_reviews)
    total_reviews_store = len(df_all)

    # Calculate store-wide average user rating
    avg_store_rating = df_all['user_rating'].mean().round(2)
    
    # --- NEW: Overall Store Agreement Rate ---
    positive_agreement = (df_all['user_rating'] >= 4) & (df_all['model_score'] == 1)
    negative_agreement = (df_all['user_rating'] <= 2) & (df_all['model_score'] == -1)
    total_aligned = positive_agreement.sum() + negative_agreement.sum()
    overall_agreement_rate = (total_aligned / total_reviews_store) * 100 if total_reviews_store > 0 else 0.0
    
    total_positive_count = df_all[df_all['model_score'] == 1].shape[0]
    overall_positive_rate = (total_positive_count / total_reviews_store) * 100 if total_reviews_store > 0 else 0.0
    
    col_1, col_2, col_3, col_4 = st.columns(4) # Increased columns
    col_1.metric("Total Store Reviews", total_reviews_store)
    col_2.metric("Overall Avg User Rating", f"{avg_store_rating} / 5.0")
    col_3.metric("Overall Model Agreement", f"{overall_agreement_rate:.1f}%", help="Percentage of reviews where model sentiment aligns with extreme user star ratings (4/5 or 1/2).")
    col_4.metric("Store Positive Rate (Model)", f"{overall_positive_rate:.1f}%", delta_color="normal")
    
    # Calculate product sentiment comparison
    sentiment_map = {1: 'Positive', 0: 'Neutral', -1: 'Negative'}
    df_all['sentiment'] = df_all['model_score'].apply(lambda x: sentiment_map.get(x, 'Neutral'))
    
    # Calculate percentage of Positive reviews per product
    product_comparison = df_all.groupby('product')['sentiment'].value_counts(normalize=True).mul(100).rename('percentage').reset_index()
    df_positive = product_comparison[product_comparison['sentiment'] == 'Positive'].rename(columns={'percentage': 'Positive %'})
    df_summary = df_all.groupby('product').agg(
        Total_Reviews=('text', 'count'),
        Avg_User_Rating=('user_rating', 'mean')
    ).reset_index().merge(df_positive[['product', 'Positive %']], on='product', how='left').fillna({'Positive %': 0}).round(2)
    
    
    st.markdown("---")
    st.subheader("Product Comparison by Model Positive %")
    
    # Interactive Bar Chart for Comparison
    fig_comp = px.bar(
        df_summary.sort_values(by='Positive %', ascending=False), 
        x='product', 
        y='Positive %', 
        color='Positive %', 
        color_continuous_scale=px.colors.sequential.deep, # Updated color scheme
        hover_data=['Total_Reviews', 'Avg_User_Rating'],
        labels={'product': 'Product Name', 'Positive %': 'Positive Sentiment (%)'},
        template='plotly_white'
    )
    st.plotly_chart(fig_comp, use_container_width=True)
    
    st.markdown("---")
    st.subheader("Detailed Product Metrics")
    st.dataframe(df_summary, use_container_width=True)

# --- Main UI Setup ---

st.set_page_config(
    page_title="E-commerce Sentiment Project", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for a clean, data science aesthetic (deep blue/white/gray)
st.markdown("""
    <style>
    /* Professional look and updated color scheme for 'more beautiful ui' */
    .stApp {
        background-color: #f7f9fc; /* Lighter background */
        padding: 25px;
        font-family: 'Inter', sans-serif; /* Set a modern font */
    }
    .product-details {
        border: 1px solid #dcdcdc;
        border-radius: 16px; /* More rounded corners */
        padding: 30px;
        background-color: #ffffff;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.05); /* Softer, larger shadow */
    }
    .review-card {
        border: 1px solid #e5e5e5;
        border-left: 6px solid #1a75ff; /* Primary color accent on left */
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        background-color: #ffffff;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    }
    /* Color change for tabs */
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p{
        font-size: 1.2rem;
        font-weight: 700;
        color: #1a75ff; /* Vibrant primary blue */
    }
    /* Price styling */
    .product-price {
        color: #E67E22; /* Warm, attractive orange/red */
        font-size: 2.0em; 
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
    # Create tabs for overall dashboard and each product
    all_tabs_names = ["E-commerce Overview"] + [p["name"] for p in PRODUCTS]
    all_tabs = st.tabs(all_tabs_names)
    
    # 1. Overall Dashboard Tab
    with all_tabs[0]:
        display_overall_dashboard()

    # 2. Individual Product Tabs
    for i, product in enumerate(PRODUCTS):
        # We start at index 1 for the product tabs since index 0 is the overview
        with all_tabs[i + 1]: 
            
            # Use a container with a class for the product details card effect
            st.markdown('<div class="product-details">', unsafe_allow_html=True)
            
            # --- Product Header ---
            st.header(product["name"])
            st.markdown(f'<p class="product-price">${product["price"]:.2f}</p>', unsafe_allow_html=True)

            col_img, col_desc_form = st.columns([1, 2])
            
            with col_img:
                st.image(product["image_url"], caption=product["name"], use_column_width=True)
                st.caption(f"Item ID: {product['id']}")
                
                # --- NEW: Key Feature List Display ---
                st.markdown("### Key Product Features")
                for feature in product.get("features", []):
                    st.markdown(f"- **{feature}**")
                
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
st.caption("Data Science Project Details: Uses TF-IDF (1,2-grams) + Linear SVM model. Requires 'sentiment_model_optimized.pkl' and 'tfidf_vectorizer_optimized.pkl'.")

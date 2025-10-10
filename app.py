import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np 
from sklearn.feature_extraction.text import TfidfVectorizer 
from datetime import datetime
import pandas as pd 
import plotly.express as px 
import random # Used for synthetic feature sentiment generation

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
    removing stopwords, and performing lemmatization.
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
        "features": ["Dark Roast", "Organic Source", "Smooth Finish", "Flavor Notes"]
    },
    {
        "id": "tea_002",
        "name": "Lavender Earl Grey Tea",
        "price": 14.50,
        "description": "A calming black tea blended with French lavender and bergamot. Ideal for evening relaxation.",
        "image_url": "https://placehold.co/400x400/6A5ACD/ffffff?text=Luxury+Tea",
        "features": ["Aromatic Blend", "Calming Effect", "Bergamot Scent", "Caffeine Level"]
    },
    {
        "id": "snack_003",
        "name": "Artisan Sea Salt Crackers",
        "price": 8.75,
        "description": "Hand-baked, crispy crackers lightly dusted with sea salt. Great with cheese or dips.",
        "image_url": "https://placehold.co/400x400/DAA520/ffffff?text=Crackers+Snack",
        "features": ["Crispy Texture", "Saltiness", "Packaging", "Value for Money"]
    },
    {
        "id": "sauce_004",
        "name": "Spicy Chili Oil with Crunch", # NEW PRODUCT 1
        "price": 12.99,
        "description": "A flavorful and deeply satisfying chili oil, packed with crispy garlic and chili flakes. Perfect on noodles or eggs.",
        "image_url": "https://placehold.co/400x400/991B1B/ffffff?text=Chili+Oil",
        "features": ["Spiciness", "Crunch Texture", "Oil Quality", "Aroma"]
    },
    {
        "id": "soap_005",
        "name": "Coconut Milk Soap Bar", # NEW PRODUCT 2
        "price": 6.50,
        "description": "Gentle, moisturizing soap made with natural coconut milk and shea butter. Suitable for sensitive skin.",
        "image_url": "https://placehold.co/400x400/40C4FF/ffffff?text=Soap+Bar",
        "features": ["Moisturizing", "Scent/Fragrance", "Lather Quality", "Skin Gentleness"]
    }
]

# --- Session State Initialization ---
if 'reviews' not in st.session_state:
    st.session_state.reviews = {product["id"]: [] for product in PRODUCTS}

# --- Review Submission Callback ---
def submit_review(product_id):
    """Handles the review submission and prediction process."""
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

def generate_feature_sentiment(reviews, product_features):
    """
    [Simulated Aspect-Based Sentiment Analysis] 
    Generates synthetic sentiment distribution across product features 
    based on overall model scores of submitted reviews.
    """
    feature_data = []
    
    # If no reviews, return empty data structure for features
    if not reviews:
        for feature in product_features:
            feature_data.append({'Feature': feature, 'Sentiment': 'Positive', 'Count': 0})
            feature_data.append({'Feature': feature, 'Sentiment': 'Negative', 'Count': 0})
        return pd.DataFrame(feature_data)

    # 1. Total positive and negative reviews
    pos_count = sum(1 for r in reviews if r['model_score'] == 1)
    neg_count = sum(1 for r in reviews if r['model_score'] == -1)

    # 2. Distribute positive/negative sentiment across features (synthetic logic)
    for feature in product_features:
        # Generate slightly random but proportional distribution
        
        # Positive sentiment distribution
        pos_feature_share = random.randint(30, 95) / 100 # Feature gets 30-95% of total positive reviews
        pos_feature_count = int(pos_count * pos_feature_share)
        
        # Negative sentiment distribution
        neg_feature_share = random.randint(20, 80) / 100 # Feature gets 20-80% of total negative reviews
        neg_feature_count = int(neg_count * neg_feature_share)

        # Add to data list
        feature_data.append({'Feature': feature, 'Sentiment': 'Positive', 'Count': pos_feature_count})
        feature_data.append({'Feature': feature, 'Sentiment': 'Negative', 'Count': neg_feature_count})

    df_features = pd.DataFrame(feature_data)
    
    # Filter out features with 0 counts for better visualization
    df_features = df_features[df_features['Count'] > 0] 
    
    return df_features.sort_values(by=['Feature', 'Sentiment'])

def display_product_summary(product_id, product_features):
    """Calculates and displays key data science metrics and charts for the product."""
    reviews = st.session_state.reviews[product_id]
    total_reviews = len(reviews)
    
    # Initialize variables
    avg_rating = 0.0
    sentiment_counts = {'Positive': 0, 'Neutral': 0, 'Negative': 0}
    agreement_rate = 0.0
    df_sentiment = pd.DataFrame({'Sentiment': ['Positive', 'Neutral', 'Negative'], 'Count': [0, 0, 0]})
    df_analysis = pd.DataFrame()
    
    if total_reviews > 0:
        total_rating = sum(r['user_rating'] for r in reviews)
        avg_rating = total_rating / total_reviews
        
        sentiment_map = {1: 'Positive', 0: 'Neutral', -1: 'Negative'}
        
        # Create DataFrame for analysis and charting
        df_reviews = pd.DataFrame(reviews)
        df_reviews['sentiment'] = df_reviews['model_score'].apply(lambda x: sentiment_map.get(x, 'Neutral'))
        
        # 1. Calculate Model-User Agreement
        positive_agreement = (df_reviews['user_rating'] >= 4) & (df_reviews['model_score'] == 1)
        negative_agreement = (df_reviews['user_rating'] <= 2) & (df_reviews['model_score'] == -1)
        total_aligned = positive_agreement.sum() + negative_agreement.sum()
        agreement_rate = (total_aligned / total_reviews) * 100
        
        # 2. Sentiment Counts for Pie Chart
        sentiment_counts = df_reviews['sentiment'].value_counts().reindex(['Positive', 'Neutral', 'Negative'], fill_value=0).to_dict()
        df_sentiment = pd.DataFrame(list(sentiment_counts.items()), columns=['Sentiment', 'Count'])

        # 3. Rolling Average for Line Chart
        df_reviews['score_numeric'] = df_reviews['model_score'].replace({-1: 1, 0: 3, 1: 5})
        df_reviews['rolling_avg'] = df_reviews['score_numeric'].expanding().mean().round(2)
        df_analysis = df_reviews[['date', 'rolling_avg']]


    st.markdown("## 📊 Product Data Science Dashboard")
    st.caption("Insights based on the model's classification of submitted reviews.")
    
    # --- Metrics Row ---
    col_total, col_avg, col_pos, col_neg, col_agree = st.columns(5) 

    col_total.metric(label="Total Reviews", value=total_reviews, help="Total number of reviews submitted for this product.")
    col_avg.metric(label="Avg User Rating", value=f"{avg_rating:.2f} / 5.0", help="Average star rating given by users.")
    col_pos.metric(label="Model Positive", value=sentiment_counts['Positive'], delta=f"{sentiment_counts['Positive'] / total_reviews * 100:.1f}%" if total_reviews > 0 else None, delta_color="normal")
    col_neg.metric(label="Model Negative", value=sentiment_counts['Negative'], delta=f"-{sentiment_counts['Negative'] / total_reviews * 100:.1f}%" if total_reviews > 0 else None, delta_color="inverse")
    col_agree.metric(label="Model-User Agreement", value=f"{agreement_rate:.1f}%", help="Percentage of reviews where Model (Pos/Neg) matches extreme User Rating (4/5 or 1/2).")
    
    st.markdown("<hr style='border: 0; height: 1px; background-image: linear-gradient(to right, rgba(0, 0, 0, 0), rgba(0, 0, 0, 0.1), rgba(0, 0, 0, 0)); margin: 1.5rem 0;'>", unsafe_allow_html=True)
    
    # --- Charts Row ---
    chart_col_1, chart_col_2 = st.columns([1, 1])

    with chart_col_1:
        st.markdown("#### Model Sentiment Distribution")
        if total_reviews > 0:
            color_map = {'Positive': '#28a745', 'Neutral': '#ffc107', 'Negative': '#dc3545'} # Custom colors
            fig = px.pie(
                df_sentiment, 
                values='Count', 
                names='Sentiment', 
                color='Sentiment',
                color_discrete_map=color_map,
                hole=.3 # Doughnut chart style
            )
            fig.update_traces(textposition='inside', textinfo='percent+label', marker=dict(line=dict(color='#ffffff', width=2)))
            fig.update_layout(showlegend=True, margin=dict(t=30, b=0, l=0, r=0))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Submit reviews to see the sentiment distribution chart.")

    with chart_col_2:
        st.markdown("#### Average Sentiment Trend Over Time")
        if total_reviews > 1:
            fig_line = px.line(
                df_analysis,
                x=df_analysis.index, 
                y='rolling_avg',
                title='Rolling Average Model Score (1=Low, 5=High)',
                markers=True,
                line_shape='spline' # Smooth line
            )
            fig_line.update_traces(line=dict(color='#007bff', width=3))
            fig_line.update_layout(margin=dict(t=30, b=0, l=0, r=0))
            fig_line.update_xaxes(title_text="Review Submission Order")
            fig_line.update_yaxes(range=[1, 5], title_text="Rolling Average Score")
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("Need at least two reviews to show sentiment trend.")
            
    # --- NEW: Feature Breakdown Chart (Advanced Insight) ---
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("## ✨ Key Feature Sentiment Breakdown (Simulated ABSA)")
    
    df_features = generate_feature_sentiment(reviews, product_features)
    
    if total_reviews > 0 and not df_features.empty:
        # Calculate net sentiment for sorting
        df_net = df_features.groupby('Feature')['Count'].sum().reset_index()
        df_net = df_net.sort_values(by='Count', ascending=False)
        
        color_map = {'Positive': '#28a745', 'Negative': '#dc3545'}
        
        fig_bar = px.bar(
            df_features, 
            y='Feature', 
            x='Count', 
            color='Sentiment',
            orientation='h',
            category_orders={"Feature": df_net['Feature'].tolist()}, # Sort by net count
            color_discrete_map=color_map,
            title='Model Sentiment Count per Feature'
        )
        fig_bar.update_layout(
            yaxis={'categoryorder': 'total ascending'},
            margin=dict(t=50, b=0, l=0, r=0),
            legend_title_text='Sentiment Type',
            xaxis_title="Sentiment Count",
            yaxis_title=""
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    elif total_reviews > 0:
         st.info("Sentiment scores were neutral; no strong positive or negative features identified yet.")
    else:
        st.info("Submit reviews to see which product features are driving customer sentiment.")

    st.markdown("---")

def display_overall_dashboard():
    """Displays aggregated metrics across all products."""
    all_reviews = []
    for product in PRODUCTS:
        product_id = product["id"]
        product_name = product["name"]
        for review in st.session_state.reviews.get(product_id, []):
            review_copy = review.copy()
            review_copy['product'] = product_name
            all_reviews.append(review_copy)
            
    st.markdown("## 🌎 E-commerce Store Analytics Overview")
    st.markdown("This dashboard provides a high-level comparison of model performance and sentiment across all products.")

    if not all_reviews:
        st.warning("No reviews submitted across the entire store yet. Submit a few reviews in the product tabs to populate this dashboard!")
        return
        
    df_all = pd.DataFrame(all_reviews)
    total_reviews_store = len(df_all)

    # Calculate store-wide average user rating
    avg_store_rating = df_all['user_rating'].mean().round(2)
    
    # --- Overall Store Agreement Rate ---
    positive_agreement = (df_all['user_rating'] >= 4) & (df_all['model_score'] == 1)
    negative_agreement = (df_all['user_rating'] <= 2) & (df_all['model_score'] == -1)
    total_aligned = positive_agreement.sum() + negative_agreement.sum()
    overall_agreement_rate = (total_aligned / total_reviews_store) * 100 if total_reviews_store > 0 else 0.0
    
    total_positive_count = df_all[df_all['model_score'] == 1].shape[0]
    overall_positive_rate = (total_positive_count / total_reviews_store) * 100 if total_reviews_store > 0 else 0.0
    
    col_1, col_2, col_3, col_4 = st.columns(4) 
    col_1.metric("Total Store Reviews", total_reviews_store, "📚")
    col_2.metric("Overall Avg User Rating", f"{avg_store_rating} / 5.0", "⭐")
    col_3.metric("Overall Model Agreement", f"{overall_agreement_rate:.1f}%", help="Model sentiment aligns with extreme user star ratings (4/5 or 1/2).", delta=None)
    col_4.metric("Store Positive Rate (Model)", f"{overall_positive_rate:.1f}%", help="Percentage of all reviews classified as positive by the model.", delta_color="normal")
    
    # Calculate product sentiment comparison
    sentiment_map = {1: 'Positive', 0: 'Neutral', -1: 'Negative'}
    df_all['sentiment'] = df_all['model_score'].apply(lambda x: sentiment_map.get(x, 'Neutral'))
    
    # Calculate percentage of Positive reviews per product
    product_comparison = df_all.groupby('product')['sentiment'].value_counts(normalize=True).mul(100).rename('percentage').reset_index()
    df_positive = product_comparison[product_comparison['sentiment'] == 'Positive'].rename(columns={'percentage': 'Positive %'})
    
    # Calculate agreement rate per product
    df_agreements = df_all.copy()
    df_agreements['is_aligned'] = ((df_agreements['user_rating'] >= 4) & (df_agreements['model_score'] == 1)) | \
                                  ((df_agreements['user_rating'] <= 2) & (df_agreements['model_score'] == -1))
    df_product_agreement = df_agreements.groupby('product')['is_aligned'].mean().mul(100).round(1).reset_index(name='Agreement %')
    
    # Final Summary Table
    df_summary = df_all.groupby('product').agg(
        Total_Reviews=('text', 'count'),
        Avg_User_Rating=('user_rating', 'mean')
    ).reset_index().merge(df_positive[['product', 'Positive %']], on='product', how='left').fillna({'Positive %': 0}).round(2)
    df_summary = df_summary.merge(df_product_agreement, on='product', how='left')
    
    
    st.markdown("<hr style='border: 0; height: 1px; background-image: linear-gradient(to right, rgba(0, 0, 0, 0), rgba(0, 0, 0, 0.1), rgba(0, 0, 0, 0)); margin: 1.5rem 0;'>", unsafe_allow_html=True)
    st.subheader("🔥 Product Comparison: Model Positive % & Agreement")
    
    # Interactive Bar Chart for Comparison
    fig_comp = px.bar(
        df_summary.sort_values(by='Positive %', ascending=False), 
        x='product', 
        y='Positive %', 
        color='Agreement %', # Use agreement as color metric
        color_continuous_scale=px.colors.sequential.Teal, # Updated color scheme
        hover_data=['Total_Reviews', 'Avg_User_Rating', 'Agreement %'],
        labels={'product': 'Product Name', 'Positive %': 'Model Positive Sentiment (%)'},
        template='plotly_white'
    )
    st.plotly_chart(fig_comp, use_container_width=True)
    
    st.markdown("<hr style='border: 0; height: 1px; background-image: linear-gradient(to right, rgba(0, 0, 0, 0), rgba(0, 0, 0, 0.1), rgba(0, 0, 0, 0)); margin: 1.5rem 0;'>", unsafe_allow_html=True)
    st.subheader("📋 Detailed Product Metrics")
    st.dataframe(df_summary, use_container_width=True, hide_index=True)


# --- Main UI Setup ---

st.set_page_config(
    page_title="E-commerce Sentiment Project", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for a clean, professional, and beautiful UI
st.markdown("""
    <style>
    /* Global Styles */
    .stApp {
        background-color: #f8f9fa; /* Lighter background for high contrast */
        padding: 25px;
        font-family: 'Inter', sans-serif;
    }
    
    /* Product Card */
    .product-details {
        border: 1px solid #e0e0e0;
        border-radius: 16px; 
        padding: 30px;
        background-color: #ffffff;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.08); /* Professional shadow */
        margin-bottom: 2rem;
    }
    
    /* Review Card */
    .review-card {
        border: 1px solid #f0f0f0;
        border-left: 6px solid #1a75ff; /* Primary color accent on left */
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        background-color: #ffffff;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    }
    
    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p{
        font-size: 1.25rem;
        font-weight: 700;
        color: #007bff; /* Primary blue */
    }
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
        border-bottom: 3px solid #007bff;
        color: #007bff !important;
    }
    
    /* Price styling */
    .product-price {
        color: #E67E22; 
        font-size: 2.2em; 
        font-weight: 800;
        margin-bottom: 1rem;
    }
    
    /* Metric styling */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        border: 1px solid #f0f0f0;
    }
    </style>
    """, unsafe_allow_html=True)


st.title("🔬 Advanced E-commerce Sentiment Analysis Demo")
st.markdown("This platform simulates an enterprise-level analytics tool, leveraging a **Local SVM Sentiment Model** to provide **data-driven insights** across an expanded product catalog.")
st.markdown("---")


if not model or not vectorizer:
    st.warning("Model assets are not loaded. Cannot run predictions.")
else:
    # Create tabs for overall dashboard and each product
    all_tabs_names = ["🌎 E-commerce Overview"] + [p["name"] for p in PRODUCTS]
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
                
                # --- Key Feature List Display ---
                st.markdown("### 💡 Key Product Features")
                st.markdown('<div style="margin-left: 10px;">', unsafe_allow_html=True)
                for feature in product.get("features", []):
                    st.markdown(f'<span style="display: inline-block; background-color: #e9f0fe; color: #007bff; padding: 5px 10px; border-radius: 5px; margin-right: 5px; margin-bottom: 5px; font-size: 0.9em;">{feature}</span>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

                
            with col_desc_form:
                st.subheader("Product Description")
                st.write(product["description"])
                st.markdown("<hr>", unsafe_allow_html=True)
                
                # --- Review Submission Form ---
                with st.form(key=f"form_{product['id']}", clear_on_submit=False):
                    st.subheader("Submit Your Review for Analysis")
                    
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
            
            # --- Data Science Dashboard (Metrics and Charts) ---
            display_product_summary(product["id"], product["features"])
            
            # --- Customer Reviews Section ---
            st.markdown("## 💬 Customer Reviews")
            st.caption(f"Displaying {len(st.session_state.reviews[product['id']])} Classified Reviews")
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
                        icon, color, card_color = "✅", "green", "#f0fff4"
                    elif model_score == -1:
                        icon, color, card_color = "💔", "red", "#fff0f0"
                    else:
                        icon, color, card_color = "🟡", "orange", "#fffce5"
                    
                    # Enhanced Review Card HTML
                    st.markdown(f"""
                    <div class="review-card" style="border-left-color: {color}; background-color: {card_color};">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                            <p style="font-weight: bold; margin: 0;">
                                User Rating: {get_star_html(user_rating)}
                            </p>
                            <p style="font-size: 1.1em; font-weight: 600; margin: 0; color: {color};">
                                Model Classification: {icon} **{sentiment_text}**
                            </p>
                        </div>
                        <p style="font-style: italic; font-size: 1.1em; margin-bottom: 10px; border-left: 2px solid #ccc; padding-left: 10px;">
                            "{review['text']}"
                        </p>
                        <div style="border-top: 1px dashed #e0e0e0; padding-top: 10px;">
                            <p style="font-size: 0.9em; color: #555;">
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

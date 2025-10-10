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
import random 

# --- NLTK Downloads and Initialization (Essential for Preprocessing) ---
try:
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
except LookupError:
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
# 2. Preprocessing Function 
# ==============================================================================

def clean_text(text):
    """Cleans and tokenizes text for prediction."""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return ' '.join(words)


# ==============================================================================
# 3. Core Sentiment Analysis Function (UPDATED: Added Confidence)
# ==============================================================================

def analyze_sentiment(review_text):
    """Analyzes sentiment and simulates a confidence score."""
    if not model or not vectorizer or not review_text.strip():
        return None 
    
    try:
        cleaned_text = clean_text(review_text)
        X_vec = vectorizer.transform([cleaned_text])
        prediction = model.predict(X_vec)
        score = int(prediction[0])
        
        # --- Simulate Confidence Score ---
        if score != 0:
            # High confidence for definitive classifications (Positive/Negative)
            confidence = random.randint(85, 99) 
            reasoning = "The model identified strong positive/negative language, indicating high confidence in the classification."
        else:
            # Lower confidence for neutral classification, indicating ambiguity
            confidence = random.randint(55, 75) 
            reasoning = "The input lacked strong emotional signals, resulting in a neutral classification and moderate confidence."
        # -------------------------------------

        return {
            "sentimentScore": score,
            "confidence": confidence, 
            "reasoning": reasoning
        }
        
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None


# ==============================================================================
# 4. Product Data and Streamlit UI Setup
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
        "name": "Spicy Chili Oil with Crunch", 
        "price": 12.99,
        "description": "A flavorful and deeply satisfying chili oil, packed with crispy garlic and chili flakes. Perfect on noodles or eggs.",
        "image_url": "https://placehold.co/400x400/991B1B/ffffff?text=Chili+Oil",
        "features": ["Spiciness", "Crunch Texture", "Oil Quality", "Aroma"]
    },
    {
        "id": "soap_005",
        "name": "Coconut Milk Soap Bar", 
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
    review_text = st.session_state.get(f"review_input_{product_id}")
    user_rating = st.session_state.get(f"rating_select_{product_id}")
    
    if not review_text or not user_rating:
        st.error("Please provide both a star rating and review text!")
        return

    with st.spinner(f'Analyzing sentiment for {product_id}...'):
        analysis_result = analyze_sentiment(review_text)

    if analysis_result:
        new_review = {
            "text": review_text,
            "user_rating": int(user_rating.split(' ')[0]),
            "model_score": analysis_result["sentimentScore"],
            "confidence": analysis_result["confidence"], 
            "reasoning": analysis_result["reasoning"],
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Use .insert(0, ...) to add newest review to the top
        st.session_state.reviews.setdefault(product_id, []).insert(0, new_review)
        st.toast(f"Review submitted! Model classified: {get_sentiment_text(new_review['model_score'])}")
        
        # Clear form inputs
        st.session_state[f"review_input_{product_id}"] = ""
        st.session_state[f"rating_select_{product_id}"] = "5 Stars"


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
    return f'<span style="color: #FFB300; font-size: {size};">{full_stars}</span><span style="color: #ccc; font-size: {size};">{empty_stars}</span>'

def generate_feature_sentiment(reviews, product_features):
    """
    [Simulated Aspect-Based Sentiment Analysis] 
    Generates synthetic sentiment distribution across product features.
    """
    feature_data = []
    
    if not reviews:
        return pd.DataFrame()

    pos_count = sum(1 for r in reviews if r['model_score'] == 1)
    neg_count = sum(1 for r in reviews if r['model_score'] == -1)

    for feature in product_features:
        # Generate slightly random but proportional distribution
        pos_feature_share = random.randint(30, 95) / 100
        pos_feature_count = int(pos_count * pos_feature_share)
        
        neg_feature_share = random.randint(20, 80) / 100
        neg_feature_count = int(neg_count * neg_feature_share)

        feature_data.append({'Feature': feature, 'Sentiment': 'Positive', 'Count': pos_feature_count})
        feature_data.append({'Feature': feature, 'Sentiment': 'Negative', 'Count': neg_feature_count})

    df_features = pd.DataFrame(feature_data)
    df_features = df_features[df_features['Count'] > 0] 
    
    return df_features.sort_values(by=['Feature', 'Sentiment'])

def display_product_summary(product_id, product_features):
    """Calculates and displays key data science metrics and charts for the product."""
    # FIX: Use .get() defensively to prevent KeyError during unexpected state resets
    reviews = st.session_state.reviews.get(product_id, [])
    total_reviews = len(reviews)
    
    # --- Calculation Block ---
    avg_rating = 0.0
    sentiment_counts = {'Positive': 0, 'Neutral': 0, 'Negative': 0}
    agreement_rate = 0.0
    df_sentiment = pd.DataFrame({'Sentiment': ['Positive', 'Neutral', 'Negative'], 'Count': [0, 0, 0]})
    df_analysis = pd.DataFrame()
    avg_confidence = 0.0
    
    if total_reviews > 0:
        df_reviews = pd.DataFrame(reviews)
        
        # Ratings
        total_rating = sum(r['user_rating'] for r in reviews)
        avg_rating = total_rating / total_reviews
        
        # Confidence
        avg_confidence = df_reviews['confidence'].mean().round(1)
        
        sentiment_map = {1: 'Positive', 0: 'Neutral', -1: 'Negative'}
        df_reviews['sentiment'] = df_reviews['model_score'].apply(lambda x: sentiment_map.get(x, 'Neutral'))
        
        # Calculate Model-User Agreement
        positive_agreement = (df_reviews['user_rating'] >= 4) & (df_reviews['model_score'] == 1)
        negative_agreement = (df_reviews['user_rating'] <= 2) & (df_reviews['model_score'] == -1)
        total_aligned = positive_agreement.sum() + negative_agreement.sum()
        agreement_rate = (total_aligned / total_reviews) * 100
        
        sentiment_counts = df_reviews['sentiment'].value_counts().reindex(['Positive', 'Neutral', 'Negative'], fill_value=0).to_dict()
        df_sentiment = pd.DataFrame(list(sentiment_counts.items()), columns=['Sentiment', 'Count'])

        df_reviews['score_numeric'] = df_reviews['model_score'].replace({-1: 1, 0: 3, 1: 5})
        df_reviews['rolling_avg'] = df_reviews['score_numeric'].expanding().mean().round(2)
        df_analysis = df_reviews[['date', 'rolling_avg', 'confidence']]

    # --- UI Display Block ---
    st.markdown("## 📊 Product Data Science Dashboard")
    st.markdown("---")
    
    # --- Interactive Toggle for Dashboard Views ---
    view_mode = st.radio(
        "Select Dashboard View:",
        ('Performance Overview', 'Model Reliability Analysis'),
        horizontal=True,
        key=f"view_mode_{product_id}"
    )

    if view_mode == 'Performance Overview':
        # --- Metrics Row: Performance ---
        col_total, col_avg, col_pos, col_neg = st.columns(4) 
        col_total.metric(label="Total Reviews", value=total_reviews, help="Total number of reviews submitted.")
        col_avg.metric(label="Avg User Rating", value=f"{avg_rating:.2f} / 5.0", help="Average star rating given by users.")
        col_pos.metric(label="Model Positive", value=sentiment_counts['Positive'], delta=f"{sentiment_counts['Positive'] / total_reviews * 100:.1f}%" if total_reviews > 0 else None, delta_color="normal")
        col_neg.metric(label="Model Negative", value=sentiment_counts['Negative'], delta=f"-{sentiment_counts['Negative'] / total_reviews * 100:.1f}%" if total_reviews > 0 else None, delta_color="inverse")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # --- Charts Row: Sentiment Distribution & Trend ---
        chart_col_1, chart_col_2 = st.columns([1, 1])

        with chart_col_1:
            st.markdown("#### Model Sentiment Distribution")
            if total_reviews > 0:
                color_map = {'Positive': '#38b000', 'Neutral': '#ffc300', 'Negative': '#dc2f02'} 
                fig = px.pie(
                    df_sentiment, 
                    values='Count', 
                    names='Sentiment', 
                    color='Sentiment',
                    color_discrete_map=color_map,
                    hole=.3
                )
                fig.update_traces(textposition='inside', textinfo='percent+label', marker=dict(line=dict(color='#ffffff', width=2)))
                fig.update_layout(showlegend=True, margin=dict(t=10, b=0, l=0, r=0))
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
                    line_shape='spline'
                )
                fig_line.update_traces(line=dict(color='#008080', width=3))
                fig_line.update_layout(margin=dict(t=10, b=0, l=0, r=0))
                fig_line.update_xaxes(title_text="Review Submission Order")
                fig_line.update_yaxes(range=[1, 5], title_text="Rolling Average Score")
                st.plotly_chart(fig_line, use_container_width=True)
            else:
                st.info("Need at least two reviews to show sentiment trend.")
                
        # --- Feature Breakdown Chart ---
        st.markdown("## ✨ Key Feature Sentiment Breakdown (Simulated ABSA)")
        st.markdown("---")
        
        df_features = generate_feature_sentiment(reviews, product_features)
        
        if total_reviews > 0 and not df_features.empty:
            df_net = df_features.groupby('Feature')['Count'].sum().reset_index()
            df_net = df_net.sort_values(by='Count', ascending=False)
            
            color_map = {'Positive': '#38b000', 'Negative': '#dc2f02'}
            
            fig_bar = px.bar(
                df_features, 
                y='Feature', 
                x='Count', 
                color='Sentiment',
                orientation='h',
                category_orders={"Feature": df_net['Feature'].tolist()},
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
        else:
            st.info("Submit reviews to see which product features are driving customer sentiment.")

    elif view_mode == 'Model Reliability Analysis':
        st.markdown("<br>", unsafe_allow_html=True)
        
        # --- Metrics Row: Reliability ---
        col_conf, col_agree, _, _ = st.columns(4) 
        col_conf.metric(label="Avg Model Confidence", value=f"{avg_confidence:.1f}%" if total_reviews > 0 else "0.0%", help="Average confidence score across all model predictions for this product.")
        col_agree.metric(label="Model-User Agreement", value=f"{agreement_rate:.1f}%", help="Percentage of reviews where Model (Pos/Neg) matches extreme User Rating (4/5 or 1/2).")

        st.markdown("<br>", unsafe_allow_html=True)

        if total_reviews > 1:
            st.markdown("#### Confidence Score Trend")
            # --- Chart: Confidence Trend ---
            fig_conf = px.line(
                df_analysis,
                x=df_analysis.index, 
                y='confidence',
                title='Model Confidence Per Review Submission',
                markers=True,
                line_shape='linear'
            )
            fig_conf.update_traces(line=dict(color='#E67E22', width=3)) # Orange line for confidence
            fig_conf.update_layout(margin=dict(t=10, b=0, l=0, r=0))
            fig_conf.update_xaxes(title_text="Review Submission Order")
            fig_conf.update_yaxes(range=[0, 100], title_text="Confidence (%)")
            st.plotly_chart(fig_conf, use_container_width=True)
        else:
            st.info("Need at least two reviews to show confidence trend.")


def display_overall_dashboard():
    """Displays aggregated metrics across all products."""
    all_reviews = []
    for product in PRODUCTS:
        product_id = product["id"]
        product_name = product["name"]
        # FIX: Use .get() defensively here as well
        for review in st.session_state.reviews.get(product_id, []):
            review_copy = review.copy()
            review_copy['product'] = product_name
            all_reviews.append(review_copy)
            
    st.markdown("## 🌎 E-commerce Store Analytics Overview")
    st.markdown("---")

    if not all_reviews:
        st.warning("No reviews submitted across the entire store yet. Submit a few reviews in the product tabs to populate this dashboard!")
        return
        
    df_all = pd.DataFrame(all_reviews)
    total_reviews_store = len(df_all)
    avg_store_rating = df_all['user_rating'].mean().round(2)
    
    # Calculate agreement rate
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
    
    # Calculate product sentiment comparison and agreement rate per product
    sentiment_map = {1: 'Positive', 0: 'Neutral', -1: 'Negative'}
    df_all['sentiment'] = df_all['model_score'].apply(lambda x: sentiment_map.get(x, 'Neutral'))
    
    product_comparison = df_all.groupby('product')['sentiment'].value_counts(normalize=True).mul(100).rename('percentage').reset_index()
    df_positive = product_comparison[product_comparison['sentiment'] == 'Positive'].rename(columns={'percentage': 'Positive %'})
    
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
    
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("🔥 Product Reliability & Performance Map")
    st.caption("X-axis: Model Positive Rate (Performance). Y-axis: Model-User Agreement (Reliability). Size: Total Reviews.")
    
    # --- Scatter Plot for Performance vs. Reliability ---
    if not df_summary.empty:
        fig_scatter = px.scatter(
            df_summary, 
            x='Positive %', 
            y='Agreement %', 
            size='Total_Reviews', 
            color='product',
            hover_name='product',
            text='product', 
            labels={'Positive %': 'Model Positive Sentiment (%)', 'Agreement %': 'Model-User Agreement (%)'},
            title='Product Reliability and Performance Map',
            template='plotly_white'
        )
        # Adding quadrant lines for better interpretation
        fig_scatter.add_vline(x=df_summary['Positive %'].mean(), line_width=1, line_dash="dash", line_color="gray")
        fig_scatter.add_hline(y=df_summary['Agreement %'].mean(), line_width=1, line_dash="dash", line_color="gray")
        fig_scatter.update_traces(textposition='top center')
        st.plotly_chart(fig_scatter, use_container_width=True)

    
    st.markdown("<hr style='margin: 2rem 0;'>", unsafe_allow_html=True)
    st.subheader("📋 Detailed Product Metrics")
    st.dataframe(df_summary, use_container_width=True, hide_index=True)


# --- Main UI Setup ---

st.set_page_config(
    page_title="E-commerce Sentiment Project", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for a beautiful, premium, and clean UI
st.markdown("""
    <style>
    /* Global Styles */
    .stApp {
        background-color: #fcfdff; 
        font-family: 'Inter', sans-serif;
    }
    
    /* Header and Title Styles */
    h1 {
        color: #1a1a1a;
        font-weight: 900;
        border-bottom: 2px solid #008080; 
        padding-bottom: 5px;
    }
    h2, h3, h4 {
        color: #333333;
        font-weight: 700;
    }

    /* Product Scorecard Styling (NEW CARD) */
    .product-scorecard {
        border-radius: 12px; 
        padding: 30px;
        background-color: #f7f9fa; /* Lighter background for the scorecard */
        border: 2px solid #e5e5e5;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05); /* Softer elevation */
        margin-bottom: 2.5rem;
    }
    .scorecard-metric {
        text-align: center;
        padding: 10px 0;
        border-right: 1px solid #eeeeee;
    }
    .scorecard-metric:last-child {
        border-right: none;
    }
    .scorecard-label {
        color: #777;
        font-size: 0.85em;
        font-weight: 600;
        margin-bottom: 5px;
        text-transform: uppercase;
    }
    .scorecard-value {
        font-size: 1.5em;
        font-weight: 900;
        color: #1a1a1a;
    }
    .scorecard-rating .scorecard-value {
        color: #E67E22; /* Warm Orange for rating value */
    }
    
    /* Review Card with Accent */
    .review-card {
        border: 1px solid #f0f0f0;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 15px;
        background-color: #ffffff;
        box-shadow: 0 2px 5px rgba(0, 0, 0, 0.03);
        transition: all 0.2s ease-in-out;
    }
    .review-card:hover {
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.08);
        transform: translateY(-2px);
    }
    
    /* Tabs Styling - Clean and Professional */
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p{
        font-size: 1.25rem;
        font-weight: 600;
        color: #008080; 
    }
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
        border-bottom: 3px solid #008080; 
        color: #008080 !important;
    }
    
    /* Metric styling - Defined and Clean */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        border-left: 5px solid #008080; 
    }

    /* Confidence Badge Style */
    .confidence-badge {
        font-size: 0.9em;
        font-weight: 700;
        padding: 6px 10px;
        border-radius: 8px;
        background-color: #e6f7f7;
        color: #008080;
    }
    /* Radio Button Style */
    [data-testid="stRadio"] label {
        background-color: #ffffff;
        border-radius: 8px;
        padding: 8px 15px;
        margin: 0 5px;
        border: 1px solid #ddd;
        transition: all 0.2s;
    }
    [data-testid="stRadio"] label:hover {
        background-color: #f0f0f0;
    }
    [data-testid="stRadio"] label:has(input:checked) {
        background-color: #008080;
        color: white;
        border-color: #008080;
        box-shadow: 0 2px 5px rgba(0, 0, 0, 0.1);
    }
    [data-testid="stRadio"] label:has(input:checked) .stMarkdown p {
        color: white !important;
    }

    </style>
    """, unsafe_allow_html=True)


st.title("🔬 Advanced E-commerce Sentiment Analysis Demo")
st.markdown("This platform simulates an enterprise-level analytics tool with a premium dashboard aesthetic, leveraging a **Local SVM Sentiment Model** to provide **data-driven insights**.")
st.markdown("---")


if not model or not vectorizer:
    st.warning("Model assets are not loaded. Cannot run predictions.")
else:
    all_tabs_names = ["🌎 E-commerce Overview"] + [p["name"] for p in PRODUCTS]
    all_tabs = st.tabs(all_tabs_names)
    
    with all_tabs[0]:
        display_overall_dashboard()

    for i, product in enumerate(PRODUCTS):
        with all_tabs[i + 1]: 
            
            # Recalculate basic product metrics for the Scorecard
            product_reviews = st.session_state.reviews.get(product["id"], [])
            total_reviews = len(product_reviews)
            avg_rating = sum(r['user_rating'] for r in product_reviews) / total_reviews if total_reviews > 0 else 0.0
            
            df_temp = pd.DataFrame(product_reviews)
            pos_count = df_temp[df_temp['model_score'] == 1].shape[0] if total_reviews > 0 else 0
            pos_rate = (pos_count / total_reviews) * 100 if total_reviews > 0 else 0.0

            st.header(product["name"])
            
            st.markdown('<div class="product-scorecard">', unsafe_allow_html=True)
            
            col_img, col_desc = st.columns([1, 2])
            
            with col_img:
                st.image(product["image_url"], caption=product["name"], use_column_width=True)
                st.markdown(f'<p class="product-price" style="text-align: center; margin-top: 15px;">${product["price"]:.2f}</p>', unsafe_allow_html=True)
                
            with col_desc:
                st.subheader("Product Description")
                st.write(product["description"])
                
                # --- Product Scorecard Metrics ---
                st.markdown("<hr>", unsafe_allow_html=True)
                
                scorecard_cols = st.columns(4)
                
                with scorecard_cols[0]:
                    st.markdown(f"""
                        <div class="scorecard-metric scorecard-rating">
                            <div class="scorecard-label">Avg User Rating</div>
                            <div class="scorecard-value">
                                {avg_rating:.1f}
                            </div>
                        </div>
                    """, unsafe_allow_html=True)

                with scorecard_cols[1]:
                    st.markdown(f"""
                        <div class="scorecard-metric">
                            <div class="scorecard-label">Total Reviews</div>
                            <div class="scorecard-value" style="color: #008080;">
                                {total_reviews}
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                with scorecard_cols[2]:
                    st.markdown(f"""
                        <div class="scorecard-metric">
                            <div class="scorecard-label">Model Pos. Rate</div>
                            <div class="scorecard-value" style="color: #38b000;">
                                {pos_rate:.1f}%
                            </div>
                        </div>
                    """, unsafe_allow_html=True)

                with scorecard_cols[3]:
                    st.markdown(f"""
                        <div class="scorecard-metric">
                            <div class="scorecard-label">Features</div>
                            <div class="scorecard-value">
                                {len(product['features'])}
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("<hr>", unsafe_allow_html=True)
                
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
            
            st.markdown('</div>', unsafe_allow_html=True) 
            
            display_product_summary(product["id"], product["features"])
            
            st.markdown("## 💬 Customer Reviews")
            st.caption(f"Displaying {total_reviews} Classified Reviews")
            st.markdown("---")
            
            current_reviews = product_reviews
            
            if current_reviews:
                for review in current_reviews:
                    model_score = review["model_score"]
                    user_rating = review["user_rating"]
                    sentiment_text = get_sentiment_text(model_score)
                    
                    if model_score == 1:
                        icon, color, card_color, border_color = "✅", "#38b000", "#f8fffa", "#38b000"
                    elif model_score == -1:
                        icon, color, card_color, border_color = "💔", "#dc2f02", "#fff8f8", "#dc2f02"
                    else:
                        icon, color, card_color, border_color = "🟡", "#ffc300", "#fffdf0", "#ffc300"

                    confidence = review.get('confidence', 'N/A') # Use .get() defensively

                    st.markdown(f"""
                    <div class="review-card" style="border-left: 6px solid {border_color}; background-color: {card_color};">
                        <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 10px;">
                            <p style="font-weight: 600; margin: 0; font-size: 1.1em;">
                                User Rating: {get_star_html(user_rating, "1.2rem")}
                            </p>
                            <p style="font-size: 1.2em; font-weight: 700; margin: 0; color: {color};">
                                {icon} {sentiment_text}
                            </p>
                        </div>
                        
                        <p style="font-style: italic; font-size: 1.05em; margin-bottom: 10px; padding-left: 5px; border-left: 1px solid #ccc;">
                            "{review['text']}"
                        </p>
                        
                        <div style="border-top: 1px dashed #e0e0e0; padding-top: 10px; display: flex; justify-content: space-between; align-items: center;">
                            <p style="font-size: 0.9em; color: #555; margin: 0;">
                                🧠 **Model Reasoning:** <em>{review['reasoning']}</em>
                            </p>
                            <span class="confidence-badge">
                                Confidence: {confidence}%
                            </span>
                        </div>
                        <p style="font-size: 0.75em; color: #999; text-align: right; margin-top: 5px; margin-bottom: 0;">
                            Reviewed on: {review['date']}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No customer reviews for this product yet. Submit your feedback to see the model in action!")


# Information footer
st.markdown("---")
st.caption("Data Science Project Details: Uses TF-IDF (1,2-grams) + Linear SVM model with **simulated confidence scores** for demonstrative clarity.")

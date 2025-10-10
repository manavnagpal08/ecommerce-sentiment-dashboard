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
            confidence = random.randint(88, 99) 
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


# --- Utility Functions for UI & Data Manipulation ---
def get_sentiment_text(score):
    """Maps model score to display text."""
    if score == 1:
        return "Positive"
    elif score == -1:
        return "Negative"
    else:
        return "Neutral"

def get_sentiment_color(score):
    """Maps model score to display color."""
    if score == 1:
        return "#38b000" # Green
    elif score == -1:
        return "#dc2f02" # Red
    else:
        return "#ffc300" # Yellow

def get_star_html(rating, size="1.5rem"):
    """Generates visual star rating based on an integer (1-5)."""
    # Ensure rating is between 0 and 5
    rating = max(0, min(5, round(rating))) 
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

def get_all_product_data():
    """Calculates all metrics for all products and returns a list of augmented product objects."""
    all_data = []
    
    for product in PRODUCTS:
        product_id = product["id"]
        reviews = st.session_state.reviews.get(product_id, [])
        total_reviews = len(reviews)
        
        avg_rating = 0.0
        pos_rate = 0.0

        if total_reviews > 0:
            df_reviews = pd.DataFrame(reviews)
            avg_rating = df_reviews['user_rating'].mean() # Keep full precision for sorting
            
            total_positive = df_reviews[df_reviews['model_score'] == 1].shape[0]
            pos_rate = (total_positive / total_reviews) * 100
        
        # Augment product object with calculated metrics
        augmented_product = product.copy()
        augmented_product['avg_rating'] = avg_rating
        augmented_product['total_reviews'] = total_reviews
        augmented_product['positive_rate'] = pos_rate
        
        all_data.append(augmented_product)
        
    return all_data


def display_product_summary(product, product_features):
    """Calculates and displays key data science metrics and charts for the product."""
    product_id = product["id"]
    reviews = st.session_state.reviews.get(product_id, [])
    total_reviews = len(reviews)
    
    # --- Calculation Block ---
    avg_rating = 0.0
    sentiment_counts = {'Positive': 0, 'Neutral': 0, 'Negative': 0}
    agreement_rate = 0.0
    avg_confidence = 0.0
    df_sentiment = pd.DataFrame({'Sentiment': ['Positive', 'Neutral', 'Negative'], 'Count': [0, 0, 0]})
    df_analysis = pd.DataFrame()
    
    if total_reviews > 0:
        df_reviews = pd.DataFrame(reviews)
        
        # Ratings
        avg_rating = df_reviews['user_rating'].mean()
        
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
    else:
        # Use pre-calculated rating from the filtered product list (0.0 if no reviews)
        avg_rating = product.get('avg_rating', 0.0)

    # --- UI Display Block ---
    
    # 1. Product Performance Metrics
    st.markdown("### 📈 Product Performance Snapshot")
    
    # Calculate percentages defensively to prevent ZeroDivisionError
    pos_rate = (sentiment_counts['Positive'] / total_reviews * 100) if total_reviews > 0 else 0.0
    neg_rate = (sentiment_counts['Negative'] / total_reviews * 100) if total_reviews > 0 else 0.0
    neut_rate = (sentiment_counts['Neutral'] / total_reviews * 100) if total_reviews > 0 else 0.0

    with st.container(border=True):
        st.markdown('<div class="scorecard-grid">', unsafe_allow_html=True)
        
        col_avg, col_pos, col_neg, col_neut = st.columns(4)
        
        with col_avg:
             st.markdown(f"""
                <div class="scorecard-metric avg-rating-card">
                    <span class="scorecard-icon">⭐</span>
                    <div class="scorecard-label">Avg User Rating</div>
                    <div class="scorecard-value">{avg_rating:.2f}</div>
                </div>
            """, unsafe_allow_html=True)
            
        with col_pos:
            st.markdown(f"""
                <div class="scorecard-metric pos-card">
                    <span class="scorecard-icon">👍</span>
                    <div class="scorecard-label">Model Positive</div>
                    <div class="scorecard-value">{sentiment_counts['Positive']}</div>
                    <div class="scorecard-rate" style="color: #38b000;">
                        +{pos_rate:.1f}%
                    </div>
                </div>
            """, unsafe_allow_html=True)

        with col_neg:
            st.markdown(f"""
                <div class="scorecard-metric neg-card">
                    <span class="scorecard-icon">👎</span>
                    <div class="scorecard-label">Model Negative</div>
                    <div class="scorecard-value">{sentiment_counts['Negative']}</div>
                    <div class="scorecard-rate" style="color: #dc2f02;">
                        -{neg_rate:.1f}%
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
        with col_neut:
            st.markdown(f"""
                <div class="scorecard-metric neut-card">
                    <span class="scorecard-icon">😐</span>
                    <div class="scorecard-label">Model Neutral</div>
                    <div class="scorecard-value">{sentiment_counts['Neutral']}</div>
                    <div class="scorecard-rate">
                        {neut_rate:.1f}%
                    </div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")

    # 2. Charts Row: Sentiment Distribution & Trend
    chart_col_1, chart_col_2 = st.columns([1, 1])

    with chart_col_1:
        st.subheader("Sentiment Distribution")
        if total_reviews > 0:
            color_map = {'Positive': '#38b000', 'Neutral': '#ffc300', 'Negative': '#dc2f02'} 
            fig = px.pie(
                df_sentiment, 
                values='Count', 
                names='Sentiment', 
                color='Sentiment',
                color_discrete_map=color_map,
                hole=.4,
                title='Model Classification Share'
            )
            fig.update_traces(textposition='outside', textinfo='percent', marker=dict(line=dict(color='#ffffff', width=2)))
            fig.update_layout(showlegend=True, margin=dict(t=30, b=0, l=0, r=0))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Submit reviews to see the sentiment distribution chart.")

    with chart_col_2:
        st.subheader("Sentiment Trend")
        if total_reviews > 1:
            fig_line = px.line(
                df_analysis,
                x=df_analysis.index, 
                y='rolling_avg',
                title='Rolling Average Model Score (1=Low, 5=High)',
                markers=True,
                line_shape='spline'
            )
            fig_line.update_traces(line=dict(color='#00bcd4', width=4)) # Teal/Cyan line for trend
            fig_line.update_layout(margin=dict(t=30, b=0, l=0, r=0))
            fig_line.update_xaxes(title_text="Review Submission Order")
            fig_line.update_yaxes(range=[1, 5], title_text="Rolling Average Score")
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("Need at least two reviews to show sentiment trend.")
            
    # 3. Feature Breakdown Chart
    st.markdown("---")
    st.subheader("🌟 Key Feature Sentiment Breakdown (Simulated ABSA)")
    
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
            title='Sentiment Count per Product Feature'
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

    # 4. Model Reliability Analysis (Hidden in Expander)
    st.markdown("---")
    with st.expander("🛠️ Model Debug & Reliability Analysis", expanded=False):
        
        conf_col, agree_col = st.columns(2)
        with conf_col:
            st.metric(label="Avg Model Confidence", value=f"{avg_confidence:.1f}%" if total_reviews > 0 else "0.0%", 
                      help="Average confidence score across all model predictions for this product.")
        with agree_col:
            st.metric(label="Model-User Agreement", value=f"{agreement_rate:.1f}%", 
                      help="Percentage of reviews where Model (Pos/Neg) matches extreme User Rating (4/5 or 1/2).")

        st.markdown("#### Confidence Score Trend")
        if total_reviews > 1:
            fig_conf = px.line(
                df_analysis,
                x=df_analysis.index, 
                y='confidence',
                title='Model Prediction Confidence Over Time',
                markers=True,
                line_shape='linear'
            )
            fig_conf.update_traces(line=dict(color='#ffc300', width=3)) # Yellow line for confidence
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
        st.warning("No reviews submitted across the entire store yet. Submit a few reviews in the product cards to populate this dashboard!")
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
    
    # Use standard Streamlit metrics with enhanced CSS
    col_1, col_2, col_3, col_4 = st.columns(4) 
    col_1.metric("Total Store Reviews", total_reviews_store, "📚")
    col_2.metric("Overall Avg User Rating", f"{avg_store_rating} / 5.0", "⭐")
    col_3.metric("Overall Model Agreement", f"{overall_agreement_rate:.1f}%", help="Model sentiment aligns with extreme user star ratings (4/5 or 1/2).", delta=None)
    col_4.metric("Store Positive Rate (Model)", f"{overall_positive_rate:.1f}%", help="Percentage of all reviews classified as positive by the model.", delta_color="normal")
    
    
    # Final Summary Table Prep
    sentiment_map = {1: 'Positive', 0: 'Neutral', -1: 'Negative'}
    df_all['sentiment'] = df_all['model_score'].apply(lambda x: sentiment_map.get(x, 'Neutral'))
    
    product_comparison = df_all.groupby('product')['sentiment'].value_counts(normalize=True).mul(100).rename('percentage').reset_index()
    df_positive = product_comparison[product_comparison['sentiment'] == 'Positive'].rename(columns={'percentage': 'Positive %'})
    
    df_agreements = df_all.copy()
    df_agreements['is_aligned'] = ((df_agreements['user_rating'] >= 4) & (df_agreements['model_score'] == 1)) | \
                                  ((df_agreements['user_rating'] <= 2) & (df_agreements['model_score'] == -1))
    df_product_agreement = df_agreements.groupby('product')['is_aligned'].mean().mul(100).round(1).reset_index(name='Agreement %')
    
    df_summary = df_all.groupby('product').agg(
        Total_Reviews=('text', 'count'),
        Avg_User_Rating=('user_rating', 'mean')
    ).reset_index().merge(df_positive[['product', 'Positive %']], on='product', how='left').fillna({'Positive %': 0}).round(2)
    df_summary = df_summary.merge(df_product_agreement, on='product', how='left')
    
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("🗺️ Product Reliability & Performance Map")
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
        fig_scatter.add_vline(x=df_summary['Positive %'].mean(), line_width=1, line_dash="dash", line_color="#00bcd4")
        fig_scatter.add_hline(y=df_summary['Agreement %'].mean(), line_width=1, line_dash="dash", line_color="#00bcd4")
        fig_scatter.update_traces(textposition='top center')
        st.plotly_chart(fig_scatter, use_container_width=True)

    
    st.markdown("<hr style='margin: 2rem 0;'>", unsafe_allow_html=True)
    st.subheader("📋 Detailed Product Metrics")
    st.dataframe(df_summary, use_container_width=True, hide_index=True)


# --- Main UI Setup ---

st.set_page_config(
    page_title="E-commerce Sentiment Project", 
    layout="wide",
    initial_sidebar_state="expanded" # Changed to expanded for visibility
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
        border-bottom: 2px solid #00bcd4; /* Teal accent */
        padding-bottom: 5px;
    }

    /* Primary Heading for Product Sections */
    h2 {
        color: #00bcd4;
        font-weight: 800;
        margin-top: 0 !important;
        padding-top: 0 !important;
    }

    /* Product Master Card - The wrapper for each product */
    .product-master-card {
        background-color: #ffffff;
        border-radius: 15px;
        padding: 30px;
        margin-bottom: 40px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
        border: 1px solid #e0e0e0;
        transition: all 0.3s;
    }
    .product-master-card:hover {
        box-shadow: 0 15px 40px rgba(0, 0, 0, 0.15);
    }
    
    /* Metric styling - Defined and Clean */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.05);
        border-left: 5px solid #00bcd4; /* Teal accent */
    }
    
    /* Sidebar styling for filters */
    [data-testid="stSidebar"] {
        background-color: #f0f8ff; /* Light blue background for sidebar */
    }
    
    /* --- SCORECARD STYLING --- */
    .scorecard-grid {
        display: flex;
        justify-content: space-between;
        gap: 20px;
        margin-top: 15px;
        margin-bottom: 15px;
    }
    .scorecard-metric {
        background-color: #f9f9fb; /* Lighter background for metrics */
        border-radius: 12px;
        padding: 20px 15px;
        text-align: center;
        flex: 1;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.05);
        border-bottom: 4px solid #f0f0f0;
        transition: all 0.3s;
    }
    .scorecard-metric:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 15px rgba(0, 0, 0, 0.1);
    }
    .scorecard-icon {
        font-size: 1.8rem;
        margin-bottom: 5px;
        display: block;
    }
    .scorecard-label {
        color: #777;
        font-size: 0.9em;
        font-weight: 600;
        text-transform: uppercase;
    }
    .scorecard-value {
        font-size: 2.2em;
        font-weight: 900;
        color: #1a1a1a;
        line-height: 1.1;
    }
    .scorecard-rate {
        font-size: 1em;
        font-weight: 600;
    }
    .avg-rating-card { border-bottom-color: #FFB300; }
    .pos-card { border-bottom-color: #38b000; }
    .neg-card { border-bottom-color: #dc2f02; }
    .neut-card { border-bottom-color: #ffc300; }
    
    /* Review Card Styling */
    .review-card {
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 15px;
        box-shadow: 0 2px 5px rgba(0, 0, 0, 0.05);
        transition: all 0.2s;
    }
    .review-card:hover {
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
    }
    
    /* Confidence Badge Style */
    .confidence-badge {
        font-size: 0.9em;
        font-weight: 700;
        padding: 6px 10px;
        border-radius: 8px;
        background-color: #e6f7f7; /* Light teal */
        color: #00bcd4;
    }

    </style>
    """, unsafe_allow_html=True)


st.title("🔬 Advanced E-commerce Sentiment Analysis Dashboard")
st.markdown("This scrollable dashboard provides a holistic view of store performance, followed by deep-dive analysis cards for each product, leveraging a **Local SVM Sentiment Model**.")
st.markdown("---")


if not model or not vectorizer:
    st.warning("Model assets are not loaded. Cannot run predictions.")
else:
    
    # 1. Store Overview (Top of the page)
    display_overall_dashboard()
    
    # --- Sidebar Filters and Sorting Logic (New Interactive Section) ---
    
    st.sidebar.header("🔍 Filter & Sort Products")
    st.sidebar.markdown("---")

    # Get all product data with calculated metrics
    all_product_data = get_all_product_data()
    
    # A. Filter by Minimum Average Rating (Sidebar Slider)
    min_rating = st.sidebar.slider(
        "Minimum Avg User Rating:",
        min_value=0.0,
        max_value=5.0,
        value=0.0,
        step=0.1,
        help="Only display products with this average user rating or higher."
    )
    
    # B. Sort By (Sidebar Selectbox)
    sort_options = {
        "Product Name (A-Z)": ("name", False),
        "Price (Low to High)": ("price", False),
        "Price (High to Low)": ("price", True),
        "Avg User Rating (High to Low)": ("avg_rating", True),
        "Total Reviews (High to Low)": ("total_reviews", True),
    }
    
    sort_label = st.sidebar.selectbox("Sort Products By:", list(sort_options.keys()))
    sort_key_config = sort_options[sort_label]
    
    # --- Apply Filtering ---
    filtered_products = [
        p for p in all_product_data
        if p.get('avg_rating', 0.0) >= min_rating
    ]
    
    # --- Apply Sorting ---
    if isinstance(sort_key_config, tuple):
        sort_key, reverse = sort_key_config
        # Use a lambda for stable sorting, handling potential None/0 values
        filtered_products.sort(key=lambda x: x.get(sort_key, 0) if isinstance(x.get(sort_key, 0), (int, float)) else 0, reverse=reverse)
    else:
        # Sort by Name (string)
        filtered_products.sort(key=lambda x: x.get(sort_key_config, ""))

    # Separator for individual products
    st.markdown("<hr style='margin: 3rem 0; border-top: 5px solid #00bcd4;'>", unsafe_allow_html=True)
    st.markdown("## 🛒 Individual Product Deep Dives")
    
    # Display the result count
    st.subheader(f"Showing {len(filtered_products)} Products")
    if not filtered_products:
        st.info("No products match the current filter and sort criteria.")


    # 2. Product Cards (Iterated down the page)
    for product in filtered_products:
        
        # Outer card/container for the entire product section
        st.markdown(f'<div id="{product["id"]}" class="product-master-card">', unsafe_allow_html=True)
        
        # Display product name, price, and current rating in the header
        rating_html = get_star_html(product.get('avg_rating', 0.0), "1.5rem")
        
        st.markdown(f"""
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <h2 style="margin-bottom: 0;">{product["name"]}</h2>
                <div style="text-align: right;">
                    <p style="font-size: 1.5em; font-weight: 700; color: #1a1a1a; margin: 0;">${product['price']:.2f}</p>
                    <p style="margin: 0;">{rating_html} ({product.get('total_reviews', 0)} reviews)</p>
                </div>
            </div>
            <hr>
        """, unsafe_allow_html=True)
        
        # --- Product Detail Card (Image & Description) ---
        with st.container():
            col_img, col_desc = st.columns([1, 2])
            
            with col_img:
                st.image(product["image_url"], caption=f"Price: ${product['price']:.2f}", use_column_width=True)
                
            with col_desc:
                st.subheader("Product Details")
                st.write(product["description"])
                st.markdown(f"**Key Features:** `{'`, `'.join(product['features'])}`")

        st.markdown("---")

        # --- Review Submission Form ---
        with st.container(border=True):
            st.subheader("📝 Submit Your Review for Analysis")
            
            with st.form(key=f"form_{product['id']}", clear_on_submit=False):
                col_rating, col_review = st.columns([1, 3])
                
                with col_rating:
                    user_rating_select = st.selectbox(
                        "Star Rating:",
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
        
        st.markdown("<br>", unsafe_allow_html=True) 

        # --- Data Science Dashboard ---
        display_product_summary(product, product["features"])
        
        st.markdown("---")
        st.subheader("💬 Customer Feedback")

        product_reviews = st.session_state.reviews.get(product["id"], [])
        total_reviews = len(product_reviews)

        # --- INTERACTIVE FILTER ---
        filter_option = st.selectbox(
            f"Filter Reviews for {product['name']} by Model Sentiment:",
            options=["All Reviews", "Positive", "Negative", "Neutral"],
            key=f"review_filter_{product['id']}"
        )

        current_reviews = product_reviews
        if filter_option != "All Reviews":
            target_score = 1 if filter_option == "Positive" else -1 if filter_option == "Negative" else 0
            current_reviews = [r for r in product_reviews if r['model_score'] == target_score]

        st.caption(f"Displaying {len(current_reviews)} out of {total_reviews} reviews ({filter_option})")
        
        if current_reviews:
            for review in current_reviews:
                model_score = review["model_score"]
                user_rating = review["user_rating"]
                sentiment_text = get_sentiment_text(model_score)
                
                color = get_sentiment_color(model_score)
                icon = "✅" if model_score == 1 else "💔" if model_score == -1 else "🟡"
                
                # Set card background and border based on sentiment
                card_color = "#f8fffa" if model_score == 1 else "#fff8f8" if model_score == -1 else "#fffdf0"
                
                confidence = review.get('confidence', 'N/A')

                st.markdown(f"""
                <div class="review-card" style="border-left: 6px solid {color}; background-color: {card_color};">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                        <p style="font-weight: 600; margin: 0; font-size: 1.1em; color: #444;">
                            User Rating: {get_star_html(user_rating, "1.2rem")}
                        </p>
                        <span class="confidence-badge">
                            Confidence: {confidence}%
                        </span>
                    </div>
                    
                    <p style="font-style: italic; font-size: 1.05em; margin-bottom: 10px; padding-left: 5px; border-left: 1px solid #ccc;">
                        "{review['text']}"
                    </p>
                    
                    <div style="border-top: 1px dashed #e0e0e0; padding-top: 10px; display: flex; justify-content: space-between; align-items: center;">
                        <p style="font-size: 1.2em; font-weight: 700; margin: 0; color: {color};">
                            {icon} Model Sentiment: {sentiment_text}
                        </p>
                        <p style="font-size: 0.85em; color: #555; margin: 0; text-align: right;">
                            Reviewed on: {review['date']}
                        </p>
                    </div>
                    <p style="font-size: 0.9em; color: #777; margin-top: 5px; margin-bottom: 0;">
                        🧠 **Model Reasoning:** <em>{review['reasoning']}</em>
                    </p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info(f"No customer reviews matching '{filter_option}' for this product. Submit your feedback to see the model in action!")
        
        st.markdown('</div>', unsafe_allow_html=True) # End product-master-card


# Information footer
st.markdown("---")
st.caption("Data Science Project Details: Uses TF-IDF (1,2-grams) + Linear SVM model with **simulated confidence scores** for demonstrative clarity.")

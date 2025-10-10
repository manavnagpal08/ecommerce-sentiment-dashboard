import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# ==============================
model = joblib.load("sentiment_model_optimized.pkl")
vectorizer = joblib.load("tfidf_vectorizer_optimized.pkl")

# ===============================
# Helper Functions
# ===============================
def predict_sentiment(text):
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    if pred == 1:
        return "Positive"
    elif pred == 0:
        return "Neutral"
    else:
        return "Negative"

def plot_sentiment_distribution(df):
    plt.figure(figsize=(6,4))
    sns.countplot(x="Sentiment", data=df, palette="coolwarm")
    plt.title("Sentiment Distribution")
    st.pyplot(plt)

def plot_wordcloud(df, sentiment=None):
    if sentiment:
        text = " ".join(df[df["Sentiment"]==sentiment]["Text"].tolist())
    else:
        text = " ".join(df["Text"].tolist())
    wc = WordCloud(width=800, height=400, background_color="white").generate(text)
    plt.figure(figsize=(10,5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    st.pyplot(plt)

# ===============================
# Streamlit UI
# ===============================
st.set_page_config(page_title="Multi-Product E-Commerce Sentiment Dashboard", layout="wide")
st.title("🛍️ Multi-Product E-Commerce Sentiment Dashboard")

# ===============================
# Sample Dataset (multi-product)
# ===============================
# For demo, create a small dataset. In real, load your CSV
data = {
    "Product": ["Laptop","Laptop","Laptop","Phone","Phone","Headphones","Headphones","Headphones","Headphones"],
    "Text": [
        "This laptop is amazing, super fast!", 
        "Battery life is too short, not happy",
        "Decent laptop for price", 
        "Phone camera is incredible", 
        "Phone heats up too quickly", 
        "Headphones sound great!", 
        "Too tight and uncomfortable", 
        "Good bass but bad microphone", 
        "Excellent headphones overall"
    ]
}

df = pd.DataFrame(data)

# ===============================
# Product Selection
# ===============================
product_list = df["Product"].unique()
selected_product = st.selectbox("Select Product", product_list)

product_reviews = df[df["Product"] == selected_product].copy()
product_reviews["Sentiment"] = product_reviews["Text"].apply(predict_sentiment)

st.subheader(f"Reviews for {selected_product}")
st.dataframe(product_reviews)

# ===============================
# Sentiment Distribution Graph
# ===============================
st.subheader("📊 Sentiment Distribution")
plot_sentiment_distribution(product_reviews)

# ===============================
# Word Clouds
# ===============================
st.subheader("💬 WordCloud - All Reviews")
plot_wordcloud(product_reviews)

st.subheader("💬 WordCloud - Positive Reviews")
plot_wordcloud(product_reviews, sentiment="Positive")

st.subheader("💬 WordCloud - Negative Reviews")
plot_wordcloud(product_reviews, sentiment="Negative")

# ==============================
# Helper: Predict sentiment
# ==============================
def predict_sentiment(text):
    transformed_text = vectorizer.transform([text])
    pred = model.predict(transformed_text)[0]
    if pred == 1:
        return "Positive 😊", "green"
    elif pred == 0:
        return "Neutral 😐", "gray"
    else:
        return "Negative 😞", "red"

# ==============================
# Streamlit UI
# ==============================
st.set_page_config(page_title="E-Commerce Review Sentiment Analyzer", page_icon="🛍️", layout="centered")

st.title("🛍️ E-Commerce Review Sentiment Analyzer")
st.markdown("Analyze customer feedback instantly using AI sentiment detection.")

# --- Sidebar Info ---
st.sidebar.header("About the App")
st.sidebar.write("""
This tool uses a machine-learning model trained on thousands of Amazon product reviews
to predict whether customer sentiment is **Positive**, **Neutral**, or **Negative**.
""")

# --- Tabs ---
tab1, tab2 = st.tabs(["🔍 Single Review", "📁 Batch Upload"])

# --- Single Review Prediction ---
with tab1:
    st.subheader("🔹 Analyze a Single Review")
    user_input = st.text_area("Enter a product review below 👇", height=150)

    if st.button("Analyze Sentiment"):
        if user_input.strip() != "":
            sentiment, color = predict_sentiment(user_input)
            st.markdown(f"### **Prediction:** <span style='color:{color}'>{sentiment}</span>", unsafe_allow_html=True)
        else:
            st.warning("Please enter a review before analyzing!")

# --- Batch Upload Prediction ---
with tab2:
    st.subheader("📂 Upload a CSV File for Bulk Sentiment Analysis")
    st.write("Your CSV should have a column named `Text` containing customer reviews.")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        if "Text" in df.columns:
            st.success(f"✅ Loaded {len(df)} reviews successfully!")
            df["Predicted Sentiment"] = df["Text"].apply(lambda x: predict_sentiment(str(x))[0])
            st.dataframe(df.head(10))

            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download Results as CSV", csv, "sentiment_results.csv", "text/csv")
        else:
            st.error("CSV must contain a 'Text' column.")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit & Machine Learning")

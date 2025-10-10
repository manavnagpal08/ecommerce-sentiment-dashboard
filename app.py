import streamlit as st
import pandas as pd
import joblib

# ==============================
# Load trained model & vectorizer
# ==============================
model = joblib.load("sentiment_model_optimized.pkl")
vectorizer = joblib.load("tfidf_vectorizer_optimized.pkl")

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

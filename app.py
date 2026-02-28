import streamlit as st
import joblib
import os
import sys
import time
import nltk
from PIL import Image

# Add src to path to import cleaning function
try:
    from src.preprocess import clean_text
except ImportError:
    import sys
    sys.path.append(os.path.abspath('src'))
    from preprocess import clean_text

# Page Configuration
st.set_page_config(
    page_title="CinemaPulse | Movie Sentiment AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Custom CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap');
    
    * {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        color: white;
    }
    
    .stTextArea textarea {
        background: rgba(255, 255, 255, 0.05) !important;
        color: white !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 15px !important;
        backdrop-filter: blur(10px);
    }
    
    div.stButton > button {
        background: linear-gradient(90deg, #FF512F 0%, #DD2476 100%);
        color: white;
        border-radius: 25px;
        border: none;
        padding: 10px 25px;
        font-weight: 600;
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(221, 36, 118, 0.4);
        color: white;
        border: none;
    }
    
    .result-card {
        padding: 2rem;
        border-radius: 20px;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(20px);
        margin-top: 2rem;
        text-align: center;
    }
    
    .sentiment-positive {
        color: #00ff88;
        font-size: 2.5rem;
        font-weight: 700;
        text-shadow: 0 0 20px rgba(0, 255, 136, 0.3);
    }
    
    .sentiment-negative {
        color: #ff4b2b;
        font-size: 2.5rem;
        font-weight: 700;
        text-shadow: 0 0 20px rgba(255, 75, 43, 0.3);
    }
    
    .confidence-bar {
        height: 10px;
        background: #333;
        border-radius: 5px;
        margin-top: 10px;
        overflow: hidden;
    }
    
    .confidence-fill {
        height: 100%;
        background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
    }
    
    /* Make sidebar text visible */
    [data-testid="stSidebar"] {
        background-color: rgba(15, 12, 41, 0.9);
    }
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    </style>
    """, unsafe_allow_html=True)

# NLTK data download (Important for deployment)
def download_nltk_resources():
    resources = ['punkt', 'stopwords', 'wordnet', 'omw-1.4']
    for res in resources:
        try:
            nltk.data.find(f'tokenizers/{res}') if res == 'punkt' else nltk.data.find(f'corpora/{res}')
        except LookupError:
            nltk.download(res, quiet=True)

# Run download safely
try:
    download_nltk_resources()
except:
    pass

# Helper Function to load models
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('models/sentiment_model.pkl')
        vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        return model, vectorizer
    except:
        return None, None

def main():
    # Sidebar
    with st.sidebar:
        st.markdown("<h2 style='text-align: center;'>🎬 Settings</h2>", unsafe_allow_html=True)
        st.image("https://img.icons8.com/clouds/200/movie-projector.png")
        st.info("This AI analyzes movie reviews to detect emotional tone using Logistic Regression & TF-IDF.")
        
        if st.button("🔄 Reset App"):
            st.rerun()

    # Main Content
    st.markdown("<h1 style='text-align: center; color: white;'>🎬 CinemaPulse AI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #aaa; margin-bottom: 2rem;'>Instant Sentiment Intelligence for Movie Reviews</p>", unsafe_allow_html=True)

    col1, col2 = st.columns([1.5, 1])

    with col1:
        st.markdown("### 📝 Write your Review")
        user_input = st.text_area(
            "What did you think of the movie?",
            placeholder="Example: The movie was a masterpiece. The visuals were stunning and the story was very moving...",
            height=200,
            label_visibility="collapsed"
        )
        
        analyze_clicked = st.button("Analyze Sentiment ✨")

    with col2:
        st.markdown("### 📊 Model Status")
        model, vectorizer = load_assets()
        
        if model and vectorizer:
            st.success("🤖 Model Status: Ready & Online")
        else:
            st.error("⚠️ Model files not found!")
            st.info("Ensure files exist in 'models/' folder.")

        if os.path.exists('sentiment_distribution.png'):
            st.image('sentiment_distribution.png', caption="Dataset Overview", use_container_width=True)

    if analyze_clicked:
        if not user_input.strip():
            st.warning("Please enter some text first!")
        elif not model:
            st.error("Model assets not available.")
        else:
            with st.spinner("Decoding emotions..."):
                time.sleep(1) # For dramatic effect
                
                # Preprocess, Vectorize, Predict
                cleaned = clean_text(user_input)
                vect = vectorizer.transform([cleaned])
                prob = model.predict_proba(vect)[0]
                pred = model.predict(vect)[0]
                
                confidence = prob[pred] * 100
                sentiment = "POSITIVE" if pred == 1 else "NEGATIVE"
                
                # Result Display
                st.markdown("<div class='result-card'>", unsafe_allow_html=True)
                if sentiment == "POSITIVE":
                    st.markdown(f"<div class='sentiment-positive'>😊 {sentiment}</div>", unsafe_allow_html=True)
                    st.balloons()
                else:
                    st.markdown(f"<div class='sentiment-negative'>😞 {sentiment}</div>", unsafe_allow_html=True)
                    st.snow()
                
                st.markdown(f"<h4>Confidence Level: {confidence:.1f}%</h4>", unsafe_allow_html=True)
                st.markdown(f"""
                    <div class='confidence-bar'>
                        <div class='confidence-fill' style='width: {confidence}%;'></div>
                    </div>
                """, unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

    # --- ANTIGRAVITY EASTER EGG SECTION ---
    # Ye code aapke app mein ek secret feature add karega

    st.markdown("---")
    st.subheader("🚀 Secret AI Mode")
    secret_code = st.text_input("Enter Secret Prompt:", placeholder="Type 'fly' or 'sh' here...")

    if secret_code.lower() == "fly":
        st.balloons()
        st.success("Antigravity Mode Activated! Check your browser tab.")
        import antigravity  # Ye Python ka asli Easter Egg hai
        
    elif secret_code.lower() == "sh":
        st.snow()
        st.info("Winter is here! You found the Snow Easter Egg.")

    elif secret_code.lower() == "gravity":
        st.warning("Gravity simulation engaged...")
        time.sleep(1)
        st.write("Everything is falling into place! 🍎")
        
    else:
        if secret_code:
            st.error("Wrong secret prompt! Try 'fly'.")

    # --- FOOTER ---
    st.markdown("""
    <div style='text-align: center;'>
        <p>Created by Shamshad Sunil | CinemaPulse AI 🎬</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

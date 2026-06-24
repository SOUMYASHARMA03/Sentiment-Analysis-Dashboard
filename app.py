
import streamlit as st
import pickle
import re
import nltk
import pandas as pd
import plotly.express as px
from datetime import datetime
import os

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Page Config
st.set_page_config(
    page_title="AI Mood Analyzer",
    page_icon="🧠",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>

.main {
    background: linear-gradient(to bottom right, #0f172a, #1e293b);
}

h1, h2, h3 {
    color: white;
}

.stTextArea textarea {
    background-color: #1e293b;
    color: white;
    border-radius: 12px;
    font-size: 18px;
}

.stButton button {
    background: linear-gradient(to right, #06b6d4, #3b82f6);
    color: white;
    border-radius: 12px;
    height: 50px;
    width: 100%;
    font-size: 18px;
    border: none;
}

.stButton button:hover {
    background: linear-gradient(to right, #2563eb, #7c3aed);
    color: white;
}

</style>
""", unsafe_allow_html=True)

# Load Model
model = pickle.load(open('model/emotion_model.pkl', 'rb'))
vectorizer = pickle.load(open('model/emotion_vectorizer.pkl', 'rb'))

ps = PorterStemmer()

# Text Cleaning

def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    text = text.split()

    text = [
        ps.stem(word)
        for word in text
        if word not in stopwords.words('english')
    ]

    return " ".join(text)

# Emotion Labels
emotion_map = {
    0: "😢 Sadness",
    1: "😊 Joy",
    2: "❤️ Love",
    3: "😠 Anger",
    4: "😨 Fear",
    5: "😲 Surprise"
}

# Emotion Tips
emotion_tips = {
    0: "💡 Try talking to someone you trust or listening to calming music.",
    1: "🌟 Keep spreading positivity and happiness!",
    2: "❤️ Appreciate the people who care about you.",
    3: "🧘 Take a deep breath and relax for a moment.",
    4: "💪 Fear is temporary. Believe in yourself.",
    5: "🎉 Unexpected moments make life exciting!"
}

# Chatbot Replies
chatbot_reply = {
    0: "I'm sorry you're feeling low. Things will get better ❤️",
    1: "That's wonderful! Keep enjoying the moment 😄",
    2: "Love and support make life beautiful ❤️",
    3: "Try taking a short break and calming your mind 😌",
    4: "You are stronger than your fears 💪",
    5: "Wow! That must have been unexpected 😲"
}

# Sidebar Navigation
menu = st.sidebar.radio(
    "📌 Navigation",
    ["🏠 Home", "🧠 Analyze Emotion", "📜 History", "ℹ️ About"]
)

# HOME PAGE
if menu == "🏠 Home":

    st.title("🧠 AI Mood Analyzer")

    st.markdown("""
    ### Welcome to the AI Mood Analyzer

    This project uses:
    - Natural Language Processing (NLP)
    - TF-IDF Vectorization
    - Machine Learning
    - Logistic Regression

    The AI predicts emotions like:
    - 😊 Joy
    - 😢 Sadness
    - 😠 Anger
    - 😨 Fear
    - ❤️ Love
    - 😲 Surprise
    """)

# ANALYZE PAGE
elif menu == "🧠 Analyze Emotion":

    st.title("🧠 AI Emotion Detection")

    st.write("Share your feelings and let AI analyze your emotions 💖")

    user_input = st.text_area("💭 What's on your mind?")

    if st.button("🔍 Analyze Emotion"):

        if len(user_input.strip()) < 3:
            st.warning("Please enter a meaningful sentence.")

        else:

            with st.spinner("Analyzing emotions..."):

                # Clean Text
                cleaned_text = clean_text(user_input)

                # Vector Transform
                vector_input = vectorizer.transform([cleaned_text])

                # Prediction
                prediction = model.predict(vector_input)[0]

                # Probability
                probability = model.predict_proba(vector_input)
                confidence = round(max(probability[0]) * 100, 2)

                # Emotion
                emotion = emotion_map[prediction]

                # Save History
                history = {
                    "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Text": user_input,
                    "Emotion": emotion,
                    "Confidence": f"{confidence}%"
                }

                history_df = pd.DataFrame([history])

                if os.path.exists("history.csv"):
                    history_df.to_csv(
                        "history.csv",
                        mode='a',
                        header=False,
                        index=False
                    )
                else:
                    history_df.to_csv("history.csv", index=False)

                # Emotion Output
                if prediction == 0:
                    st.error(f"{emotion} ({confidence}%)")

                elif prediction == 1:
                    st.success(f"{emotion} ({confidence}%)")

                elif prediction == 2:
                    st.success(f"{emotion} ({confidence}%)")

                elif prediction == 3:
                    st.error(f"{emotion} ({confidence}%)")

                elif prediction == 4:
                    st.warning(f"{emotion} ({confidence}%)")

                elif prediction == 5:
                    st.info(f"{emotion} ({confidence}%)")

                # Emotion Tip
                st.subheader("🩺 Emotion Tip")
                st.write(emotion_tips[prediction])

                # Chatbot Companion
                st.subheader("🤖 AI Companion")
                st.write(chatbot_reply[prediction])

                # Animated Pie Chart
                st.subheader("📊 Emotion Probability Distribution")

                emotions = list(emotion_map.values())
                scores = probability[0]

                pie_df = pd.DataFrame({
                    "Emotion": emotions,
                    "Confidence": scores
                })

                fig = px.pie(
                    pie_df,
                    names='Emotion',
                    values='Confidence',
                    hole=0.4,
                    title='Emotion Confidence Distribution'
                )

                st.plotly_chart(fig, use_container_width=True)

                # Neutral Check
                if confidence < 45:
                    st.warning("⚪ Emotion appears Neutral or Mixed.")

# HISTORY PAGE
elif menu == "📜 History":

    st.title("📜 Emotion Prediction History")

    if os.path.exists("history.csv"):

        df = pd.read_csv("history.csv")

        st.dataframe(df.tail(10), use_container_width=True)

    else:
        st.warning("No history found.")

# ABOUT PAGE
elif menu == "ℹ️ About":

    st.title("ℹ️ About Project")

    st.markdown("""
    ## AI Mood Analyzer

    This project was built using:

    - Python
    - Streamlit
    - NLP
    - TF-IDF Vectorization
    - Logistic Regression
    - Plotly Charts

    ### Features
    - Multi-emotion detection
    - Confidence percentage
    - Animated charts
    - Emotion tips
    - AI chatbot companion
    - Prediction history
    - Professional UI
    """)


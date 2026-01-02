import streamlit as st
import pandas as pd
import requests
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Trending Topic WordCloud",
    page_icon="☁️",
    layout="wide"
)

# ---------------- UI STYLING ----------------
st.markdown("""
<style>
.title {
    font-size: 36px;
    font-weight: bold;
    text-align: center;
    color: #4A90E2;
}
.subtitle {
    text-align: center;
    color: gray;
    font-size: 18px;
}
.card {
    background-color: #f8f9fa;
    padding: 22px;
    border-radius: 12px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">Trending Topic WordCloud Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">TF-IDF • 500–5000 Words • Streamlit UI</div>', unsafe_allow_html=True)
st.write("")

# ---------------- HELPER FUNCTIONS ----------------
def fetch_wikipedia_text(topic, max_words=5000):
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic.replace(' ', '_')}"
    response = requests.get(url)

    if response.status_code != 200:
        return ""

    text = response.json().get("extract", "")
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()

    if len(words) < 500:
        return ""

    return " ".join(words[:max_words])

def generate_wordcloud(text):
    df = pd.DataFrame([text], columns=["content"])

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=2000
    )
    tfidf_matrix = vectorizer.fit_transform(df["content"])

    scores = tfidf_matrix.toarray()[0]
    words = vectorizer.get_feature_names_out()
    freq = dict(zip(words, scores))

    wc = WordCloud(
        width=900,
        height=450,
        background_color="white",
        colormap="viridis"
    ).generate_from_frequencies(freq)

    return wc

def show_wordcloud(wc):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs([
    "🤖 Artificial Intelligence",
    "🌍 Climate Change",
    "📱 Social Media Trends"
])

# ---------------- TAB 1 ----------------
with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("🤖 Artificial Intelligence")

    if st.button("Generate WordCloud", key="ai"):
        with st.spinner("Fetching data..."):
            text = fetch_wikipedia_text("Artificial Intelligence")
            if text:
                wc = generate_wordcloud(text)
                show_wordcloud(wc)
            else:
                st.error("Not enough data found.")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TAB 2 ----------------
with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("🌍 Climate Change")

    if st.button("Generate WordCloud", key="climate"):
        with st.spinner("Fetching data..."):
            text = fetch_wikipedia_text("Climate Change")
            if text:
                wc = generate_wordcloud(text)
                show_wordcloud(wc)
            else:
                st.error("Not enough data found.")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TAB 3 ----------------
with tab3:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("📱 Social Media Trends")

    if st.button("Generate WordCloud", key="social"):
        with st.spinner("Fetching data..."):
            text = fetch_wikipedia_text("Social Media")
            if text:
                wc = generate_wordcloud(text)
                show_wordcloud(wc)
            else:
                st.error("Not enough data found.")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown(
    "<center>Built using Streamlit • TF-IDF • WordCloud</center>",
    unsafe_allow_html=True
)

"""ReviewSense - Sentiment Analysis dashboard (Streamlit)."""
from collections import Counter

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from nlp import SAMPLE_PATH, analyze, detect_review_column, train_model

st.set_page_config(page_title="ReviewSense", page_icon="💜", layout="wide")

COLORS = {"positive": "#34d399", "neutral": "#60a5fa", "negative": "#f472b6"}
ORDER = ["positive", "neutral", "negative"]

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 15% 0%, #2a1366 0%, #0b0720 45%, #071a3d 100%);}
.hero {padding: 28px 32px; border-radius: 22px; margin-bottom: 18px;
  background: linear-gradient(120deg, rgba(139,92,246,.35), rgba(59,130,246,.25));
  border: 1px solid rgba(167,139,250,.35); box-shadow: 0 10px 40px rgba(88,28,235,.25);}
.hero h1 {margin: 0; font-size: 2.6rem; background: linear-gradient(90deg,#c4b5fd,#60a5fa);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {margin: 6px 0 0; color: #c7c2f0; font-size: 1.05rem;}
.kpi {padding: 18px 20px; border-radius: 18px; background: rgba(26,18,64,.75);
  border: 1px solid rgba(139,92,246,.35); text-align: center;}
.kpi .v {font-size: 2.1rem; font-weight: 700;}
.kpi .l {color: #a8a1d8; font-size: .85rem; letter-spacing: .08em; text-transform: uppercase;}
section[data-testid="stSidebar"] {background: #120b33; border-right: 1px solid rgba(139,92,246,.3);}
div.stDownloadButton > button, div.stButton > button {border-radius: 12px; border: 0; color: white;
  background: linear-gradient(90deg,#7c3aed,#2563eb); font-weight: 600;}
</style>
""", unsafe_allow_html=True)

st.markdown("""<div class="hero"><h1>💜 ReviewSense</h1>
<p>Turn customer reviews into insight: upload a CSV, classify sentiment, explore and download results.</p></div>""",
            unsafe_allow_html=True)


@st.cache_resource(show_spinner="Training sentiment model...")
def get_model():
    return train_model()


def kpi(col, label, value, color="#e9e5ff"):
    col.markdown(f'<div class="kpi"><div class="v" style="color:{color}">{value}</div>'
                 f'<div class="l">{label}</div></div>', unsafe_allow_html=True)


# ---------------- Sidebar: data input ----------------
with st.sidebar:
    st.header("📂 Data")
    uploaded = st.file_uploader("Upload reviews CSV", type=["csv"])
    use_sample = st.checkbox("Use sample dataset", value=uploaded is None)
    st.caption("Tip: any CSV with a text column of reviews works - the column is detected automatically.")

df = None
if uploaded is not None:
    for enc in ("utf-8", "latin-1"):
        try:
            uploaded.seek(0)
            df = pd.read_csv(uploaded, encoding=enc)
            break
        except Exception:
            df = None
    if df is None or df.empty:
        st.error("Could not read this CSV. Please check the file and try again.")
        st.stop()
elif use_sample:
    df = pd.read_csv(SAMPLE_PATH)
else:
    st.info("👈 Upload a CSV or tick **Use sample dataset** to begin.")
    st.stop()

guess = detect_review_column(df)
if guess is None:
    st.error("No text column found in this file.")
    st.stop()

with st.sidebar:
    cols = list(df.columns)
    column = st.selectbox("Review column (auto-detected)", cols, index=cols.index(guess))

result = analyze(df, column, get_model())
counts = result["sentiment"].value_counts().reindex(ORDER, fill_value=0)
total = len(result)

# ---------------- KPIs ----------------
c = st.columns(4)
kpi(c[0], "Total reviews", f"{total:,}")
for i, s in enumerate(ORDER, start=1):
    kpi(c[i], s, f"{counts[s]:,} · {counts[s] / total:.0%}", COLORS[s])
st.write("")

# ---------------- Charts ----------------
dist = counts.rename_axis("sentiment").reset_index(name="count")
scale = alt.Scale(domain=ORDER, range=[COLORS[s] for s in ORDER])
left, right = st.columns(2)
with left:
    st.subheader("Sentiment distribution")
    donut = alt.Chart(dist).mark_arc(innerRadius=70, outerRadius=130).encode(
        theta="count:Q", color=alt.Color("sentiment:N", scale=scale, legend=alt.Legend(orient="bottom")),
        tooltip=["sentiment", "count"]).properties(height=320)
    st.altair_chart(donut, use_container_width=True)
with right:
    st.subheader("Review counts")
    bars = alt.Chart(dist).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
        x=alt.X("sentiment:N", sort=ORDER, title=None), y=alt.Y("count:Q", title="Reviews"),
        color=alt.Color("sentiment:N", scale=scale, legend=None),
        tooltip=["sentiment", "count"]).properties(height=320)
    st.altair_chart(bars, use_container_width=True)

st.subheader("Most frequent words")
pick = st.radio("Sentiment", ORDER, horizontal=True, label_visibility="collapsed")
words = Counter(w.replace("not_", "not ") for t in result.loc[result.sentiment == pick, "clean_text"]
                for w in t.split())
if words:
    wdf = pd.DataFrame(words.most_common(12), columns=["word", "count"])
    st.altair_chart(alt.Chart(wdf).mark_bar(color=COLORS[pick], cornerRadiusEnd=6).encode(
        y=alt.Y("word:N", sort="-x", title=None), x="count:Q", tooltip=["word", "count"]
    ).properties(height=320), use_container_width=True)
else:
    st.caption("No words to show for this sentiment.")

# ---------------- Search & filter ----------------
st.subheader("🔎 Explore reviews")
f1, f2, f3 = st.columns([2, 2, 2])
query = f1.text_input("Search text", placeholder="e.g. battery, delivery, refund")
chosen = f2.multiselect("Sentiment", ORDER, default=ORDER)
lo, hi = f3.slider("Sentiment score", -1.0, 1.0, (-1.0, 1.0), 0.05)

view = result[result.sentiment.isin(chosen) & result.sentiment_score.between(lo, hi)]
if query:
    view = view[view[column].astype(str).str.contains(query, case=False, na=False, regex=False)]

st.caption(f"Showing {len(view):,} of {total:,} reviews")
st.dataframe(view.drop(columns=["clean_text"]), use_container_width=True, height=380,
             column_config={"sentiment_score": st.column_config.ProgressColumn(
                 "sentiment_score", min_value=-1.0, max_value=1.0, format="%.2f")})

d1, d2 = st.columns(2)
d1.download_button("⬇️ Download filtered results (CSV)", view.to_csv(index=False).encode("utf-8"),
                   "reviewsense_filtered.csv", "text/csv")
d2.download_button("⬇️ Download all analyzed results (CSV)", result.to_csv(index=False).encode("utf-8"),
                   "reviewsense_results.csv", "text/csv")

with st.expander("🧠 How it works"):
    st.markdown("""
1. **Preprocessing** - lowercase, remove URLs/HTML/digits/punctuation, tokenize, remove stopwords, tag negations (`not good` → `not_good`).
2. **Features** - TF-IDF with unigrams and bigrams.
3. **Model** - Logistic Regression (scikit-learn) trained on the bundled sample reviews.
4. **Lexicon blend** - a word-polarity score is averaged with the model score for robustness.
5. **Labels** - score > 0.15 positive, < -0.15 negative, otherwise neutral.
""")

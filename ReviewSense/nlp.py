"""NLP utilities: preprocessing, column detection, model training and prediction."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

SAMPLE_PATH = Path(__file__).parent / "sample_reviews.csv"

NEGATIONS = {"not", "no", "never", "nor", "cannot", "cant", "dont", "doesnt",
             "didnt", "isnt", "wasnt", "wont", "wouldnt", "couldnt", "shouldnt",
             "arent", "hardly", "neither"}

STOPWORDS = set("""a an the and or but if while of at by for with about against between into
through during before after above below to from up down in out on off over under again further
then once here there when where why how all any both each few more most other some such only own
same so than too very can will just should now i me my myself we our you your he him his she her
it its they them their what which who whom this that these those am is are was were be been being
have has had having do does did doing would could s t""".split()) - NEGATIONS

POSITIVE = set("""love loved lovely great good excellent amazing awesome fantastic wonderful perfect
best happy pleased satisfied recommend recommended comfortable stylish beautiful gorgeous elegant
fast smooth sturdy durable easy bright crisp sharp vibrant worth value superb brilliant nice
impressive responsive clear strong enjoy enjoyed incredible outstanding wow""".split())

NEGATIVE = set("""terrible awful horrible bad worst poor disappointed disappointing disappointment
useless waste broken broke hate hated slow laggy crash crashing crashes noisy leak leaks leaking
cheap scratched blurry uncomfortable frustrating frustrated dangerous hot confusing refund
stopped fails failed fail problem problems defective damaged ridiculous annoying unreliable
overpriced""".split())


def basic_tokens(text: str) -> list[str]:
    """Lowercase, strip URLs/HTML/punctuation/digits and tokenize."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("'", "").replace("\u2019", "")
    text = re.sub(r"[^a-z\s]", " ", text)
    return text.split()


def preprocess(text: str) -> str:
    """Full pipeline: clean -> tokenize -> negation tagging -> stopword removal."""
    tokens, out, negate = basic_tokens(text), [], False
    for tok in tokens:
        if tok in NEGATIONS:
            negate = True
            continue
        if tok in STOPWORDS or len(tok) < 2:
            continue
        out.append(f"not_{tok}" if negate else tok)
        negate = False
    return " ".join(out)


def lexicon_score(text: str) -> float:
    """Rule-based polarity in [-1, 1] with simple negation flipping."""
    tokens, score = basic_tokens(text), 0.0
    for i, tok in enumerate(tokens):
        val = 1.0 if tok in POSITIVE else -1.0 if tok in NEGATIVE else 0.0
        if val and i > 0 and tokens[i - 1] in NEGATIONS:
            val *= -0.8
        score += val
    return float(np.tanh(score / 2))


def detect_review_column(df: pd.DataFrame) -> str | None:
    """Pick the column most likely to contain review text."""
    hints = ["review", "comment", "feedback", "text", "content", "body",
             "opinion", "description", "message", "remarks"]
    cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype).startswith("str")]
    if not cols:
        return None
    for hint in hints:
        for c in cols:
            if hint in str(c).lower():
                return c
    return max(cols, key=lambda c: df[c].astype(str).str.len().mean())


def train_model():
    """Train TF-IDF + Logistic Regression on the bundled labelled sample set."""
    data = pd.read_csv(SAMPLE_PATH)
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
        LogisticRegression(max_iter=1000, C=4.0),
    )
    model.fit(data["review"].map(preprocess), data["label"])
    return model


def analyze(df: pd.DataFrame, column: str, model) -> pd.DataFrame:
    """Add cleaned text, score and sentiment columns (model + lexicon blend)."""
    out = df.copy()
    raw = out[column].fillna("").astype(str)
    cleaned = raw.map(preprocess)
    proba = model.predict_proba(cleaned)
    cls = list(model.classes_)
    model_pol = proba[:, cls.index("positive")] - proba[:, cls.index("negative")]
    lex = raw.map(lexicon_score).to_numpy()
    score = 0.5 * model_pol + 0.5 * lex
    out["clean_text"] = cleaned
    out["sentiment_score"] = np.round(score, 3)
    out["sentiment"] = np.where(score > 0.15, "positive",
                         np.where(score < -0.15, "negative", "neutral"))
    out.loc[raw.str.strip() == "", "sentiment"] = "neutral"
    return out

# 💜 ReviewSense - Sentiment Analysis
website:https://sentiment-analysis-sral9ywpfs5u2rer43dkky.streamlit.app/

Classify customer reviews as positive, negative or neutral and explore them in a dark purple/blue dashboard.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy free
Push this folder to GitHub, then create an app on https://share.streamlit.io pointing to `app.py`.

## Files
- `app.py` - Streamlit UI (upload, charts, search/filter, download)
- `nlp.py` - preprocessing, column detection, model training, prediction
- `sample_reviews.csv` - labelled sample dataset
- `.streamlit/config.toml` - dark theme

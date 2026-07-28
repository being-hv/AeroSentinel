# AeroSentinel CX : [deployed here](https://aerosentinel-cx.streamlit.app)

Turn raw airline passenger reviews into predicted satisfaction scores, recurring complaint themes, and actionable service recommendations.

[![Python](https://img.shields.io/badge/Python-3.12+-38BDF8?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-10E8A6?style=for-the-badge&logo=streamlit&logoColor=white)](https://aerosentinel-cx.streamlit.app)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest_%2B_LDA-F5A623?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![NLTK](https://img.shields.io/badge/NLP-NLTK_%2B_TextBlob-8B5CF6?style=for-the-badge)](https://www.nltk.org/)
[![Matplotlib](https://img.shields.io/badge/Charts-Matplotlib_%2B_Seaborn-00F0FF?style=for-the-badge)](https://matplotlib.org/)

---

## What is AeroSentinel CX?

**AeroSentinel CX** is an end-to-end NLP and machine learning dashboard built around British Airways customer reviews.

Instead of reading through passenger feedback manually, teams can feed reviews into the pipeline to clean text, score sentiment, cluster complaint themes, predict satisfaction levels, and pull concrete operational recommendations from a single dark-mode dashboard.

---

## Why AeroSentinel CX?

Raw reviews are messy and slow to audit.  
AeroSentinel CX turns them into **structured, trackable customer experience telemetry**.

It helps with:
- Airline CSAT tracking and trend monitoring
- Early detection of negative passenger experiences
- Root-cause theme discovery (delays, baggage, crew, meals, seating)
- Real-time review scoring with instant service recommendations
- Executive reporting and filtered CSV exports

---

## Preview

![AeroSentinel CX Dashboard](docs/screenshots/dashboard_overview.png)

---

## Architecture

```mermaid
flowchart LR
    A["data/reviews.csv<br/>Raw Reviews"] --> B["utils/data_processing.py<br/>Clean & NLTK Tokenize"]
    B --> C["TextBlob<br/>Polarity & Subjectivity"]
    C --> D["data/cleaned_reviews.csv<br/>Enriched Dataset"]
    D --> E["utils/modeling.py<br/>TF-IDF + RandomForest + CV"]
    E --> F["models/<br/>model.pkl · metrics.json · lda_topics.json"]
    D --> G["LDA Topic Modeling<br/>5 Clusters"]
    G --> H["Recommendation Engine<br/>Keyword Rules"]
    D --> I["utils/visualization.py<br/>Dark Charts"]
    I --> J["data/plots/*.png"]
    F --> K["app/app.py<br/>AeroSentinel CX Terminal"]
    J --> K
    H --> K
```

---

## Core Analysis Lifecycle

```text
Raw Passenger Reviews (data/reviews.csv)
      ↓
Encoding Detection & Deduplication
      ↓
Text Preprocessing (lowercase, URL/symbol strip, NLTK stopwords)
      ↓
Sentiment Scoring (TextBlob polarity & subjectivity)
      ↓
CSAT Classification (TF-IDF + RandomForestClassifier)
      ↓
Topic Modeling (5-cluster LDA)
      ↓
Recommendation Mapping (topic & review keyword rules)
      ↓
Interactive Telemetry Dashboard (Streamlit)
```

---

## Key Features

### 1) Automated Text Preprocessing Pipeline
- Detects file encoding automatically (`utf-8` with `cp1252` fallback)
- Locates review text columns dynamically (case-insensitive match)
- Removes duplicate rows, missing reviews, URLs, numbers, punctuation, and English stopwords
- Writes enriched records to `data/cleaned_reviews.csv`

### 2) Sentiment Scoring Engine
Uses `TextBlob` to enrich every review with:
- **Polarity**: continuous score from `-1.0` (negative) to `+1.0` (positive)
- **Subjectivity**: continuous score from `0.0` (factual) to `1.0` (opinionated)
- **Sentiment Label**: `Positive` (`> 0.1`), `Negative` (`< -0.1`), or `Neutral`

### 3) Predictive CSAT & 3-Class Sentiment Model
- Vectorizes cleaned reviews with `TfidfVectorizer(max_features=2000)`
- Trains a `RandomForestClassifier(n_estimators=200, random_state=42)` on an 80/20 split, plus a companion 3-class Sentiment (`Positive` / `Neutral` / `Negative`) holdout and `StratifiedKFold` cross-validation suite (`sentiment_accuracy=83.3%`, `sentiment_f1=82.9%`, 2-fold Stratified CV)
- Persists trained artifacts (`models/model.pkl`, `models/vectorizer.pkl`, `models/metrics.json`, `models/lda_topics.json`)
- Classifies incoming reviews in real time with per-class probability confidence, matched TF-IDF attribution tokens, and triggered recommendation categories

### 4) Topic Intelligence (LDA)
- Fits a 5-component `LatentDirichletAllocation` model over `CountVectorizer(max_features=1000)`
- Extracts and persists the top 10 weighted keywords per cluster (`models/lda_topics.json`) to surface recurring service themes
- Provides interactive topic vocabulary inspection and review drill-down inside the dashboard

### 5) Actionable Recommendation Engine
Maps both topic clusters and individual passenger reviews to targeted operational actions via structured `ACTION_RULES`:
- Flight delays / cancellations / schedules -> **Improve scheduling**
- Baggage / luggage handling -> **Improve baggage tracking**
- Staff / crew / customer service -> **Improve staff training**
- Food / meals -> **Improve meal quality**
- Seats / cabin / comfort -> **Improve seating comfort**
- General issues -> **Improve service consistency**

### 6) 5-Tab Executive Dashboard (Apple Frosted-Glass Mirror Headbar + Cyberpunk)
- **01 // Telemetry Overview** — sticky frosted-glass Mirror Headbar, inline `Cohort Telemetry Filters` expander, KPI strip, and 4 dark-themed charts
- **02 // Predictive Engine** — real-time review scorer with class confidence bars, top TF-IDF attribution chips, matched action triggers, plus a **Batch Review CSV Scoring** runner
- **03 // Topic Intelligence** — persistent LDA vocabulary matrix, cluster negative counts, and review drill-down
- **04 // Data Ledger** — full keyword-searchable table synced with inline cohort filters and CSV export
- **05 // Model Diagnostics** — 5-star CSAT holdout metrics alongside 3-class Sentiment Holdout + `StratifiedKFold` CV telemetry and confusion matrix heatmap

### 7) Custom Dark Telemetry UI
- Sticky Apple frosted-glass Mirror Headbar (`as-headbar`) with zero emojis over an obsidian and cyan formal-cyberpunk palette configured in `.streamlit/config.toml`
- Custom Matplotlib/Seaborn charts matching the dashboard background with zero white-box artifacts
- Inline filter drawer and real-time artifact status badges (`READY`, `ARMED`, `SYNCED`)

---

## Dashboard Charts

| Sentiment Distribution | Rating Distribution |
| --- | --- |
| ![Sentiment Distribution](data/plots/sentiment_pie.png) | ![Rating Distribution](data/plots/rating_histogram.png) |

| LDA Topic Distribution | Most Frequent Terms (Top 15) |
| --- | --- |
| ![Topic Distribution](data/plots/topic_distribution.png) | ![Word Frequency](data/plots/word_frequency.png) |

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Dashboard | Streamlit (custom CSS + `.streamlit/config.toml`) |
| Data Handling | Pandas, NumPy |
| NLP & Sentiment | NLTK, TextBlob |
| Machine Learning | scikit-learn (`TfidfVectorizer`, `RandomForestClassifier`) |
| Topic Modeling | scikit-learn (`CountVectorizer`, `LatentDirichletAllocation`) |
| Visualization | Matplotlib, Seaborn |
| Persistence | Joblib, JSON, CSV |
| Fonts | Space Grotesk, Inter, JetBrains Mono |

---

## Project Structure

```bash
AeroSentinel/
├── .streamlit/
│   └── config.toml                 # Dark theme configuration
├── app/
│   ├── __init__.py
│   └── app.py                      # 5-tab Streamlit dashboard
├── data/
│   ├── reviews.csv                 # Raw British Airways reviews
│   ├── cleaned_reviews.csv         # Processed dataset with sentiment & topics
│   └── plots/
│       ├── sentiment_pie.png
│       ├── rating_histogram.png
│       ├── topic_distribution.png
│       └── word_frequency.png
├── docs/
│   └── screenshots/
│       └── dashboard_overview.png  # Live dashboard screenshot
├── models/
│   ├── metrics.json                # Accuracy, precision, recall, F1, confusion matrix
│   ├── model.pkl                   # Trained RandomForestClassifier
│   └── vectorizer.pkl              # Fitted TF-IDF vectorizer
├── notebooks/
│   └── analysis.py                 # Quick dataset exploration script
├── utils/
│   ├── __init__.py
│   ├── data_processing.py          # Loading, cleaning, TextBlob sentiment
│   ├── modeling.py                 # Training, inference, LDA, recommendations
│   └── visualization.py            # Dark-theme chart & confusion matrix helpers
├── pipeline.py                     # End-to-end training & artifact generator
├── requirements.txt                # Python dependencies
├── .gitignore
└── README.md
```

---

## Quick Start (Local Development)

### Prerequisites

- Python **3.12+**
- `pip`
- Git

### 1. Clone the repository

```bash
git clone https://github.com/being-hv/AeroSentinel.git
cd AeroSentinel
```

### 2. Create and activate a virtual environment

macOS / Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the pipeline (optional)

Pre-generated model artifacts and charts are already included. Re-run this whenever you update `data/reviews.csv`:

```bash
python pipeline.py
```

Required NLTK packages (`stopwords`, `punkt`, `punkt_tab`) download automatically on first run.

### 5. Launch the dashboard

```bash
streamlit run app/app.py
```

Open: [http://localhost:8501](http://localhost:8501)

---

## Available Commands

Run from the project root:

```bash
python pipeline.py          # clean data, train model, run LDA, regenerate charts
streamlit run app/app.py    # launch the Streamlit dashboard
python notebooks/analysis.py # print quick dataset preview
```

---

## Example Review Inputs (Predictive Engine)

Try pasting reviews like these into **02 // Predictive Engine**:

- **Delayed Flight**: `"The flight was delayed for hours and the staff seemed stressed and uncommunicative."`
- **Friendly Crew**: `"Excellent service and the cabin crew were very friendly, attentive, and professional."`
- **Lost Baggage**: `"My luggage was lost and baggage handling at the airport was awful."`
- **Meal Quality**: `"Food quality was poor and the meal was cold."`
- **Seating Comfort**: `"The seat was cramped and uncomfortable for the entire flight."`

---

## Recommendation Rules

When classifying a topic or single review, the recommender checks cleaned keywords in priority order:

1. `delay`, `late`, `cancel`, `schedule` -> `Improve scheduling`
2. `baggage`, `luggage`, `bag` -> `Improve baggage tracking`
3. `staff`, `crew`, `service`, `customer` -> `Improve staff training`
4. `food`, `meal`, `eat` -> `Improve meal quality`
5. `seat`, `cabin`, `comfort` -> `Improve seating comfort`
6. Fallback -> `Improve service consistency`

---

## Deployment

### Live Deployment

- Live app: [https://aerosentinel-cx.streamlit.app](https://aerosentinel-cx.streamlit.app)

### Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
2. Click **Create app** and select `being-hv/AeroSentinel`
3. Set branch to `main` and main file path to `app/app.py`
4. Under **Advanced settings**, choose Python `3.12`
5. Click **Deploy**

---

## Data Schema

### Raw Input (`data/reviews.csv`)

| Column | Type | Description |
| --- | --- | --- |
| `review` | `string` | Raw passenger review text |
| `rating` | `int` | Customer rating (`1`–`5`) |

### Processed Output (`data/cleaned_reviews.csv`)

| Column | Type | Description |
| --- | --- | --- |
| `review` | `string` | Original review text |
| `rating` | `int` | Original star rating |
| `clean_review` | `string` | Preprocessed token string |
| `Polarity` | `float` | TextBlob polarity (`-1.0` to `+1.0`) |
| `Subjectivity` | `float` | TextBlob subjectivity (`0.0` to `1.0`) |
| `Sentiment` | `string` | `Positive`, `Neutral`, or `Negative` |
| `Topic` | `int` | Dominant LDA cluster ID (`0`–`4`) |
| `Recommendation` | `string` | Mapped operational action |

---

## Model Diagnostics Note

The bundled `data/reviews.csv` is a 29-row sample dataset spanning ratings 1 through 5. With an 80/20 split (~6 holdout rows across 5 classes), `models/metrics.json` reflects that small test split honestly (`0.0` weighted accuracy). Drop in the full British Airways reviews CSV and re-run `python pipeline.py` to refresh the model, metrics, topic clusters, and charts automatically.

---

## Roadmap

### Completed
- Automated text cleaning and NLTK preprocessing
- TextBlob polarity, subjectivity, and sentiment labeling
- TF-IDF + RandomForest satisfaction model
- 5-cluster LDA topic modeling and keyword recommendations
- 5-tab dark telemetry dashboard with CSV export
- Live deployment on Streamlit Community Cloud

### Next
- Train on the full multi-thousand review British Airways dataset
- Add transformer sentiment (`DistilBERT` / `BERT`) and `BERTopic`
- Benchmark `LogisticRegression` and `XGBoost` alongside RandomForest
- Add a FastAPI inference endpoint for live review ingestion
- Add batch CSV upload inside the dashboard
- Add unit tests and GitHub Actions CI

---

## Contributing

```bash
# 1) Fork and clone
git clone https://github.com/<your-username>/AeroSentinel.git
cd AeroSentinel

# 2) Create a branch
git checkout -b feat/your-feature-name

# 3) Set up and run
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py

# 4) Commit and push
git add .
git commit -m "feat: add <feature-name>"
git push origin feat/your-feature-name
```

---

## Commit Convention

- `feat:` new features
- `fix:` bug fixes
- `docs:` documentation updates
- `refactor:` internal code improvements
- `chore:` config or tooling changes
- `style:` UI/formatting-only changes
- `test:` test additions or updates

---

## Troubleshooting

### 1) Model fails to unpickle with `TypeError`
Re-run the pipeline inside your active environment so the pickle matches your installed `scikit-learn` version:

```bash
python pipeline.py
```

### 2) Missing NLTK corpora
Run the pipeline once with internet access, or download manually:

```bash
python -c "import nltk; nltk.download(['stopwords', 'punkt', 'punkt_tab'])"
```

### 3) Port already in use

```bash
streamlit run app/app.py --server.port 8502
```

---

## Final Note

AeroSentinel CX is built around a simple idea:

> Passenger feedback is only useful when it turns into clear operational action.

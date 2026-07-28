"""Model training, prediction, and topic modeling utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from utils.data_processing import DATA_DIR, MODEL_DIR, clean_text

ACTION_RULES = [
    (["delay", "late", "cancel", "schedule"], "Improve scheduling"),
    (["baggage", "luggage", "bag"], "Improve baggage tracking"),
    (["staff", "crew", "service", "customer"], "Improve staff training"),
    (["food", "meal", "eat"], "Improve meal quality"),
    (["seat", "cabin", "comfort"], "Improve seating comfort"),
]



def map_sentiment_to_label(sentiment: str) -> int:
    """Convert sentiment strings to numeric labels for classification."""
    mapping = {"Negative": 0, "Neutral": 1, "Positive": 2}
    return mapping.get(sentiment, 1)



def train_and_evaluate(df: pd.DataFrame) -> Dict[str, object]:
    """Train a RandomForest model using the review text and save model artifacts."""
    if "clean_review" not in df.columns:
        raise ValueError("The dataframe must contain a clean_review column before model training.")

    if "rating" in df.columns:
        target = df["rating"].astype(int)
    else:
        target = df["Sentiment"].apply(map_sentiment_to_label)

    features = df["clean_review"].fillna("")
    target_series = pd.Series(target)
    counts = target_series.value_counts()
    stratify = target_series if len(counts) > 1 and counts.min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    vectorizer = TfidfVectorizer(max_features=2000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train_tfidf, y_train)
    predictions = model.predict(X_test_tfidf)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, average="weighted", zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, predictions, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "total_samples": int(len(df)),
    }

    # Evaluate 3-class sentiment classification (Positive / Neutral / Negative) + 5-fold CV
    if "Sentiment" in df.columns:
        sent_y = df["Sentiment"].fillna("Neutral").astype(str)
        sent_counts = sent_y.value_counts()
        sent_strat = sent_y if len(sent_counts) > 1 and sent_counts.min() >= 2 else None
        sx_tr, sx_te, sy_tr, sy_te = train_test_split(
            features, sent_y, test_size=0.2, random_state=42, stratify=sent_strat
        )
        s_vec = TfidfVectorizer(max_features=2000)
        s_clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
        s_clf.fit(s_vec.fit_transform(sx_tr), sy_tr)
        s_pred = s_clf.predict(s_vec.transform(sx_te))
        sent_labels = sorted(sent_y.unique().tolist())

        # Stratified CV across full dataset (safe split count for small corpora)
        n_splits = max(2, min(5, int(sent_counts.min()))) if len(sent_counts) > 1 else 2
        if int(sent_counts.min()) >= 2:
            from sklearn.pipeline import make_pipeline

            cv_pipe = make_pipeline(
                TfidfVectorizer(max_features=2000),
                RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
            )
            cv_scores = cross_val_score(
                cv_pipe,
                features,
                sent_y,
                cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42),
                scoring="accuracy",
            )
            cv_mean = float(cv_scores.mean())
            cv_std = float(cv_scores.std())
        else:
            cv_mean = float(accuracy_score(sy_te, s_pred))
            cv_std = 0.0

        metrics.update(
            {
                "sentiment_accuracy": round(float(accuracy_score(sy_te, s_pred)), 4),
                "sentiment_precision": round(
                    float(precision_score(sy_te, s_pred, average="weighted", zero_division=0)), 4
                ),
                "sentiment_recall": round(
                    float(recall_score(sy_te, s_pred, average="weighted", zero_division=0)), 4
                ),
                "sentiment_f1": round(
                    float(f1_score(sy_te, s_pred, average="weighted", zero_division=0)), 4
                ),
                "sentiment_cv_mean": round(cv_mean, 4),
                "sentiment_cv_std": round(cv_std, 4),
                "sentiment_cv_folds": int(n_splits),
                "sentiment_labels": sent_labels,
                "sentiment_confusion_matrix": confusion_matrix(sy_te, s_pred, labels=sent_labels).tolist(),
            }
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    import json

    joblib.dump(model, MODEL_DIR / "model.pkl")
    joblib.dump(vectorizer, MODEL_DIR / "vectorizer.pkl")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Accuracy: {metrics['accuracy']}")
    print(f"Precision: {metrics['precision']}")
    print(f"Recall: {metrics['recall']}")
    print(f"F1 Score: {metrics['f1_score']}")
    print("Confusion Matrix:")
    print(np.array(metrics["confusion_matrix"]))
    return metrics



def predict_satisfaction(review_text: str, model_path: Path | None = None, vectorizer_path: Path | None = None) -> Tuple[str, str]:
    """Predict satisfaction for a single review text and return a label plus a recommendation."""
    model_path = model_path or MODEL_DIR / "model.pkl"
    vectorizer_path = vectorizer_path or MODEL_DIR / "vectorizer.pkl"

    if not model_path.exists() or not vectorizer_path.exists():
        raise FileNotFoundError("Train the model first by running the pipeline.")

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    cleaned_review = clean_text(review_text)
    transformed = vectorizer.transform([cleaned_review])
    prediction = model.predict(transformed)[0]

    if isinstance(prediction, (int, np.integer)):
        if prediction >= 4:
            satisfaction = "Satisfied"
        elif prediction <= 2:
            satisfaction = "Dissatisfied"
        else:
            satisfaction = "Neutral"
    else:
        satisfaction = str(prediction)

    recommendation = recommend_from_text(cleaned_review)
    return satisfaction, recommendation



def run_topic_modeling(df: pd.DataFrame) -> pd.DataFrame:
    """Run LDA topic modeling and assign a dominant topic to each review."""
    if "clean_review" not in df.columns:
        raise ValueError("The dataframe must contain a clean_review column before topic modeling.")

    vectorizer = CountVectorizer(max_features=1000, stop_words="english")
    document_term_matrix = vectorizer.fit_transform(df["clean_review"])

    lda = LatentDirichletAllocation(n_components=5, random_state=42, max_iter=10)
    lda.fit(document_term_matrix)
    topic_distribution = lda.transform(document_term_matrix)
    df["Topic"] = np.argmax(topic_distribution, axis=1)

    feature_names = np.array(vectorizer.get_feature_names_out())
    print("Top 10 words from each topic:")
    for topic_index in range(lda.n_components):
        top_words = feature_names[np.argsort(lda.components_[topic_index])[-10:]][::-1]
        print(f"Topic {topic_index}: {', '.join(top_words)}")

    topic_recommendations = {}
    for topic_index in range(lda.n_components):
        topic_recommendations[topic_index] = build_recommendation_from_topic(
            feature_names[np.argsort(lda.components_[topic_index])[-10:]][::-1]
        )

    df["Recommendation"] = df["Topic"].map(topic_recommendations)
    df.to_csv(DATA_DIR / "cleaned_reviews.csv", index=False)

    import json

    lda_summary = [
        {
            "topic_id": int(idx),
            "keywords": feature_names[np.argsort(lda.components_[idx])[-8:]][::-1].tolist(),
            "recommendation": topic_recommendations[idx],
        }
        for idx in range(lda.n_components)
    ]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "lda_topics.json").write_text(json.dumps(lda_summary, indent=2), encoding="utf-8")
    return df



def build_recommendation_from_topic(topic_words: List[str]) -> str:
    """Assign a business recommendation based on keyword patterns in a topic."""
    joined = " ".join(topic_words).lower()
    if any(keyword in joined for keyword in ["delay", "late", "cancel", "schedule"]):
        return "Improve scheduling"
    if any(keyword in joined for keyword in ["baggage", "luggage", "bag"]):
        return "Improve baggage tracking"
    if any(keyword in joined for keyword in ["staff", "crew", "service", "customer"]):
        return "Improve staff training"
    if any(keyword in joined for keyword in ["food", "meal", "eat"]):
        return "Improve meal quality"
    if any(keyword in joined for keyword in ["seat", "cabin", "comfort"]):
        return "Improve seating comfort"
    return "Improve service consistency"



def recommend_from_text(review_text: str) -> str:
    """Return a recommendation for a raw review using keyword matching."""
    cleaned = clean_text(review_text).lower()
    for keywords, action in ACTION_RULES:
        if any(keyword in cleaned for keyword in keywords):
            return action
    return "Improve service consistency"


def predict_satisfaction_detailed(
    review_text: str,
    model_path: Path | None = None,
    vectorizer_path: Path | None = None,
) -> Dict[str, object]:
    """Predict satisfaction along with confidence score, matched triggers, and top weighted tokens."""
    model_path = model_path or MODEL_DIR / "model.pkl"
    vectorizer_path = vectorizer_path or MODEL_DIR / "vectorizer.pkl"
    if not model_path.exists() or not vectorizer_path.exists():
        raise FileNotFoundError("Train the model first by running the pipeline.")

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    cleaned_review = clean_text(review_text)
    transformed = vectorizer.transform([cleaned_review])
    prediction = model.predict(transformed)[0]

    if isinstance(prediction, (int, np.integer)):
        if prediction >= 4:
            satisfaction = "Satisfied"
        elif prediction <= 2:
            satisfaction = "Dissatisfied"
        else:
            satisfaction = "Neutral"
    else:
        satisfaction = str(prediction)

    confidence = 0.0
    class_probs: Dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(transformed)[0]
        confidence = float(np.max(proba))
        classes = getattr(model, "classes_", range(len(proba)))
        class_probs = {str(c): round(float(p), 4) for c, p in zip(classes, proba)}

    # Identify top contributing TF-IDF tokens in the input review
    top_tokens: List[Tuple[str, float]] = []
    feature_names = vectorizer.get_feature_names_out()
    importances = getattr(model, "feature_importances_", None)
    nz_cols = transformed.nonzero()[1]
    if len(nz_cols) > 0:
        row_arr = transformed.toarray()[0]
        scored = []
        for idx in nz_cols:
            imp = float(importances[idx]) if importances is not None else 1.0
            scored.append((str(feature_names[idx]), round(float(row_arr[idx]) * (1.0 + imp * 20.0), 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        top_tokens = scored[:6]

    matched_triggers: List[str] = []
    lower_clean = cleaned_review.lower()
    for keywords, _ in ACTION_RULES:
        for kw in keywords:
            if kw in lower_clean:
                matched_triggers.append(kw)

    return {
        "satisfaction": satisfaction,
        "raw_prediction": str(prediction),
        "confidence": round(confidence, 4),
        "class_probabilities": class_probs,
        "recommendation": recommend_from_text(review_text),
        "matched_triggers": sorted(set(matched_triggers)),
        "top_tokens": top_tokens,
        "cleaned_review": cleaned_review,
    }

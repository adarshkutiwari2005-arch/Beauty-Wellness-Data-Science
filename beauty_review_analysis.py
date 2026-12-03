#!/usr/bin/env python3
"""
Beauty & Wellness Review Intelligence
-------------------------------------
A small, reproducible Week 1 data-science project.

Input CSV columns:
review_id, brand, product, category, rating, price_inr, review_text, channel

Run:
    python beauty_review_analysis.py
    python beauty_review_analysis.py --input beauty_wellness_sample_reviews.csv
    python beauty_review_analysis.py --input my_reviews.csv --output results

Important:
- The bundled sample data is synthetic and is for learning/testing only.
- Rating-derived sentiment is a proxy label, not human-annotated truth.
- Do not use model output for medical/skin-safety claims or individual diagnosis.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "review_id", "brand", "product", "category",
    "rating", "price_inr", "review_text", "channel"
}

ASPECT_KEYWORDS = {
    "texture_or_feel": ["texture", "sticky", "greasy", "light", "smooth", "heavy", "absorbs"],
    "results_or_quality": ["result", "quality", "works", "effective", "bright", "soft", "frizz"],
    "irritation_or_comfort": ["irritation", "itchy", "redness", "dry", "sensitive", "uncomfortable"],
    "price_or_value": ["price", "expensive", "value", "cost", "worth", "reasonable"],
    "packaging_or_service": ["bottle", "packaging", "leaked", "pump", "cap", "support", "delivery"],
    "fragrance": ["fragrance", "smell", "scent", "odor"]
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze beauty product reviews.")
    parser.add_argument("--input", default="beauty_wellness_sample_reviews.csv",
                        help="Path to input review CSV.")
    parser.add_argument("--output", default="beauty_analysis_output",
                        help="Directory for reports and charts.")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def load_and_validate(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}. Place the sample CSV beside this script "
            "or pass --input with the correct path."
        )
    data = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")

    data = data.copy()
    data["rating"] = pd.to_numeric(data["rating"], errors="coerce")
    data["price_inr"] = pd.to_numeric(data["price_inr"], errors="coerce")
    data["review_text"] = data["review_text"].fillna("").astype(str).str.strip()
    data = data.dropna(subset=["rating"])
    data = data[data["rating"].between(1, 5)]
    data = data[data["review_text"].str.len() > 0]
    data["rating"] = data["rating"].astype(int)
    if data.empty:
        raise ValueError("No valid review rows remain after cleaning.")
    return data


def add_derived_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["sentiment"] = np.select(
        [data["rating"] <= 2, data["rating"] == 3, data["rating"] >= 4],
        ["negative", "neutral", "positive"],
        default="unknown"
    )
    data["review_length"] = data["review_text"].str.split().str.len()
    data["review_month"] = pd.NaT  # Placeholder if a review_date field is added later.
    return data


def aspect_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Count reviews mentioning each interpretable topic/aspect."""
    text = data["review_text"].str.lower()
    records = []
    for aspect, keywords in ASPECT_KEYWORDS.items():
        pattern = r"\b(?:" + "|".join(map(re.escape, keywords)) + r")\b"
        mask = text.str.contains(pattern, regex=True, na=False)
        subset = data.loc[mask]
        records.append({
            "aspect": aspect,
            "review_mentions": int(mask.sum()),
            "negative_mentions": int((subset["sentiment"] == "negative").sum()),
            "average_rating": round(float(subset["rating"].mean()), 2) if len(subset) else np.nan
        })
    return pd.DataFrame(records).sort_values(
        ["negative_mentions", "review_mentions"], ascending=False
    )


def train_sentiment_model(data: pd.DataFrame, output_dir: Path, random_state: int) -> str:
    """
    Train a simple TF-IDF + Logistic Regression baseline using rating-derived labels.
    Neutral reviews are excluded to create a binary polarity baseline.
    """
    model_data = data[data["sentiment"].isin(["positive", "negative"])].copy()
    counts = model_data["sentiment"].value_counts()
    if len(counts) < 2 or counts.min() < 2 or len(model_data) < 8:
        return ("Model skipped: insufficient examples in both positive and negative "
                "classes. Collect more labelled reviews before modelling.")

    try:
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    except ImportError:
        return ("Model skipped: install scikit-learn with "
                "`python -m pip install scikit-learn`.")

    X_train, X_test, y_train, y_test = train_test_split(
        model_data["review_text"], model_data["sentiment"],
        test_size=0.25, random_state=random_state, stratify=model_data["sentiment"]
    )
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=1,
            max_features=5000, strip_accents="unicode"
        )),
        ("classifier", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ))
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)
    matrix = confusion_matrix(y_test, predictions, labels=["negative", "positive"])

    (output_dir / "model_evaluation.txt").write_text(
        f"Baseline accuracy: {accuracy:.3f}\n\n"
        f"Classification report:\n{report}\n"
        f"Confusion matrix (rows=true, columns=predicted; negative, positive):\n{matrix}\n\n"
        "Caution: target labels are inferred from star ratings. This is a weak proxy "
        "for text sentiment and can make the evaluation look better or worse than "
        "a manually annotated benchmark. Review misclassifications manually.\n",
        encoding="utf-8"
    )
    return f"Baseline TF-IDF + Logistic Regression trained. Hold-out accuracy: {accuracy:.3f}"


def create_charts(data: pd.DataFrame, aspects: pd.DataFrame, output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        logging.warning("Charts skipped. Install matplotlib and seaborn.")
        return

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7, 4))
    sns.countplot(data=data, x="rating", color="#4C78A8")
    plt.title("Review rating distribution")
    plt.xlabel("Star rating")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.savefig(output_dir / "rating_distribution.png", dpi=160)
    plt.close()

    sentiment_order = ["negative", "neutral", "positive"]
    plt.figure(figsize=(7, 4))
    sns.countplot(data=data, x="sentiment", order=sentiment_order, color="#72A0C1")
    plt.title("Rating-derived sentiment distribution")
    plt.xlabel("Sentiment group")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.savefig(output_dir / "sentiment_distribution.png", dpi=160)
    plt.close()

    plot_data = aspects.sort_values("negative_mentions", ascending=True)
    plt.figure(figsize=(8, 5))
    plt.barh(plot_data["aspect"], plot_data["negative_mentions"], color="#D17A66")
    plt.title("Negative review mentions by aspect")
    plt.xlabel("Number of negative reviews mentioning aspect")
    plt.ylabel("Review aspect")
    plt.tight_layout()
    plt.savefig(output_dir / "negative_aspects.png", dpi=160)
    plt.close()


def write_summary(data: pd.DataFrame, aspects: pd.DataFrame, model_note: str,
                  output_dir: Path) -> None:
    sentiment_counts = data["sentiment"].value_counts()
    negative_share = float((data["sentiment"] == "negative").mean() * 100)
    summary = [
        "BEAUTY & WELLNESS REVIEW INTELLIGENCE — SUMMARY",
        "=" * 52,
        f"Valid reviews analyzed: {len(data)}",
        f"Average rating: {data['rating'].mean():.2f}/5",
        f"Negative review share (rating <= 2): {negative_share:.1f}%",
        "",
        "Sentiment counts (rating-derived):",
        sentiment_counts.to_string(),
        "",
        "Aspect summary:",
        aspects.to_string(index=False),
        "",
        "Model:",
        model_note,
        "",
        "Business interpretation:",
        "Prioritize aspects with many negative mentions, then inspect example reviews. "
        "Do not treat mention counts as causal evidence. Validate themes with a larger, "
        "representative sample and customer interviews.",
    ]
    (output_dir / "analysis_summary.txt").write_text("\n".join(summary), encoding="utf-8")


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = add_derived_features(load_and_validate(input_path))
    aspects = aspect_summary(data)
    model_note = train_sentiment_model(data, output_dir, args.random_state)
    create_charts(data, aspects, output_dir)
    write_summary(data, aspects, model_note, output_dir)

    data.to_csv(output_dir / "cleaned_reviews.csv", index=False)
    aspects.to_csv(output_dir / "aspect_summary.csv", index=False)
    logging.info("Analysis complete. Results saved to: %s", output_dir.resolve())
    logging.info("%s", model_note)


if __name__ == "__main__":
    main()

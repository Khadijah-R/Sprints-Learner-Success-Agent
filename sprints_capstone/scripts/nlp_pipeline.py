"""
Sprints Learner Success & Support Agent
Standalone Sprint 4 NLP processing pipeline.

Usage:
    python nlp_pipeline.py --data ../data/learners_cleaned.csv

Dependencies:
    pandas, textblob, spacy, gensim

The script analyzes the feedback column, extracts general and learning-topic
entities, trains a small Word2Vec demonstration model, and saves outputs.
The separate api.py file exposes the message-analysis endpoint for n8n.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import spacy
from spacy.matcher import PhraseMatcher
from textblob import TextBlob
from gensim.utils import simple_preprocess
from gensim.models import Word2Vec


DOMAIN_TERMS = [
    "python", "sql", "machine learning", "deep learning",
    "data analysis", "assignment", "quiz", "project",
    "pytorch", "pandas", "n8n"
]

CURRICULUM_KEYWORDS = {
    "lesson", "course", "topic", "module", "quiz", "assignment",
    "project", "explain", "understand", "lecture", "content"
}
HUMAN_SUPPORT_KEYWORDS = {
    "help", "stuck", "struggling", "cannot", "can't", "confused",
    "problem", "issue", "difficult", "frustrated", "urgent"
}


def sentiment_details(text: str) -> dict:
    score = TextBlob(str(text)).sentiment
    if score.polarity > 0.10:
        label = "positive"
    elif score.polarity < -0.10:
        label = "negative"
    else:
        label = "neutral"
    return {
        "sentiment_polarity": float(score.polarity),
        "sentiment_subjectivity": float(score.subjectivity),
        "sentiment_label": label,
    }


def build_topic_matcher(nlp):
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    matcher.add("LEARNING_TOPIC", [nlp.make_doc(term) for term in DOMAIN_TERMS])
    return matcher


def extract_entities(text: str, nlp, matcher) -> list[dict]:
    doc = nlp(str(text))
    results = [{"text": ent.text, "label": ent.label_} for ent in doc.ents]
    for _, start, end in matcher(doc):
        span = doc[start:end]
        item = {"text": span.text, "label": "LEARNING_TOPIC"}
        if item not in results:
            results.append(item)
    return results


def analyze_message(message: str, nlp, matcher) -> dict:
    message = str(message).strip()
    sentiment = TextBlob(message).sentiment
    entities = extract_entities(message, nlp, matcher)
    words = set(re.findall(r"[a-z']+", message.lower()))

    has_human_signal = bool(words & HUMAN_SUPPORT_KEYWORDS) or sentiment.polarity < -0.25
    has_curriculum_signal = bool(words & CURRICULUM_KEYWORDS)

    if has_human_signal:
        route = "human_support"
    elif has_curriculum_signal:
        route = "curriculum_support"
    else:
        route = "general_support"

    if sentiment.polarity > 0.10:
        sentiment_label = "positive"
    elif sentiment.polarity < -0.10:
        sentiment_label = "negative"
    else:
        sentiment_label = "neutral"

    return {
        "message": message,
        "sentiment": {
            "label": sentiment_label,
            "polarity": round(float(sentiment.polarity), 4),
            "subjectivity": round(float(sentiment.subjectivity), 4),
        },
        "entities": entities,
        "route": route,
        "routing_note": (
            "Prototype keyword and sentiment rules; "
            "human review is required for important cases."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Run the Sprint 4 feedback NLP pipeline.")
    parser.add_argument("--data", type=Path, default=Path("../data/learners_cleaned.csv"))
    parser.add_argument("--output", type=Path, default=Path("../data/sprint4_nlp_outputs"))
    parser.add_argument("--feedback-column", default="forum_feedback_text")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Dataset not found: {args.data}")

    df = pd.read_csv(args.data)
    if args.feedback_column not in df.columns:
        raise ValueError(
            f"Feedback column '{args.feedback_column}' not found. "
            f"Available columns: {df.columns.tolist()}"
        )

    feedback = df[["learner_id", args.feedback_column]].copy()
    feedback[args.feedback_column] = feedback[args.feedback_column].fillna("").astype(str)
    feedback = feedback[feedback[args.feedback_column].str.strip().ne("")].copy()

    print("Loading spaCy English model...")
    nlp = spacy.load("en_core_web_sm")
    matcher = build_topic_matcher(nlp)

    sentiment_df = feedback[args.feedback_column].apply(sentiment_details).apply(pd.Series)
    feedback = pd.concat([feedback.reset_index(drop=True), sentiment_df.reset_index(drop=True)], axis=1)

    feedback["entities"] = feedback[args.feedback_column].apply(
        lambda value: json.dumps(extract_entities(value, nlp, matcher), ensure_ascii=False)
    )
    feedback["route"] = feedback[args.feedback_column].apply(
        lambda value: analyze_message(value, nlp, matcher)["route"]
    )

    sentences = [
        simple_preprocess(value, deacc=True)
        for value in feedback[args.feedback_column].tolist()
    ]
    sentences = [tokens for tokens in sentences if tokens]
    if not sentences:
        raise ValueError("No usable tokens found in the feedback corpus.")

    # Small-corpus demonstration only; not a reliable semantic model.
    word2vec_model = Word2Vec(
        sentences=sentences,
        vector_size=20,
        window=3,
        min_count=1,
        workers=1,
        sg=1,
        epochs=100,
        seed=42,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    feedback.to_csv(args.output / "feedback_nlp_analysis.csv", index=False)
    word2vec_model.save(str(args.output / "custom_feedback_word2vec.model"))

    sample = analyze_message(
        "I am confused about the machine learning assignment.", nlp, matcher
    )
    with open(args.output / "sample_api_response.json", "w", encoding="utf-8") as handle:
        json.dump(sample, handle, indent=2, ensure_ascii=False)

    print(f"Messages analyzed: {len(feedback)}")
    print("Sentiment counts:")
    print(feedback["sentiment_label"].value_counts().to_string())
    print(f"Word2Vec vocabulary size: {len(word2vec_model.wv)}")
    print("Saved outputs to:", args.output.resolve())
    print("Reminder: keyword routing and sentiment are exploratory; review important cases.")


if __name__ == "__main__":
    main()

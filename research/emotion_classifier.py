"""
Surfin ML — Emotion Classifier
Uses a pre-trained transformer model (j-hartmann/emotion-english-distilroberta-base)
to classify emotions from journal text into 7 categories:
anger, disgust, fear, joy, neutral, sadness, surprise
"""

import os
os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from transformers import pipeline
import numpy as np


# Emotion categories and their valence (positive=1, negative=-1, neutral=0)
EMOTION_VALENCE = {
    "joy": 1.0,
    "surprise": 0.3,
    "neutral": 0.0,
    "fear": -0.8,
    "disgust": -0.9,
    "sadness": -0.9,
    "anger": -1.0,
}

# Map emotions to broader categories for drift tracking
NEGATIVE_EMOTIONS = {"fear", "disgust", "sadness", "anger"}
POSITIVE_EMOTIONS = {"joy", "surprise"}


class EmotionClassifier:
    """
    Wrapper around a HuggingFace emotion classification pipeline.
    Model: j-hartmann/emotion-english-distilroberta-base
    Predicts 7 emotions from free text.
    """

    def __init__(self, model_name: str = "j-hartmann/emotion-english-distilroberta-base"):
        print(f"[EmotionClassifier] Loading model: {model_name}")
        self.classifier = pipeline(
            "text-classification",
            model=model_name,
            top_k=None,          # Return scores for ALL emotion labels
            truncation=True,
            max_length=512,
        )
        print("[EmotionClassifier] Model loaded successfully.\n")

    def classify(self, text: str) -> dict:
        """
        Classify a journal entry.

        Returns:
            {
                "top_emotion": str,
                "top_score": float,
                "all_scores": {emotion: score, ...},
                "valence": float,         # weighted emotional valence (-1 to +1)
                "negative_ratio": float,  # proportion of negative emotion scores
            }
        """
        if not text or not text.strip():
            return self._empty_result()

        raw = self.classifier(text)[0]  # list of {label, score} dicts

        all_scores = {item["label"]: round(item["score"], 4) for item in raw}
        top = max(raw, key=lambda x: x["score"])

        # Compute weighted valence
        valence = sum(
            EMOTION_VALENCE.get(label, 0.0) * score
            for label, score in all_scores.items()
        )

        # Negative emotion ratio
        negative_ratio = sum(
            score for label, score in all_scores.items()
            if label in NEGATIVE_EMOTIONS
        )

        return {
            "top_emotion": top["label"],
            "top_score": round(top["score"], 4),
            "all_scores": all_scores,
            "valence": round(valence, 4),
            "negative_ratio": round(negative_ratio, 4),
        }

    def classify_batch(self, texts: list[str]) -> list[dict]:
        """Classify a list of journal entries."""
        return [self.classify(t) for t in texts]

    @staticmethod
    def _empty_result() -> dict:
        return {
            "top_emotion": "neutral",
            "top_score": 1.0,
            "all_scores": {e: 0.0 for e in EMOTION_VALENCE},
            "valence": 0.0,
            "negative_ratio": 0.0,
        }

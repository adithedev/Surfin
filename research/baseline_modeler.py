"""
Surfin ML — Personal Baseline Modeler
Builds and maintains a rolling personal emotional baseline per user.
Uses exponentially-weighted moving averages (EWMA) for adaptive baselines.
"""

import numpy as np
import pandas as pd
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EmotionalBaseline:
    """Represents a user's personal emotional baseline at a given point in time."""
    user_id: str
    n_entries: int = 0

    # Rolling mean and std of valence
    valence_mean: float = 0.0
    valence_std: float = 0.3      # prior std before data

    # Rolling mean and std of negative emotion ratio
    neg_ratio_mean: float = 0.3
    neg_ratio_std: float = 0.15

    # Per-emotion rolling averages
    emotion_means: dict = field(default_factory=lambda: {
        "joy": 0.2, "surprise": 0.1, "neutral": 0.2,
        "fear": 0.1, "disgust": 0.1, "sadness": 0.15, "anger": 0.15,
    })

    # History for window-based calculations
    valence_history: list = field(default_factory=list)
    neg_ratio_history: list = field(default_factory=list)

    # Whether baseline is considered "stable" (enough data)
    is_stable: bool = False
    STABILITY_THRESHOLD: int = 7   # need at least 7 entries


class BaselineModeler:
    """
    Builds and updates a personal emotional baseline for each user.

    Key design:
    - Uses EWMA (exponentially weighted moving average) for smooth adaptation
    - Tracks both mean and standard deviation for threshold computation
    - Baseline becomes "stable" after STABILITY_THRESHOLD entries
    - Window size configurable (default: last 14 entries for std estimation)
    """

    def __init__(self, ewma_span: int = 7, window_size: int = 14):
        """
        Args:
            ewma_span: Span for exponential moving average (higher = slower adaptation)
            window_size: Window for rolling std computation
        """
        self.ewma_span = ewma_span
        self.window_size = window_size
        self.alpha = 2.0 / (ewma_span + 1)   # EWMA smoothing factor
        self._baselines: dict[str, EmotionalBaseline] = {}

    def get_or_create(self, user_id: str) -> EmotionalBaseline:
        if user_id not in self._baselines:
            self._baselines[user_id] = EmotionalBaseline(user_id=user_id)
        return self._baselines[user_id]

    def update(self, user_id: str, emotion_result: dict) -> EmotionalBaseline:
        """
        Update baseline with a new emotion classification result.

        Args:
            user_id: Unique user identifier
            emotion_result: Output dict from EmotionClassifier.classify()

        Returns:
            Updated EmotionalBaseline
        """
        baseline = self.get_or_create(user_id)
        valence = emotion_result["valence"]
        neg_ratio = emotion_result["negative_ratio"]
        all_scores = emotion_result["all_scores"]

        baseline.n_entries += 1

        # Update valence history
        baseline.valence_history.append(valence)
        baseline.neg_ratio_history.append(neg_ratio)

        # Keep only last window_size entries for std
        if len(baseline.valence_history) > self.window_size * 2:
            baseline.valence_history = baseline.valence_history[-self.window_size * 2:]
            baseline.neg_ratio_history = baseline.neg_ratio_history[-self.window_size * 2:]

        # EWMA update for means
        if baseline.n_entries == 1:
            baseline.valence_mean = valence
            baseline.neg_ratio_mean = neg_ratio
        else:
            baseline.valence_mean = (
                self.alpha * valence + (1 - self.alpha) * baseline.valence_mean
            )
            baseline.neg_ratio_mean = (
                self.alpha * neg_ratio + (1 - self.alpha) * baseline.neg_ratio_mean
            )

        # Rolling std (use last window_size entries once we have enough)
        window_v = baseline.valence_history[-self.window_size:]
        window_n = baseline.neg_ratio_history[-self.window_size:]

        if len(window_v) >= 3:
            baseline.valence_std = max(np.std(window_v), 0.05)   # floor to avoid zero
            baseline.neg_ratio_std = max(np.std(window_n), 0.03)

        # EWMA for per-emotion scores
        for emotion, score in all_scores.items():
            if emotion in baseline.emotion_means:
                baseline.emotion_means[emotion] = (
                    self.alpha * score + (1 - self.alpha) * baseline.emotion_means[emotion]
                )

        # Mark baseline as stable
        baseline.is_stable = baseline.n_entries >= baseline.STABILITY_THRESHOLD

        return baseline

    def get_baseline_summary(self, user_id: str) -> dict:
        """Return a human-readable summary of the user's baseline."""
        b = self.get_or_create(user_id)
        return {
            "user_id": user_id,
            "entries_logged": b.n_entries,
            "baseline_stable": b.is_stable,
            "avg_valence": round(b.valence_mean, 3),
            "valence_std": round(b.valence_std, 3),
            "avg_negative_ratio": round(b.neg_ratio_mean, 3),
            "dominant_emotion": max(b.emotion_means, key=b.emotion_means.get),
            "emotion_means": {k: round(v, 3) for k, v in b.emotion_means.items()},
        }

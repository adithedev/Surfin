"""
Surfin ML — Emotional Drift Detection Engine
Detects gradual emotional deterioration using multi-signal deviation analysis.

Drift is flagged when MULTIPLE signals deviate from the personal baseline —
not just a single bad entry. This prevents false positives from one-off events.
"""

import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from models.baseline_modeler import EmotionalBaseline


class DriftLevel(Enum):
    NORMAL = "NORMAL"
    MILD_DRIFT = "MILD_DRIFT"
    MODERATE_DRIFT = "MODERATE_DRIFT"
    SEVERE_DRIFT = "SEVERE_DRIFT"


DRIFT_COLORS = {
    DriftLevel.NORMAL: "green",
    DriftLevel.MILD_DRIFT: "yellow",
    DriftLevel.MODERATE_DRIFT: "orange",
    DriftLevel.SEVERE_DRIFT: "red",
}


@dataclass
class DriftResult:
    """Result of a drift detection check."""
    drift_level: DriftLevel
    drift_score: float                    # 0.0 to 1.0 composite score
    signals_triggered: list[str]          # which signals fired
    signal_details: dict                  # per-signal deviation info
    message: str                          # human-readable summary
    recommend_action: str


class DriftDetector:
    """
    Multi-signal emotional drift detector.

    Signals monitored (from the Surfin design doc):
      1. Valence deviation       — current valence vs baseline mean
      2. Negative ratio spike    — current neg_ratio vs baseline
      3. Moving average shift    — 3-entry MA vs baseline
      4. Emotion distribution    — dominant emotion shift from baseline
      5. Consecutive low entries — streak of negative entries

    Drift is scored compositely and thresholded into 4 levels.
    """

    # Multipliers on baseline std to define "mild" and "severe" thresholds
    MILD_SIGMA = 1.0       # 1 std dev from baseline
    MODERATE_SIGMA = 1.5
    SEVERE_SIGMA = 2.5

    def __init__(self, recent_window: int = 3):
        """
        Args:
            recent_window: Number of recent entries used for moving-average signal
        """
        self.recent_window = recent_window
        # Per-user history of recent emotion results (for MA signal)
        self._recent_entries: dict[str, list] = {}

    def update_recent(self, user_id: str, emotion_result: dict):
        """Add a new entry to the recent window for a user."""
        if user_id not in self._recent_entries:
            self._recent_entries[user_id] = []
        self._recent_entries[user_id].append(emotion_result)
        # Keep only recent_window entries
        self._recent_entries[user_id] = self._recent_entries[user_id][-self.recent_window:]

    def detect(
        self,
        user_id: str,
        current_result: dict,
        baseline: EmotionalBaseline,
    ) -> DriftResult:
        """
        Run drift detection for a new journal entry.

        Args:
            user_id: User identifier
            current_result: Latest emotion classification result
            baseline: User's current personal baseline

        Returns:
            DriftResult with level, score, and explanation
        """
        self.update_recent(user_id, current_result)
        recent = self._recent_entries.get(user_id, [])

        signals_triggered = []
        signal_details = {}
        signal_scores = []

        # ── Signal 1: Valence Deviation ──────────────────────────────────────
        val_dev = baseline.valence_mean - current_result["valence"]   # positive = getting worse
        val_sigma = val_dev / (baseline.valence_std + 1e-6)
        signal_details["valence_deviation"] = {
            "current": round(current_result["valence"], 3),
            "baseline_mean": round(baseline.valence_mean, 3),
            "deviation_sigma": round(val_sigma, 2),
        }
        if val_sigma > self.SEVERE_SIGMA:
            signals_triggered.append("valence_deviation:severe")
            signal_scores.append(1.0)
        elif val_sigma > self.MODERATE_SIGMA:
            signals_triggered.append("valence_deviation:moderate")
            signal_scores.append(0.65)
        elif val_sigma > self.MILD_SIGMA:
            signals_triggered.append("valence_deviation:mild")
            signal_scores.append(0.35)
        else:
            signal_scores.append(0.0)

        # ── Signal 2: Negative Emotion Ratio Spike ────────────────────────────
        neg_dev = current_result["negative_ratio"] - baseline.neg_ratio_mean
        neg_sigma = neg_dev / (baseline.neg_ratio_std + 1e-6)
        signal_details["negative_ratio"] = {
            "current": round(current_result["negative_ratio"], 3),
            "baseline_mean": round(baseline.neg_ratio_mean, 3),
            "deviation_sigma": round(neg_sigma, 2),
        }
        if neg_sigma > self.SEVERE_SIGMA:
            signals_triggered.append("negative_ratio:severe")
            signal_scores.append(1.0)
        elif neg_sigma > self.MODERATE_SIGMA:
            signals_triggered.append("negative_ratio:moderate")
            signal_scores.append(0.65)
        elif neg_sigma > self.MILD_SIGMA:
            signals_triggered.append("negative_ratio:mild")
            signal_scores.append(0.35)
        else:
            signal_scores.append(0.0)

        # ── Signal 3: Moving Average Shift ────────────────────────────────────
        if len(recent) >= 2:
            recent_valences = [r["valence"] for r in recent]
            ma_valence = np.mean(recent_valences)
            ma_dev = baseline.valence_mean - ma_valence
            ma_sigma = ma_dev / (baseline.valence_std + 1e-6)
            signal_details["moving_avg_shift"] = {
                "ma_valence": round(ma_valence, 3),
                "baseline_mean": round(baseline.valence_mean, 3),
                "deviation_sigma": round(ma_sigma, 2),
                "window": len(recent),
            }
            if ma_sigma > self.MODERATE_SIGMA:
                signals_triggered.append("moving_avg_shift:sustained")
                signal_scores.append(0.8)
            elif ma_sigma > self.MILD_SIGMA:
                signals_triggered.append("moving_avg_shift:mild")
                signal_scores.append(0.4)
            else:
                signal_scores.append(0.0)
        else:
            signal_details["moving_avg_shift"] = {"note": "insufficient history"}
            signal_scores.append(0.0)

        # ── Signal 4: Emotion Distribution Shift ─────────────────────────────
        current_top = current_result["top_emotion"]
        baseline_dominant = max(baseline.emotion_means, key=baseline.emotion_means.get)
        from models.emotion_classifier import NEGATIVE_EMOTIONS, POSITIVE_EMOTIONS

        signal_details["emotion_distribution"] = {
            "current_top": current_top,
            "baseline_dominant": baseline_dominant,
        }
        if current_top in NEGATIVE_EMOTIONS and baseline_dominant in POSITIVE_EMOTIONS:
            # Shift from positive to negative dominant
            shift_score = current_result["top_score"]  # magnitude of shift
            if shift_score > 0.6:
                signals_triggered.append("emotion_distribution:major_shift")
                signal_scores.append(0.75)
            else:
                signals_triggered.append("emotion_distribution:minor_shift")
                signal_scores.append(0.35)
        else:
            signal_scores.append(0.0)

        # ── Signal 5: Consecutive Negative Streak ────────────────────────────
        if len(recent) >= 2:
            streak = sum(
                1 for r in recent
                if r["top_emotion"] in NEGATIVE_EMOTIONS
            )
            signal_details["consecutive_negative"] = {
                "streak": streak,
                "window": len(recent),
            }
            if streak == len(recent) and streak >= 3:
                signals_triggered.append("consecutive_negative:streak_3+")
                signal_scores.append(0.9)
            elif streak >= 2:
                signals_triggered.append("consecutive_negative:streak_2")
                signal_scores.append(0.5)
            else:
                signal_scores.append(0.0)
        else:
            signal_details["consecutive_negative"] = {"note": "insufficient history"}
            signal_scores.append(0.0)

        # ── Composite Drift Score ─────────────────────────────────────────────
        # Weighted average: valence and MA are weighted higher
        weights = [0.30, 0.20, 0.25, 0.10, 0.15]
        drift_score = float(np.dot(signal_scores, weights))
        drift_score = min(drift_score, 1.0)

        # Only use full scoring if baseline is stable; dampen early on
        if not baseline.is_stable:
            drift_score *= 0.6   # reduce sensitivity before baseline stabilizes

        # ── Determine Drift Level ─────────────────────────────────────────────
        if drift_score >= 0.60:
            level = DriftLevel.SEVERE_DRIFT
            message = "⚠️  Significant emotional drift detected. Your mood has been notably lower than your personal baseline."
            action = "Consider talking to someone you trust or a mental health professional. Remember: asking for help is strength."
        elif drift_score >= 0.38:
            level = DriftLevel.MODERATE_DRIFT
            message = "🔶 Moderate emotional drift noticed. You've been feeling more negatively than usual lately."
            action = "Try a grounding activity: a walk, journaling freely, or connecting with a friend."
        elif drift_score >= 0.18:
            level = DriftLevel.MILD_DRIFT
            message = "🟡 Mild drift detected. Small shifts from your emotional baseline observed."
            action = "A good time for a check-in: how is your sleep, workload, and social energy?"
        else:
            level = DriftLevel.NORMAL
            message = "✅ Emotional state within your personal normal range."
            action = "Keep up your self-reflection practice!"

        return DriftResult(
            drift_level=level,
            drift_score=round(drift_score, 4),
            signals_triggered=signals_triggered,
            signal_details=signal_details,
            message=message,
            recommend_action=action,
        )

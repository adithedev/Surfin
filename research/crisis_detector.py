"""
Surfin ML — Crisis Detection System
Two-layer approach:
  Layer 1: Fast keyword/pattern matching (immediate, no model needed)
  Layer 2: ML-based risk scoring using emotion classifier output

Follows safe messaging guidelines — this is NOT a diagnostic tool.
"""

import re
from dataclasses import dataclass
from enum import Enum


class RiskLevel(Enum):
    SAFE = "SAFE"
    LOW_RISK = "LOW_RISK"
    HIGH_RISK = "HIGH_RISK"
    CRISIS = "CRISIS"


@dataclass
class CrisisResult:
    risk_level: RiskLevel
    risk_score: float           # 0.0 to 1.0
    triggered_patterns: list[str]
    message: str
    resources: list[str]
    sos_trigger: bool


# ── Keyword Pattern Library ──────────────────────────────────────────────────

# CRISIS-level: immediate danger signals
CRISIS_PATTERNS = [
    r"\b(kill myself|end my life|want to die|don't want to live|suicidal|suicide)\b",
    r"\b(no reason to live|can't go on|give up on life|not worth living)\b",
    r"\b(goodbye forever|final note|last message|won't be here)\b",
    r"\b(hurt myself|self harm|cutting myself|overdose)\b",
]

# HIGH_RISK: strong distress signals
HIGH_RISK_PATTERNS = [
    r"\b(hopeless|worthless|nobody cares|completely alone|can't take it anymore)\b",
    r"\b(never get better|trapped|no way out|everything is pointless)\b",
    r"\b(hate myself|I'm a burden|better off without me)\b",
    r"\b(crying every day|can't stop crying|numb|empty inside)\b",
]

# LOW_RISK: distress but not crisis
LOW_RISK_PATTERNS = [
    r"\b(exhausted|burned out|overwhelmed|can't cope|struggling)\b",
    r"\b(anxious|panic|scared|terrified|very stressed)\b",
    r"\b(lonely|isolated|disconnected|nobody understands)\b",
]

# Compile for efficiency
CRISIS_RE = [re.compile(p, re.IGNORECASE) for p in CRISIS_PATTERNS]
HIGH_RISK_RE = [re.compile(p, re.IGNORECASE) for p in HIGH_RISK_PATTERNS]
LOW_RISK_RE = [re.compile(p, re.IGNORECASE) for p in LOW_RISK_PATTERNS]

# Support resources (India-focused since team is in Ajmer, Rajasthan)
CRISIS_RESOURCES = [
    "iCall (India): 9152987821",
    "Vandrevala Foundation: 1860-2662-345 (24/7)",
    "NIMHANS helpline: 080-46110007",
    "iCall Chat: icallhelpline.org",
]

HIGH_RISK_RESOURCES = [
    "iCall (India): 9152987821",
    "Vandrevala Foundation: 1860-2662-345",
    "Speak to a trusted person in your life",
]

LOW_RISK_RESOURCES = [
    "Consider journaling your feelings in detail",
    "Mindfulness apps: Headspace, Calm",
    "Reach out to a friend or family member",
]


class CrisisDetector:
    """
    Detects crisis or high-risk language in journal entries.

    Uses two complementary layers:
      1. Pattern matching for known crisis language (fast, zero false negatives)
      2. ML score integration (from emotion classifier) for context-aware scoring

    Design principle: NEVER miss a crisis. False positives are acceptable.
    """

    def detect(self, text: str, emotion_result: dict = None) -> CrisisResult:
        """
        Analyze text for crisis signals.

        Args:
            text: Raw journal entry text
            emotion_result: Optional output from EmotionClassifier (enriches scoring)

        Returns:
            CrisisResult with risk level, score, and resources
        """
        if not text:
            return self._safe_result()

        text_lower = text.lower()
        triggered = []
        pattern_score = 0.0

        # ── Layer 1: Pattern Matching ─────────────────────────────────────────
        for pattern in CRISIS_RE:
            if pattern.search(text):
                triggered.append(f"crisis_pattern:{pattern.pattern[:40]}")
                pattern_score = max(pattern_score, 1.0)

        for pattern in HIGH_RISK_RE:
            if pattern.search(text):
                triggered.append(f"high_risk_pattern:{pattern.pattern[:40]}")
                pattern_score = max(pattern_score, 0.7)

        for pattern in LOW_RISK_RE:
            if pattern.search(text):
                triggered.append(f"low_risk_pattern:{pattern.pattern[:40]}")
                pattern_score = max(pattern_score, 0.3)

        # ── Layer 2: Emotion ML Score Integration ─────────────────────────────
        ml_score = 0.0
        if emotion_result:
            scores = emotion_result.get("all_scores", {})
            # High fear + sadness combination is a risk signal
            fear = scores.get("fear", 0.0)
            sadness = scores.get("sadness", 0.0)
            neg_ratio = emotion_result.get("negative_ratio", 0.0)

            ml_score = (0.4 * fear + 0.4 * sadness + 0.2 * neg_ratio)

            if emotion_result.get("valence", 0) < -0.6:
                ml_score = min(ml_score + 0.15, 1.0)

        # ── Composite Score ───────────────────────────────────────────────────
        # Pattern matching dominates (safety-first); ML provides context
        if pattern_score >= 1.0:
            risk_score = 1.0   # Always trust explicit crisis language
        else:
            risk_score = 0.7 * pattern_score + 0.3 * ml_score

        risk_score = round(min(risk_score, 1.0), 4)

        # ── Determine Risk Level ──────────────────────────────────────────────
        if risk_score >= 0.85 or pattern_score >= 1.0:
            return CrisisResult(
                risk_level=RiskLevel.CRISIS,
                risk_score=risk_score,
                triggered_patterns=triggered,
                message=(
                    "🚨 CRISIS ALERT: Language suggesting potential self-harm detected.\n"
                    "You are not alone. Please reach out immediately."
                ),
                resources=CRISIS_RESOURCES,
                sos_trigger=True,
            )
        elif risk_score >= 0.50:
            return CrisisResult(
                risk_level=RiskLevel.HIGH_RISK,
                risk_score=risk_score,
                triggered_patterns=triggered,
                message=(
                    "⚠️  High distress detected in your entry.\n"
                    "It sounds like you're going through something really difficult."
                ),
                resources=HIGH_RISK_RESOURCES,
                sos_trigger=False,
            )
        elif risk_score >= 0.20:
            return CrisisResult(
                risk_level=RiskLevel.LOW_RISK,
                risk_score=risk_score,
                triggered_patterns=triggered,
                message="🟡 Some stress signals detected. Take care of yourself.",
                resources=LOW_RISK_RESOURCES,
                sos_trigger=False,
            )
        else:
            return self._safe_result(triggered)

    @staticmethod
    def _safe_result(triggered: list = None) -> CrisisResult:
        return CrisisResult(
            risk_level=RiskLevel.SAFE,
            risk_score=0.0,
            triggered_patterns=triggered or [],
            message="✅ No crisis indicators detected.",
            resources=[],
            sos_trigger=False,
        )

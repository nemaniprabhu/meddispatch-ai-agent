"""
NLP Symptom Triage & Priority Classifier.
Analyzes free-text emergency descriptions using weighted medical token scoring
(a transparent probabilistic/linear classifier) to determine severity, specialty,
and required ambulance capability (ALS vs BLS).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import re


@dataclass
class TriageResult:
    severity_label: str       # CRITICAL, HIGH, MODERATE
    severity_score: float     # 0.0 to 10.0
    required_specialty: str   # cardiac, trauma, neuro, burn, respiratory, general
    required_unit: str        # ALS or BLS
    matched_signals: List[str]


# Weighted clinical keywords: term -> (severity_weight, specialty_hint)
CLINICAL_KNOWLEDGE_BASE: Dict[str, Tuple[float, str]] = {
    "cardiac": (4.5, "cardiac"),
    "arrest": (5.0, "cardiac"),
    "chest pain": (4.2, "cardiac"),
    "heart": (3.8, "cardiac"),
    "unconscious": (4.5, "trauma"),
    "unresponsive": (4.6, "neuro"),
    "stroke": (4.5, "neuro"),
    "slurred": (3.5, "neuro"),
    "droop": (3.5, "neuro"),
    "seizure": (3.8, "neuro"),
    "bleeding": (3.4, "trauma"),
    "hemorrhage": (4.5, "trauma"),
    "collision": (3.6, "trauma"),
    "accident": (3.0, "trauma"),
    "fracture": (2.2, "trauma"),
    "burn": (3.2, "burn"),
    "smoke": (3.0, "burn"),
    "fire": (2.8, "burn"),
    "breathing": (3.6, "respiratory"),
    "shortness of breath": (4.0, "respiratory"),
    "asthma": (3.2, "respiratory"),
    "choking": (4.4, "respiratory"),
    "wheezing": (2.6, "respiratory"),
    "severe": (1.8, "general"),
    "acute": (1.5, "general"),
    "critical": (2.2, "general"),
    "minor": (-1.5, "general"),
    "sprain": (1.0, "general"),
    "laceration": (1.4, "general"),
    "fall": (1.5, "general"),
    "dizzy": (1.6, "neuro"),
}


def classify_incident(description: str) -> TriageResult:
    """Classifies emergency text into severity, medical specialty, and unit tier."""
    text = re.sub(r"\s+", " ", description.lower().strip())
    score = 2.0  # baseline emergency score
    specialty_votes: Dict[str, float] = {
        "cardiac": 0.0,
        "trauma": 0.0,
        "neuro": 0.0,
        "burn": 0.0,
        "respiratory": 0.0,
        "general": 0.5,
    }
    matched: List[str] = []

    for phrase, (weight, spec) in CLINICAL_KNOWLEDGE_BASE.items():
        if phrase in text:
            score += weight
            if spec != "general":
                specialty_votes[spec] += max(0.5, weight)
            matched.append(f"{phrase} ({weight:+.1f})")

    clamped_score = round(max(1.0, min(10.0, score)), 2)
    best_specialty = max(specialty_votes.items(), key=lambda item: item[1])[0]

    if clamped_score >= 7.0:
        severity_label = "CRITICAL"
        required_unit = "ALS"
    elif clamped_score >= 4.5:
        severity_label = "HIGH"
        required_unit = "ALS" if best_specialty in {"cardiac", "neuro"} else "BLS"
    else:
        severity_label = "MODERATE"
        required_unit = "BLS"

    return TriageResult(
        severity_label=severity_label,
        severity_score=clamped_score,
        required_specialty=best_specialty,
        required_unit=required_unit,
        matched_signals=matched,
    )

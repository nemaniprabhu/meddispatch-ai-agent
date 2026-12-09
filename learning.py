"""
Adaptive Memory & Online Learning Module for MedDispatch AI Agent.
Maintains episodic history of dispatches and updates road corridor congestion
beliefs using Exponential Moving Average (EMA) when observed delays differ
from predicted route costs.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class DispatchEpisode:
    tick: int
    incident_id: str
    severity_label: str
    ambulance_id: str
    hospital_id: str
    predicted_cost: float
    actual_ticks: int
    utility_score: float


class AdaptiveMemory:
    """Episodic + parametric memory enabling the agent to learn from experience."""

    def __init__(self, learning_rate: float = 0.25) -> None:
        self.alpha = learning_rate
        # Learned multiplicative penalty per undirected road pair (u, v)
        self.corridor_penalties: Dict[Tuple[str, str], float] = {}
        self.episodes: List[DispatchEpisode] = []

    def record_route_feedback(self, path: List[str], predicted_cost: float, actual_cost: float) -> List[str]:
        """Updates corridor beliefs based on ratio of actual vs predicted traversal cost."""
        if len(path) < 2 or predicted_cost <= 0:
            return []

        ratio = max(0.75, min(2.0, actual_cost / predicted_cost))
        updated_edges: List[str] = []
        for i in range(len(path) - 1):
            pair = tuple(sorted((path[i], path[i + 1])))
            prev = self.corridor_penalties.get(pair, 1.0)
            new_val = round((1.0 - self.alpha) * prev + self.alpha * ratio, 3)
            self.corridor_penalties[pair] = new_val
            if abs(new_val - prev) >= 0.02:
                updated_edges.append(f"{pair[0]}<->{pair[1]}:{new_val:.2f}x")
        return updated_edges

    def log_episode(self, episode: DispatchEpisode) -> None:
        self.episodes.append(episode)

    def stats(self) -> dict:
        total = len(self.episodes)
        avg_utility = round(sum(e.utility_score for e in self.episodes) / total, 2) if total else 0.0
        avg_ticks = round(sum(e.actual_ticks for e in self.episodes) / total, 2) if total else 0.0
        return {
            "episodes_completed": total,
            "avg_utility": avg_utility,
            "avg_response_ticks": avg_ticks,
            "learned_corridors": {
                f"{k[0]}-{k[1]}": v for k, v in self.corridor_penalties.items() if abs(v - 1.0) >= 0.02
            },
        }

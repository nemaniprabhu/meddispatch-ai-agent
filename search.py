"""
Informed Heuristic Search (A* Algorithm) for optimal emergency route planning.
Uses Euclidean geometric distance as an admissible heuristic over the city graph,
combined with learned congestion multipliers from past agent episodes.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import heapq
import math

from .environment import CityEnvironment


def heuristic_distance(env: CityEnvironment, node_a: str, node_b: str) -> float:
    """Admissible straight-line heuristic scaled to the graph's distance units."""
    na = env.nodes[node_a]
    nb = env.nodes[node_b]
    # Minimum traffic factor in city is 0.8, so 0.8 * euclidean_km never overestimates
    return 0.8 * (math.hypot(na.x - nb.x, na.y - nb.y) / 40.0)


def astar_route(
    env: CityEnvironment,
    start: str,
    goal: str,
    learned_penalties: Optional[Dict[Tuple[str, str], float]] = None,
) -> Tuple[List[str], float, int]:
    """
    Computes the lowest-cost path from `start` to `goal` using A* search.

    Returns:
        (path_nodes, total_estimated_cost, nodes_expanded)
        If unreachable, returns ([], float('inf'), nodes_expanded).
    """
    if start == goal:
        return [start], 0.0, 1

    penalties = learned_penalties or {}
    open_heap: List[Tuple[float, float, str]] = []
    heapq.heappush(open_heap, (heuristic_distance(env, start, goal), 0.0, start))

    came_from: Dict[str, str] = {}
    g_score: Dict[str, float] = {start: 0.0}
    closed = set()
    nodes_expanded = 0

    while open_heap:
        _, current_g, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)
        nodes_expanded += 1

        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path, round(current_g, 2), nodes_expanded

        for edge in env.adjacency.get(current, []):
            if edge.blocked:
                continue
            neighbor = edge.target
            if neighbor in closed:
                continue

            pair = tuple(sorted((current, neighbor)))
            learned_mult = penalties.get(pair, 1.0)
            step_cost = edge.effective_cost * learned_mult
            tentative_g = current_g + step_cost

            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic_distance(env, neighbor, goal)
                heapq.heappush(open_heap, (f_score, tentative_g, neighbor))

    return [], float("inf"), nodes_expanded

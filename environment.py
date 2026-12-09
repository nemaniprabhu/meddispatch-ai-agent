"""
Environment simulation for the MedDispatch AI Agent.
Models a dynamic city road network, hospitals, ambulances, and emergency incidents.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import random


@dataclass
class Node:
    node_id: str
    name: str
    x: float
    y: float
    zone: str = "urban"


@dataclass
class Edge:
    source: str
    target: str
    base_distance_km: float
    traffic_factor: float = 1.0  # 1.0 = free flow, >1.0 = congested
    blocked: bool = False

    @property
    def effective_cost(self) -> float:
        if self.blocked:
            return float("inf")
        return self.base_distance_km * self.traffic_factor


@dataclass
class Hospital:
    hospital_id: str
    name: str
    node_id: str
    specialties: List[str]
    total_beds: int
    available_beds: int

    def load_ratio(self) -> float:
        if self.total_beds <= 0:
            return 1.0
        return 1.0 - (self.available_beds / self.total_beds)


@dataclass
class Ambulance:
    ambulance_id: str
    callsign: str
    unit_type: str  # "ALS" (Advanced Life Support) or "BLS" (Basic Life Support)
    current_node: str
    home_node: str
    status: str = "IDLE"  # IDLE, EN_ROUTE_TO_PATIENT, TRANSPORTING, RETURNING
    assigned_incident_id: Optional[str] = None
    target_hospital_id: Optional[str] = None
    route: List[str] = field(default_factory=list)
    route_index: int = 0
    ticks_elapsed: int = 0


@dataclass
class EmergencyIncident:
    incident_id: str
    description: str
    node_id: str
    created_tick: int
    severity_label: str = "UNKNOWN"
    severity_score: float = 0.0
    required_specialty: str = "general"
    required_unit: str = "BLS"
    status: str = "PENDING"  # PENDING, DISPATCHED, PICKED_UP, RESOLVED
    assigned_ambulance_id: Optional[str] = None
    assigned_hospital_id: Optional[str] = None
    dispatched_tick: Optional[int] = None
    resolved_tick: Optional[int] = None


class CityEnvironment:
    """Simulated dynamic city environment observed and acted upon by the AI Agent."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.tick: int = 0
        self.nodes: Dict[str, Node] = {}
        self.adjacency: Dict[str, List[Edge]] = {}
        self.hospitals: Dict[str, Hospital] = {}
        self.ambulances: Dict[str, Ambulance] = {}
        self.incidents: Dict[str, EmergencyIncident] = {}
        self.incident_counter: int = 0
        self._build_default_city()

    def _add_node(self, node_id: str, name: str, x: float, y: float, zone: str = "urban") -> None:
        self.nodes[node_id] = Node(node_id=node_id, name=name, x=x, y=y, zone=zone)
        self.adjacency.setdefault(node_id, [])

    def _add_road(self, u: str, v: str, traffic_factor: float = 1.0) -> None:
        nu, nv = self.nodes[u], self.nodes[v]
        dist = round(math.hypot(nu.x - nv.x, nu.y - nv.y) / 40.0, 2)
        self.adjacency[u].append(Edge(source=u, target=v, base_distance_km=dist, traffic_factor=traffic_factor))
        self.adjacency[v].append(Edge(source=v, target=u, base_distance_km=dist, traffic_factor=traffic_factor))

    def _build_default_city(self) -> None:
        # 12 interconnected city intersections / landmarks on a 800x520 SVG coordinate grid
        locations = [
            ("N1", "Northgate Hub", 120, 80, "residential"),
            ("N2", "Tech Park", 340, 70, "commercial"),
            ("N3", "University Campus", 580, 90, "campus"),
            ("N4", "Eastview Plaza", 720, 170, "commercial"),
            ("N5", "Westend Market", 90, 240, "commercial"),
            ("N6", "Central Junction", 310, 230, "downtown"),
            ("N7", "Civic Center", 500, 240, "downtown"),
            ("N8", "Riverfront", 690, 340, "industrial"),
            ("N9", "South Station", 140, 410, "transit"),
            ("N10", "Metro Square", 350, 400, "downtown"),
            ("N11", "Harbor Bridge", 540, 430, "industrial"),
            ("N12", "Airport Expressway", 720, 460, "transit"),
        ]
        for nid, name, x, y, zone in locations:
            self._add_node(nid, name, x, y, zone)

        roads = [
            ("N1", "N2", 1.0), ("N2", "N3", 1.1), ("N3", "N4", 1.0),
            ("N1", "N5", 1.0), ("N1", "N6", 1.2), ("N2", "N6", 1.3),
            ("N2", "N7", 1.1), ("N3", "N7", 1.0), ("N4", "N7", 1.2),
            ("N4", "N8", 1.1), ("N5", "N6", 1.3), ("N6", "N7", 1.5),
            ("N7", "N8", 1.2), ("N5", "N9", 1.0), ("N6", "N10", 1.4),
            ("N7", "N11", 1.1), ("N8", "N12", 1.0), ("N9", "N10", 1.1),
            ("N10", "N11", 1.2), ("N11", "N12", 1.0), ("N6", "N9", 1.2),
        ]
        for u, v, tf in roads:
            self._add_road(u, v, tf)

        # 3 Hospitals with distinct specialties and capacities
        self.hospitals = {
            "H1": Hospital("H1", "City General Trauma Center", "N3", ["trauma", "cardiac", "general"], 20, 9),
            "H2": Hospital("H2", "St. Jude Cardiac & Stroke", "N9", ["cardiac", "neuro", "general"], 16, 7),
            "H3": Hospital("H3", "Metro Community Clinic", "N8", ["general", "burn", "respiratory"], 14, 10),
        }

        # 4 Ambulances stationed across the city
        self.ambulances = {
            "A1": Ambulance("A1", "Medic-Alpha (ALS)", "ALS", "N1", "N1"),
            "A2": Ambulance("A2", "Medic-Bravo (ALS)", "ALS", "N6", "N6"),
            "A3": Ambulance("A3", "Rescue-Charlie (BLS)", "BLS", "N10", "N10"),
            "A4": Ambulance("A4", "Rescue-Delta (BLS)", "BLS", "N4", "N4"),
        }

    def get_edge(self, u: str, v: str) -> Optional[Edge]:
        for edge in self.adjacency.get(u, []):
            if edge.target == v:
                return edge
        return None

    def set_road_blocked(self, u: str, v: str, blocked: bool) -> bool:
        e1 = self.get_edge(u, v)
        e2 = self.get_edge(v, u)
        if not e1 or not e2:
            return False
        e1.blocked = blocked
        e2.blocked = blocked
        return True

    def set_traffic_factor(self, u: str, v: str, factor: float) -> bool:
        e1 = self.get_edge(u, v)
        e2 = self.get_edge(v, u)
        if not e1 or not e2:
            return False
        clamped = max(0.8, min(4.0, round(factor, 2)))
        e1.traffic_factor = clamped
        e2.traffic_factor = clamped
        return True

    def fluctuate_traffic(self) -> List[str]:
        """Simulates stochastic real-world traffic shifts on random corridors."""
        changes: List[str] = []
        seen_pairs = set()
        for u, edges in self.adjacency.items():
            for e in edges:
                pair = tuple(sorted((e.source, e.target)))
                if pair in seen_pairs or e.blocked:
                    continue
                seen_pairs.add(pair)
                if self.rng.random() < 0.25:
                    delta = self.rng.uniform(-0.25, 0.35)
                    new_factor = max(0.9, min(3.0, round(e.traffic_factor + delta, 2)))
                    if abs(new_factor - e.traffic_factor) >= 0.15:
                        self.set_traffic_factor(pair[0], pair[1], new_factor)
                        changes.append(f"{pair[0]}<->{pair[1]} traffic={new_factor}x")
        return changes

    def create_incident(self, description: str, node_id: str) -> EmergencyIncident:
        if node_id not in self.nodes:
            raise ValueError(f"Unknown node_id: {node_id}")
        self.incident_counter += 1
        inc_id = f"INC-{self.incident_counter:03d}"
        inc = EmergencyIncident(
            incident_id=inc_id,
            description=description,
            node_id=node_id,
            created_tick=self.tick,
        )
        self.incidents[inc_id] = inc
        return inc

    def generate_random_incident(self) -> EmergencyIncident:
        samples = [
            ("62yo male experiencing severe chest pain and cardiac arrest symptoms", "cardiac"),
            ("Multi-vehicle highway collision with unconscious driver and heavy bleeding", "trauma"),
            ("Elderly pedestrian sudden facial droop and slurred speech, suspected stroke", "neuro"),
            ("Kitchen grease fire causing second-degree arm burns and smoke inhalation", "burn"),
            ("Asthma patient with acute shortness of breath and wheezing", "respiratory"),
            ("Minor ankle sprain and laceration from bicycle fall", "general"),
        ]
        desc, _ = self.rng.choice(samples)
        node_id = self.rng.choice(list(self.nodes.keys()))
        return self.create_incident(desc, node_id)

    def to_dict(self) -> dict:
        seen_edges = set()
        edges_list = []
        for u, edges in self.adjacency.items():
            for e in edges:
                pair = tuple(sorted((e.source, e.target)))
                if pair in seen_edges:
                    continue
                seen_edges.add(pair)
                edges_list.append({
                    "source": pair[0],
                    "target": pair[1],
                    "base_distance_km": e.base_distance_km,
                    "traffic_factor": e.traffic_factor,
                    "blocked": e.blocked,
                    "effective_cost": None if e.blocked else round(e.effective_cost, 2),
                })

        return {
            "tick": self.tick,
            "nodes": [vars(n) for n in self.nodes.values()],
            "edges": edges_list,
            "hospitals": [
                {**vars(h), "load_ratio": round(h.load_ratio(), 2)}
                for h in self.hospitals.values()
            ],
            "ambulances": [vars(a) for a in self.ambulances.values()],
            "incidents": [vars(i) for i in reversed(list(self.incidents.values()))],
        }

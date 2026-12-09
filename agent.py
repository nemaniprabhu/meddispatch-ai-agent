"""
Core Intelligent AI Agent: MedDispatchAgent.
Implements a Goal-Based & Utility-Based Agent architecture with an explicit:
  1. PERCEIVE (Sensors)
  2. REASON & PLAN (NLP Triage + Multi-Objective Utility + A* Path Planning)
  3. ACT (Actuators: Dispatch, Dynamic Re-route, Hospital Admission)
  4. LEARN (Episodic Memory & Corridor Belief Updates)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .environment import Ambulance, CityEnvironment, EmergencyIncident, Hospital
from .learning import AdaptiveMemory, DispatchEpisode
from .search import astar_route
from .triage import classify_incident


@dataclass
class AgentDecisionTrace:
    tick: int
    phase: str
    summary: str
    details: str


class MedDispatchAgent:
    """Autonomous Utility-Based Emergency Dispatch & Routing AI Agent."""

    def __init__(self, env: CityEnvironment) -> None:
        self.env = env
        self.memory = AdaptiveMemory(learning_rate=0.25)
        self.traces: List[AgentDecisionTrace] = []
        self.total_astar_expansions: int = 0
        self.reroute_count: int = 0

    def _log_trace(self, phase: str, summary: str, details: str) -> None:
        self.traces.insert(0, AgentDecisionTrace(
            tick=self.env.tick,
            phase=phase,
            summary=summary,
            details=details,
        ))
        # Keep recent 60 reasoning traces for inspection
        if len(self.traces) > 60:
            self.traces = self.traces[:60]

    def perceive_and_triage(self) -> List[EmergencyIncident]:
        """Sensor stage: detects untriaged incidents and classifies urgency."""
        pending = []
        for inc in self.env.incidents.values():
            if inc.severity_label == "UNKNOWN":
                triage = classify_incident(inc.description)
                inc.severity_label = triage.severity_label
                inc.severity_score = triage.severity_score
                inc.required_specialty = triage.required_specialty
                inc.required_unit = triage.required_unit
                self._log_trace(
                    "PERCEIVE + TRIAGE",
                    f"{inc.incident_id} classified as {inc.severity_label} ({inc.severity_score}/10)",
                    f"Specialty={inc.required_specialty}, Unit={inc.required_unit}, Signals={triage.matched_signals}",
                )
            if inc.status == "PENDING":
                pending.append(inc)

        # Prioritize queue by highest severity first, then earliest arrival
        pending.sort(key=lambda i: (-i.severity_score, i.created_tick))
        return pending

    def _evaluate_utility(
        self,
        incident: EmergencyIncident,
        amb: Ambulance,
        hosp: Hospital,
    ) -> Optional[Tuple[float, List[str], List[str], float, int]]:
        """
        Utility function U(a, h | e) balancing:
          - Response time (ambulance -> incident via A*)
          - Transport time (incident -> hospital via A*)
          - Specialty & ALS/BLS capability match
          - Hospital bed availability / load balancing
        Higher utility = better assignment.
        """
        if hosp.available_beds <= 0:
            return None

        to_patient, cost1, exp1 = astar_route(
            self.env, amb.current_node, incident.node_id, self.memory.corridor_penalties
        )
        if not to_patient:
            return None

        to_hospital, cost2, exp2 = astar_route(
            self.env, incident.node_id, hosp.node_id, self.memory.corridor_penalties
        )
        if not to_hospital:
            return None

        total_cost = round(cost1 + cost2, 2)
        expansions = exp1 + exp2

        # Urgency multiplier makes travel delay much costlier for CRITICAL incidents
        urgency_weight = 1.0 + (incident.severity_score / 5.0)
        time_penalty = (cost1 * 1.4 + cost2) * urgency_weight

        specialty_bonus = 18.0 if incident.required_specialty in hosp.specialties else -10.0
        unit_bonus = 12.0 if amb.unit_type == incident.required_unit else (
            4.0 if amb.unit_type == "ALS" else -8.0
        )
        bed_penalty = hosp.load_ratio() * 14.0

        utility = round(100.0 - time_penalty + specialty_bonus + unit_bonus - bed_penalty, 2)
        return utility, to_patient, to_hospital, total_cost, expansions

    def plan_and_dispatch(self, pending_incidents: List[EmergencyIncident]) -> int:
        """Reasoning + Action stage: selects highest-utility (ambulance, hospital) match."""
        dispatched_now = 0
        idle_ambulances = [a for a in self.env.ambulances.values() if a.status == "IDLE"]

        for inc in pending_incidents:
            if not idle_ambulances:
                break

            best_choice = None
            best_amb: Optional[Ambulance] = None
            best_hosp: Optional[Hospital] = None
            candidates_evaluated = 0

            for amb in idle_ambulances:
                for hosp in self.env.hospitals.values():
                    res = self._evaluate_utility(inc, amb, hosp)
                    if res is None:
                        continue
                    candidates_evaluated += 1
                    self.total_astar_expansions += res[4]
                    if best_choice is None or res[0] > best_choice[0]:
                        best_choice = res
                        best_amb = amb
                        best_hosp = hosp

            if best_choice and best_amb and best_hosp:
                utility, to_patient, _, total_cost, _ = best_choice
                best_amb.status = "EN_ROUTE_TO_PATIENT"
                best_amb.assigned_incident_id = inc.incident_id
                best_amb.target_hospital_id = best_hosp.hospital_id
                best_amb.route = to_patient
                best_amb.route_index = 0
                best_amb.ticks_elapsed = 0

                inc.status = "DISPATCHED"
                inc.assigned_ambulance_id = best_amb.ambulance_id
                inc.assigned_hospital_id = best_hosp.hospital_id
                inc.dispatched_tick = self.env.tick

                idle_ambulances.remove(best_amb)
                dispatched_now += 1

                self._log_trace(
                    "DECIDE + DISPATCH",
                    f"Dispatched {best_amb.callsign} -> {inc.incident_id} -> {best_hosp.name}",
                    f"Utility={utility} (evaluated {candidates_evaluated} pairs), A* Path={'->'.join(to_patient)}, EstCost={total_cost}",
                )
        return dispatched_now

    def _ensure_valid_route_or_reroute(self, amb: Ambulance, goal_node: str) -> bool:
        """Checks if next road segment became blocked; if so, triggers dynamic A* replanning."""
        if amb.route_index + 1 >= len(amb.route):
            return True

        nxt = amb.route[amb.route_index + 1]
        edge = self.env.get_edge(amb.current_node, nxt)
        if edge and not edge.blocked:
            return True

        # Dynamic Replanning triggered!
        new_path, new_cost, exp = astar_route(
            self.env, amb.current_node, goal_node, self.memory.corridor_penalties
        )
        self.total_astar_expansions += exp
        if new_path:
            amb.route = new_path
            amb.route_index = 0
            self.reroute_count += 1
            self._log_trace(
                "DYNAMIC RE-ROUTE",
                f"{amb.callsign} blocked at {amb.current_node}->{nxt}; replanned via A*",
                f"New Path={'->'.join(new_path)}, EstCost={new_cost}",
            )
            return True

        self._log_trace(
            "BLOCKED ALERT",
            f"{amb.callsign} has no reachable path from {amb.current_node} to {goal_node}",
            "Waiting for road clearance.",
        )
        return False

    def step_simulation(self) -> dict:
        """Executes one full Sense -> Plan -> Act -> Learn cycle."""
        self.env.tick += 1
        traffic_updates = self.env.fluctuate_traffic()
        if traffic_updates:
            self._log_trace(
                "ENVIRONMENT UPDATE",
                f"Live traffic shifted on {len(traffic_updates)} road(s)",
                ", ".join(traffic_updates[:4]),
            )

        pending = self.perceive_and_triage()
        self.plan_and_dispatch(pending)

        # Advance active ambulances along their A* routes
        for amb in self.env.ambulances.values():
            if amb.status == "IDLE":
                continue

            amb.ticks_elapsed += 1
            inc = self.env.incidents.get(amb.assigned_incident_id or "")
            hosp = self.env.hospitals.get(amb.target_hospital_id or "")

            if amb.status == "EN_ROUTE_TO_PATIENT" and inc and hosp:
                if self._ensure_valid_route_or_reroute(amb, inc.node_id):
                    if amb.route_index + 1 < len(amb.route):
                        amb.route_index += 1
                        amb.current_node = amb.route[amb.route_index]

                    if amb.current_node == inc.node_id:
                        inc.status = "PICKED_UP"
                        amb.status = "TRANSPORTING"
                        hosp_path, hosp_cost, exp = astar_route(
                            self.env, inc.node_id, hosp.node_id, self.memory.corridor_penalties
                        )
                        self.total_astar_expansions += exp
                        amb.route = hosp_path if hosp_path else [inc.node_id]
                        amb.route_index = 0
                        self._log_trace(
                            "ACT: PICKUP",
                            f"{amb.callsign} reached {inc.incident_id} at {inc.node_id}",
                            f"Routing to {hosp.name} via {'->'.join(amb.route)} (cost={hosp_cost})",
                        )

            elif amb.status == "TRANSPORTING" and inc and hosp:
                if self._ensure_valid_route_or_reroute(amb, hosp.node_id):
                    if amb.route_index + 1 < len(amb.route):
                        amb.route_index += 1
                        amb.current_node = amb.route[amb.route_index]

                    if amb.current_node == hosp.node_id:
                        inc.status = "RESOLVED"
                        inc.resolved_tick = self.env.tick
                        hosp.available_beds = max(0, hosp.available_beds - 1)

                        # Learning step: update corridor beliefs & log episode
                        actual_duration = max(1, amb.ticks_elapsed)
                        predicted_proxy = max(1.0, len(amb.route) * 1.3)
                        learned_updates = self.memory.record_route_feedback(
                            amb.route, predicted_proxy, float(actual_duration)
                        )
                        self.memory.log_episode(DispatchEpisode(
                            tick=self.env.tick,
                            incident_id=inc.incident_id,
                            severity_label=inc.severity_label,
                            ambulance_id=amb.ambulance_id,
                            hospital_id=hosp.hospital_id,
                            predicted_cost=round(predicted_proxy, 2),
                            actual_ticks=actual_duration,
                            utility_score=round(max(10.0, 100.0 - actual_duration * 4.5), 2),
                        ))

                        self._log_trace(
                            "LEARN + RESOLVE",
                            f"{inc.incident_id} admitted to {hosp.name} in {actual_duration} ticks",
                            f"Remaining beds={hosp.available_beds}/{hosp.total_beds}. Corridor updates={learned_updates or 'none'}",
                        )

                        # Return ambulance to IDLE at hospital (or ready for next dispatch)
                        amb.status = "IDLE"
                        amb.assigned_incident_id = None
                        amb.target_hospital_id = None
                        amb.route = []
                        amb.route_index = 0

        return self.get_state()

    def get_state(self) -> dict:
        state = self.env.to_dict()
        state["agent_metrics"] = {
            **self.memory.stats(),
            "total_astar_expansions": self.total_astar_expansions,
            "dynamic_reroutes": self.reroute_count,
            "pending_incidents": sum(1 for i in self.env.incidents.values() if i.status == "PENDING"),
            "active_missions": sum(1 for a in self.env.ambulances.values() if a.status != "IDLE"),
            "resolved_incidents": sum(1 for i in self.env.incidents.values() if i.status == "RESOLVED"),
        }
        state["traces"] = [vars(t) for t in self.traces]
        return state

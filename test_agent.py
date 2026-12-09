"""Automated unit and integration tests for MedDispatch AI Agent."""

import io
import json
import unittest

from src.agent import MedDispatchAgent
from src.environment import CityEnvironment
from src.search import astar_route
from src.server import DashboardHandler
from src.triage import classify_incident


class TestTriageClassifier(unittest.TestCase):
    def test_critical_cardiac_classification(self):
        res = classify_incident("65yo male with severe chest pain and cardiac arrest")
        self.assertEqual(res.severity_label, "CRITICAL")
        self.assertEqual(res.required_specialty, "cardiac")
        self.assertEqual(res.required_unit, "ALS")
        self.assertGreaterEqual(res.severity_score, 7.0)

    def test_moderate_minor_injury_classification(self):
        res = classify_incident("Minor ankle sprain after small fall")
        self.assertEqual(res.severity_label, "MODERATE")
        self.assertEqual(res.required_unit, "BLS")
        self.assertLess(res.severity_score, 4.5)


class TestAStarSearch(unittest.TestCase):
    def test_astar_finds_valid_path_and_avoids_blocks(self):
        env = CityEnvironment(seed=1)
        path, cost, expanded = astar_route(env, "N1", "N3")
        self.assertTrue(len(path) >= 2)
        self.assertEqual(path[0], "N1")
        self.assertEqual(path[-1], "N3")
        self.assertGreater(cost, 0.0)
        self.assertGreater(expanded, 0)

        # Block N1<->N2 and verify A* reroutes via N6->N2 or N6->N7->N3
        env.set_road_blocked("N1", "N2", True)
        new_path, new_cost, _ = astar_route(env, "N1", "N3")
        self.assertEqual(new_path[0], "N1")
        self.assertEqual(new_path[-1], "N3")
        self.assertNotEqual(new_path[1], "N2")
        self.assertGreater(new_cost, 0.0)


class TestAgentDecisionAndLearning(unittest.TestCase):
    def test_priority_dispatch_and_resolution_updates_memory(self):
        env = CityEnvironment(seed=42)
        agent = MedDispatchAgent(env)

        # Create moderate incident first, then critical incident
        mod = env.create_incident("Minor ankle sprain", "N12")
        crit = env.create_incident("Unconscious male with cardiac arrest and chest pain", "N5")

        pending = agent.perceive_and_triage()
        # Agent must prioritize CRITICAL over MODERATE regardless of arrival order
        self.assertEqual(pending[0].incident_id, crit.incident_id)
        self.assertEqual(pending[1].incident_id, mod.incident_id)

        for _ in range(15):
            agent.step_simulation()

        self.assertEqual(crit.status, "RESOLVED")
        self.assertEqual(mod.status, "RESOLVED")
        self.assertGreaterEqual(agent.memory.stats()["episodes_completed"], 2)

    def test_dynamic_reroute_on_mid_mission_block(self):
        env = CityEnvironment(seed=7)
        agent = MedDispatchAgent(env)
        # Keep only A1 idle so we deterministically track its route
        for aid in ("A2", "A3", "A4"):
            env.ambulances[aid].status = "BUSY"

        env.create_incident("Severe bleeding trauma near Civic Center", "N7")
        agent.step_simulation()  # Tick 1: dispatches A1 from N1 -> ... -> N7
        a1 = env.ambulances["A1"]
        self.assertTrue(len(a1.route) >= 2)
        # Block the next edge on A1's planned path
        curr = a1.current_node
        nxt = a1.route[a1.route_index + 1]
        env.set_road_blocked(curr, nxt, True)

        agent.step_simulation()  # Tick 2: triggers dynamic A* replanning
        self.assertGreaterEqual(agent.reroute_count, 1)


class _FakeSocket:
    """In-memory socket adapter for testing BaseHTTPRequestHandler without network binding."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        return self._rfile if "r" in mode else self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        pass


def _invoke_handler(raw_request: bytes) -> tuple[int, str]:
    sock = _FakeSocket(raw_request)
    DashboardHandler(sock, ("127.0.0.1", 0), None)
    raw_resp = sock._wfile.getvalue().decode("utf-8")
    header_block, _, body = raw_resp.partition("\r\n\r\n")
    status_code = int(header_block.splitlines()[0].split()[1])
    return status_code, body


class TestWebServerEndpoints(unittest.TestCase):
    def test_http_api_smoke(self):
        status, html = _invoke_handler(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        self.assertEqual(status, 200)
        self.assertIn("MedDispatch AI", html)

        status, state_raw = _invoke_handler(b"GET /api/state HTTP/1.1\r\nHost: localhost\r\n\r\n")
        self.assertEqual(status, 200)
        state = json.loads(state_raw)
        self.assertIn("agent_metrics", state)

        status, stepped_raw = _invoke_handler(
            b"POST /api/step HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}"
        )
        self.assertEqual(status, 200)
        stepped = json.loads(stepped_raw)
        self.assertGreaterEqual(stepped["tick"], 1)


if __name__ == "__main__":
    unittest.main()

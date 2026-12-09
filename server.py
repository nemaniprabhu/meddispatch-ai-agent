"""
Lightweight HTTP server exposing the MedDispatch AI Agent REST API and Web Dashboard.
Built strictly with Python's standard library (zero external dependencies).
"""

from __future__ import annotations
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import threading

from .agent import MedDispatchAgent
from .environment import CityEnvironment

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class SimulationController:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> dict:
        self.env = CityEnvironment(seed=42)
        self.agent = MedDispatchAgent(self.env)
        # Seed one initial incident so the dashboard is immediately informative
        self.env.create_incident(
            "64yo male with acute chest pain and difficulty breathing",
            "N5",
        )
        return self.agent.get_state()


CONTROLLER = SimulationController()


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def do_GET(self) -> None:
        if self.path == "/" or self.path == "/index.html":
            html = (STATIC_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if self.path == "/api/state":
            with CONTROLLER.lock:
                self._send_json(CONTROLLER.agent.get_state())
            return

        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        with CONTROLLER.lock:
            if self.path == "/api/step":
                self._send_json(CONTROLLER.agent.step_simulation())
                return

            if self.path == "/api/incident/random":
                CONTROLLER.env.generate_random_incident()
                CONTROLLER.agent.perceive_and_triage()
                self._send_json(CONTROLLER.agent.get_state())
                return

            if self.path == "/api/incident":
                body = self._read_json()
                desc = str(body.get("description", "")).strip()
                node_id = str(body.get("node_id", "N6")).strip()
                if not desc:
                    self._send_json({"error": "Description is required"}, status=400)
                    return
                CONTROLLER.env.create_incident(desc, node_id)
                CONTROLLER.agent.perceive_and_triage()
                self._send_json(CONTROLLER.agent.get_state())
                return

            if self.path == "/api/road/toggle":
                body = self._read_json()
                u = str(body.get("u", ""))
                v = str(body.get("v", ""))
                blocked = bool(body.get("blocked", True))
                ok = CONTROLLER.env.set_road_blocked(u, v, blocked)
                if not ok:
                    self._send_json({"error": "Invalid road segment"}, status=400)
                    return
                CONTROLLER.agent._log_trace(
                    "ENVIRONMENT EVENT",
                    f"Road {u}<->{v} {'BLOCKED' if blocked else 'CLEARED'}",
                    "Agent will dynamically re-route active units if affected.",
                )
                self._send_json(CONTROLLER.agent.get_state())
                return

            if self.path == "/api/reset":
                self._send_json(CONTROLLER.reset())
                return

        self._send_json({"error": "Not found"}, status=404)

    def log_message(self, format: str, *args) -> None:
        # Keep console clean during demo
        return


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    print(f"MedDispatch AI Dashboard running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down MedDispatch AI server.")
        server.server_close()

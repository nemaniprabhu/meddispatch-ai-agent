"""
Entry point for MedDispatch AI — Intelligent Emergency Dispatch & Routing Agent.
Supports:
  python main.py          -> Starts the interactive Web Dashboard on http://127.0.0.1:8000
  python main.py --cli    -> Runs an automated multi-tick CLI demonstration
"""

from __future__ import annotations
import argparse
import os
import webbrowser

from src.agent import MedDispatchAgent
from src.environment import CityEnvironment
from src.server import run_server


def run_cli_demo(ticks: int = 12) -> None:
    env = CityEnvironment(seed=42)
    agent = MedDispatchAgent(env)

    print("=" * 72)
    print("MedDispatch AI — Intelligent Emergency Dispatch & Routing Agent (CLI)")
    print("=" * 72)

    # Seed realistic concurrent emergencies
    env.create_incident("65yo male with severe chest pain and cardiac arrest", "N5")
    env.create_incident("Highway collision with unconscious victim and bleeding", "N12")
    env.create_incident("Minor ankle sprain and laceration near park", "N2")

    reroute_demo_triggered = False
    for t in range(1, ticks + 1):
        # Simulate a live roadblock mid-mission to showcase dynamic A* replanning
        if not reroute_demo_triggered and t >= 2:
            for amb in env.ambulances.values():
                if amb.status in ("EN_ROUTE_TO_PATIENT", "TRANSPORTING") and amb.route_index + 1 < len(amb.route):
                    u = amb.current_node
                    v = amb.route[amb.route_index + 1]
                    env.set_road_blocked(u, v, True)
                    agent._log_trace(
                        "ENVIRONMENT EVENT",
                        f"Road {u}<->{v} BLOCKED due to traffic accident",
                        "Testing dynamic A* re-routing.",
                    )
                    reroute_demo_triggered = True
                    break

        state = agent.step_simulation()
        m = state["agent_metrics"]
        print(
            f"[Tick {t:02d}] Pending={m['pending_incidents']} | "
            f"Active={m['active_missions']} | Resolved={m['resolved_incidents']} | "
            f"A* Expansions={m['total_astar_expansions']} | Reroutes={m['dynamic_reroutes']}"
        )
        for trace in state["traces"]:
            if trace["tick"] == t:
                print(f"   -> [{trace['phase']}] {trace['summary']}")

    print("\nFinal Agent Learning Summary:")
    print(agent.memory.stats())


def main() -> None:
    default_port = int(os.environ.get("PORT", "8000"))
    default_host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"

    parser = argparse.ArgumentParser(description="MedDispatch AI Agent")
    parser.add_argument("--cli", action="store_true", help="Run automated CLI simulation demo")
    parser.add_argument("--host", type=str, default=default_host, help="Server bind host")
    parser.add_argument("--port", type=int, default=default_port, help="Web dashboard port (default: 8000 or $PORT)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open web browser")
    args = parser.parse_args()

    if args.cli:
        run_cli_demo()
        return

    if not args.no_browser and "PORT" not in os.environ:
        webbrowser.open(f"http://127.0.0.1:{args.port}")
    run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()

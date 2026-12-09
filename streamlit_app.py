"""
Streamlit Cloud Entrypoint for MedDispatch AI — Intelligent Emergency Dispatch & Routing Agent.
Deploy directly on https://share.streamlit.io with Main file path: streamlit_app.py
"""

from __future__ import annotations
import html
import streamlit as st
import streamlit.components.v1 as components

from src.agent import MedDispatchAgent
from src.environment import CityEnvironment


st.set_page_config(
    page_title="MedDispatch AI — Intelligent Emergency Dispatch Agent",
    page_icon="🚑",
    layout="wide",
)


def init_simulation() -> None:
    env = CityEnvironment(seed=42)
    agent = MedDispatchAgent(env)
    env.create_incident(
        "64yo male with acute chest pain and difficulty breathing",
        "N5",
    )
    agent.perceive_and_triage()
    st.session_state.env = env
    st.session_state.agent = agent


if "agent" not in st.session_state:
    init_simulation()

env: CityEnvironment = st.session_state.env
agent: MedDispatchAgent = st.session_state.agent
state = agent.get_state()


def build_city_svg(sim_state: dict) -> str:
    node_map = {n["node_id"]: n for n in sim_state["nodes"]}
    parts = [
        '<div style="background:#070c18;border:1px solid #283548;border-radius:10px;padding:8px;">',
        '<svg viewBox="0 0 820 520" style="width:100%;height:auto;display:block;font-family:sans-serif;">',
    ]

    # Roads
    for e in sim_state["edges"]:
        a, b = node_map[e["source"]], node_map[e["target"]]
        color = "#22c55e"
        dash = ""
        if e["blocked"]:
            color = "#ef4444"
            dash = 'stroke-dasharray="7 5"'
        elif e["traffic_factor"] >= 1.6:
            color = "#ef4444"
        elif e["traffic_factor"] >= 1.25:
            color = "#f59e0b"

        mx, my = (a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2
        label = "BLOCK" if e["blocked"] else f"{e['traffic_factor']:.1f}x"
        label_color = "#fca5a5" if e["blocked"] else "#cbd5e1"
        parts.append(
            f'<line x1="{a["x"]}" y1="{a["y"]}" x2="{b["x"]}" y2="{b["y"]}" '
            f'stroke="{color}" stroke-width="3.5" stroke-opacity="0.78" {dash} />'
            f'<rect x="{mx - 18}" y="{my - 9}" width="36" height="17" rx="4" '
            f'fill="#0f172a" stroke="#334155" stroke-width="1" />'
            f'<text x="{mx}" y="{my + 3}" text-anchor="middle" fill="{label_color}" '
            f'font-size="9" font-weight="600">{label}</text>'
        )

    # Active A* routes
    for amb in sim_state["ambulances"]:
        route = amb.get("route") or []
        idx = amb.get("route_index", 0)
        if len(route) > 1 and idx < len(route):
            pts = " ".join(f'{node_map[nid]["x"]},{node_map[nid]["y"]}' for nid in route[idx:])
            parts.append(
                f'<polyline points="{pts}" fill="none" stroke="#38bdf8" stroke-width="5" '
                f'stroke-dasharray="8 5" stroke-linecap="round" />'
            )

    # City nodes
    for n in sim_state["nodes"]:
        safe_name = html.escape(n["name"])
        parts.append(
            f'<circle cx="{n["x"]}" cy="{n["y"]}" r="11" fill="#1e293b" stroke="#64748b" stroke-width="2" />'
            f'<text x="{n["x"]}" y="{n["y"] + 3}" text-anchor="middle" fill="#f8fafc" '
            f'font-size="9" font-weight="700">{n["node_id"]}</text>'
            f'<text x="{n["x"]}" y="{n["y"] + 23}" text-anchor="middle" fill="#94a3b8" '
            f'font-size="10">{safe_name}</text>'
        )

    # Hospitals
    for h in sim_state["hospitals"]:
        n = node_map[h["node_id"]]
        parts.append(
            f'<rect x="{n["x"] + 10}" y="{n["y"] - 24}" width="28" height="18" rx="4" '
            f'fill="#7e22ce" stroke="#d8b4fe" stroke-width="1.5" />'
            f'<text x="{n["x"] + 24}" y="{n["y"] - 12}" text-anchor="middle" fill="#fff" '
            f'font-size="9" font-weight="700">H:{h["available_beds"]}</text>'
        )

    # Active incidents
    for inc in sim_state["incidents"]:
        if inc["status"] == "RESOLVED":
            continue
        n = node_map[inc["node_id"]]
        parts.append(
            f'<circle cx="{n["x"] - 16}" cy="{n["y"] - 14}" r="8" '
            f'fill="#e11d48" stroke="#fecdd3" stroke-width="2" />'
            f'<text x="{n["x"] - 16}" y="{n["y"] - 11}" text-anchor="middle" fill="#fff" '
            f'font-size="9" font-weight="700">!</text>'
        )

    # Ambulances
    for idx, amb in enumerate(sim_state["ambulances"]):
        n = node_map[amb["current_node"]]
        offset = -4 if idx % 2 == 0 else 4
        fill = "#0284c7" if amb["status"] == "IDLE" else "#0ea5e9"
        parts.append(
            f'<rect x="{n["x"] - 13 + offset}" y="{n["y"] - 25}" width="26" height="15" rx="4" '
            f'fill="{fill}" stroke="#e0f2fe" stroke-width="1.5" />'
            f'<text x="{n["x"] + offset}" y="{n["y"] - 15}" text-anchor="middle" fill="#fff" '
            f'font-size="8.5" font-weight="700">{amb["ambulance_id"]}</text>'
        )

    parts.append("</svg></div>")
    return "".join(parts)


st.title("🚑 MedDispatch AI — Intelligent Emergency Dispatch & Routing Agent")
st.caption(
    "BTAM531 Artificial Intelligence | Utility-Based Agent • NLP Triage • A* Heuristic Search • Dynamic Re-Routing • Adaptive Learning"
)

# Top Controls
c1, c2, c3, c4 = st.columns([1.2, 1.3, 1.1, 2.4])
with c1:
    if st.button("▶ Step Cycle (+1 Tick)", type="primary", use_container_width=True):
        agent.step_simulation()
        st.rerun()
with c2:
    if st.button("➕ Random Emergency", use_container_width=True):
        env.generate_random_incident()
        agent.perceive_and_triage()
        st.rerun()
with c3:
    if st.button("🔄 Reset", use_container_width=True):
        init_simulation()
        st.rerun()

# KPI Metrics Row
m = state["agent_metrics"]
k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
k1.metric("Tick", state["tick"])
k2.metric("Pending", m["pending_incidents"])
k3.metric("Active", m["active_missions"])
k4.metric("Resolved", m["resolved_incidents"])
k5.metric("A* Expansions", m["total_astar_expansions"])
k6.metric("Re-Routes", m["dynamic_reroutes"])
k7.metric("Avg Utility", m["avg_utility"])

left, right = st.columns([1.55, 1.0])

with left:
    st.subheader("Live City Road Network & Agent Routing")
    components.html(build_city_svg(state), height=540)
    st.caption("Legend: Green = Clear Road | Amber = Moderate Traffic | Red/Dashed = Heavy or Blocked | Blue Dashed = Active A* Route | Purple = Hospital (H:Beds)")

    st.subheader("Simulate Live Roadblock (Dynamic A* Re-Routing)")
    edge_options = [f"{e['source']} <-> {e['target']}" for e in state["edges"]]
    rc1, rc2, rc3 = st.columns([2, 1, 1])
    with rc1:
        selected_road = st.selectbox("Select Road Corridor", edge_options, label_visibility="collapsed")
    u, v = [part.strip() for part in selected_road.split("<->")]
    with rc2:
        if st.button("🚧 Block Road", use_container_width=True):
            env.set_road_blocked(u, v, True)
            agent._log_trace(
                "ENVIRONMENT EVENT",
                f"Road {u}<->{v} BLOCKED",
                "Agent will dynamically re-route active units if affected.",
            )
            st.rerun()
    with rc3:
        if st.button("✅ Clear Road", use_container_width=True):
            env.set_road_blocked(u, v, False)
            agent._log_trace(
                "ENVIRONMENT EVENT",
                f"Road {u}<->{v} CLEARED",
                "Normal routing restored.",
            )
            st.rerun()

with right:
    st.subheader("Report New Emergency")
    with st.form("report_emergency", clear_on_submit=True):
        desc = st.text_input(
            "Incident Description",
            placeholder="e.g., 58yo male with severe chest pain and shortness of breath",
        )
        node_choices = [f"{n['node_id']} — {n['name']}" for n in state["nodes"]]
        chosen_node = st.selectbox("Location", node_choices)
        submitted = st.form_submit_button("🚨 Dispatch AI Agent", use_container_width=True)
        if submitted and desc.strip():
            nid = chosen_node.split("—")[0].strip()
            env.create_incident(desc.strip(), nid)
            agent.perceive_and_triage()
            st.rerun()

    st.subheader("Emergency Queue & Triage")
    if not state["incidents"]:
        st.info("No incidents reported yet.")
    else:
        for inc in state["incidents"][:6]:
            badge = f"**{inc['severity_label']}** ({inc['severity_score']}/10) • `{inc['status']}`"
            st.markdown(
                f"- **{inc['incident_id']} @ {inc['node_id']}** ({inc['required_specialty']}) — {badge}  \n"
                f"  _{inc['description']}_"
            )

    st.subheader("Ambulances & Hospitals")
    for amb in state["ambulances"]:
        route_txt = " → ".join(amb["route"]) if amb["route"] else "Standing by"
        st.markdown(f"- **{amb['callsign']}** @ `{amb['current_node']}` — `{amb['status']}` | Route: `{route_txt}`")
    for hosp in state["hospitals"]:
        st.markdown(
            f"- 🏥 **{hosp['name']}** (`{hosp['node_id']}`): **{hosp['available_beds']}/{hosp['total_beds']}** beds | "
            f"Specialties: {', '.join(hosp['specialties'])}"
        )

st.subheader("Agent Reasoning Trace (Sense → Triage → Plan → Act → Learn)")
if not state["traces"]:
    st.info("Click 'Step Cycle (+1 Tick)' to execute an agent decision cycle.")
else:
    for tr in state["traces"][:12]:
        st.markdown(f"**[Tick {tr['tick']}] `{tr['phase']}` — {tr['summary']}**  \n{tr['details']}")

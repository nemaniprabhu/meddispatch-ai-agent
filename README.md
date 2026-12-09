# MedDispatch AI — Intelligent Emergency Ambulance Dispatch & Dynamic Routing Agent

**Course:** BTAM531 – Artificial Intelligence | **Assessment:** CIA-3 (Design & Development of an Intelligent AI Agent)  
**Language:** Python 3.13 (100% Standard Library Core — Zero External Dependencies Required Locally)

> **Live Website (Direct Open Link):** [🚀 Open MedDispatch AI Web App](https://meddispatch-ai-agent.streamlit.app)  
> *(If Streamlit Community Cloud gave your deployment a different `*.streamlit.app` URL, replace the link above with your exact deployed URL from `share.streamlit.io`.)*

---

## Overview

**MedDispatch AI** is an autonomous, utility-based Intelligent AI Agent built in Python to solve real-time urban emergency medical dispatch and dynamic ambulance routing. Unlike a static shortest-path script or rule-only dispatcher, MedDispatch AI operates in a continuous **Sense → Triage → Plan → Act → Learn** loop: it parses unstructured emergency text calls, prioritizes critical patients over earlier minor calls, evaluates multi-objective `(Ambulance, Hospital)` utility scores, computes optimal routes with **A\* Heuristic Search**, dynamically re-routes around unexpected roadblocks mid-mission, and learns corridor delay beliefs across episodes.

---

## Architecture Overview

```mermaid
flowchart LR
    S["Sensors: Emergency Feed + GPS + Traffic + Beds (src/environment.py)"] --> P["Perceive & NLP Triage (src/triage.py)"]
    P --> R["Utility Scoring & Priority Queue (src/agent.py)"]
    R --> PL["Admissible A* Route Planner (src/search.py)"]
    PL --> A["Actuators: Dispatch & Dynamic Re-Route (src/agent.py)"]
    A --> L["Adaptive EMA Memory (src/learning.py)"]
    L --> PL
    A --> UI["Web Dashboard & REST API (src/server.py, static/index.html, streamlit_app.py)"]
```

---

## AI Agent Workflow (CIA-3 Core Concepts)

1. **Perception & NLP Symptom Triage ([`src/triage.py`](src/triage.py), [`src/agent.py`](src/agent.py)):**  
   `perceive_and_triage()` scans incoming free-text incident reports and runs `classify_incident()` using a weighted clinical lexicon (`CLINICAL_KNOWLEDGE_BASE`) to assign a severity score (`1.0–10.0`), severity tier (`CRITICAL`, `HIGH`, `MODERATE`), required hospital specialty (`cardiac`, `trauma`, `neuro`, `burn`, `respiratory`, `general`), and required ambulance tier (`ALS` vs `BLS`). Pending cases are prioritized in a severity-first queue `(-severity_score, created_tick)`.
2. **Reasoning & Multi-Objective Utility Evaluation ([`src/agent.py`](src/agent.py)):**  
   `_evaluate_utility()` scores every `(idle Ambulance, Hospital with available beds)` candidate pair by combining urgency-weighted A\* travel cost (pickup + hospital transport), specialty match bonus, `ALS`/`BLS` capability match bonus, and hospital bed load penalty (`load_ratio()`), selecting the highest-utility dispatch.
3. **Planning — Informed A\* Heuristic Search ([`src/search.py`](src/search.py)):**  
   `astar_route()` finds minimum-cost paths across a 12-node weighted city graph (`N1`–`N12`) using $f(n) = g(n) + h(n)$, where edge weights combine `base_distance_km * traffic_factor * learned_penalty` and `heuristic_distance()` uses scaled straight-line Euclidean distance (`0.8 * straight_line_km`).
4. **Action & Dynamic Mid-Route Re-Routing ([`src/agent.py`](src/agent.py), [`src/environment.py`](src/environment.py)):**  
   `step_simulation()` advances active ambulances (`EN_ROUTE_TO_PATIENT` → `TRANSPORTING` → `IDLE`). Before each hop, `_ensure_valid_route_or_reroute()` checks whether the upcoming road segment became blocked; if blocked, it immediately recomputes an alternate A\* detour from the ambulance's current node and logs a `DYNAMIC RE-ROUTE` trace.
5. **Learning & Adaptation ([`src/learning.py`](src/learning.py)):**  
   Upon hospital admission (`RESOLVED`), `AdaptiveMemory` records a `DispatchEpisode` into episodic memory and updates per-corridor belief multipliers $\theta_{u,v}$ via Exponential Moving Average ($\alpha = 0.25$) comparing actual mission ticks against predicted route cost.
6. **Interactive Web Dashboard & REST API ([`src/server.py`](src/server.py), [`static/index.html`](static/index.html), [`streamlit_app.py`](streamlit_app.py)):**  
   Provides both a zero-dependency local `ThreadingHTTPServer` dashboard (`http://127.0.0.1:8000`) with clickable SVG roadblock toggles and a cloud-ready Streamlit interface (`streamlit_app.py`), exposing live KPIs, emergency queues, ambulance routes, and `AgentDecisionTrace` reasoning logs.

---

## Project Structure

```text
meddispatch-ai-agent/
├── main.py                 # Entry point (--cli demo or local Web Dashboard on port 8000)
├── streamlit_app.py        # Streamlit Community Cloud interactive web UI
├── requirements.txt        # Optional dependency (streamlit>=1.35.0) for cloud deployment
├── Procfile                # Process declaration for web deployment
├── src/
│   ├── __init__.py
│   ├── agent.py            # MedDispatchAgent (Sense -> Triage -> Plan -> Act -> Learn loop)
│   ├── environment.py      # Dynamic CityEnvironment (12 nodes, 21 roads, 3 hospitals, 4 ambulances)
│   ├── learning.py         # AdaptiveMemory (episodic log + EMA corridor learning)
│   ├── search.py           # A* heuristic pathfinding algorithm
│   ├── server.py           # Zero-dependency HTTP server & JSON REST API
│   └── triage.py           # Weighted NLP clinical triage classifier
├── static/
│   └── index.html          # Interactive SVG city map dashboard UI
├── screenshots/
│   ├── 01_initial_dashboard.png
│   ├── 02_triage_and_dispatch.png
│   ├── 03_dynamic_reroute.png
│   ├── 04_cli_and_tests.png
│   └── 05_live_dashboard_capture.jpg
├── tests/
│   └── test_agent.py       # Automated unit & HTTP API integration tests (6/6 passing)
├── PROJECT_REPORT.md       # Complete CIA-3 academic report + Viva Q&A
└── README.md
```

---

## Quick Start (VS Code / Local PowerShell / Terminal)

### 1. Open the Project Folder
```powershell
cd meddispatch-ai-agent
```
*(No virtual environment or `pip install` is required for local execution — the core agent, server, CLI, and tests run on Python 3.13's standard library.)*

### 2. Launch Interactive Web Dashboard (Recommended)
```powershell
python main.py
```
Open **`http://127.0.0.1:8000`** in your browser.
- Submit custom emergencies (e.g., `"Elderly pedestrian sudden facial droop and slurred speech, suspected stroke"`).
- Click **Step Cycle (+1 Tick)** or toggle **Auto-Run**.
- **Click any road segment** on the SVG map to block/unblock it and watch the agent trigger **Dynamic A\* Re-Routing**.

### 3. Run Automated CLI Simulation Demo
```powershell
python main.py --cli
```
Runs a 12-tick scenario with concurrent emergencies, a mid-mission roadblock triggering `[DYNAMIC RE-ROUTE]`, and prints the final `AdaptiveMemory` learning summary.

### 4. Run Automated Unit & Integration Tests
```powershell
python -m unittest discover -s tests -v
```
Verifies NLP triage classification, A\* block avoidance, priority-queue ordering, mid-mission dynamic re-routing, episodic memory learning, and HTTP API endpoints (`6 / 6` tests passing).

---

## Deploying the Public Web App (Streamlit Community Cloud)

1. Ensure the full repository (including the `src/` folder and `streamlit_app.py`) is pushed to GitHub (`https://github.com/nemaniprabhu/meddispatch-ai-agent`).
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app → Deploy a public app from GitHub**.
3. Set Repository to `nemaniprabhu/meddispatch-ai-agent`, Branch to `main`, and Main file path to `streamlit_app.py`, then click **Deploy**.
4. Copy the generated `https://*.streamlit.app` URL into the **Live Website** link at the top of this `README.md`.

---

## Screenshots

| Initial Dashboard (`Tick 0`) | Custom Emergency Triage & A\* Dispatch (`Tick 1`) |
| :---: | :---: |
| ![Initial Dashboard](screenshots/01_initial_dashboard.png) | ![Triage and Dispatch](screenshots/02_triage_and_dispatch.png) |

| Live Roadblock & Dynamic Re-Routing (`Tick 2`) | CLI Simulation & Unit Tests (`6/6 OK`) |
| :---: | :---: |
| ![Dynamic Re-Routing](screenshots/03_dynamic_reroute.png) | ![CLI and Tests](screenshots/04_cli_and_tests.png) |

### Live Local Dashboard Execution (`http://127.0.0.1:8000`)
![Live Local Dashboard](screenshots/05_live_dashboard_capture.jpg)

---

## Academic Documentation
- **Full Project Report & Viva Preparation:** [`PROJECT_REPORT.md`](PROJECT_REPORT.md)
- **GitHub Repository:** [https://github.com/nemaniprabhu/meddispatch-ai-agent](https://github.com/nemaniprabhu/meddispatch-ai-agent)

# PROJECT REPORT: MedDispatch AI — Intelligent Emergency Ambulance Dispatch & Dynamic Routing Agent

**Student Name:** Nemani Prabhu  
**USN:** 2112508901  
**Course Code:** BTAM531 – Artificial Intelligence  
**GitHub Repository:** https://github.com/nemaniprabhu/meddispatch-ai-agent  

---

## 1. Abstract
Urban emergency medical response requires rapid, high-stakes decision-making under uncertainty: incoming calls vary widely in clinical urgency, road traffic changes continuously, roadblocks occur unexpectedly, and hospitals have finite bed capacities and specialized trauma/cardiac capabilities. This project presents **MedDispatch AI**, a software-based Intelligent AI Agent developed in Python that automates emergency symptom triage, utility-based ambulance-to-hospital matching, optimal A\* route planning, dynamic mid-transit re-routing, and experiential corridor learning.

---

## 2. Problem Statement
Human emergency dispatchers face cognitive overload when multiple emergencies arrive simultaneously across congested city networks. Suboptimal dispatch decisions—such as sending a Basic Life Support (BLS) unit to a cardiac arrest, routing through a blocked intersection, or overloading a single hospital—directly increase response latency and mortality risk.  
**Objective:** Design and implement an autonomous AI Agent capable of perceiving a dynamic city environment, prioritizing emergencies intelligently, computing optimal routes, adapting to live roadblocks, and improving routing accuracy over time.

---

## 3. PEAS Specification of the AI Agent

| PEAS Component | Specification in MedDispatch AI |
| :--- | :--- |
| **Performance Measure (P)** | Minimize weighted patient pickup + hospital arrival time; maximize clinical specialty & ALS/BLS unit match; balance hospital bed load; maximize episode utility score. |
| **Environment (E)** | Partially observable, stochastic, dynamic, discrete-time 12-node city road graph with fluctuating traffic factors, toggleable roadblocks, 4 ambulances (ALS/BLS), and 3 hospitals with finite beds. |
| **Actuators (A)** | Dispatch ambulance (`EN_ROUTE_TO_PATIENT`), trigger mid-mission A\* re-route, admit patient to target hospital (`RESOLVED`), update corridor penalty weights. |
| **Sensors (S)** | Free-text emergency incident feed, ambulance GPS node telemetry, live road traffic & blockage status, hospital bed availability monitor. |

---

## 4. Agent Architecture & AI Techniques Used
MedDispatch AI combines **Goal-Based**, **Utility-Based**, and **Learning Agent** paradigms in a structured four-stage cycle (`src/agent.py`):

1. **Perceive & NLP Triage (`src/triage.py`)**  
   A weighted clinical lexicon classifier parses unstructured incident descriptions (e.g., *"65yo male with chest pain and cardiac arrest"*) to compute a severity score (1.0–10.0), severity tier (`CRITICAL`, `HIGH`, `MODERATE`), required hospital specialty (`cardiac`, `trauma`, `neuro`, `burn`, `respiratory`, `general`), and ambulance capability (`ALS` vs `BLS`). Pending incidents are prioritized in a max-severity queue.

2. **Multi-Objective Utility Function (`src/agent.py`)**  
   For each idle ambulance $a$ and hospital $h$ with available beds, the agent evaluates:
   $$U(a, h \mid e) = 100 - \left[(1.4 \cdot c_{a \to e} + c_{e \to h}) \cdot \left(1 + \frac{S_e}{5}\right)\right] + B_{\text{spec}} + B_{\text{unit}} - 14 \cdot L_h$$
   where $c_{a \to e}$ and $c_{e \to h}$ are A\* route costs, $S_e$ is incident severity, $B_{\text{spec}}$ rewards hospital specialty match, $B_{\text{unit}}$ rewards ALS/BLS match, and $L_h$ penalizes high hospital bed occupancy.

3. **Informed Heuristic Search — A\* Algorithm (`src/search.py`)**  
   Computes optimal paths minimizing $f(n) = g(n) + h(n)$, where $g(n)$ accumulates `base_distance_km * traffic_factor * learned_penalty` and $h(n) = 0.8 \cdot \text{Euclidean}(n, \text{goal})$ is an admissible heuristic guaranteeing optimal path discovery. If a road along an ambulance's active route becomes blocked, the agent immediately triggers **Dynamic Re-Routing** from the ambulance's current node.

4. **Episodic Memory & Adaptive Learning (`src/learning.py`)**  
   After each resolved mission, the agent compares observed mission ticks against predicted traversal cost and updates its internal belief multiplier per road corridor using an Exponential Moving Average (EMA) with learning rate $\alpha = 0.25$:
   $$\theta_{u,v}^{\text{new}} = (1 - \alpha)\theta_{u,v}^{\text{old}} + \alpha \cdot \text{ratio}$$

---

## 5. System Implementation
- **Language:** Python 3.13 (100% standard library: `heapq`, `dataclasses`, `http.server`, `json`, `unittest`).
- **Modules:**
  - `src/environment.py`: Graph topology, hospitals, ambulances, stochastic traffic simulation.
  - `src/triage.py`: Symptom NLP classifier.
  - `src/search.py`: Admissible A\* pathfinder.
  - `src/learning.py`: Episodic memory & corridor weight learner.
  - `src/agent.py`: Core `MedDispatchAgent` orchestrating the Sense → Plan → Act → Learn loop.
  - `src/server.py` & `static/index.html`: Real-time SVG city dashboard and REST API.
  - `main.py`: Entry point supporting both web UI and `--cli` mode.

---

## 6. Testing & Verification Results
Automated unit and integration tests (`tests/test_agent.py`) verify:
1. NLP classification accurately distinguishes `CRITICAL` cardiac emergencies from `MODERATE` minor injuries.
2. A\* search finds optimal paths and reroutes around blocked roads.
3. Priority queue dispatches `CRITICAL` cases before earlier `MODERATE` cases.
4. Mid-mission roadblocks trigger automatic A\* dynamic re-routing (`reroute_count >= 1`).
5. Completed dispatches persist to episodic memory and update corridor beliefs.
6. HTTP API endpoints (`/`, `/api/state`, `/api/step`) return HTTP 200 with valid JSON state.

All **6 / 6 tests pass** (`python -m unittest discover -s tests -v`).

---

## 7. Screenshots

### 7.1 Initial Dashboard & City Graph (`Tick 0`)
![Initial Dashboard and City Graph](screenshots/01_initial_dashboard.png)

### 7.2 Custom Emergency Triage & A* Dispatch (`Tick 1`)
![Custom Emergency Triage and A* Dispatch](screenshots/02_triage_and_dispatch.png)

### 7.3 Live Roadblock & Dynamic A* Re-Routing (`Tick 2`)
![Live Roadblock and Dynamic Re-Routing](screenshots/03_dynamic_reroute.png)

### 7.4 CLI Simulation & Automated Unit Test Verification
![CLI Execution and Unit Test Pass Output](screenshots/04_cli_and_tests.png)

---

## 8. Viva Preparation Summary (Key Implementation Questions)
1. **What type of AI Agent is MedDispatch AI?**  
   It is a hybrid **Goal-Based, Utility-Based, and Learning Agent** following a closed **Perceive → Reason/Plan → Act → Learn** loop (`src/agent.py`).
2. **Why is the A* heuristic $h(n) = 0.8 \cdot \text{Euclidean}(n, \text{goal})$ admissible?**  
   The minimum road traffic multiplier in `CityEnvironment.set_traffic_factor` is `0.8` (and stochastic traffic fluctuation stays in `0.9–3.0`), and straight-line distance is always $\le$ road path distance, so under baseline corridor weights (`1.0x`), `0.8 * Euclidean` never overestimates remaining cost. (When EMA corridor learning adjusts a fast corridor's multiplier down toward `0.75`, it slightly relaxes strict admissibility in exchange for faster goal-directed search.)
3. **How does the agent handle multiple simultaneous emergencies?**  
   `perceive_and_triage()` classifies every incoming emergency using weighted clinical NLP tokens (`src/triage.py`) and sorts the pending queue by `(-severity_score, created_tick)` so `CRITICAL` cases preempt earlier `MODERATE` cases.
4. **How does dynamic re-routing work?**  
   Before advancing an active ambulance along `amb.route[amb.route_index + 1]`, `_ensure_valid_route_or_reroute()` checks `edge.blocked`. If blocked, it immediately recomputes an A* route from `amb.current_node` to the target and increments `reroute_count`.
5. **What does the agent learn across missions?**  
   `AdaptiveMemory` (`src/learning.py`) logs each resolved episode (`DispatchEpisode`) and updates corridor belief multipliers $\theta_{u,v}$ via Exponential Moving Average ($\alpha = 0.25$) comparing actual duration to predicted route cost.

---

## 9. GitHub Repository Link
- **GitHub Repository (Complete Source Code):** [https://github.com/nemaniprabhu/meddispatch-ai-agent](https://github.com/nemaniprabhu/meddispatch-ai-agent)

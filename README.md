# MedDispatch AI — Intelligent Emergency Dispatch & Routing Agent

**Course:** BTAM531 – Artificial Intelligence (CIA-3 Practical Assignment)  
**Language:** Python 3.13  

Live Demo 🚀 Streamlit App: https://meddispatch-ai-agent.streamlit.app  
*(Replace this URL with your deployed `*.streamlit.app` link from Streamlit Community Cloud.)*

## Overview
**MedDispatch AI** is an autonomous, utility-based Intelligent AI Agent designed to solve real-time emergency medical triage, ambulance fleet dispatch, hospital bed allocation, and dynamic traffic-aware route planning.

### Key AI Capabilities Demonstrated
1. **PEAS-Compliant Intelligent Agent Loop (`src/agent.py`)**:
   - **Perceive:** Reads incoming emergency text alerts, GPS fleet positions, live traffic factors, roadblocks, and hospital bed capacities.
   - **Reason & Plan:** Combines NLP symptom triage, multi-objective utility evaluation, and **A\* Heuristic Search**.
   - **Act:** Dispatches optimal `(Ambulance, Hospital)` pairs and performs **dynamic mid-route replanning** when roads become blocked.
   - **Learn:** Maintains episodic memory and updates corridor delay beliefs via Exponential Moving Average (EMA) (`src/learning.py`).
2. **NLP Symptom Triage Classifier (`src/triage.py`)**:
   - Scores free-text emergency descriptions into severity tiers (`CRITICAL`, `HIGH`, `MODERATE`), required specialty (`cardiac`, `trauma`, `neuro`, `burn`, `respiratory`, `general`), and ambulance capability (`ALS` vs `BLS`).
3. **Informed A\* Search (`src/search.py`)**:
   - Uses an admissible scaled Euclidean heuristic (`0.8 * straight_line_km`) over a 12-node weighted city graph with dynamic traffic multipliers and learned corridor penalties.
4. **Interactive Web Dashboard & CLI (`src/server.py`, `static/index.html`, `main.py`)**:
   - Live SVG city network where clicking any road toggles a roadblock to observe real-time A\* re-routing and agent reasoning traces.

## Project Structure
```text
meddispatch-ai-agent/
├── main.py                 # Entry point (--cli or Web Dashboard)
├── streamlit_app.py        # Streamlit Cloud interactive UI
├── requirements.txt        # Optional Streamlit deployment dependency
├── Procfile                # Process declaration for web deployment
├── src/
│   ├── __init__.py
│   ├── agent.py            # MedDispatchAgent (Sense-Plan-Act-Learn loop)
│   ├── environment.py      # Dynamic CityEnvironment, Nodes, Edges, Fleet, Hospitals
│   ├── learning.py         # AdaptiveMemory (episodic log + EMA corridor learning)
│   ├── search.py           # A* heuristic pathfinding algorithm
│   ├── server.py           # Zero-dependency HTTP server & REST API
│   └── triage.py           # Weighted NLP clinical triage classifier
├── static/
│   └── index.html          # Interactive SVG dashboard UI
├── screenshots/            # Verified working application & CLI/test screenshots
├── tests/
│   └── test_agent.py       # Automated unit & integration tests
├── PROJECT_REPORT.md       # Complete CIA-3 academic report
└── README.md
```

## How to Run

### 1. Launch Interactive Web Dashboard (Recommended for Screenshots)
```bash
python main.py
```
Then open `http://127.0.0.1:8000` in your browser.
- Submit custom emergencies (e.g., `"65yo male with chest pain and shortness of breath"`).
- Click **Step Cycle (+1 Tick)** or toggle **Auto-Run**.
- **Click any road segment** on the map to block/unblock it and watch the agent trigger **Dynamic Re-Routing**.

### 2. Run CLI Simulation Demo
```bash
python main.py --cli
```

### 3. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

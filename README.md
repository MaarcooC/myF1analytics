# myF1analytics

**myF1analytics** is a Python-based Formula 1 telemetry and race pace analysis project powered by [FastF1](https://github.com/theOehrly/Fast-F1). It provides modular tools to compare multi-driver telemetry traces, analyze practice sessions, and explore post-session F1 data locally.

---

## Current Features

* **Multi-Lap Telemetry Comparison:** Overlay speed, throttle, brake, and gear (`nGear`) traces across up to 4 laps from one or multiple drivers on the same chart, complete with circuit corner markers.
* **Teammate & Multi-Run Styling:** Automatically differentiates laps from the same team or driver using distinct line styles (`-`, `--`, `-.`, `:`).
* **Local Data Caching:** Uses FastF1's local disk cache for fast offline reloading once a session is downloaded.

## Examples & Notebook

Check out `telemetry_sandbox.ipynb` in this repository for ready-to-run usage examples. The notebook already includes saved output previews of **3 telemetry comparison charts** across pre-season testing and Grand Prix qualifying sessions.

## Roadmap

Planned features currently under development:

- [ ] **Free Practice Race Pace Analysis (FP1 / FP2 / FP3):** Automated stint detection to separate qualifying simulations from high-fuel long runs, filter out traffic/yellow-flag outliers, and calculate average pace and tire degradation slopes.
- [ ] **Local Web Interface:** An interactive local web dashboard (built with Streamlit and Plotly) to dynamically select seasons, Grands Prix, sessions, and drivers, featuring unified hover tooltips and interactive zoom for all charts.
- [ ] **Qualifying & Race Predictions:** Statistical and simulation-based models using practice pace and historical circuit data.

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/MaarcooC/myF1analytics.git](https://github.com/MaarcooC/myF1analytics.git)
   cd myF1analytics```
   
2. **Create and activate a virtual environment:**
   ```
   python3 -m venv .venv

   # On Linux/macOS:
   source .venv/bin/activate

   # On Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   ```
3. **Install dependencies:**
   ```
   pip install -r requirements.txt
   ```
4. **Run the sandbox notebook:**

   Open `telemetry_sandbox.ipynb` in Jupyter or VS Code, select the `.venv` Python interpreter, and run the cells.

## Disclaimer

This project is an independent, non-commercial data analysis tool and is **not affiliated with, endorsed by, or connected to Formula 1, the FIA, or any Formula 1 team**.

All timing and telemetry data is accessed via the open-source [FastF1](https://docs.fastf1.dev/) library.

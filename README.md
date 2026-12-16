# myF1Analytics

An interactive web application built with **Streamlit**, **FastF1**, **Plotly**, **Matplotlib**, and **Seaborn** to analyze Formula 1 telemetry, long-run race pace simulations, and full-race strategies.

---

## Features

### 1. Interactive Lap Selection & Multi-Channel Telemetry
* **Event & Session Browser:** Supports all Grand Prix sessions (`FP1`, `FP2`, `FP3`, `Q`, `SQ`, `Sprint`, `R`) as well as **Pre-Season Testing** (`Day 1`, `Day 2`, `Day 3`).
* **Visual Lap Picker:** Interactive scatter plot of lap times where left-clicking (or `Shift+Click` / box-selecting) dots immediately loads those laps into the telemetry comparison, alongside a quick reset to each driver's fastest lap.
* **Synchronized Telemetry Channels:** Compares **Speed (km/h)**, **Delta Time (s)** against the fastest selected lap, **Throttle (%)**, **Brake (%)**, and **Gear** resampled on a shared 5 m track grid with circuit corner markers (`T1`, `T2`, ...) along the X-axis.

![Lap Selection Preview](images/laps_selection_preview.png)

![Telemetry Comparison Preview](images/telemetry_preview.png)

---

### 2. Practice & Pre-Season Testing: Long-Run Pace Analysis
* Automatically detects consecutive clean stint runs during Practice (`FP1–FP3`) and Pre-Season Testing sessions.
* Filters out pit in/out laps and anomalous slow laps using a configurable threshold.
* Computes stint summary metrics (lap count, mean pace, degradation slope in `s/lap`, and tyre compound) with optional linear degradation trendlines.

![Long Runs Pace Analysis Preview](images/long_runs_preview.png)

---

### 3. Grand Prix Race & Strategy Overview
Available automatically when selecting a **Race (`R`)** or **Sprint** session:
* **Podium & Fastest Lap KPIs:** Quick summary cards for `P1`, `P2`, `P3`, and the fastest lap of the race.
* **Driver Laptimes Distribution:** Violin and swarm plots showing pace consistency and compound usage across top finishers.
* **Position Changes:** Lap-by-lap race position tracker for every driver.
* **Team Pace Comparison:** Boxplot ranking teams from fastest to slowest median quick-lap pace.
* **Tyre Strategies:** Horizontal stint breakdown showing tyre compound choices and stint lengths across the full grid.

---

## Project Structure

```text
myF1analytics/
├── app.py                  # Main Streamlit web application & session state controller
├── requirements.txt        # Minimal Python dependencies
├── .env                    # Optional local F1TV credentials (ignored by Git)
├── cache/                  # Automatic local FastF1 cache directory
├── images/                 # Application preview screenshots
│   ├── laps_selections_preview.png
│   ├── telemetry_preview.png
│   └── long_runs_preview.png
└── src/
    ├── telemetry.py        # Lap overview chart & synchronized 5-channel telemetry engine
    ├── pace.py             # Long-run stint detection, degradation modeling & pace plots
    └── race.py             # Race distributions, position tracker, team pace & tyre strategy plots
```
## Setup & Installation

1. **Clone the repository and create a virtual environment:**

   ```bash
   git clone https://github.com/MaarcooC/myF1analytics
   cd myF1analytics
   python -m venv .venv
   source .venv/bin/activate
   ```

2. **Install the required packages:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure F1TV Authentication (Optional for Live/Recent Telemetry):**

   Create a `.env` file in the project root so FastF1 can automatically authenticate and refresh tokens when downloading telemetry:

   ```env
   F1_USERNAME="your_f1_account_email@example.com"
   F1_PASSWORD="your_f1_account_password"
   ```

   Alternatively, authenticate once via the FastF1 CLI:

   ```bash
   python -m fastf1 auth f1tv --authenticate
   ```

## Running the Application

Start the local Streamlit server:

```bash
streamlit run app.py
```

Open [**http://localhost:8501**](http://localhost:8501) in your browser.

Downloaded sessions are cached automatically inside `cache/` for fast offline access on subsequent runs.

## Acknowledgments & Credits
FastF1: Core Formula 1 timing and telemetry data engine powering this project. Several race analysis visualizations and color-mapping conventions in `src/race.py` are adapted from the official FastF1 documentation and gallery examples.

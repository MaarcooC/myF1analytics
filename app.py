"""
myF1Analytics — Single-page interactive F1 Telemetry & Race Pace web application.
Run locally with: streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import fastf1
import matplotlib.pyplot as plt
import streamlit as st


def _load_local_env(env_path: Path = Path(".env")) -> None:
    """Load F1_USERNAME and F1_PASSWORD from a local .env file if present."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_local_env()

from src.pace import analyze_race_pace, plot_race_pace
from src.race import (
    get_race_highlights,
    plot_driver_laptimes_distribution,
    plot_position_changes,
    plot_team_pace_comparison,
    plot_tyre_strategies,
)
from src.telemetry import (
    analyze_single_lap_telemetry,
    build_interactive_lap_selector_fig,
    get_drivers_laps_overview,
)

# Page setup & minimal custom styling
st.set_page_config(
    page_title="myF1Analytics",
    page_icon="🏎️",
    layout="wide",
)

st.markdown(
    """
    <style>
        .main-header {
            font-size: 2.6rem;
            font-weight: 800;
            letter-spacing: -0.5px;
            background: linear-gradient(90deg, #FF1801 0%, #FF6B4A 50%, #FFFFFF 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.1rem;
        }
        .sub-header {
            color: #9CA3AF;
            font-size: 0.95rem;
            margin-bottom: 1.5rem;
        }
    </style>
    <div class="main-header">myF1Analytics</div>
    <div class="sub-header">F1 Telemetry &amp; Race Pace Analysis Suite</div>
    """,
    unsafe_allow_html=True,
)

# Configure local FastF1 cache silently in background
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)
fastf1.Cache.configure(cache_dir=str(CACHE_DIR))
fastf1.Cache.offline_mode(False)


@st.cache_data(show_spinner=False)
def get_event_schedule_catalog(year: int) -> list[dict[str, object]]:
    """
    Fetch official event schedule including Pre-Season Testing.
    Returns a list of event descriptors with test_number (for testing events)
    and available session labels.
    """
    try:
        fastf1.Cache.offline_mode(False)
        schedule = fastf1.get_event_schedule(year, include_testing=True)
    except Exception:
        fastf1.Cache.offline_mode(True)
        schedule = fastf1.get_event_schedule(year, include_testing=True)

    events: list[dict[str, object]] = []
    testing_counter = 0

    for _, row in schedule.iterrows():
        ev_name = str(row["EventName"])
        ev_format = str(row.get("EventFormat", "")).lower()
        is_testing = ev_format == "testing" or "test" in ev_name.lower()

        if is_testing:
            testing_counter += 1
            day_sessions = [
                f"Day {i}"
                for i in range(1, 6)
                if f"Session{i}" in row
                and str(row[f"Session{i}"]).strip() not in ("", "None", "nan")
            ]
            if not day_sessions:
                day_sessions = ["Day 1", "Day 2", "Day 3"]

            events.append(
                {
                    "display_name": f"{ev_name} (Test #{testing_counter})"
                    if testing_counter > 1
                    else ev_name,
                    "event_name": ev_name,
                    "is_testing": True,
                    "test_number": testing_counter,
                    "sessions": day_sessions,
                }
            )
        else:
            if "sprint_qualifying" in ev_format or "sprint_shootout" in ev_format:
                gp_sessions = ["FP1", "SQ", "Sprint", "Q", "R"]
            elif "sprint" in ev_format:
                gp_sessions = ["FP1", "Q", "FP2", "Sprint", "R"]
            else:
                gp_sessions = ["FP1", "FP2", "FP3", "Q", "R"]

            events.append(
                {
                    "display_name": ev_name,
                    "event_name": ev_name,
                    "is_testing": False,
                    "test_number": None,
                    "sessions": gp_sessions,
                }
            )

    return events


@st.cache_resource(show_spinner="Loading FastF1 session data...")
def load_f1_session(
    year: int,
    event_name: str,
    session_label: str,
    is_testing: bool,
    test_number: int | None,
) -> tuple[fastf1.core.Session, bool]:
    """
    Load either a Grand Prix session (get_session) or a Pre-Season Testing day
    (get_testing_session), falling back to offline cache if network is unreachable.
    """

    def _build_session() -> fastf1.core.Session:
        if is_testing:
            day_num = int(session_label.replace("Day", "").strip())
            return fastf1.get_testing_session(year, int(test_number or 1), day_num)
        return fastf1.get_session(year, event_name, session_label)

    try:
        fastf1.Cache.offline_mode(False)
        session = _build_session()
        session.load(laps=True, telemetry=True, weather=False, messages=False)
    except Exception:
        fastf1.Cache.offline_mode(True)
        session = _build_session()
        session.load(laps=True, telemetry=True, weather=False, messages=False)

    car_data_dict = getattr(session, "_car_data", None)
    has_telemetry = isinstance(car_data_dict, dict) and len(car_data_dict) > 0

    return session, has_telemetry


def _extract_selected_laps(
    selection_event: object,
    overview_df,
) -> list[tuple[str, int]]:
    """
    Extract (Driver, LapNumber) tuples from Streamlit's Plotly selection event,
    handling both dict-style and object-style PlotlyState returns as well as
    customdata and (curve_number, x) coordinates.
    """
    if selection_event is None:
        return []

    sel_obj = (
        selection_event.get("selection")
        if isinstance(selection_event, dict)
        else getattr(selection_event, "selection", None)
    )
    if sel_obj is None:
        return []

    points = (
        sel_obj.get("points", [])
        if isinstance(sel_obj, dict)
        else getattr(sel_obj, "points", [])
    )
    if not points:
        return []

    unique_drivers = list(overview_df["Driver"].unique())
    picked: list[tuple[str, int]] = []

    for pt in points:
        get_val = (
            (lambda k: pt.get(k))
            if isinstance(pt, dict)
            else (lambda k: getattr(pt, k, None))
        )

        custom = get_val("customdata")
        if isinstance(custom, (list, tuple)) and len(custom) >= 2:
            picked.append((str(custom[0]), int(custom[1])))
            continue

        c_num = get_val("curve_number")
        if c_num is None:
            c_num = get_val("curveNumber")
        x_val = get_val("x")

        if c_num is not None and x_val is not None:
            drv_idx = int(c_num) // 2
            if 0 <= drv_idx < len(unique_drivers):
                picked.append((str(unique_drivers[drv_idx]), int(round(float(x_val)))))

    return list(dict.fromkeys(picked))


def _reset_to_fastest_callback(defaults: list[str]) -> None:
    """Callback executed before widget instantiation to reset selected laps safely."""
    st.session_state["selected_lap_labels"] = list(defaults)
    st.session_state["last_chart_selection"] = []


# --- 1. SESSION SELECTOR BAR ---
with st.container(border=True):
    col_year, col_gp, col_sess = st.columns([1, 2.5, 1.5])

    years_list = list(range(2026, 2017, -1))
    with col_year:
        selected_year = st.selectbox(
            "Year",
            options=years_list,
            index=years_list.index(2022),
        )

    with col_gp:
        try:
            event_catalog = get_event_schedule_catalog(selected_year)
        except Exception as exc:
            st.error(f"Unable to load event schedule for {selected_year}: {exc}")
            st.stop()

        display_names = [str(ev["display_name"]) for ev in event_catalog]
        default_gp_idx = (
            display_names.index("Italian Grand Prix")
            if "Italian Grand Prix" in display_names
            else 0
        )
        selected_display_name = st.selectbox(
            "Event / Grand Prix",
            options=display_names,
            index=default_gp_idx,
        )
        selected_event = event_catalog[display_names.index(selected_display_name)]

    with col_sess:
        session_options = list(selected_event["sessions"])
        default_sess_idx = (
            session_options.index("FP2") if "FP2" in session_options else 0
        )
        selected_session_name = st.selectbox(
            "Session",
            options=session_options,
            index=default_sess_idx,
        )

try:
    session, has_telemetry = load_f1_session(
        selected_year,
        str(selected_event["event_name"]),
        selected_session_name,
        bool(selected_event["is_testing"]),
        selected_event["test_number"],  # type: ignore[arg-type]
    )
    available_drivers = sorted(session.laps["Driver"].dropna().unique().tolist())
except Exception as exc:
    st.error(
        f"Unable to load {selected_year} {selected_display_name} ({selected_session_name}).\n\nDetails: {exc}"
    )
    st.stop()

is_practice_or_test = bool(selected_event["is_testing"]) or selected_session_name in {
    "FP1",
    "FP2",
    "FP3",
}
is_race_session = selected_session_name in {"R", "Sprint"}

st.divider()

# --- 2. SINGLE LAP TELEMETRY ANALYSIS ---
st.subheader("Single Lap Telemetry Analysis")

if not has_telemetry:
    st.warning(
        f"Telemetry stream is unavailable for **{selected_year} {selected_display_name} ({selected_session_name})**. "
        "You can still inspect lap times below."
    )

ctrl_col1, ctrl_col2 = st.columns([3, 1])
with ctrl_col1:
    default_drvs = (
        [d for d in ["VER", "LEC", "SAI"] if d in available_drivers]
        or available_drivers[:2]
    )
    selected_drivers = st.multiselect(
        "Select Drivers",
        options=available_drivers,
        default=default_drvs,
    )
with ctrl_col2:
    include_pit = st.checkbox("Include In/Out Laps", value=False)

if selected_drivers:
    overview_df = get_drivers_laps_overview(
        session, selected_drivers, include_pit_laps=include_pit
    )

    if not overview_df.empty:
        all_lap_options = [
            f"{row['Driver']} - Lap {row['LapNumber']} ({row['LapTimeFormatted']})"
            for _, row in overview_df.iterrows()
        ]
        option_to_tuple = {
            f"{row['Driver']} - Lap {row['LapNumber']} ({row['LapTimeFormatted']})": (
                str(row["Driver"]),
                int(row["LapNumber"]),
            )
            for _, row in overview_df.iterrows()
        }
        tuple_to_option = {v: k for k, v in option_to_tuple.items()}

        fastest_defaults: list[str] = []
        for drv in selected_drivers:
            drv_sub = overview_df[overview_df["Driver"] == drv]
            if not drv_sub.empty:
                fastest_row = drv_sub.loc[drv_sub["LapTimeSeconds"].idxmin()]
                pair = (str(fastest_row["Driver"]), int(fastest_row["LapNumber"]))
                if pair in tuple_to_option:
                    fastest_defaults.append(tuple_to_option[pair])

        context_key = (
            selected_year,
            str(selected_event["event_name"]),
            selected_session_name,
            tuple(selected_drivers),
            include_pit,
        )
        if st.session_state.get("lap_context_key") != context_key:
            st.session_state["lap_context_key"] = context_key
            st.session_state["selected_lap_labels"] = list(fastest_defaults)
            st.session_state["last_chart_selection"] = []

        current_selected_pairs = [
            option_to_tuple[lbl]
            for lbl in st.session_state.get("selected_lap_labels", [])
            if lbl in option_to_tuple
        ]

        lap_selector_fig = build_interactive_lap_selector_fig(
            session, overview_df, selected_pairs=current_selected_pairs
        )

        selection_event = st.plotly_chart(
            lap_selector_fig,
            width="stretch",
            on_select="rerun",
            selection_mode=("points", "box", "lasso"),
            key="lap_scatter_selector",
        )

        picked_laps = _extract_selected_laps(selection_event, overview_df)
        picked_labels = [
            tuple_to_option[pair] for pair in picked_laps if pair in tuple_to_option
        ]

        if picked_labels != st.session_state.get("last_chart_selection", []):
            st.session_state["last_chart_selection"] = picked_labels
            if picked_labels:
                st.session_state["selected_lap_labels"] = list(picked_labels)

        st.session_state["selected_lap_labels"] = [
            lbl
            for lbl in st.session_state.get("selected_lap_labels", [])
            if lbl in option_to_tuple
        ]

        sel_col1, sel_col2 = st.columns([4.5, 1])
        with sel_col1:
            manual_labels = st.multiselect(
                "Selected Laps for Telemetry (click dots above or edit here)",
                options=all_lap_options,
                key="selected_lap_labels",
            )
        with sel_col2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            st.button(
                "Reset to Fastest Laps",
                width="stretch",
                on_click=_reset_to_fastest_callback,
                args=(fastest_defaults,),
            )

        final_selected_laps = [option_to_tuple[lbl] for lbl in manual_labels]

        if final_selected_laps and has_telemetry:
            with st.spinner("Computing telemetry comparison..."):
                try:
                    tel_fig = analyze_single_lap_telemetry(session, final_selected_laps)
                    st.plotly_chart(tel_fig, width="stretch")
                except Exception as exc:
                    st.error(f"Could not render telemetry for selected laps: {exc}")
        elif not final_selected_laps:
            st.info("Click on one or more lap dots in the chart above to display telemetry.")
    else:
        st.warning("No valid laps found for the selected drivers.")
else:
    st.info("Select at least one driver above to inspect laps.")

# --- 3. PRACTICE / TESTING ONLY: RACE PACE SIMULATION ANALYSIS (LONG RUNS) ---
if is_practice_or_test:
    st.divider()
    with st.expander("Race Pace Simulation Analysis (Long Runs)", expanded=False):
        pace_col1, pace_col2, pace_col3 = st.columns(3)
        with pace_col1:
            min_laps = st.number_input("Min Consecutive Laps", min_value=2, max_value=15, value=3)
        with pace_col2:
            slow_thresh = st.slider(
                "Slow Lap Threshold (s)", min_value=1.0, max_value=5.0, value=2.5, step=0.1
            )
        with pace_col3:
            show_trends = st.checkbox("Show Degradation Trendlines", value=True)

        laps_pace_df, summary_pace_df = analyze_race_pace(
            session=session,
            drivers=selected_drivers if selected_drivers else None,
            min_stint_laps=int(min_laps),
            slow_lap_threshold_sec=float(slow_thresh),
            include_slow_laps=True,
        )

        if not summary_pace_df.empty:
            st.dataframe(
                summary_pace_df.drop(columns=["MeanPaceSec"]),
                width="stretch",
                hide_index=True,
            )
            fig_pace, _ = plot_race_pace(
                session=session,
                laps_df=laps_pace_df,
                summary_df=summary_pace_df,
                show_trendlines=show_trends,
            )
            st.pyplot(fig_pace)
            plt.close(fig_pace)
        else:
            st.info("No long-run stints detected with the current filter thresholds.")

# --- 4. RACE ONLY: FULL RACE PACE, POSITIONS & TYRE STRATEGIES ---
if is_race_session:
    st.divider()
    st.subheader("Race Analysis & Strategy Overview")

    highlights = get_race_highlights(session)
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("1st Place", highlights["P1"])
    kpi2.metric("2nd Place", highlights["P2"])
    kpi3.metric("3rd Place", highlights["P3"])
    kpi4.metric("Fastest Lap", highlights["FastestLap"])

    tab_dist, tab_pos, tab_team, tab_tyre = st.tabs(
        [
            "Driver Laptimes Distribution",
            "Position Changes",
            "Team Pace Comparison",
            "Tyre Strategies",
        ]
    )

    with tab_dist:
        top_n_drivers = st.slider(
            "Number of Top Finishers to Display",
            min_value=5,
            max_value=20,
            value=10,
            step=1,
        )
        try:
            fig_dist = plot_driver_laptimes_distribution(session, top_n=top_n_drivers)
            st.pyplot(fig_dist)
            plt.close(fig_dist)
        except Exception as exc:
            st.error(f"Could not generate lap time distribution plot: {exc}")

    with tab_pos:
        try:
            fig_pos = plot_position_changes(session)
            st.pyplot(fig_pos)
            plt.close(fig_pos)
        except Exception as exc:
            st.error(f"Could not generate position changes plot: {exc}")

    with tab_team:
        try:
            fig_team = plot_team_pace_comparison(session)
            st.pyplot(fig_team)
            plt.close(fig_team)
        except Exception as exc:
            st.error(f"Could not generate team pace comparison plot: {exc}")

    with tab_tyre:
        try:
            fig_tyre = plot_tyre_strategies(session)
            st.pyplot(fig_tyre)
            plt.close(fig_tyre)
        except Exception as exc:
            st.error(f"Could not generate tyre strategy plot: {exc}")
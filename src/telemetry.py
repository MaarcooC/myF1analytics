"""
Single-lap telemetry comparison and interactive lap-selection utilities for myF1Analytics.
"""

from __future__ import annotations

import fastf1
import fastf1.plotting
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.pace import format_laptime


def _compute_cumulative_time(tel: pd.DataFrame, lap_time_sec: float) -> np.ndarray:
    """
    Compute cumulative elapsed time along track distance from Speed and Distance
    channels, normalized to match the exact official LapTime.
    """
    dist = tel["Distance"].to_numpy(dtype=float)
    speed_ms = np.maximum(tel["Speed"].to_numpy(dtype=float) / 3.6, 1.0)

    ds = np.diff(dist, prepend=dist[0])
    ds = np.maximum(ds, 0.0)
    dt = ds / speed_ms
    cum_time = np.cumsum(dt)

    if cum_time[-1] > 0:
        cum_time = cum_time * (lap_time_sec / cum_time[-1])

    return cum_time


def get_drivers_laps_overview(
    session: fastf1.core.Session,
    drivers: list[str],
    include_pit_laps: bool = False,
) -> pd.DataFrame:
    """
    Extract all valid laps for the selected drivers to populate the interactive
    lap-selector scatter plot.
    """
    if not drivers:
        return pd.DataFrame()

    laps = session.laps.pick_drivers(drivers).copy()
    laps = laps[laps["LapTime"].notna()].copy()

    if not include_pit_laps:
        laps = laps[laps["PitInTime"].isna() & laps["PitOutTime"].isna()].copy()

    if laps.empty:
        return pd.DataFrame()

    laps["LapTimeSeconds"] = laps["LapTime"].dt.total_seconds()
    laps["LapTimeFormatted"] = laps["LapTimeSeconds"].apply(format_laptime)
    laps["Compound"] = laps["Compound"].fillna("UNKNOWN").astype(str)
    laps["LapNumber"] = laps["LapNumber"].astype(int)

    return laps.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)


def build_interactive_lap_selector_fig(
    session: fastf1.core.Session,
    laps_df: pd.DataFrame,
    selected_pairs: list[tuple[str, int]] | None = None,
) -> go.Figure:
    """
    Build an interactive Plotly scatter chart of all laps for the selected drivers.
    Uses dragmode='zoom' + clickmode='event+select' so a single left-click on any dot
    immediately selects it (and Shift+Click selects multiple dots).
    """
    fig = go.Figure()
    selected_set = set(selected_pairs or [])

    for drv in laps_df["Driver"].unique():
        drv_laps = laps_df[laps_df["Driver"] == drv].reset_index(drop=True)
        try:
            color = fastf1.plotting.get_driver_color(drv, session=session)
        except Exception:
            color = "#38BDF8"

        # Background connecting line (non-interactive so it never steals dot clicks)
        fig.add_trace(
            go.Scatter(
                x=drv_laps["LapNumber"],
                y=drv_laps["LapTimeSeconds"],
                mode="lines",
                name=f"{drv}_line",
                showlegend=False,
                hoverinfo="skip",
                line=dict(width=1.2, color=color, dash="dot"),
            )
        )

        # Highlight currently active laps with a bright white ring
        line_widths = [
            2.5 if (drv, int(lap_n)) in selected_set else 1.0
            for lap_n in drv_laps["LapNumber"]
        ]
        line_colors = [
            "#FFFFFF" if (drv, int(lap_n)) in selected_set else "#111111"
            for lap_n in drv_laps["LapNumber"]
        ]
        marker_sizes = [
            13 if (drv, int(lap_n)) in selected_set else 10
            for lap_n in drv_laps["LapNumber"]
        ]

        # Interactive marker trace
        fig.add_trace(
            go.Scatter(
                x=drv_laps["LapNumber"],
                y=drv_laps["LapTimeSeconds"],
                mode="markers",
                name=drv,
                marker=dict(
                    size=marker_sizes,
                    color=color,
                    line=dict(width=line_widths, color=line_colors),
                ),
                customdata=np.stack(
                    [
                        drv_laps["Driver"],
                        drv_laps["LapNumber"],
                        drv_laps["LapTimeFormatted"],
                        drv_laps["Compound"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]} — Lap %{customdata[1]}</b><br>"
                    "Time: %{customdata[2]}<br>"
                    "Compound: %{customdata[3]}<extra></extra>"
                ),
            )
        )

    y_min, y_max = laps_df["LapTimeSeconds"].min(), laps_df["LapTimeSeconds"].max()
    tick_vals = np.linspace(y_min, y_max, num=6)
    tick_text = [format_laptime(val)[:-2] for val in tick_vals]

    fig.update_layout(
        template="plotly_dark",
        height=370,
        margin=dict(l=20, r=20, t=40, b=20),
        title=dict(
            text="Left-click a dot (or Shift+Click / Box-Select multiple dots) to inspect telemetry",
            font=dict(size=14),
        ),
        xaxis=dict(title="Lap Number", dtick=2, gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(
            title="Lap Time",
            tickmode="array",
            tickvals=tick_vals,
            ticktext=tick_text,
            gridcolor="rgba(255,255,255,0.08)",
        ),
        clickmode="event+select",
        dragmode="zoom",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return fig


def analyze_single_lap_telemetry(
    session: fastf1.core.Session,
    selected_laps: list[tuple[str, int]],
) -> go.Figure:
    """
    Load car telemetry for each (Driver, LapNumber) pair and generate a synchronized
    multi-channel comparison figure (Speed, Delta Time, Throttle, Brake, Gear)
    with circuit corner numbers mapped along the X-axis.
    """
    if not selected_laps:
        raise ValueError("Please select at least one lap to analyze telemetry.")

    lap_entries = []
    for drv, lap_num in selected_laps:
        drv_laps = session.laps.pick_drivers(drv)
        target = drv_laps[drv_laps["LapNumber"] == lap_num]
        if target.empty:
            continue
        lap_obj = target.iloc[0]
        tel = lap_obj.get_car_data().add_distance()
        lap_sec = float(lap_obj["LapTime"].total_seconds())
        cum_time = _compute_cumulative_time(tel, lap_sec)
        lap_entries.append(
            {
                "driver": drv,
                "lap_num": int(lap_num),
                "lap_obj": lap_obj,
                "tel": tel,
                "lap_sec": lap_sec,
                "cum_time": cum_time,
                "label": f"{drv} L{int(lap_num)} ({format_laptime(lap_sec)})",
            }
        )

    if not lap_entries:
        raise ValueError("Could not extract telemetry for the selected laps.")

    # Sort so the fastest selected lap becomes the reference for Delta Time
    lap_entries.sort(key=lambda item: item["lap_sec"])
    ref_entry = lap_entries[0]

    # Common 5 m distance grid so unified hover tooltips align across all drivers
    max_dist = min(float(entry["tel"]["Distance"].max()) for entry in lap_entries)
    common_dist = np.arange(0.0, max_dist, 5.0)
    ref_dist_raw = ref_entry["tel"]["Distance"].to_numpy(dtype=float)
    ref_time_grid = np.interp(common_dist, ref_dist_raw, ref_entry["cum_time"])

    fig = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.34, 0.18, 0.18, 0.15, 0.15],
        subplot_titles=(
            "Speed (km/h)",
            f"Delta Time vs {ref_entry['label']} (s)",
            "Throttle (%)",
            "Brake (%)",
            "Gear",
        ),
    )

    used_drivers: dict[str, int] = {}
    dashes = ["solid", "dash", "dot", "dashdot"]

    for entry in lap_entries:
        drv = entry["driver"]
        tel = entry["tel"]
        label = entry["label"]
        short_name = f"{drv} L{entry['lap_num']}"

        try:
            color = fastf1.plotting.get_driver_color(drv, session=session)
        except Exception:
            color = None

        dash_idx = used_drivers.get(drv, 0)
        dash = dashes[dash_idx % len(dashes)]
        used_drivers[drv] = dash_idx + 1

        raw_dist = tel["Distance"].to_numpy(dtype=float)

        entry_time_grid = np.interp(common_dist, raw_dist, entry["cum_time"])
        delta_grid = np.zeros_like(common_dist) if entry is ref_entry else (entry_time_grid - ref_time_grid)
        speed_grid = np.interp(common_dist, raw_dist, tel["Speed"].to_numpy(dtype=float))
        throttle_grid = np.interp(common_dist, raw_dist, tel["Throttle"].to_numpy(dtype=float))

        idx_nearest = np.clip(
            np.searchsorted(raw_dist, common_dist, side="right") - 1,
            0,
            len(raw_dist) - 1,
        )
        brake_raw = (
            tel["Brake"].to_numpy(dtype=float) * 100.0
            if tel["Brake"].max() <= 1
            else tel["Brake"].to_numpy(dtype=float)
        )
        brake_grid = brake_raw[idx_nearest]
        gear_grid = tel["nGear"].to_numpy(dtype=int)[idx_nearest]

        # 1. Speed (Top)
        fig.add_trace(
            go.Scatter(
                x=common_dist,
                y=speed_grid,
                name=label,
                legendgroup=label,
                line=dict(color=color, width=2.2, dash=dash),
                hovertemplate=f"{short_name}: <b>%{{y:.1f}} km/h</b><extra></extra>",
            ),
            row=1,
            col=1,
        )

        # 2. Delta Time (Below Speed)
        fig.add_trace(
            go.Scatter(
                x=common_dist,
                y=delta_grid,
                name=short_name,
                legendgroup=label,
                showlegend=False,
                line=dict(color=color, width=2, dash=dash),
                hovertemplate=f"{short_name}: <b>%{{y:+.3f}} s</b><extra></extra>",
            ),
            row=2,
            col=1,
        )

        # 3. Throttle
        fig.add_trace(
            go.Scatter(
                x=common_dist,
                y=throttle_grid,
                name=short_name,
                legendgroup=label,
                showlegend=False,
                line=dict(color=color, width=1.8, dash=dash),
                hovertemplate=f"{short_name}: <b>%{{y:.0f}}%</b><extra></extra>",
            ),
            row=3,
            col=1,
        )

        # 4. Brake
        fig.add_trace(
            go.Scatter(
                x=common_dist,
                y=brake_grid,
                name=short_name,
                legendgroup=label,
                showlegend=False,
                line=dict(color=color, width=1.8, dash=dash),
                hovertemplate=f"{short_name}: <b>%{{y:.0f}}%</b><extra></extra>",
            ),
            row=4,
            col=1,
        )

        # 5. Gear
        fig.add_trace(
            go.Scatter(
                x=common_dist,
                y=gear_grid,
                name=short_name,
                legendgroup=label,
                showlegend=False,
                line=dict(color=color, width=1.8, dash=dash),
                hovertemplate=f"{short_name}: <b>Gear %{{y:.0f}}</b><extra></extra>",
            ),
            row=5,
            col=1,
        )

    # Map circuit corner numbers onto the X-axis and draw vertical corner reference lines
    corner_tick_vals: list[float] = []
    corner_tick_text: list[str] = []
    try:
        circuit_info = session.get_circuit_info()
        if circuit_info is not None and not circuit_info.corners.empty:
            corners_df = circuit_info.corners.copy()
            corners_df = corners_df[corners_df["Distance"] <= max_dist]
            for _, c_row in corners_df.iterrows():
                c_dist = float(c_row["Distance"])
                c_num = int(c_row["Number"])
                c_letter = str(c_row["Letter"]) if pd.notna(c_row["Letter"]) else ""
                c_label = f"T{c_num}{c_letter}"
                corner_tick_vals.append(c_dist)
                corner_tick_text.append(c_label)

                fig.add_vline(
                    x=c_dist,
                    line_width=1,
                    line_dash="dot",
                    line_color="rgba(255, 255, 255, 0.14)",
                )
    except Exception:
        pass

    fig.update_layout(
        template="plotly_dark",
        height=890,
        margin=dict(l=30, r=20, t=55, b=35),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    if corner_tick_vals:
        fig.update_xaxes(
            title_text="Corner Number",
            tickmode="array",
            tickvals=corner_tick_vals,
            ticktext=corner_tick_text,
            hoverformat=".0f",
            row=5,
            col=1,
        )
    else:
        fig.update_xaxes(
            title_text="Track Distance (m)",
            hoverformat=".0f",
            row=5,
            col=1,
        )

    fig.update_yaxes(zeroline=True, zerolinecolor="rgba(255,255,255,0.3)", row=2, col=1)

    return fig
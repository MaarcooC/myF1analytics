"""
Race pace analysis and visualization module for F1 Free Practice sessions.
"""

from __future__ import annotations

import fastf1
import fastf1.plotting
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd


def format_laptime(seconds: float) -> str:
    """Convert lap time in seconds (e.g. 85.432) to 'M:SS.mmm' format."""
    if pd.isna(seconds) or seconds <= 0:
        return "-"
    minutes = int(seconds // 60)
    rem_seconds = seconds % 60
    return f"{minutes}:{rem_seconds:06.3f}"


def _format_axis_laptime(seconds: float, _pos: float | None = None) -> str:
    """Format Y-axis tick values as 'M:SS.s'."""
    if pd.isna(seconds) or seconds <= 0:
        return ""
    minutes = int(seconds // 60)
    rem_seconds = seconds % 60
    return f"{minutes}:{rem_seconds:04.1f}"


def analyze_race_pace(
    session: fastf1.core.Session,
    drivers: list[str] | None = None,
    min_stint_laps: int = 3,
    slow_lap_threshold_sec: float = 2.5,
    min_delta_from_session_best: float = 2.0,
    include_slow_laps: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract and analyze race pace simulations (long runs) from a Free Practice session.

    Parameters
    ----------
    session : fastf1.core.Session
        Loaded FastF1 session object (auto-loads lap data if not already loaded).
    drivers : list[str] | None, optional
        List of driver abbreviations (e.g. ['VER', 'LEC']) or numbers.
        If None, analyzes all drivers in the session.
    min_stint_laps : int, optional
        Minimum number of consecutive representative laps required to qualify a stint
        as a race pace run.
    slow_lap_threshold_sec : float, optional
        Maximum delta (in seconds) above the stint's median pace for a lap to be
        considered representative (filters out traffic, cool-down laps, and mistakes).
    min_delta_from_session_best : float, optional
        Minimum delta (in seconds) slower than the overall session fastest lap
        required for a stint to be considered a high-fuel race simulation rather than
        a low-fuel qualifying simulation.
    include_slow_laps : bool, optional
        If True, slow/outlier laps within valid long-run stints are retained in `laps_df`
        with `IsRepresentative = False` so they can be plotted distinctly (e.g. as 'X').

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        - laps_df: Processed lap-by-lap DataFrame for all detected long runs.
        - summary_df: Aggregated stint metrics per driver (MeanPace, MedianPace,
          BestLap, StdDev, DegradationPerLap, ValidLaps, Compound).
    """
    # Auto-load lap data if not already loaded in the session object
    try:
        all_laps = session.laps.copy()
    except fastf1.core.DataNotLoadedError:
        session.load(telemetry=False)
        all_laps = session.laps.copy()

    if all_laps.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Compute overall session fastest lap as low-fuel qualifying benchmark
    valid_session_times = all_laps["LapTime"].dropna().dt.total_seconds()
    session_best_sec = (
        float(valid_session_times.min()) if not valid_session_times.empty else 0.0
    )

    # Filter specific drivers if requested
    laps = all_laps.pick_drivers(drivers).copy() if drivers else all_laps.copy()

    # Exclude pit-in and pit-out laps and laps without a valid LapTime
    laps = laps[
        laps["PitOutTime"].isna()
        & laps["PitInTime"].isna()
        & laps["LapTime"].notna()
    ].copy()

    if laps.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Convert LapTime to float seconds
    laps["LapTimeSeconds"] = laps["LapTime"].dt.total_seconds()

    # Exclude only major track interruptions (SC='4', VSC='5'/'6'/'7', Red Flag='5').
    # Keep green ('1') and minor local yellow ('2') / deleted laps so genuine
    # race-pace laps are evaluated strictly by their pace delta.
    major_disruption_codes = ("4", "5", "6", "7")
    if "TrackStatus" in laps.columns:
        track_status_str = laps["TrackStatus"].astype(str)
        is_major_disruption = track_status_str.apply(
            lambda s: any(code in s for code in major_disruption_codes)
        )
        laps = laps[~is_major_disruption].copy()

    # Sort chronologically per driver and compute stint lap progression
    laps = laps.sort_values(["Driver", "Stint", "LapNumber"]).reset_index(drop=True)
    laps["StintLapNumber"] = laps.groupby(["Driver", "Stint"]).cumcount() + 1

    processed_laps: list[pd.DataFrame] = []
    summary_rows: list[dict] = []

    for (drv, stint), stint_df in laps.groupby(["Driver", "Stint"], sort=False):
        stint_df = stint_df.copy()

        # Use median lap time as baseline to avoid skew from a single outlier lap
        median_pace = stint_df["LapTimeSeconds"].median()
        stint_df["IsRepresentative"] = (
            stint_df["LapTimeSeconds"] <= (median_pace + slow_lap_threshold_sec)
        )

        rep_laps = stint_df[stint_df["IsRepresentative"]]

        # 1. Require at least `min_stint_laps` total representative laps
        if len(rep_laps) < min_stint_laps:
            continue

        # 2. Require at least `min_stint_laps` CONSECUTIVE representative laps
        # (filters out push-cool-push qualifying runs while keeping short 3-lap high-fuel stints)
        max_consecutive = (
            stint_df["IsRepresentative"]
            .groupby((~stint_df["IsRepresentative"]).cumsum())
            .sum()
            .max()
        )
        if max_consecutive < min_stint_laps:
            continue

        # 3. Discard low-fuel qualifying simulations (too close to session best)
        med_sec = float(rep_laps["LapTimeSeconds"].median())
        if (
            session_best_sec > 0
            and (med_sec - session_best_sec) < min_delta_from_session_best
        ):
            continue

        # Add human-readable M:SS.mmm column
        stint_df["LapTimeFormatted"] = stint_df["LapTimeSeconds"].apply(format_laptime)

        if include_slow_laps:
            processed_laps.append(stint_df)
        else:
            processed_laps.append(rep_laps.copy())

        # Compute summary metrics on representative laps only
        mean_sec = float(rep_laps["LapTimeSeconds"].mean())
        best_sec = float(rep_laps["LapTimeSeconds"].min())
        std_sec = float(rep_laps["LapTimeSeconds"].std()) if len(rep_laps) > 1 else 0.0

        # Estimate linear tyre degradation (seconds per lap) across StintLapNumber
        if len(rep_laps) >= 2:
            slope, _ = np.polyfit(
                rep_laps["StintLapNumber"].to_numpy(dtype=float),
                rep_laps["LapTimeSeconds"].to_numpy(dtype=float),
                deg=1,
            )
            deg_per_lap = float(slope)
        else:
            deg_per_lap = 0.0

        # Determine primary tyre compound used in the stint
        compound = (
            str(rep_laps["Compound"].mode().iloc[0])
            if "Compound" in rep_laps.columns and not rep_laps["Compound"].dropna().empty
            else "UNKNOWN"
        )

        summary_rows.append(
            {
                "Driver": drv,
                "Stint": int(stint),
                "Compound": compound,
                "ValidLaps": int(len(rep_laps)),
                "MeanPace": format_laptime(mean_sec),
                "MedianPace": format_laptime(med_sec),
                "BestLap": format_laptime(best_sec),
                "StdDev": round(std_sec, 3),
                "DegradationPerLap": round(deg_per_lap, 3),
                "MeanPaceSec": round(mean_sec, 3),
            }
        )

    if not processed_laps:
        return pd.DataFrame(), pd.DataFrame()

    laps_df = pd.concat(processed_laps, ignore_index=True)
    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(["MeanPaceSec", "Driver", "Stint"])
        .reset_index(drop=True)
    )

    return laps_df, summary_df


def plot_race_pace(
    session: fastf1.core.Session,
    laps_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    show_trendlines: bool = False,
    figsize: tuple[int, int] = (13, 6),
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot race pace stints with M:SS.s Y-axis formatting, official driver styling,
    and optional linear degradation trendlines.

    Parameters
    ----------
    session : fastf1.core.Session
        FastF1 session object used for driver colors and title metadata.
    laps_df : pd.DataFrame
        Lap-level DataFrame returned by `analyze_race_pace`.
    summary_df : pd.DataFrame
        Stint summary DataFrame returned by `analyze_race_pace`.
    show_trendlines : bool, optional
        If True, overlays linear degradation trendlines for each stint.
    figsize : tuple[int, int], optional
        Matplotlib figure dimensions.

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
        The generated Matplotlib Figure and Axes objects.
    """
    if laps_df.empty or summary_df.empty:
        raise ValueError("No valid long-run data available to plot.")

    fastf1.plotting.setup_mpl(color_scheme="fastf1")

    fig, ax = plt.subplots(figsize=figsize)

    # Track line styles per driver when multiple long runs exist
    driver_stint_counts: dict[str, int] = {}
    stint_linestyles = ["-", "--", "-.", ":"]

    for _, row in summary_df.iterrows():
        drv = row["Driver"]
        stint = row["Stint"]
        compound = row["Compound"]
        mean_pace_str = row["MeanPace"]
        deg = row["DegradationPerLap"]

        stint_laps = laps_df[
            (laps_df["Driver"] == drv) & (laps_df["Stint"] == stint)
        ].sort_values("StintLapNumber")

        rep_laps = stint_laps[stint_laps["IsRepresentative"]]
        slow_laps = stint_laps[~stint_laps["IsRepresentative"]]

        # Retrieve official driver color via FastF1
        try:
            style = fastf1.plotting.get_driver_style(
                identifier=drv,
                style=["color"],
                session=session,
            )
            color = style["color"]
        except Exception:
            color = None

        idx = driver_stint_counts.get(drv, 0)
        linestyle = stint_linestyles[idx % len(stint_linestyles)]
        driver_stint_counts[drv] = idx + 1

        label = (
            f"{drv} (S{stint} - {compound} | Avg: {mean_pace_str} | {deg:+.3f}s/lap)"
        )

        # Plot representative laps connected by a line
        ax.plot(
            rep_laps["StintLapNumber"],
            rep_laps["LapTimeSeconds"],
            marker="o",
            markersize=5.5,
            linewidth=2.0,
            linestyle=linestyle,
            color=color,
            label=label,
        )

        # Plot outlier/slow laps as 'X' markers without connecting lines
        if not slow_laps.empty:
            ax.scatter(
                slow_laps["StintLapNumber"],
                slow_laps["LapTimeSeconds"],
                marker="x",
                s=55,
                linewidths=1.8,
                color=color,
                alpha=0.85,
                zorder=4,
            )

        # Optional linear degradation trendline
        if show_trendlines and len(rep_laps) >= 2:
            x_vals = rep_laps["StintLapNumber"].to_numpy(dtype=float)
            y_vals = rep_laps["LapTimeSeconds"].to_numpy(dtype=float)
            slope, intercept = np.polyfit(x_vals, y_vals, deg=1)
            ax.plot(
                x_vals,
                slope * x_vals + intercept,
                linestyle=":",
                linewidth=1.3,
                color=color,
                alpha=0.75,
            )

    # Format Y-axis ticks as M:SS.s and force integer X-axis lap numbers
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(_format_axis_laptime))
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    event_name = getattr(session.event, "EventName", "Grand Prix")
    year = getattr(session.event, "EventDate", None)
    year_str = f"{year.year} " if year is not None else ""

    ax.set_title(
        f"{year_str}{event_name} - {session.name} Race Pace Simulation",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Stint Lap Number", fontsize=11)
    ax.set_ylabel("Lap Time", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=True,
        fontsize=9,
    )

    plt.tight_layout()
    return fig, ax
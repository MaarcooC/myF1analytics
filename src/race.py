"""
Full-race visualization suite for myF1Analytics:
- Driver Laptimes Distribution (Violin + Swarm plot for top finishers)
- Position Changes over the race
- Team Pace Comparison (Boxplot ranked by median pace)
- Tyre Strategies (Horizontal stint bars by finishing order)
"""

from __future__ import annotations

import fastf1
import fastf1.plotting
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _apply_dark_theme(fig: plt.Figure, ax: plt.Axes) -> None:
    """Apply consistent dark background styling matching the Streamlit dark theme."""
    bg_color = "#0E1117"
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)
    ax.tick_params(colors="#E5E7EB")
    ax.xaxis.label.set_color("#E5E7EB")
    ax.yaxis.label.set_color("#E5E7EB")
    ax.title.set_color("#FFFFFF")
    for spine in ax.spines.values():
        spine.set_color("#374151")


def get_race_highlights(session: fastf1.core.Session) -> dict[str, str]:
    """Extract podium finishers and fastest lap summary for quick KPI cards."""
    highlights = {
        "P1": "N/A",
        "P2": "N/A",
        "P3": "N/A",
        "FastestLap": "N/A",
    }

    try:
        results = session.results
        if results is not None and not results.empty:
            for pos, key in [(1, "P1"), (2, "P2"), (3, "P3")]:
                row = results[results["Position"] == pos]
                if not row.empty:
                    abb = str(row.iloc[0]["Abbreviation"])
                    team = str(row.iloc[0]["TeamName"])
                    highlights[key] = f"{abb} ({team})"
    except Exception:
        pass

    try:
        fastest = session.laps.pick_fastest()
        if fastest is not None and pd.notna(fastest["LapTime"]):
            total_sec = fastest["LapTime"].total_seconds()
            mins = int(total_sec // 60)
            secs = total_sec % 60
            highlights["FastestLap"] = (
                f"{fastest['Driver']} — {mins}:{secs:06.3f} (L{int(fastest['LapNumber'])})"
            )
    except Exception:
        pass

    return highlights


def plot_driver_laptimes_distribution(
    session: fastf1.core.Session, top_n: int = 10
) -> plt.Figure:
    """
    Violin + Swarm plot of quick lap time distributions for the top N finishers,
    colored by driver and tyre compound.
    """
    fastf1.plotting.setup_mpl(mpl_timedelta_support=False, color_scheme="fastf1")

    finishers = list(session.drivers[:top_n])
    driver_laps = session.laps.pick_drivers(finishers).pick_quicklaps().reset_index(drop=True)
    driver_laps["LapTime(s)"] = driver_laps["LapTime"].dt.total_seconds()

    finishing_order = []
    for drv_num in finishers:
        try:
            abb = session.get_driver(drv_num)["Abbreviation"]
            if abb in driver_laps["Driver"].values and abb not in finishing_order:
                finishing_order.append(abb)
        except Exception:
            continue

    fig, ax = plt.subplots(figsize=(11, 5.2))
    _apply_dark_theme(fig, ax)

    driver_palette = fastf1.plotting.get_driver_color_mapping(session=session)
    compound_palette = fastf1.plotting.get_compound_mapping(session=session)
    present_compounds = [
        c for c in ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
        if c in driver_laps["Compound"].dropna().unique()
    ]

    sns.violinplot(
        data=driver_laps,
        x="Driver",
        y="LapTime(s)",
        hue="Driver",
        inner=None,
        density_norm="area",
        order=finishing_order,
        palette=driver_palette,
        legend=False,
        ax=ax,
    )

    sns.swarmplot(
        data=driver_laps,
        x="Driver",
        y="LapTime(s)",
        order=finishing_order,
        hue="Compound",
        palette=compound_palette,
        hue_order=present_compounds if present_compounds else None,
        linewidth=0,
        size=4.5,
        ax=ax,
    )

    ax.set_xlabel("Driver (Finishing Order)")
    ax.set_ylabel("Lap Time (s)")
    ax.set_title(
        f"{session.event.year} {session.event['EventName']} — Top {len(finishing_order)} Lap Time Distributions",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.18, color="#FFFFFF")
    if ax.get_legend() is not None:
        ax.legend(title="Compound", frameon=True, facecolor="#1F2937", edgecolor="#374151")
    sns.despine(left=True, bottom=True)
    plt.tight_layout()
    return fig


def plot_position_changes(session: fastf1.core.Session) -> plt.Figure:
    """Plot each driver's race position at the end of every lap."""
    fastf1.plotting.setup_mpl(mpl_timedelta_support=False, color_scheme="fastf1")

    fig, ax = plt.subplots(figsize=(11, 5.6))
    _apply_dark_theme(fig, ax)

    max_pos = 20
    for drv in session.drivers:
        drv_laps = session.laps.pick_drivers(drv)
        if drv_laps.empty or drv_laps["Position"].isna().all():
            continue

        abb = str(drv_laps["Driver"].iloc[0])
        max_pos = max(max_pos, int(drv_laps["Position"].max()))
        try:
            style = fastf1.plotting.get_driver_style(
                identifier=abb,
                style=["color", "linestyle"],
                session=session,
            )
        except Exception:
            style = {}

        ax.plot(
            drv_laps["LapNumber"],
            drv_laps["Position"],
            label=abb,
            linewidth=1.8,
            **style,
        )

    ax.set_ylim([max_pos + 0.5, 0.5])
    ax.set_yticks([1, 5, 10, 15, 20])
    ax.set_xlabel("Lap Number")
    ax.set_ylabel("Position")
    ax.set_title(
        f"{session.event.year} {session.event['EventName']} — Position Changes",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.15, color="#FFFFFF")
    ax.legend(
        bbox_to_anchor=(1.01, 1.0),
        loc="upper left",
        frameon=True,
        facecolor="#1F2937",
        edgecolor="#374151",
        fontsize=8.5,
    )
    plt.tight_layout()
    return fig


def plot_team_pace_comparison(session: fastf1.core.Session) -> plt.Figure:
    """Rank teams from fastest to slowest median quick-lap pace using boxplots."""
    fastf1.plotting.setup_mpl(mpl_timedelta_support=False, color_scheme="fastf1")

    laps = session.laps.pick_quicklaps()
    transformed_laps = laps.copy()
    transformed_laps["LapTime (s)"] = laps["LapTime"].dt.total_seconds()
    transformed_laps = transformed_laps.dropna(subset=["Team", "LapTime (s)"])

    team_order = (
        transformed_laps[["Team", "LapTime (s)"]]
        .groupby("Team")
        .median()["LapTime (s)"]
        .sort_values()
        .index
    )

    team_palette = {}
    for team in team_order:
        try:
            team_palette[team] = fastf1.plotting.get_team_color(team, session=session)
        except Exception:
            team_palette[team] = "#6B7280"

    fig, ax = plt.subplots(figsize=(11, 5.4))
    _apply_dark_theme(fig, ax)

    sns.boxplot(
        data=transformed_laps,
        x="Team",
        y="LapTime (s)",
        hue="Team",
        order=team_order,
        palette=team_palette,
        legend=False,
        whiskerprops={"color": "#E5E7EB"},
        boxprops={"edgecolor": "#E5E7EB"},
        medianprops={"color": "#111827", "linewidth": 2},
        capprops={"color": "#E5E7EB"},
        ax=ax,
    )

    ax.set_title(
        f"{session.event.year} {session.event['EventName']} — Team Pace Comparison (Median Quick Laps)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set(xlabel=None)
    ax.set_ylabel("Lap Time (s)")
    ax.grid(axis="y", linestyle="--", alpha=0.18, color="#FFFFFF")
    plt.xticks(rotation=20, ha="right")
    sns.despine(left=True, bottom=True)
    plt.tight_layout()
    return fig


def plot_tyre_strategies(session: fastf1.core.Session) -> plt.Figure:
    """Plot horizontal stint bars for all drivers ordered by finishing classification."""
    fastf1.plotting.setup_mpl(mpl_timedelta_support=False, color_scheme="fastf1")

    laps = session.laps
    drivers = [session.get_driver(driver)["Abbreviation"] for driver in session.drivers]

    stints = (
        laps[["Driver", "Stint", "Compound", "LapNumber"]]
        .groupby(["Driver", "Stint", "Compound"], dropna=False)
        .count()
        .reset_index()
        .rename(columns={"LapNumber": "StintLength"})
    )

    fig, ax = plt.subplots(figsize=(10, 7.2))
    _apply_dark_theme(fig, ax)

    used_compounds: set[str] = set()

    for driver in drivers:
        driver_stints = stints.loc[stints["Driver"] == driver].sort_values("Stint")
        previous_stint_end = 0
        for _, row in driver_stints.iterrows():
            compound = str(row["Compound"]) if pd.notna(row["Compound"]) else "UNKNOWN"
            used_compounds.add(compound)
            try:
                compound_color = fastf1.plotting.get_compound_color(
                    compound, session=session
                )
            except Exception:
                compound_color = "#6B7280"

            ax.barh(
                y=driver,
                width=row["StintLength"],
                left=previous_stint_end,
                color=compound_color,
                edgecolor="#111827",
                linewidth=1.1,
                fill=True,
            )
            previous_stint_end += row["StintLength"]

    ax.set_title(
        f"{session.event.year} {session.event['EventName']} — Tyre Strategies",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Lap Number")
    ax.grid(False)
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    # Add clear legend for tyre compounds used in this race
    legend_handles = []
    for comp in ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]:
        if comp in used_compounds:
            try:
                c_col = fastf1.plotting.get_compound_color(comp, session=session)
            except Exception:
                c_col = "#6B7280"
            legend_handles.append(mpatches.Patch(color=c_col, label=comp))

    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            frameon=True,
            facecolor="#1F2937",
            edgecolor="#374151",
        )

    plt.tight_layout()
    return fig
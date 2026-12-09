import matplotlib.pyplot as plt
import fastf1
import fastf1.plotting


def plot_multi_lap_telemetry(
    session: fastf1.core.Session,
    selections: list[tuple[str, str | int]],
    extra_channels: list[str] | None = None,
    max_laps: int = 4,
) -> tuple[plt.Figure, list[plt.Axes]]:
    """
    Plot overlaid speed telemetry with circuit corner markers for up to 4 laps
    across one or more drivers, with optional synchronized subplots below for
    Throttle, Brake, and Gear (nGear).

    Args:
        session: Loaded FastF1 Session object (telemetry must be loaded).
        selections: List of tuples (driver_code, lap_selector), where:
            - driver_code: 3-letter driver abbreviation (e.g., 'VER', 'LEC').
            - lap_selector: 'fastest' for the driver's fastest lap, or an int
              for a specific lap number (e.g., 14).
        extra_channels: Optional list of additional telemetry channels to plot
            below the speed chart. Supported values: 'Throttle', 'Brake', 'nGear'
            (also accepts lowercase aliases: 'throttle', 'brake', 'gear', 'gears').
        max_laps: Maximum number of overlaid laps allowed for readability (default: 4).

    Returns:
        Tuple containing the Matplotlib (fig, axes_list) objects.
    """
    if not selections:
        raise ValueError("At least one (driver, lap) selection must be provided.")

    if len(selections) > max_laps:
        raise ValueError(
            f"Too many laps selected ({len(selections)}). Maximum allowed is {max_laps}."
        )

    # Normalize and validate requested extra channels
    channel_map = {
        "throttle": ("Throttle", "Throttle (%)", [-5, 105]),
        "brake": ("Brake", "Brake (0/1)", [-0.1, 1.1]),
        "ngear": ("nGear", "Gear", [0, 9]),
        "gear": ("nGear", "Gear", [0, 9]),
        "gears": ("nGear", "Gear", [0, 9]),
    }

    normalized_channels: list[tuple[str, str, list[float]]] = []
    if extra_channels:
        for ch in extra_channels:
            key = ch.strip().lower()
            if key not in channel_map:
                raise ValueError(
                    f"Unsupported channel '{ch}'. Choose from: Throttle, Brake, nGear."
                )
            normalized_channels.append(channel_map[key])

    # Enable FastF1 dark theme and timedelta support
    fastf1.plotting.setup_mpl(mpl_timedelta_support=True, color_scheme="fastf1")

    # Configure figure height and subplot height ratios (Speed gets 3x height)
    num_subplots = 1 + len(normalized_channels)
    height_ratios = [3] + [1] * len(normalized_channels)
    fig_height = 6 + 2.2 * len(normalized_channels)

    fig, axes = plt.subplots(
        nrows=num_subplots,
        ncols=1,
        figsize=(12, fig_height),
        sharex=True,
        gridspec_kw={"height_ratios": height_ratios},
    )

    # Ensure axes is always a list even when num_subplots == 1
    if num_subplots == 1:
        axes = [axes]
    else:
        axes = list(axes)

    ax_speed = axes[0]

    global_v_min = float("inf")
    global_v_max = float("-inf")

    line_styles = ["-", "--", "-.", ":"]
    used_colors: dict[str, int] = {}

    for driver, lap_selector in selections:
        driver_laps = session.laps.pick_drivers(driver)

        if driver_laps.empty:
            raise ValueError(f"No laps found for driver '{driver}' in this session.")

        if lap_selector == "fastest":
            target_lap = driver_laps.pick_fastest()
            lap_desc = "Fastest"
        elif isinstance(lap_selector, int):
            matching_laps = driver_laps[driver_laps["LapNumber"] == lap_selector]
            if matching_laps.empty:
                raise ValueError(f"Lap {lap_selector} not found for driver '{driver}'.")
            target_lap = matching_laps.iloc[0]
            lap_desc = f"Lap {lap_selector}"
        else:
            raise ValueError(
                f"Invalid lap selector '{lap_selector}'. Use 'fastest' or an integer lap number."
            )

        # Extract car telemetry and compute track distance in meters
        car_data = target_lap.get_car_data().add_distance()

        global_v_min = min(global_v_min, car_data["Speed"].min())
        global_v_max = max(global_v_max, car_data["Speed"].max())

        # Resolve team color and assign distinct linestyle if needed
        team_color = fastf1.plotting.get_team_color(target_lap["Team"], session=session)
        color_count = used_colors.get(team_color, 0)
        linestyle = line_styles[color_count % len(line_styles)]
        used_colors[team_color] = color_count + 1

        # Format lap time cleanly
        lap_time = target_lap["LapTime"]
        if hasattr(lap_time, "total_seconds") and str(lap_time) != "NaT":
            total_sec = lap_time.total_seconds()
            mins = int(total_sec // 60)
            secs = total_sec % 60
            time_str = f"{mins}:{secs:06.3f}"
        else:
            time_str = "No Time"

        label = f"{driver} ({lap_desc} - {time_str})"

        # Plot primary Speed trace
        ax_speed.plot(
            car_data["Distance"],
            car_data["Speed"],
            color=team_color,
            linestyle=linestyle,
            linewidth=1.8,
            label=label,
        )

        # Plot requested extra telemetry channels
        for idx, (col_name, _, _) in enumerate(normalized_channels, start=1):
            y_data = car_data[col_name]
            # Convert boolean Brake channel to integer (0 or 1) for clean plotting
            if col_name == "Brake":
                y_data = y_data.astype(int)

            # Use step plot for discrete channels (Brake, nGear) for sharper transitions
            if col_name in ("Brake", "nGear"):
                axes[idx].step(
                    car_data["Distance"],
                    y_data,
                    where="post",
                    color=team_color,
                    linestyle=linestyle,
                    linewidth=1.4,
                )
            else:
                axes[idx].plot(
                    car_data["Distance"],
                    y_data,
                    color=team_color,
                    linestyle=linestyle,
                    linewidth=1.4,
                )

    # Overlay circuit corner lines across all subplots
    circuit_info = session.get_circuit_info()
    corner_distances = circuit_info.corners["Distance"]

    ax_speed.vlines(
        x=corner_distances,
        ymin=global_v_min - 20,
        ymax=global_v_max + 20,
        linestyles="dotted",
        colors="grey",
        alpha=0.7,
    )

    for _, corner in circuit_info.corners.iterrows():
        txt = f"{corner['Number']}{corner['Letter']}"
        ax_speed.text(
            corner["Distance"],
            global_v_min - 30,
            txt,
            va="center_baseline",
            ha="center",
            size="small",
            color="lightgrey",
        )

    # Configure Speed subplot
    event_name = session.event["EventName"]
    session_name = session.name
    year = session.event.year

    ax_speed.set_title(
        f"{year} {event_name} - {session_name} | Telemetry Comparison", pad=15
    )
    ax_speed.set_ylabel("Speed (km/h)")
    ax_speed.set_ylim([global_v_min - 40, global_v_max + 20])
    ax_speed.grid(axis="y", linestyle="--", alpha=0.2)
    ax_speed.legend(loc="upper right", framealpha=0.8)

    # Configure extra subplots (labels, y-limits, corner guides)
    for idx, (col_name, y_label, y_lims) in enumerate(normalized_channels, start=1):
        ax_sub = axes[idx]
        ax_sub.vlines(
            x=corner_distances,
            ymin=y_lims[0],
            ymax=y_lims[1],
            linestyles="dotted",
            colors="grey",
            alpha=0.5,
        )
        ax_sub.set_ylabel(y_label)
        ax_sub.set_ylim(y_lims)
        ax_sub.grid(axis="y", linestyle="--", alpha=0.2)
        if col_name == "nGear":
            ax_sub.set_yticks(range(1, 9))
        elif col_name == "Brake":
            ax_sub.set_yticks([0, 1])
            ax_sub.set_yticklabels(["Off", "On"])

    # Set X-axis label only on the bottom-most subplot
    axes[-1].set_xlabel("Distance (m)")

    plt.tight_layout()
    return fig, axes
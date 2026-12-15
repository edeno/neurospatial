"""Aery Jones et al. (2026): mouse MEC and CA1 on an X-maze (DANDI 001701).

What was recorded: Neuropixels units in medial entorhinal cortex (six mice,
one Neuropixels 1.0 probe) or in medial entorhinal cortex and dorsal
hippocampus (six mice, two 4-shank Neuropixels 2.0 probes) while the mice
learned to pair reward locations on an X-shaped maze. Before each trial a
door opened to "either the northwest or southwest arm" (the sample arm); once
the mouse took a small reward there, "the doors opened to both the northeast
and southeast arms" (the choice arms). The matching arm was rewarded on days
1 to 10 (match-to-sample) and the opposite arm on days 11 to 20
(nonmatch-to-sample), 100 trials a day with "the sample arm switching every
ten trials" (the paper's Results and Methods). Position and head direction
come from green and red LEDs on the headstage holder, filmed from above and
labelled with DeepLabCut.

Sessions are DANDI 001701's 218 files (version 0.260120.0303, CC-BY-4.0), one
per mouse and day, 13 to 104 MB, 6.2 GB in all. A session id is the file's
name up to ``_behavior+ecephys``; its ``DY<nn>`` is the day on the X-maze.
The default session, ``sub-BaggySweatpants_ses-BaggySweatpants-DY07-g1``, is
a one-probe mouse on a match-to-sample day: 402 units, 276 of them in medial
entorhinal cortex.

Sources read: DANDI 001701's metadata and all 218 files; the paper (Aery
Jones, Low, Cho & Giocomo 2026, Nature Neuroscience,
https://doi.org/10.1038/s41593-026-02232-0), whose Data availability names
this dandiset; and the authors' code
(https://github.com/emilyasterjones/AeryJones_2025, GPL-3.0, read to learn
how the files were written; none of it is used here).

What the loader converts:

- positions: the file's ``position`` series as stored, in cm (its unit is
  "centimeters"), "(0,0) is bottom left corner". Sample times are the
  series' starting time plus the sample number over its rate: the files hold
  no time per frame.
- headings: the file's ``head direction`` series as stored. Its unit says
  degrees, but the values are radians ("0 is east"), wrapped to [-π, π].
- ``units``: ``peak_channel`` is the electrodes-table row the file gives each
  unit and ``electrode_group`` the group it names. ``brain_region`` is that
  row's ``location`` in a file with one probe. In a file with two probes it
  is missing: see the watch-outs.
- environment: the maze's five segments fitted to the tracked samples (four
  arms and the centre arm between their junctions), in 2 cm bins, with the
  four reward ports as point regions named by compass direction.
- ``rec.lfp``: the one LFP channel per probe that the file holds, at 625 Hz,
  as stored (µV). None for the one session whose LFP is another day's.
- epochs: ``tracking``, from the first to the last position sample, and
  ``before_tracking``, from the start of the neural recording (0 s) to the
  first position sample (2.5 to 44 s later).
- events, trials: none. The files hold no trial table.

Analysis choices (``params``):

- ``bin_size`` 2 cm, the paper's linearized position bin;
- ``min_speed`` 2 cm/s, the paper's movement threshold ("moving (>2 cm s−1)");
- ``dt`` 0.25 s, the loader's decoding bin (the paper's state-space decoder
  uses 2 ms bins);
- ``analysis_epochs``: the tracked span, and ``train_epochs`` /
  ``test_epochs``, its alternating 60 s blocks.
"""

from __future__ import annotations

import contextlib
import os
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from neurospatial.datasets._lfp import LFPFile, LFPSource
from neurospatial.datasets._params import alternating_blocks
from neurospatial.datasets._recording import (
    Conversion,
    Recording,
    heading_vs_movement,
    tracked_mask,
)
from neurospatial.datasets._tracks import nearest_segment, placement_tolerance

if TYPE_CHECKING:
    from collections.abc import Iterator

    import networkx as nx

    from neurospatial import Environment
    from neurospatial.datasets._catalog import SessionEntry

__all__ = [
    "EXPECTED_WATCH_OUTS",
    "REQUIRES",
    "WATCH_OUTS",
    "WORKED_RESULT",
    "load_session",
]

#: The paper's finding this dataset reproduces, or why there is none yet.
WORKED_RESULT: dict[str, Any] = {
    "status": "not possible yet",
    "level": None,
    "finding": None,
    "quote": None,
    "source": None,
    "paper": None,
    "ours": None,
    "criterion": None,
    "parameters": None,
    "unmatched": (),
    "attempted": None,
    "why": (
        "The paper's numbers are means over mice of per-session values "
        '("it is always mean over mice", Statistics and reproducibility), '
        "shown as plotted points, and its central results rest on a "
        "state-space decoder of linearized position in 2 ms bins and on "
        "trial outcomes. The files hold no trial table, and one session's "
        "number cannot be checked against a mean over twelve mice."
    ),
}

#: Modules of the ``datasets`` extra the loader imports.
REQUIRES = ("pynwb",)

#: An arm's length, cm: the paper's 40 cm arm plus its 10 cm reward segment.
ARM_LENGTH = 50.0
#: The paper's centre arm, cm, which the fitted junctions are compared with.
CENTRE_LENGTH = 30.0
#: The paper's gap between arms that do not touch, in its linearized maze, cm.
ARM_GAP = 15.0
BIN_SIZE = 2.0
#: The paper's movement threshold, cm/s.
MIN_SPEED = 2.0
DT = 0.25
BLOCK = 60.0
#: Half the width of the band around the maze's centre left out of the arm
#: fits, cm: half the paper's 30 cm centre arm.
CENTRE_BAND = CENTRE_LENGTH / 2
#: The fewest samples an arm's axis is fitted from.
MIN_ARM_SAMPLES = 100
#: The maze's centre lies between these percentiles of the samples.
CENTRE_PERCENTILES = (0.5, 99.5)
#: Half the track's width is this quantile of the samples' distance from it.
TOLERANCE_QUANTILE = 0.99
#: Heading is compared with movement faster than this, cm/s, at about
#: ``COMPARE_RATE`` Hz (the rule ``peyrache_rsc`` uses).
MOVING = 10.0
COMPARE_RATE = 10.0
#: A heading frame is verified by movement when the circular mean of heading
#: minus movement is within ``FRAME_MEAN`` rad of 0 and the spread is under
#: ``FRAME_SPREAD`` rad.
FRAME_MEAN = 0.2
FRAME_SPREAD = np.radians(45.0)
#: The LFP's rate, as the files state it, Hz.
LFP_RATE = 625.0
#: An LFP that outlasts the last spike by more than this, s, is not the
#: session's. One file's does, by 681 s: sub-AppleBottom_ses-AppleBottom-DY09-g1,
#: whose LFP equals the day before's over its first 60 s, sample for sample
#: (largest difference 1e-8 µV). Every other file's ends within 0.5 s of the
#: last spike.
LFP_SLACK = 5.0
#: Tracking that runs on past the last spike by more than this, s, shows the
#: stated rate is too low.
OVERRUN = 1.0

_POSITION = "processing/behavior/Position/position"
_COMPASS = "processing/behavior/CompassDirection/head direction"
_PAPER = "Aery Jones et al. 2026"
_CODE = "https://github.com/emilyasterjones/AeryJones_2025"
_ARMS = {
    "northwest": (-1, 1),
    "southwest": (-1, -1),
    "northeast": (1, 1),
    "southeast": (1, -1),
}
_SESSION = re.compile(r"-DY(\d\d)-g\d$")

#: Findings computed from the data (by the checks or this loader) that each
#: verified session must report, as patterns searched for in its watch_outs.
EXPECTED_WATCH_OUTS: dict[str, tuple[str, ...]] = {
    "sub-BaggySweatpants_ses-BaggySweatpants-DY07-g1": (
        r"Heading follows movement: heading minus the direction of movement",
        r"lie outside the inferred environment",
    ),
}

#: Pitfalls of each session checked by hand, with their evidence.
WATCH_OUTS: dict[str, tuple[str, ...]] = {
    "sub-BaggySweatpants_ses-BaggySweatpants-DY07-g1": (
        "The stored 60 Hz is close but not exact in this session. With sample "
        "times spaced at an assumed rate, the units' mean spatial information "
        "on the linearized maze (2 cm bins, running above 2 cm/s, the 307 "
        "units with 200 or more spikes) is highest between 60.010 and 60.025 "
        "frames/s (0.300 to 0.305 bits/spike, against 0.285 at the stored "
        "60.000 and 0.242 at 60.060): a lag of 0.2 to 0.5 s between positions "
        "and spikes by the session's end. The loader keeps the file's rate.",
    ),
}

_NO_TRIALS = (
    "The files hold no trial table, though the dandiset's description lists "
    "'trial information' and the paper's Data availability 'trial data': none "
    "of the 218 files has an intervals group, so rec.trials is None and there "
    "are no reward, poke or door times. Which arm was the sample and whether "
    "a choice was correct can only be worked out from the path."
)
_SIDES = (
    f"Which arms are the sample arms is stated two ways ({_PAPER}). The "
    "Results put them in the west ('either the northwest or southwest arm') "
    "and the choice arms in the east. The Methods first say 'one of the east "
    "doors was opened ... Then, both west doors would open', then 'starting "
    "with ten trials with the southwest door open, then ten trials with the "
    "northwest door open'. In the default session the west ports are visited "
    "in runs of ten, starting at the southwest port, and the east ports in "
    "short irregular runs: the sample arms are the west arms of the file's "
    "frame. The loader names the ports by compass direction only."
)
_RATE = (
    "Sample times are evenly spaced at the file's rate, which the authors' "
    f"code truncates to a whole number of Hz (Position.rate = int(...) of the "
    f"mean frame interval, Yggdrasil/Position/position.py, {_CODE}); the time "
    "of each frame, which that code holds, is not in the file. A session "
    "whose camera ran at 60.4 frames/s is stored as 60 Hz, and its positions "
    "then fall behind the spikes by 0.4 s more every minute."
)


def load_session(
    entry: SessionEntry, path_or_stream: str | os.PathLike[str]
) -> Recording:
    """Read one DANDI 001701 session into a :class:`Recording`.

    Parameters
    ----------
    entry : SessionEntry
        The session's registry entry.
    path_or_stream : str or path
        The cached NWB file, or its URL to read by byte range.

    Returns
    -------
    Recording
        Unchecked; :func:`neurospatial.datasets.load` runs the checks.

    Raises
    ------
    ValueError
        If the position series is not in centimeters, the head direction is
        not within [-π, π], or an arm of the maze has too few samples to fit.
    """
    from neurospatial._angles import wrap_angle
    from neurospatial.io.nwb import read_position, read_units

    with _open(os.fspath(path_or_stream)) as nwb:
        position = read_position(nwb, position_name=_POSITION)
        behavior = nwb.processing["behavior"]
        series = behavior["Position"]["position"]
        compass = behavior["CompassDirection"]["head direction"]
        stated_position = (
            f"unit {series.unit!r}, conversion {series.conversion:g}, reference "
            f"frame {series.reference_frame!r}, starting time "
            f"{series.starting_time:.6g} s, rate {series.rate:g} Hz"
        )
        stored_heading = np.asarray(compass.data[:], dtype=np.float64)
        stated_heading = (
            f"unit {compass.unit!r}, reference frame {compass.reference_frame!r}"
        )
        units = read_units(nwb)
        peak = np.asarray(nwb.units["electrodes"].target.data[:], dtype=np.int64)
        unit_groups = [group.name for group in nwb.units["electrode_group"][:]]
        locations = np.asarray(nwb.electrodes["location"][:], dtype=str)
        probes = {
            name: f"{group.device.description} in {group.location}"
            for name, group in nwb.electrode_groups.items()
        }
        hippocampal = [
            name
            for name, group in nwb.electrode_groups.items()
            if group.location == "hippocampus"
        ]
        lfp_samples = {
            name: (int(module["LFP"]["LFP"].data.shape[0]), module["LFP"]["LFP"].rate)
            for name, module in nwb.processing.items()
            if name.startswith("probe_")
        }
        subject = nwb.subject
        animal = f"mouse {subject.subject_id} ({subject.sex}, {subject.genotype})"
        started = nwb.session_start_time
    if position.units != "cm":
        msg = f"{entry.session}: {_POSITION} is in {position.units!r}, not cm"
        raise ValueError(msg)
    times = np.asarray(position.times, dtype=np.float64)
    positions = np.asarray(position.positions, dtype=np.float64)
    if np.nanmax(np.abs(stored_heading)) > np.pi + 1e-6:
        msg = (
            f"{entry.session}: {_COMPASS} reaches "
            f"{np.nanmax(np.abs(stored_heading)):.4g}, beyond π: the loader reads "
            "it as radians, which every published file holds"
        )
        raise ValueError(msg)
    headings = np.asarray(wrap_angle(stored_heading), dtype=np.float64)
    graph, fitted = _fit_maze(positions[tracked_mask(positions)], entry.session)
    env, placement, width_quantile = _maze_environment(graph, positions, entry.session)
    one_probe = len(probes) == 1
    assert units.unit_table is not None  # read_units always reads the table
    table = units.unit_table[[]].copy()
    table["brain_region"] = locations[peak] if one_probe else None
    table["label"] = None
    table["peak_channel"] = peak
    table["electrode_group"] = unit_groups
    regions = tuple(dict.fromkeys(table["brain_region"].dropna().astype(str)))
    last_spike = max(float(train[-1]) for train in units.spike_times if len(train))
    train, test = alternating_blocks(float(times[0]), float(times[-1]), BLOCK)
    mean, spread = _heading_against_movement(times, positions, headings)
    lfp, lfp_watch_outs = _lfp_source(
        entry, path_or_stream, lfp_samples, probes, hippocampal, last_spike
    )
    return Recording(
        **entry.identity(path_or_stream),
        animal=animal,
        apparatus=f"{entry.info.apparatus}; {_day(entry.session)}",
        brain_regions=regions or entry.info.brain_regions,
        clock=(
            "the file's clock, seconds from the start of the neural recording "
            f"({started:%Y-%m-%d} {started:%H:%M})"
        ),
        times=times,
        epochs={
            "tracking": np.array([[times[0], times[-1]]]),
            "before_tracking": np.array([[0.0, times[0]]]),
        },
        spike_times=tuple(units.spike_times),
        units=table,
        env=env,
        env_kind="inferred",
        env_source=(
            "the X-maze's four arms and centre arm fitted to the tracked "
            f"samples, each arm the paper's {ARM_LENGTH:g} cm (40 cm arm plus "
            f"10 cm reward segment, {_PAPER}, Methods), {BIN_SIZE:g} cm bins; "
            "the reward ports as point regions"
        ),
        track_width_quantile=width_quantile,
        positions=positions,
        position_units="cm",
        tracking=(
            "green and red LEDs on the headstage holder, filmed from above and "
            "labelled with DeepLabCut; position, head direction and speed "
            f"smoothed with a 15-frame Hanning filter ({_PAPER}, Methods)"
        ),
        headings=headings,
        heading_source="the file's head direction series, read as radians",
        params={
            "bin_size": BIN_SIZE,
            "min_speed": MIN_SPEED,
            "dt": DT,
            "analysis_epochs": np.array([[times[0], times[-1]]]),
            "train_epochs": train,
            "test_epochs": test,
        },
        conversions=(
            Conversion(
                f"positions: {_POSITION} as stored, cm; sample times are the "
                "starting time plus the sample number over the rate",
                "stated",
                f"the file's series: {stated_position}",
            ),
            Conversion(
                "headings: the file's head direction as stored, read as "
                "radians and wrapped to [-π, π]",
                "inferred",
                f"the file's series says {stated_heading}, but its values run "
                f"from {np.nanmin(stored_heading):.4f} to "
                f"{np.nanmax(stored_heading):.4f}, the range of an angle in "
                "radians; a head that turned through 6.28 degrees in all could "
                "not follow the path, and read as radians the six one-probe "
                "mice's headings lie within 0.3 rad of the direction of "
                "movement in all 102 of their sessions",
            ),
            Conversion(
                "epochs: 'tracking', from the first to the last position "
                "sample; 'before_tracking', from 0 s to the first position sample",
                "inferred",
                "the neural recording starts at 0 s on the file's clock (each "
                "LFP series' starting_time is 0 and the first spike falls in the "
                "first 0.02 s of every file); this file's position series starts "
                f"at {times[0]:.6g} s",
            ),
            Conversion(
                "units: 'peak_channel' is the electrodes-table row the file "
                "gives each unit, 'electrode_group' the group it names"
                + (
                    "; 'brain_region' is that row's location"
                    if one_probe
                    else "; 'brain_region' is left missing"
                ),
                "stated",
                "the file's units table (columns electrodes and electrode_group) "
                f"and electrodes table (column location); probes: {probes}",
            ),
            fitted,
            placement,
        ),
        watch_outs=(
            *WATCH_OUTS.get(entry.session, ()),
            *_probe_watch_out(probes, unit_groups, len(peak)),
            *_overrun_watch_out(times, last_spike, series.rate),
            _RATE,
            _frame_watch_out(mean, spread),
            _NO_TRIALS,
            _SIDES,
            *_outside_brain(table),
            *lfp_watch_outs,
        ),
        lfp=lfp,
    )


@contextlib.contextmanager
def _open(source: str) -> Iterator[Any]:
    """Open a session file without pynwb's notice about its devices.

    Each file's Device states a manufacturer, a field pynwb 3.1 deprecates
    with a DeprecationWarning at every read. A reader of a published file can
    do nothing about it, and it would stop a load where warnings are errors.
    """
    from neurospatial.datasets._fetch import open_nwb

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "The 'manufacturer' field is deprecated", DeprecationWarning
        )
        with open_nwb(source) as nwb:
            yield nwb


def _day(session: str) -> str:
    """``"day 7 on the X-maze (match-to-sample by the paper's schedule)"``."""
    found = _SESSION.search(session)
    if found is None:
        return "day not named by the session id"
    day = int(found.group(1))
    rule = "match-to-sample" if day <= 10 else "nonmatch-to-sample"
    return f"day {day} on the X-maze ({rule} by the paper's schedule)"


def _fit_maze(
    samples: NDArray[np.float64], session: str
) -> tuple[nx.Graph, Conversion]:
    """The maze's two junctions and four ports, fitted to the tracked samples.

    Each arm's axis is the principal axis of its samples: those in its
    quadrant about the maze's centre, more than ``CENTRE_BAND`` from the
    centre along x. A junction is where the two arms of one side cross; a
    port lies ``ARM_LENGTH`` from its junction along its arm.

    Parameters
    ----------
    samples : ndarray, shape (n_tracked, 2)
        Finite positions, cm.
    session : str
        Named in the error.

    Returns
    -------
    graph : networkx.Graph
        Nodes ``<compass>_port`` and ``<side>_junction`` with ``pos``; edges
        with ``distance``.
    fitted : Conversion
        The fit, with its numbers.

    Raises
    ------
    ValueError
        If an arm has fewer than ``MIN_ARM_SAMPLES`` samples.
    """
    import networkx as nx

    low, high = np.percentile(samples, CENTRE_PERCENTILES, axis=0)
    centre = (low + high) / 2
    offset = samples - centre
    axes: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    for name, (east, north) in _ARMS.items():
        mine = (east * offset[:, 0] > CENTRE_BAND) & (north * offset[:, 1] > 0)
        if mine.sum() < MIN_ARM_SAMPLES:
            msg = (
                f"{session}: the {name} arm has {int(mine.sum())} tracked "
                f"samples, fewer than the {MIN_ARM_SAMPLES} its axis is fitted "
                "from"
            )
            raise ValueError(msg)
        points = samples[mine]
        mean = points.mean(axis=0)
        axis = np.linalg.svd(points - mean, full_matrices=False)[2][0]
        axes[name] = (mean, axis if axis @ (mean - centre) > 0 else -axis)
    graph = nx.Graph()
    reaches, angles = [], []
    junctions = {}
    for side in ("west", "east"):
        (mean_a, unit_a), (mean_b, unit_b) = axes[f"north{side}"], axes[f"south{side}"]
        along = np.linalg.solve(np.column_stack([unit_a, -unit_b]), mean_b - mean_a)
        junction = mean_a + along[0] * unit_a
        junctions[side] = junction
        graph.add_node(f"{side}_junction", pos=(float(junction[0]), float(junction[1])))
        for arm in (f"north{side}", f"south{side}"):
            unit = axes[arm][1]
            port = junction + ARM_LENGTH * unit
            graph.add_node(f"{arm}_port", pos=(float(port[0]), float(port[1])))
            graph.add_edge(f"{arm}_port", f"{side}_junction", distance=ARM_LENGTH)
            relative = samples - junction
            on_arm = (
                np.abs(relative[:, 0] * unit[1] - relative[:, 1] * unit[0]) < 8.0
            ) & (relative @ unit > 5.0)
            reaches.append(float(np.quantile((relative @ unit)[on_arm], 0.995)))
            angles.append(float(np.degrees(np.arctan2(unit[1], unit[0]))))
    separation = float(np.linalg.norm(junctions["east"] - junctions["west"]))
    graph.add_edge("west_junction", "east_junction", distance=separation)
    fitted = Conversion(
        "environment: four arms and the centre arm fitted to the tracked "
        f"samples; junctions at ({junctions['west'][0]:.1f}, "
        f"{junctions['west'][1]:.1f}) and ({junctions['east'][0]:.1f}, "
        f"{junctions['east'][1]:.1f}) cm, {separation:.1f} cm apart; arms at "
        + ", ".join(f"{angle:.0f}" for angle in angles)
        + " degrees (northwest, southwest, northeast, southeast)",
        "inferred",
        "the files hold no maze geometry (the authors' arena definitions are "
        "not published). Each arm's axis is the principal axis of the samples "
        f"in its quadrant more than {CENTRE_BAND:g} cm from the centre along x; "
        "a junction is where the two arms of a side cross, and a port lies the "
        f"paper's {ARM_LENGTH:g} cm from it along the arm. Along the arms the "
        f"samples' 99.5th percentile reaches {min(reaches):.1f} to "
        f"{max(reaches):.1f} cm from the junction. The junctions are "
        f"{separation:.1f} cm apart, against the paper's {CENTRE_LENGTH:g} cm "
        "centre arm: the tracked head cuts the corners, and the paper's centre "
        "arm runs between the doors, whose positions are not in the files. "
        "The ports are named by compass direction from the file's frame: "
        "'(0,0) is bottom left corner' for position and '0 is east' for head "
        "direction, so east is +x and north is +y",
    )
    return graph, fitted


def _maze_environment(
    graph: nx.Graph, positions: NDArray[np.float64], session: str
) -> tuple[Environment, Conversion, float | None]:
    """The fitted maze as a track environment, its width a placement tolerance.

    The edges are in the paper's linearized order: northwest arm, a gap,
    southwest arm, centre arm, northeast arm, a gap, southeast arm.
    """
    from neurospatial import Environment
    from neurospatial.regions import Region

    order = [
        ("northwest_port", "west_junction"),
        ("southwest_port", "west_junction"),
        ("west_junction", "east_junction"),
        ("east_junction", "northeast_port"),
        ("east_junction", "southeast_port"),
    ]
    pos = {node: np.asarray(graph.nodes[node]["pos"]) for node in graph.nodes}
    tracked = positions[tracked_mask(positions)]
    distance = nearest_segment(
        tracked,
        np.array([pos[a] for a, _ in order]),
        np.array([pos[b] for _, b in order]),
    ).distance
    width, quantile, tolerance = placement_tolerance(
        distance,
        TOLERANCE_QUANTILE,
        floor=BIN_SIZE,
        measured="the tracked point's distance from the fitted maze",
        reason=(
            "No source read states the corridor's width, so the track is as "
            "wide as the samples: the tracked point is between two LEDs on the "
            "headstage holder, which swing across the corridor."
        ),
    )
    regions = {
        f"{arm}_port": Region(name=f"{arm}_port", kind="point", data=pos[f"{arm}_port"])
        for arm in _ARMS
    }
    env = Environment.from_graph(
        graph,
        order,
        bin_size=BIN_SIZE,
        edge_spacing=[ARM_GAP, 0.0, 0.0, ARM_GAP],
        units="cm",
        name=f"aery_jones_2026 {session}",
        regions=regions,
        track_width=width,
    )
    placement = Conversion(
        f"environment: track_width {width:.3g} cm, a placement tolerance; "
        f"linearized as the paper's maze, with {ARM_GAP:g} cm between arms that "
        "do not touch",
        "inferred",
        f"{tolerance}; the paper: 'A 15-cm buffer was added during "
        "linearization between positions that are not adjacent in two "
        f"dimensions' ({_PAPER}, Methods)",
    )
    return env, placement, quantile


def _heading_against_movement(
    times: NDArray[np.float64],
    positions: NDArray[np.float64],
    headings: NDArray[np.float64],
) -> tuple[float, float]:
    """Circular mean and spread of heading minus movement, rad, while running."""
    step = max(round(1.0 / (COMPARE_RATE * float(np.median(np.diff(times))))), 1)
    return heading_vs_movement(
        times[::step], positions[::step], headings[::step], min_speed=MOVING
    )


def _frame_watch_out(mean: float, spread: float) -> str:
    """Whether the heading follows the path, with its numbers."""
    numbers = (
        f"heading minus the direction of movement above {MOVING:g} cm/s, at "
        f"{COMPARE_RATE:g} Hz: mean {mean:+.2f} rad, spread "
        f"{np.degrees(spread):.0f} degrees (verified means |mean| <= "
        f"{FRAME_MEAN:g} rad and a spread under {np.degrees(FRAME_SPREAD):.0f} "
        "degrees)"
    )
    if spread >= FRAME_SPREAD:
        return (
            f"The heading does not follow movement in this session: {numbers}. "
            "It follows movement in all 102 sessions of the six mice with a "
            "Neuropixels 1.0 probe (spread 7 to 14 degrees) and in none of the "
            "116 sessions of the six mice with Neuropixels 2.0 probes (spread "
            "48 to 91 degrees), whose LEDs sit on a different implant; no "
            "source read says how their head direction relates to the head. "
            "The values are kept as stored: do not use them as head direction "
            "without checking."
        )
    if abs(mean) > FRAME_MEAN:
        return (
            f"The heading follows movement with an offset: {numbers}. The "
            "spread is as small as in the verified sessions, so the LEDs' axis "
            "is turned from the head's by the mean. The values are kept as "
            "stored."
        )
    return f"Heading follows movement: {numbers}."


def _probe_watch_out(
    probes: dict[str, str], unit_groups: list[str], n_units: int
) -> tuple[str, ...]:
    """Why a two-probe file's units carry no brain region."""
    if len(probes) == 1:
        return ()
    named = ", ".join(f"{name} ({what})" for name, what in probes.items())
    counts = {name: unit_groups.count(name) for name in dict.fromkeys(unit_groups)}
    return (
        f"The units' brain regions cannot be read from this file. It has two "
        f"probes, {named}, of 384 electrodes each, but gives all {n_units} "
        f"units to {counts} with electrodes-table rows 0 to 383, the first "
        "probe's. The paper analyses units of both medial entorhinal cortex "
        "and CA1 in these mice, and the authors' code that adds units "
        "(Yggdrasil/NWB/nwb.py, add_spikes) uses a unit's peak channel on its "
        "own probe as the electrodes-table row, so a second-probe unit lands "
        "on the first probe's row and takes its group and location. Which "
        "units are from which probe is not recorded: units['brain_region'] is "
        "missing and units['peak_channel'] is a channel of an unknown probe. "
        "Use a one-probe session where the region matters.",
    )


def _overrun_watch_out(
    times: NDArray[np.float64], last_spike: float, rate: float
) -> tuple[str, ...]:
    """Tracking that outlasts the neural recording: the stated rate is too low."""
    overrun = float(times[-1]) - last_spike
    if overrun <= OVERRUN:
        return ()
    least = (times.size - 1) / (last_spike - float(times[0]))
    return (
        f"The position clock is wrong in this session: its samples run to "
        f"{times[-1]:.1f} s, {overrun:.1f} s after the last spike "
        f"({last_spike:.1f} s), though the camera's frames were timed on the "
        "neural recording's clock and cannot outlast it. The stored rate, "
        f"{rate:g} Hz, is too low: {times.size} frames ending by the last spike "
        f"need at least {least:.2f} Hz. Positions fall behind the spikes by a "
        f"lag that grows to {overrun:.0f} s or more by the end, so rate maps "
        "and decoding of this session are smeared along the path.",
    )


def _outside_brain(table: Any) -> tuple[str, ...]:
    """Units whose electrode the file places outside the brain."""
    outside = table["brain_region"].isin(["Above brain", "root"])
    if not outside.any():
        return ()
    counts = table.loc[outside, "brain_region"].value_counts().to_dict()
    return (
        f"The file locates the electrodes of {int(outside.sum())} of the "
        f"{len(table)} units outside any brain area ({counts}): the paper's "
        "site assignments 'were coarsely adjusted over days'.",
    )


def _read_lfp(
    sources: tuple[str | Path, ...], channels: tuple[str, ...]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Read LFP channels of a session file, as stored (µV), on the file's clock.

    Parameters
    ----------
    sources : tuple of (str or path)
        The one NWB file, or its URL.
    channels : tuple of str
        Processing-module names, ``probe_<p>_channel_<c>``.

    Returns
    -------
    samples : ndarray, shape (n_time, n_channels)
    times : ndarray, shape (n_time,)
        Seconds, from the series' starting time and rate.

    Raises
    ------
    ValueError
        If the channels asked for differ in length, start or rate.
    """
    with _open(str(sources[0])) as nwb:
        series = [nwb.processing[name]["LFP"]["LFP"] for name in channels]
        clocks = {(s.data.shape[0], s.starting_time, s.rate) for s in series}
        if len(clocks) != 1:
            msg = (
                f"the LFP channels {channels} differ in length, start or rate: "
                f"{sorted(clocks)}"
            )
            raise ValueError(msg)
        samples = np.column_stack(
            [np.asarray(s.data[:, 0], dtype=np.float64) for s in series]
        )
        first = series[0]
        times = first.starting_time + np.arange(samples.shape[0]) / first.rate
    return samples, times


def _lfp_source(
    entry: SessionEntry,
    source: str | os.PathLike[str],
    lfp_samples: dict[str, tuple[int, float]],
    probes: dict[str, str],
    hippocampal: list[str],
    last_spike: float,
) -> tuple[LFPSource | None, tuple[str, ...]]:
    """The session's LFP channels, in its own file, and their watch-outs."""
    if not lfp_samples:
        return None, ("This file holds no LFP: rec.lfp is None.",)
    longest = max(n / rate for n, rate in lfp_samples.values())
    if longest - last_spike > LFP_SLACK:
        return None, (
            f"The file's LFP runs {longest:.0f} s, {longest - last_spike:.0f} s "
            f"past the last spike ({last_spike:.0f} s); every other file's ends "
            "within 0.5 s of it. It is not this session's, and rec.lfp is None.",
        )
    streamed = isinstance(source, str) and source.startswith(("https://", "http://"))
    channels = {}
    for name in lfp_samples:
        probe = "_".join(name.split("_")[:2])
        channels[name] = (
            f"channel {name.rsplit('_', 1)[1]} of {probe}, "
            f"{probes.get(probe, 'a probe the file does not describe')}"
        )
    lfp = LFPSource(
        dataset=entry.info.dataset,
        files=(
            LFPFile(
                path=entry.file_name,
                sha256=entry.sha256,
                size_bytes=entry.size_bytes,
                asset_id=entry.asset_id,
            ),
        ),
        sampling_rate=LFP_RATE,
        channels=channels,
        unit="uV",
        unit_basis=Conversion(
            "LFP: as stored, µV; the series' conversion is not applied",
            "inferred",
            "each LFP series says unit 'volts', conversion 1e6, which makes the "
            "stored values (standard deviation 30 to 400) tens of megavolts; "
            f"the authors' code writes the conversion with the comment "
            f"'microvolts' (Yggdrasil/NWB/nwb.py, {_CODE}), and tens to "
            "hundreds of microvolts is what an LFP measures",
        ),
        times_basis=Conversion(
            "LFP times: the series' starting time (0 s) plus sample number / 625 Hz",
            "stated",
            "each LFP series' starting_time and rate; its length ends within "
            "0.5 s of the session's last spike",
        ),
        reader=_read_lfp,
        ripple_channels=tuple(
            name for name in lfp_samples if "_".join(name.split("_")[:2]) in hippocampal
        ),
        cache=None if streamed else Path(source).parents[1],
    )
    notes = (
        "The LFP is one channel per probe, the one the paper analysed: "
        "'selected as the channel that consistently over days contained "
        "active cells and had the highest theta power (MEC) or most SWRs "
        f"(CA1)' ({_PAPER}, Methods). Its processing module's name gives the "
        "probe and channel; the series' own electrode reference points at "
        "electrodes-table row 0 in every file and is not the channel. The "
        "filter is stated three ways: the series say '2nd-order Butterworth "
        "0.5-300Hz', the paper's Methods a 3rd-order Butterworth at 0.1-500 "
        "Hz, and its Data availability '0.1-300-Hz filtered LFP'.",
    )
    return lfp, notes

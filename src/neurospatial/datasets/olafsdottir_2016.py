"""Ólafsdóttir, Carpenter & Barry (2016): CA1 and deep MEC on a Z-track, then rest (Zenodo 5566548).

What was recorded: tetrodes in dorsal CA1 and in layers V/VI of the medial
entorhinal cortex of six male Lister Hooded rats, on the Axona dacqUSB system.
On a recording day a rat shuttled back and forth on an elevated Z-shaped track
(two parallel 190 cm runways joined by a 220 cm diagonal, 10 cm wide) for 20
laps, rested for about an hour and a half in a cylindrical enclosure (18 cm
across, 61 cm high) outside the track's curtains, and then foraged in a 1 m
open field, where the MEC cells were classified. The paper asks whether grid
cells replay with place cells during that rest; its replay events are all from
the rest enclosure.

Where it lives: Zenodo 5566548 (CC-BY-4.0), one stored (uncompressed) zip of
9.91 GB, a folder per rat and day. The paper itself says its data are
available on request; the deposit, titled for it, came in 2021. A load reads
the members it needs by HTTP byte range: each trial's tetrode files, Tint
cuts, ``.pos`` and ``.set`` (0.3 to 1.2 GB a day); the ``.egf`` LFP comes
with ``rec.lfp.fetch``.

Sources read: the paper and its Online Methods (Nature Neuroscience
19:792-794), its Supplementary Information (Supplementary Table 1) and
Supplementary Software (``decode_calcPosterior.m``, ``lineTraj_decode.m``,
``lineTraj_get_res.m``, ``lineTraj_reget_lnBnd.m``), Ólafsdóttir, Carpenter &
Barry 2017 (Neuron 96:925-935, the same rats and track), the deposit's
``README.txt`` and record description, the files, and the format sources
:mod:`neurospatial.datasets._axona` names.

Sessions: one per recording day, ``<rat>-<date>`` from the deposit's folder,
with every trial of that day on one clock. The track trial (``track1``) holds
the positions; the rest (``sleepPOST``) and open-field (``screening``) trials
are untracked epochs here, their positions in ``params`` (see below), since
they are in other frames.

What the loader converts:

- clock: the track trial's, from its first sample. The rest and open-field
  trials start at their ``.set`` ``trial_time`` minus the track's (1 s
  resolution, inferred; each file's own clock starts at 0).
- spike times: each tetrode file's 4-byte timestamps / its ``timebase``
  (96 kHz), plus the trial's start.
- units: every cluster from 1 up in a trial's Tint ``.cut`` (cluster 0 is
  Tint's unassigned spikes), named ``T<tetrode>_c<cluster>``. Each trial was cut
  on its own and no file says which ids carry over, so the mean waveforms decide
  (inferred), in two steps. First, for each trial and brain region: its clusters
  join the track's units of the same id where most are nearest their own id on
  the track (:func:`joins_the_track`). Then, inside a joined region, a cluster
  much nearer another id of its tetrode than its own is kept apart
  (:data:`MAX_NEARER`), since single tetrodes were renumbered. A cluster kept
  apart is a unit of its own, ``T<tetrode>_c<cluster>_<epoch>``
  (``T9_c5_rest``), whose ``units["cluster"]`` is the Tint id plus 1000 for the
  day's first trial after the track and 2000 for the second, as in
  ``rec.marks.clusters``. It is not given the name of the cell it resembles, and
  the track unit of its id has no spikes in that trial. The first step keeps
  R2217-2014-12-13's rest apart in CA1, and the open field in MEC on
  R2142-2014-08-06, R2217-2014-12-18 and R2335-2015-10-26 and in CA1 on
  R2337-2015-11-27; the second keeps 18 clusters apart on seven days. The load
  warns of both, and the watch-outs name the units and give the counts. ``.clu``
  files are not read: the README says the ``.cut`` files supersede them.
- brain regions: tetrodes 1 to 8 in MEC and 9 to 16 in CA1, the other way
  round for R2142 (the README).
- marks: every detected spike of every tetrode, sorted or not, with its peak
  on each channel in microvolts: the stored sample's maximum over the 50
  samples x ``1000 ADC_fullscale_mv / (gain_ch 128)`` from that trial's
  ``.set``. ``rec.marks.waveforms("T10")`` reads the waveforms.
- LFP, on request: each ``.egf`` file in microvolts, named by the wire it
  recorded (``T10.1``, tetrode 10's first), which is seldom the one its EEG slot
  names. The ``.set`` file's ``mode_ch`` and ``b_in_ch`` say that 103 of the
  deposit's 121 LFP channels recorded another tetrode's wire, a reference
  input, and that 118 stored it negated; the loader takes the name and region
  from the wire and undoes the sign (inferred,
  :func:`neurospatial.datasets._axona.channel_input`). Where several channels
  of a day recorded one wire, each is named for both, ``T5.2_via_T8.3``.
- positions: the big LED (the ``.pos`` file's first spot), pixels x 100 /
  ``pixels_per_metre``, in cm on the camera's axes: y runs down the image. 1023,
  the format's mark for a spot not found, is NaN. Frame ``k`` (from 1) is at
  ``k / 50`` s.
- headings: none. The little LED is found in few track frames, and where both
  are, the direction from it to the big one does not follow movement (the
  watch-outs give the numbers). ``params["little_led_positions"]`` keeps the
  little LED's positions, in cm, for a reader who wants to try.
- speed: ``params["lab_speed"]``, cm/s at each track frame, as the Barry lab's
  own code computes it (``postprocess_pos_data``, PythonSpkAnalysis d51c15a:
  jumps over 2 m/s dropped, gaps filled, a 0.4 s boxcar, both LEDs weighted);
  defined at every frame. The 2017 analysis takes it for every speed rule.
  The code weights the little LED by the share of frames it was found in (4% to
  25% on the track) and fills its long gaps linearly, which can pull the head
  position towards a straight line between distant frames.
  ``rec.positions`` stay the raw big LED.
- corner stops: ``rec.epochs["corner_stops"]``, each stay at a corner of the
  Z from arriving within 20 cm of it, along the track, to the last sample
  that near before the animal is 40 cm away (our choice), with the run it
  arrived on in ``params["corner_stop_direction"]``; ``["engaged"]`` and
  ``["disengaged"]`` are Ólafsdóttir, Carpenter & Barry 2017's sections of
  them, the first and last 5 s and the time between.
- ``params["train_epochs"]`` and ``["test_epochs"]``: the runs alternating
  within each direction, so both halves hold both directions. Consecutive runs
  alternate in direction, so even and odd runs would split them by direction.
- ``params["rest_times"]``, ``["rest_positions"]`` (and ``open_field_...``):
  that trial's frames and big-LED positions, cm in its own tracking window,
  which is not the track's frame.

The environment is a Z of three straight pieces fitted to the track trial's
running samples (inferred; the paper states 190, 220 and 190 cm, and at the
header's pixels_per_metre the fit is 6 to 14% longer, and on R2142's day, whose
header gives 390 rather than 300, 19% shorter), in 2 cm bins (the paper's), its
first node the end where the session started.
"""

from __future__ import annotations

import functools
import math
import os
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from neurospatial._angles import wrap_angle
from neurospatial._intervals import run_sample_bounds
from neurospatial.datasets._axona import (
    UNTRACKED,
    ChannelInput,
    PositionTrack,
    channel_input,
    microvolts_per_unit,
    read_continuous,
    read_cut,
    read_position,
    read_set,
    read_tetrode,
    tetrode_channels,
)
from neurospatial.datasets._lfp import LFPFile, LFPSource
from neurospatial.datasets._marks import UNSORTED, SpikeMarks
from neurospatial.datasets._params import alternate_within
from neurospatial.datasets._recording import (
    Conversion,
    Recording,
    heading_vs_movement,
    session_speed,
    tracked_mask,
)
from neurospatial.datasets._tracks import (
    end_to_end_runs,
    nearest_segment,
    placement_tolerance,
    principal_line,
    track_graph,
)

if TYPE_CHECKING:
    import networkx as nx
    import pandas as pd

    from neurospatial import Environment
    from neurospatial.datasets._catalog import SessionEntry

__all__ = [
    "EXPECTED_WATCH_OUTS",
    "PAPER_SESSIONS",
    "REQUIRES",
    "WATCH_OUTS",
    "corner_stops",
    "engagement_sections",
    "joins_the_track",
    "load_session",
    "read_session_lfp",
    "run_intervals",
    "session_members",
    "z_track_graph",
]

#: Modules of the ``datasets`` extra the loader imports.
REQUIRES: tuple[str, ...] = ("fsspec",)

#: The paper's linearized bins, cm ("dwell time and spikes binned into 2 cm bins").
BIN_SIZE = 2.0
#: The paper's run gate for rate maps, cm/s ("less than 3 cm/s were also excluded").
MIN_SPEED = 3.0
#: The paper's rate-map smoothing, a Gaussian of sigma 5 bins, cm.
BANDWIDTH = 5 * BIN_SIZE
#: The paper's decoding check on the track: 500 ms bins, s.
DT = 0.5
#: The paper's replay decoding bins, s.
REPLAY_DT = 0.01
#: The stated Z: two parallel runways and the diagonal joining them, cm.
ARM_LENGTH = 190.0
DIAGONAL_LENGTH = 220.0
STATED_LENGTH = 2 * ARM_LENGTH + DIAGONAL_LENGTH
#: The stated runway width, cm: the narrowest ``track_width``.
RUNWAY_WIDTH = 10.0
#: Left out of the paper's rate maps: the last 10 cm at each end, 5 cm round a corner.
END_EXCLUSION = 10.0
CORNER_EXCLUSION = 5.0
#: A run joins one end zone to the other; the zone is the end's excluded 10 cm.
END_ZONE = END_EXCLUSION
#: The track is fitted to samples faster than this, cm/s: running, not the
#: turning and eating at the ends and corners, where the head sweeps off the runway.
FIT_MIN_SPEED = 10.0
#: The share of track samples the placement tolerance leaves outside the track.
TOLERANCE_QUANTILE = 0.99
#: Ólafsdóttir et al. 2017's rate maps leave out speeds below 10 cm/s, cm/s.
MIN_SPEED_2017 = 10.0
#: Its replay events are at the corners with the animal below 3 cm/s, cm/s.
IMMOBILE_SPEED = 3.0
#: The Barry lab's position post-processing (``postprocess_pos_data``,
#: Barry-lab/PythonSpkAnalysis at d51c15a, ``barrylab.params``): a frame
#: reached faster than this from the last kept one is dropped, cm/s ...
LAB_MAX_SPEED = 200.0
#: ... and each LED's positions are smoothed with a boxcar this long, s.
LAB_BOXCAR = 0.4
#: Its LED-swap test: a swap must bring both LEDs this much closer, pixels.
_LAB_SWAP_PIXELS = 5.0
#: A corner stop starts when the animal comes within CORNER_ZONE of a corner,
#: along the track, and ends when it was last that near before going
#: CORNER_LEAVE away, cm. Our choice: the paper names no distance. Of the
#: samples below 3 cm/s within 40 cm of a corner, 87% are within 20 cm of it on
#: the default day and 73% on R2192-2014-09-17
#: (neurospatial-reproductions, scripts/olafsdottir_2016/corner_stops.py); the head LED swings
#: past 20 cm and back while the rat eats, which the second, wider bound does
#: not count as leaving.
CORNER_ZONE = 20.0
CORNER_LEAVE = 40.0
#: The paper's engaged periods: the first and last 5 s of a corner stop, s. A
#: stop shorter than 10 s is engaged throughout, and a section shorter than
#: 2 s is left out.
ENGAGED_SECONDS = 5.0
MIN_SECTION = 2.0
#: Above this speed, cm/s, the LED heading is compared with movement.
HEADING_MIN_SPEED = 10.0
#: The ``.egf`` rate, Hz (each header's ``sample_rate 4800 Hz``).
LFP_RATE = 4800.0
#: The trials of a day, in their order, and the epoch each becomes.
EPOCHS = {
    "track1": "track",
    "sleepPOST": "rest",
    "screening": "open_field",
    "screening2": "open_field_2",
}
#: The rat whose tetrodes 1 to 8 are in CA1 and 9 to 16 in MEC (the README).
REVERSED_RAT = "R2142"
#: Directions of travel are binned in degrees; the diagonal's peak lies at
#: least this far from the runways'; a sample within the tolerance of a peak
#: belongs to it.
_ANGLE_BIN = 5.0
_PEAK_APART = 30.0
_ANGLE_TOLERANCE = 10.0
#: A sample's direction of travel is its displacement over this long, s: a
#: frame's step is a pixel or less while walking.
_STEP_SECONDS = 0.5
#: A trial's cluster ids are the track's where the agreement of their mean
#: waveforms, corrected for chance, is at least this: half of the way from the
#: count unrelated ids would give to every cluster nearest its own id. Our
#: choice; over the deposit's days the agreement is 0.84 to 1 or below 0.2.
MIN_AGREEMENT = 0.5
#: In a joined region, a cluster is kept apart where its mean waveform's distance
#: from another track id of its tetrode is below this share of its distance from
#: its own. One cell does not come near it: over the deposit's 1,832 clusters
#: with 20 spikes in both the first and the last third of a trial, one cut and
#: so one cell, the share is never below 0.83. A wrong id mostly does: with the
#: ids of the joined tetrodes shuffled, it is below 2/3 for 96%. The cut-off
#: lies under 0.83 because two trials, each cut on its own, differ by more than
#: the thirds of one trial (a median 4.8 uV against 2.8), so near ties stay joined.
MAX_NEARER = 2.0 / 3.0
#: Added to the Tint id of a cluster that is not joined, times the trial's
#: number after the track, so a tetrode's cluster numbers name one unit each.
TRIAL_CLUSTERS = 1000
#: The share of a runway's samples beyond the end the fit places.
_END_QUANTILE = 0.005
#: Supplementary Table 1 of the paper, by rat: place cells, grid cells and the
#: "Number of events" of each of its sessions, in its order.
PAPER_TABLE = {
    "R2192": ((72, 4, 192), (70, 3, 240), (68, 6, 155)),
    "R2217": ((40, 6, 93), (34, 3, 14)),
    "R2142": ((39, 3, 11),),
    "R2335": ((34, 6, 5),),
    "R2336": ((71, 3, 200), (48, 3, 76)),
    "R2337": ((70, 3, 15), (46, 3, 4)),
}
#: Each deposit day as the paper's session (rat, its number in Supplementary
#: Table 1, the evidence), or None where the files cannot tell. Inferred: the
#: paper numbers sessions without dates. A session's place cells are among its
#: CA1 units, so a day with fewer CA1 units than a session's place cells is not
#: that session; date order is no evidence, since it contradicts this for R2336.
PAPER_SESSIONS: dict[str, tuple[str, int, str] | None] = {
    "R2142-2014-08-06": ("R2142", 1, "the paper's only R2142 session"),
    "R2192-2014-09-17": None,
    "R2192-2014-10-01": None,
    "R2217-2014-12-13": None,
    "R2217-2014-12-18": None,
    "R2335-2015-10-26": ("R2335", 1, "the paper's only R2335 session"),
    "R2336-2015-11-01": (
        "R2336",
        2,
        "56 CA1 units on the track, fewer than the 71 place cells of session 1",
    ),
    "R2336-2015-11-04": (
        "R2336",
        1,
        "71 CA1 units, as many as session 1's 71 place cells, where the other "
        "day has 56",
    ),
    "R2337-2015-11-27": (
        "R2337",
        1,
        "70 CA1 units on the track, as many as session 1's 70 place cells, where "
        "the other day has 46",
    ),
    "R2337-2015-12-01": (
        "R2337",
        2,
        "46 CA1 units, fewer than the 70 place cells of session 1",
    ),
}

#: Findings computed from the data that each verified session must report, as
#: patterns searched for in its watch_outs.
EXPECTED_WATCH_OUTS: dict[str, tuple[str, ...]] = {
    "R2336-2015-11-01": (
        r"the fitted Z is 674 cm from end to end, 1\.12 times",
        r"The big LED is not found in 20\.6% of the track frames",
        r"circular mean of \+111 degrees",
        r"rest, CA1: 46 of 53 nearest their own id, 6\.9 expected by chance; joined",
        r"rest, MEC: 2 of 2 .* weak evidence .* probability 0\.5\)",
        r"tetrodes \[1, 3, 4, 5, 7, 8\]",
        r"68 runs from end to end \(34 outbound, 34 inbound",
        r"session 2 of 2 \(inferred: 56 CA1 units",
        r"T15_c15_rest \(15\.0 uV from the track's c15, 8\.9 from its c16\)",
    ),
}

#: Pitfalls of each session checked by hand, with their evidence.
WATCH_OUTS: dict[str, tuple[str, ...]] = {
    "R2336-2015-11-01": (
        "Though the earlier of R2336's two days, this is the paper's session 2 "
        "as the deposit sorts it: it holds 56 CA1 units on the track, fewer than the "
        "71 place cells Supplementary Table 1 lists for session 1, and R2336-2015-11-04 "
        "holds 71. By the paper's place-cell rule (with an interneuron cut of 5 Hz "
        "chosen here) this day has 52 place cells and R2336-2015-11-04 59, where "
        "the table lists 48 and 71.",
    ),
}

_STEM = re.compile(r"^(\d{8})_(R\d{4})_(track1|sleepPOST|screening2?)$")
_TETRODE = re.compile(r"^(?P<stem>.+)\.(?P<tetrode>\d{1,2})$")
_CUT = re.compile(r"^(?P<stem>.+)_(?P<tetrode>\d{1,2})\.cut$")


class _Trial(NamedTuple):
    """One recording of the day: its files, settings and place on the clock."""

    kind: str
    stem: str
    settings: dict[str, str]
    start: float
    duration: float
    tetrodes: dict[int, Path]
    cuts: dict[int, Path]
    position: Path


def _trials(folder: Path, names: set[str]) -> list[_Trial]:
    """The day's trials found among ``names``, in time order, each with its start.

    Raises
    ------
    ValueError
        If a trial lacks its ``.set`` or ``.pos`` file, the day has no track
        trial, or two trials overlap in time.
    """
    stems: dict[str, str] = {}
    for name in names:
        stem = name.rsplit(".", 1)[0] if not name.endswith(".cut") else ""
        if (match := _STEM.match(stem)) is not None:
            stems[stem] = match[3]
    starts = {}
    trials = []
    for stem, kind in stems.items():
        if f"{stem}.set" not in names or f"{stem}.pos" not in names:
            msg = f"{stem}: its .set or .pos file is not among the session's files"
            raise ValueError(msg)
        settings = read_set(folder / f"{stem}.set")
        starts[stem] = datetime.strptime(
            f"{settings['trial_date'].split(', ')[-1]} {settings['trial_time']}",
            "%d %b %Y %H:%M:%S",
        )
        tetrodes = {
            int(m["tetrode"]): folder / name
            for name in names
            if (m := _TETRODE.match(name)) and m["stem"] == stem
        }
        cuts = {
            int(m["tetrode"]): folder / name
            for name in names
            if (m := _CUT.match(name)) and m["stem"] == stem
        }
        trials.append(
            (kind, stem, settings, float(settings["duration"]), tetrodes, cuts)
        )
    track = [stem for stem, kind in stems.items() if kind == "track1"]
    if len(track) != 1:
        msg = f"{len(track)} track trials among the session's files, not one"
        raise ValueError(msg)
    zero = starts[track[0]]
    built = sorted(
        (
            _Trial(
                kind, stem, settings, (starts[stem] - zero).total_seconds(), duration,
                tetrodes, cuts, folder / f"{stem}.pos",
            )
            for kind, stem, settings, duration, tetrodes, cuts in trials
        ),
        key=lambda trial: trial.start,
    )  # fmt: skip
    for first, second in pairwise(built):
        if first.start + first.duration > second.start:
            msg = (
                f"{first.stem} runs to {first.start + first.duration:g} s, past the "
                f"start of {second.stem} at {second.start:g} s"
            )
            raise ValueError(msg)
    return built


def session_members(names: list[str]) -> dict[str, tuple[list[str], list[str]]]:
    """Each recording day's members in the deposit's zip: those a load reads, and the LFP.

    A day is a ``r<rat>/<date>`` folder, whose session id is ``R<rat>-<date>``.
    A load reads each trial's tetrode files, ``_<tetrode>.cut`` files, ``.pos``
    and ``.set``; the LFP is each trial's ``.egf`` files. Left out: ``.clu``
    (the README: superseded by the ``.cut`` files), ``.eeg`` (the ``.egf`` at
    250 Hz), ``.inp``, the ``*_cell_info.mat`` and ``*_tet_info.mat`` files, and
    the cut files named for no tetrode (``<trial>.cut``, ``_6.ut``).
    ``scripts/build_dataset_registry.py`` calls this to list the sessions.

    Parameters
    ----------
    names : list of str
        Every member path of the zip.

    Returns
    -------
    dict of str to (list of str, list of str)
        Each session id, its load members and its ``.egf`` members, sorted.
    """
    days: dict[str, tuple[list[str], list[str]]] = {}
    for name in names:
        parts = name.split("/")
        if len(parts) != 3 or not parts[2]:
            continue
        folder, date, file = parts
        stem, _, suffix = file.partition(".")
        cut = _CUT.match(file)
        if cut is not None:
            stem = cut["stem"]
        if _STEM.match(stem) is None:
            continue
        session = f"{folder.upper()}-{date}"
        load, lfp = days.setdefault(session, ([], []))
        if cut is not None or suffix in ("pos", "set") or suffix.isdigit():
            load.append(name)
        elif re.fullmatch(r"egf\d*", suffix):
            lfp.append(name)
    return {
        day: (sorted(load), sorted(lfp)) for day, (load, lfp) in sorted(days.items())
    }


def _region(rat: str, tetrode: int) -> str:
    """The brain region of a tetrode: 1 to 8 MEC, 9 to 16 CA1, reversed for R2142."""
    first_half = tetrode <= 8
    if rat == REVERSED_RAT:
        first_half = not first_half
    return "MEC" if first_half else "CA1"


def _positions_cm(track: PositionTrack, spot: int) -> NDArray[np.float64]:
    """One spot's tracked pixels in cm on the camera's axes; NaN where not found.

    ``spot`` 0 is the big LED (words 0 and 1), 1 the little one (words 2, 3).
    """
    xy = track.words[:, 2 * spot : 2 * spot + 2].astype(np.float64)
    xy[np.any(track.words[:, 2 * spot : 2 * spot + 2] == UNTRACKED, axis=1)] = np.nan
    return xy * 100.0 / track.pixels_per_metre


def _lab_swaps(
    position: NDArray[np.float64], pixels: NDArray[np.float64]
) -> NDArray[np.intp]:
    """Frames whose two LEDs the Barry lab's code swaps (``led_swap_filter``).

    A frame is swapped when the big LED lies closer to the little one's
    previous position than to its own by more than :data:`_LAB_SWAP_PIXELS`,
    the little LED is not found or does the same, and the big LED's pixel
    count lies further below its mean than above the little one's, in their
    standard deviations. A step with a coordinate not found sums the found
    ones, as the code's ``nansum``.

    Parameters
    ----------
    position : ndarray, shape (n_frames, 2, 2)
        Pixels of the big and the little LED, x then y; NaN where not found.
    pixels : ndarray, shape (n_frames, 2)
        Each LED's pixel count; NaN where not found.

    Returns
    -------
    ndarray of int, shape (n_swapped,)
    """
    mean = np.nanmean(pixels, axis=0)
    std = np.nanstd(pixels, axis=0, ddof=1)

    def distance(led: int, previous: int) -> NDArray[np.float64]:
        step = position[1:, led] - position[:-1, previous]
        moved: NDArray[np.float64] = np.sqrt(np.nansum(step**2, axis=1))
        return moved

    switched = (distance(0, 1) < distance(0, 0) - _LAB_SWAP_PIXELS) & (
        np.isnan(position[1:, 1, 0])
        | (distance(1, 0) < distance(1, 1) - _LAB_SWAP_PIXELS)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        shrunk = (mean[0] - pixels[1:, 0]) / std[0] > (pixels[1:, 0] - mean[1]) / std[1]
    swaps: NDArray[np.intp] = np.flatnonzero(switched & shrunk) + 1
    return swaps


def _lab_speed(track: PositionTrack) -> NDArray[np.float64]:
    """The head's speed as the Barry lab's code computes it, cm/s.

    A port of ``postprocess_pos_data`` (``barrylab/io/_position.py``,
    Barry-lab/PythonSpkAnalysis at d51c15a, MIT; a port of the lab's MATLAB
    ``postprocess_pos_data.m``) as its ``load_dacq`` calls it. An LED found
    in no frame is left out. Frames where the two LEDs swapped are swapped
    back (:func:`_lab_swaps`). In each LED, a frame reached faster than
    :data:`LAB_MAX_SPEED` from the last frame kept is dropped, the gaps are
    filled linearly (the first and last position found held beyond them),
    and the positions are smoothed with a :data:`LAB_BOXCAR` boxcar, edges
    repeated. The head is the mean of the two LEDs weighted by the share of
    frames each was found in. The speed of frame ``k`` is its distance to
    frame ``k + 1`` times the frame rate; the last frame takes the one
    before's.

    Parameters
    ----------
    track : PositionTrack
        The trial's ``.pos`` file.

    Returns
    -------
    ndarray, shape (n_frames,)
        Finite at every frame of a trial with an LED found.
    """
    from scipy.ndimage import convolve1d

    position = track.words[:, :4].astype(np.float64).reshape(-1, 2, 2)
    pixels = track.words[:, 4:6].astype(np.float64)
    used = ~np.all((position == 0) | (position == UNTRACKED), axis=(0, 2))
    position, pixels = position[:, used], pixels[:, used]
    position[position == UNTRACKED] = np.nan
    pixels[pixels == UNTRACKED] = np.nan
    weights = np.sum(~np.isnan(position[:, :, 0]), axis=0) / float(len(position))
    if position.shape[1] == 2:
        swaps = _lab_swaps(position, pixels)
        position[swaps] = position[swaps, ::-1]
    rate = track.sample_rate
    max_step = LAB_MAX_SPEED / 100.0 * track.pixels_per_metre / rate
    frames = np.arange(len(position))
    width = int(np.ceil(LAB_BOXCAR * rate))
    smoothed = []
    for led in range(position.shape[1]):
        xy = position[:, led]
        found = np.flatnonzero(~np.isnan(xy[:, 0]))
        if found.size:
            # Sequential: each frame is compared with the last frame kept.
            previous = found[0]
            for frame in found[1:]:
                gap = frame - previous
                step = (xy[frame, 0] - xy[previous, 0]) ** 2 + (
                    xy[frame, 1] - xy[previous, 1]
                ) ** 2
                if step / gap**2 > max_step**2:
                    xy[frame] = np.nan
                else:
                    previous = frame
        missing = np.isnan(xy).any(axis=1)
        if not missing.all():
            for axis in range(2):
                xy[missing, axis] = np.interp(
                    frames[missing], frames[~missing], xy[~missing, axis]
                )
        smoothed.append(convolve1d(xy, np.ones(width) / width, axis=0, mode="nearest"))
    if len(smoothed) == 1:
        head = smoothed[0]
    else:
        head = (weights[0] * smoothed[0] + weights[1] * smoothed[1]) / np.sum(weights)
    step = np.sqrt(np.diff(head[:, 0]) ** 2 + np.diff(head[:, 1]) ** 2)
    speed = np.append(step, step[-1:] if step.size else 0.0)
    speed_cm: NDArray[np.float64] = speed * (100.0 * rate / track.pixels_per_metre)
    return speed_cm


def _headings(
    big: NDArray[np.float64], little: NDArray[np.float64], bearing: float
) -> NDArray[np.float64]:
    """From the little LED to the big one, radians in the positions' frame.

    The lab's code (``postprocess_pos_data.m`` as ported) takes the big light as
    the front and subtracts its ``lightBearing_1`` in a y-up frame; with y
    down, as these positions are, the bearing is added.
    """
    step = big - little
    angle = np.arctan2(step[:, 1], step[:, 0]) + np.radians(bearing)
    return wrap_angle(angle)


def _light_bearing(trial: _Trial) -> float:
    """The big LED's ``lightBearing_1`` from the trial's ``.set``, degrees.

    The angle of the light from the head's axis, which :func:`_headings`
    takes for the heading watch-out. dacqUSB writes it in every two-spot
    ``.set`` file; a file without it is refused rather than read as 0, which
    would turn the light's mounting into a heading error.
    """
    try:
        return float(trial.settings["lightBearing_1"].split()[0])
    except (KeyError, IndexError, ValueError) as exc:
        value = trial.settings.get("lightBearing_1")
        msg = (
            f"{trial.stem}.set: lightBearing_1 is {value!r}, not an angle in "
            "degrees; the LEDs' direction cannot be compared with the head's"
        )
        raise ValueError(msg) from exc


#: The Z's ends and corners in order along the track, and its runways.
_Z_NODES = ("start", "corner_1", "corner_2", "end")
_Z_EDGES = tuple(pairwise(_Z_NODES))


def z_track_graph(nodes: NDArray[np.float64]) -> nx.Graph:
    """The Z-track as a graph of its four ends and corners.

    Parameters
    ----------
    nodes : ndarray, shape (4, 2)
        The start of the first runway, the two corners, and the end of the
        last runway, in order along the track, cm.

    Returns
    -------
    networkx.Graph
        Nodes ``start``, ``corner_1``, ``corner_2`` and ``end`` with ``pos``;
        edges along the track with ``distance``, cm.
    """
    return track_graph(dict(zip(_Z_NODES, nodes, strict=True)), _Z_EDGES)


def _axial_peaks(angle: NDArray[np.float64]) -> tuple[float, float]:
    """The two most common directions of travel, mod 180 degrees, radians.

    A histogram of 5 degree bins over [0, pi). The first peak is the fullest
    bin of the three neighbouring bins that hold the most samples, the last
    bin neighbouring the first: a runway along the camera's x axis falls on
    both sides of 0 = 180 degrees, and a single bin's count would halve it
    (R2142's runways lost to the diagonal so). The second peak is the most
    common direction at least 30 degrees from the first.
    """
    edges = np.radians(np.arange(0.0, 180.0 + _ANGLE_BIN, _ANGLE_BIN))
    counts, _ = np.histogram(np.mod(angle, np.pi), bins=edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    window = counts + np.roll(counts, 1) + np.roll(counts, -1)
    near = (int(np.argmax(window)) + np.array([-1, 0, 1])) % counts.size
    first = int(near[np.argmax(counts[near])])
    apart = np.abs(wrap_angle(2 * (centres - centres[first]))) / 2
    second = int(np.argmax(np.where(apart >= np.radians(_PEAK_APART), counts, -1)))
    return float(centres[first]), float(centres[second])


def _fit_z(
    points: NDArray[np.float64], steps: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The Z's ends and corners from running samples and their directions of travel.

    The two runways are parallel and the diagonal is not, so running samples
    fall into two directions of travel. Samples moving within 10 degrees of
    the commoner direction are the runways, split into the two by their side
    of the line between them; those within 10 degrees of the other are the
    diagonal. Each runway is a total-least-squares line through its samples,
    from where they reach at one end to the other (their 0.5% and 99.5%
    quantiles along it); its tip nearer the diagonal's line is a corner, and
    the diagonal runs from corner to corner.

    Parameters
    ----------
    points : ndarray, shape (n, 2)
        Positions of running samples, cm.
    steps : ndarray, shape (n, 2)
        Each sample's displacement over the next half second, any length
        unit.

    Returns
    -------
    ndarray, shape (4, 2)
        An end, the corners, and the other end, in order along the track, cm.
    """
    angle = np.arctan2(steps[:, 1], steps[:, 0])
    arm_angle, diagonal_angle = _axial_peaks(angle)

    def near(target: float) -> NDArray[np.bool_]:
        apart = np.abs(wrap_angle(2 * (angle - target))) / 2
        return np.asarray(apart <= np.radians(_ANGLE_TOLERANCE), dtype=bool)

    arms, diagonal = points[near(arm_angle)], points[near(diagonal_angle)]
    normal = np.array([-np.sin(arm_angle), np.cos(arm_angle)])
    side = arms @ normal
    split = 0.5 * (np.quantile(side, 0.1) + np.quantile(side, 0.9))
    centre, direction = principal_line(diagonal)
    nodes = []
    for mine in (arms[side < split], arms[side >= split]):
        point, along_runway = principal_line(mine)
        along = (mine - point) @ along_runway
        reach = np.quantile(along, [_END_QUANTILE, 1.0 - _END_QUANTILE])
        tips = point + reach[:, None] * along_runway
        # The corner is the tip nearer the diagonal's line.
        relative = tips - centre
        off = np.abs(direction[0] * relative[:, 1] - direction[1] * relative[:, 0])
        corner, end = (tips[0], tips[1]) if off[0] < off[1] else (tips[1], tips[0])
        nodes.append((end, corner))
    return np.array([nodes[0][0], nodes[0][1], nodes[1][1], nodes[1][0]])


def _oriented(
    nodes: NDArray[np.float64], first: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The nodes in track order from the end nearer the first tracked sample."""
    if np.linalg.norm(nodes[-1] - first) < np.linalg.norm(nodes[0] - first):
        return np.array(nodes[::-1], dtype=np.float64)
    return nodes


def _linear(
    positions: NDArray[np.float64], nodes: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each sample's distance along the track from its start, and from the track.

    NaN for an untracked sample. Distances are cm.
    """
    lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    before = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
    tracked = tracked_mask(positions)
    linear = np.full(len(positions), np.nan)
    distance = np.full(len(positions), np.nan)
    nearest = nearest_segment(positions[tracked], nodes[:-1], nodes[1:])
    linear[tracked] = before[nearest.segment] + nearest.along * lengths[nearest.segment]
    distance[tracked] = nearest.distance
    return linear, distance


def run_intervals(
    times: NDArray[np.float64],
    linear: NDArray[np.float64],
    length: float,
    *,
    end_zone: float = END_ZONE,
) -> tuple[NDArray[np.float64], NDArray[np.str_]]:
    """Runs from one end of the track to the other, and their direction.

    A run starts at the last sample in one end zone (within ``end_zone`` of
    that end) before the animal reaches the other end zone, and stops at the
    first sample there. Running out of a zone and back into it is no run.

    Parameters
    ----------
    times : ndarray, shape (n_time,)
        Seconds.
    linear : ndarray, shape (n_time,)
        Distance along the track from its start, cm; NaN where untracked.
    length : float
        The track's length, cm.
    end_zone : float, default 10.0
        cm.

    Returns
    -------
    rows : ndarray, shape (n_runs, 2)
        ``[start, stop]`` seconds.
    direction : ndarray of str, shape (n_runs,)
        ``"outbound"`` from the start end to the far one, ``"inbound"`` back.

    Examples
    --------
    >>> times = np.arange(7.0)
    >>> linear = np.array([2.0, 5.0, 50.0, 95.0, 60.0, 98.0, 3.0])
    >>> rows, direction = run_intervals(times, linear, 100.0)
    >>> rows.tolist(), direction.tolist()
    ([[1.0, 3.0], [5.0, 6.0]], ['outbound', 'inbound'])
    """
    rows, outbound = end_to_end_runs(
        times, linear <= end_zone, linear >= length - end_zone
    )
    return rows, np.where(outbound, "outbound", "inbound")


def corner_stops(
    times: NDArray[np.float64],
    linear: NDArray[np.float64],
    corners: NDArray[np.float64],
    *,
    zone: float = CORNER_ZONE,
    leave: float = CORNER_LEAVE,
) -> tuple[NDArray[np.float64], NDArray[np.str_], NDArray[np.int64]]:
    """Stays at the track's corners: from arriving to leaving, with the run's direction.

    A stop at a corner starts at the first tracked sample within ``zone`` of
    it, along the track, after the animal was more than ``leave`` away, and
    ends at the last sample within ``zone`` before it is more than ``leave``
    away again. Samples between the two distances, and untracked ones, neither
    start nor end a stop. A stay with no sample beyond ``leave`` before it
    (the trial starting at the corner) has no direction, and a single sample
    near the corner has no duration: both are left out.

    Parameters
    ----------
    times : ndarray, shape (n_time,)
        Seconds.
    linear : ndarray, shape (n_time,)
        Distance along the track from its start, cm; NaN where untracked.
    corners : ndarray, shape (n_corners,)
        Each corner's distance along the track, cm.
    zone, leave : float
        cm.

    Returns
    -------
    rows : ndarray, shape (n_stops, 2)
        ``[arrival, departure]`` seconds, sorted by arrival.
    direction : ndarray of str, shape (n_stops,)
        The run the animal arrived on: ``"outbound"`` from the start's side,
        ``"inbound"`` from the end's.
    corner : ndarray of int, shape (n_stops,)
        Which corner, from 1 at the start's end.

    Examples
    --------
    >>> times = np.arange(10.0)
    >>> linear = np.array([0, 70, 95, 125, 102, 99, 150, 104, 103, 30.0])
    >>> rows, direction, corner = corner_stops(times, linear, np.array([100.0]))
    >>> rows.tolist(), direction.tolist(), corner.tolist()
    ([[2.0, 5.0], [7.0, 8.0]], ['outbound', 'inbound'], [1, 1])
    """
    tracked = np.flatnonzero(np.isfinite(linear))
    rows, direction, which = [], [], []
    for number, corner in enumerate(corners, 1):
        offset = linear[tracked] - corner
        state = np.where(
            np.abs(offset) <= zone, 1, np.where(np.abs(offset) > leave, -1, 0)
        )
        decided = np.flatnonzero(state != 0)
        near = state[decided] == 1
        for first, after in run_sample_bounds(near):
            arrival = times[tracked[decided[first]]]
            departure = times[tracked[decided[after - 1]]]
            if first == 0 or departure == arrival:
                continue
            came_from = offset[decided[first - 1]]
            rows.append([arrival, departure])
            direction.append("outbound" if came_from < 0 else "inbound")
            which.append(number)
    order = np.argsort([row[0] for row in rows], kind="stable")
    return (
        np.array(rows, dtype=np.float64).reshape(-1, 2)[order],
        np.array(direction, dtype=str)[order],
        np.array(which, dtype=np.int64)[order],
    )


def engagement_sections(
    stops: NDArray[np.float64],
    *,
    engaged: float = ENGAGED_SECONDS,
    min_section: float = MIN_SECTION,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The engaged and disengaged sections of corner stops (Ólafsdóttir et al. 2017).

    The first and last ``engaged`` seconds of a stop are engaged and the time
    between them disengaged; a stop no longer than ``2 * engaged`` is engaged
    throughout. Sections shorter than ``min_section`` are left out.

    Parameters
    ----------
    stops : ndarray, shape (n_stops, 2)
        ``[arrival, departure]`` seconds.
    engaged, min_section : float
        Seconds.

    Returns
    -------
    engaged_rows, disengaged_rows : ndarray, shape (n, 2)
        ``[start, stop]`` seconds, in time order.

    Examples
    --------
    >>> stops = np.array([[0.0, 1.0], [10.0, 18.0], [30.0, 41.0], [50.0, 70.0]])
    >>> engaged, disengaged = engagement_sections(stops)
    >>> engaged.tolist()
    [[10.0, 18.0], [30.0, 35.0], [36.0, 41.0], [50.0, 55.0], [65.0, 70.0]]
    >>> disengaged.tolist()
    [[55.0, 65.0]]
    """
    start, stop = stops[:, 0], stops[:, 1]
    whole = stop - start <= 2 * engaged
    split = ~whole
    engaged_rows = np.concatenate(
        [
            stops[whole],
            np.column_stack([start[split], start[split] + engaged]),
            np.column_stack([stop[split] - engaged, stop[split]]),
        ]
    )
    disengaged_rows = np.column_stack([start[split] + engaged, stop[split] - engaged])

    def kept(rows: NDArray[np.float64]) -> NDArray[np.float64]:
        rows = rows[rows[:, 1] - rows[:, 0] >= min_section]
        return rows[np.argsort(rows[:, 0], kind="stable")]

    return kept(engaged_rows), kept(disengaged_rows)


def _declared_track(
    times: NDArray[np.float64], positions: NDArray[np.float64], session: str
) -> tuple[Environment, NDArray[np.float64], float, Conversion]:
    """The stated Z on the track trial's samples, its width a placement tolerance.

    Returns
    -------
    env : Environment
    nodes : ndarray, shape (4, 2)
    width : float
        ``track_width``, cm.
    placement : Conversion
    """
    from neurospatial import Environment

    tracked = tracked_mask(positions)
    samples = positions[tracked]
    speed = session_speed(times, positions)
    fast = tracked & (
        np.nan_to_num(speed if speed is not None else 0.0) > FIT_MIN_SPEED
    )
    lag = round(_STEP_SECONDS / float(np.median(np.diff(times))))
    running = fast[:-lag] & fast[lag:]
    steps = positions[lag:] - positions[:-lag]
    nodes = _oriented(_fit_z(positions[:-lag][running], steps[running]), samples[0])
    _, distance = _linear(positions, nodes)
    width, _, evidence = placement_tolerance(
        distance[tracked],
        TOLERANCE_QUANTILE,
        floor=RUNWAY_WIDTH,
        measured="the big LED's distance from the fitted track",
        reason=(
            f"The runways are {RUNWAY_WIDTH:g} cm wide with no walls, and a "
            "head-mounted LED swings beyond them."
        ),
    )
    graph = z_track_graph(nodes)
    env = Environment.from_graph(
        graph,
        list(_Z_EDGES),
        bin_size=BIN_SIZE,
        units="cm",
        name=f"olafsdottir_2016 {session}",
        track_width=width,
    )
    lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    placement = Conversion(
        "environment: a Z of three straight pieces, its four ends and corners "
        f"fitted to the track trial's samples ({lengths[0]:.0f}, {lengths[1]:.0f} "
        f"and {lengths[2]:.0f} cm); track_width {width:.3g} cm",
        "inferred",
        "no file gives the track's place in the camera's frame. The paper states "
        f"runways of {ARM_LENGTH:g} cm joined by a {DIAGONAL_LENGTH:g} cm diagonal; "
        f"the fit's pieces are {lengths[0]:.0f}, {lengths[1]:.0f} and "
        f"{lengths[2]:.0f} cm at the .pos file's pixels_per_metre. {evidence}",
    )
    return env, nodes, width, placement


def _read_cut_for(trial: _Trial, tetrode: int, n_spikes: int) -> NDArray[np.int64]:
    """The trial's clusters for a tetrode, checked; all UNSORTED without a cut."""
    path = trial.cuts.get(tetrode)
    if path is None:
        return np.full(n_spikes, UNSORTED, dtype=np.int64)
    clusters, cut_for = read_cut(path)
    if cut_for != trial.stem or clusters.size != n_spikes:
        msg = (
            f"{path.name}: cut for {cut_for} with {clusters.size} spikes, not for "
            f"{trial.stem} with its {n_spikes}"
        )
        raise ValueError(msg)
    return clusters


def _tetrode_scale(settings: Any, tetrode: int) -> NDArray[np.float64]:
    """Microvolts per stored unit of each of a tetrode's channels."""
    channels = tetrode_channels(tetrode)
    return np.array([microvolts_per_unit(settings, ch, 1) for ch in channels])


class _Lost(NamedTuple):
    """The spikes a trial's tetrode file no longer holds, from a zero-filled end."""

    file: str
    trial: int
    kept: int
    lost: int
    start: float
    stop: float
    clusters: tuple[int, ...]


class _Spikes(NamedTuple):
    """One tetrode's spikes over the day."""

    times: NDArray[np.float64]
    amplitudes: NDArray[np.float32]
    clusters: NDArray[np.int64]
    trial: NDArray[np.int64]
    means: dict[tuple[int, int], NDArray[np.float64]]
    lost: tuple[_Lost, ...] = ()


def _tetrode_spikes(trials: list[_Trial], tetrode: int) -> _Spikes:
    """A tetrode's spikes in every trial: times on the day's clock, peaks in uV.

    ``means`` holds each (trial, cluster)'s mean waveform in uV, for checking
    that a cluster id names one cell across trials. ``lost`` describes each
    trial's file whose end is zero-filled: the cut is checked against the
    header's count and kept for the spikes the file still holds.
    """
    times, amplitudes, clusters, which = [], [], [], []
    means = {}
    lost = []
    for index, trial in enumerate(trials):
        path = trial.tetrodes.get(tetrode)
        if path is None:
            continue
        spikes = read_tetrode(path)
        scale = _tetrode_scale(trial.settings, tetrode)
        n = spikes.times.size
        cut = _read_cut_for(trial, tetrode, n + spikes.n_lost)
        if spikes.n_lost:
            gone = tuple(int(c) for c in np.unique(cut[n:]) if c > 0)
            lost.append(
                _Lost(
                    path.name, index, n, spikes.n_lost,
                    trial.start + (spikes.times[-1] if n else 0.0),
                    trial.start + trial.duration, gone,
                )
            )  # fmt: skip
        ids = cut[:n]
        times.append(spikes.times + trial.start)
        amplitudes.append((spikes.waveforms.max(axis=2) * scale).astype(np.float32))
        clusters.append(ids)
        which.append(np.full(n, index))
        for cluster in np.unique(ids[ids > 0]):
            waves = spikes.waveforms[ids == cluster].astype(np.float64)
            means[index, int(cluster)] = waves.mean(axis=0) * scale[:, None]
    if not times:
        empty = np.empty(0)
        return _Spikes(empty, np.empty((0, 4), np.float32), empty.astype(np.int64),
                       empty.astype(np.int64), means, tuple(lost))  # fmt: skip
    return _Spikes(
        np.concatenate(times), np.concatenate(amplitudes), np.concatenate(clusters),
        np.concatenate(which), means, tuple(lost),
    )  # fmt: skip


def read_waveforms(
    folder: Path, electrode: str, *, files: Mapping[str, tuple[tuple[str, str], ...]]
) -> NDArray[np.float32]:
    """One tetrode's waveforms over the day, in microvolts.

    Parameters
    ----------
    folder : path
        The session's fetched files.
    electrode : str
        ``"T<tetrode>"``.
    files : Mapping[str, tuple of (str, str)]
        For each electrode, its tetrode file and that trial's ``.set`` file,
        in the order of the day's trials.

    Returns
    -------
    ndarray of float32, shape (n_spikes, 4, 50)
    """
    tetrode = int(electrode[1:])
    parts = []
    for tetrode_file, set_file in files[electrode]:
        scale = _tetrode_scale(read_set(folder / set_file), tetrode).astype(np.float32)
        waves = read_tetrode(folder / tetrode_file).waveforms
        parts.append(waves.astype(np.float32) * scale[None, :, None])
    return np.concatenate(parts)


class _Nearer(NamedTuple):
    """A cluster whose mean waveform is nearer another track id than its own.

    ``own`` and ``other`` are its distances, uV, from the track's cluster of
    its id and from the track's nearest other cluster, ``nearest``.
    """

    tetrode: int
    cluster: int
    nearest: int
    own: float
    other: float

    @property
    def clearly(self) -> bool:
        """Whether it is kept apart: a wrong id, not a near tie."""
        return self.other < MAX_NEARER * self.own


class _Identity(NamedTuple):
    """Whether a trial's cluster ids are the track's, in one brain region.

    Attributes
    ----------
    trial : int
        The trial's index in the day.
    region : str
    same : int
        Clusters whose mean waveform is nearest that of their own id on the
        track.
    tetrodes : tuple of (int, int)
        For each tetrode with clusters compared: how many were, and how many
        clusters it has on the track.
    alone : int
        Clusters sharing an id with the only track cluster of their tetrode,
        which has no other to be nearer to.
    nearer_another : tuple of _Nearer
        The clusters compared that are nearer another id.
    clusters : int
        The region's sorted clusters in the trial.
    """

    trial: int
    region: str
    same: int
    tetrodes: tuple[tuple[int, int], ...]
    alone: int
    nearer_another: tuple[_Nearer, ...]
    clusters: int

    @property
    def chances(self) -> tuple[float, ...]:
        """For each cluster compared, one over its tetrode's track clusters."""
        return tuple(1.0 / track for n, track in self.tetrodes for _ in range(n))

    @property
    def joined(self) -> bool:
        """Whether the region's ids are the track's as a whole."""
        return joins_the_track(self.same, self.chances)

    @property
    def kept_apart(self) -> tuple[_Nearer, ...]:
        """In a joined region, the clusters that are not the track's of their id."""
        if not self.joined:
            return ()
        return tuple(one for one in self.nearer_another if one.clearly)


def joins_the_track(same: int, chances: Sequence[float]) -> bool:
    """Whether a trial's cluster ids name the track's cells, by their waveforms.

    ``(same - expected) / (n - expected) >= 0.5``, where ``n`` clusters were
    compared, ``same`` of them have a mean waveform nearest their own id's on
    the track, and ``expected`` is how many would if the ids were unrelated:
    the sum of ``chances``. It is 1 where every id holds and near 0 where the
    trial was numbered afresh. With no cluster to compare there is no
    evidence that the ids hold, and they are not joined.

    Parameters
    ----------
    same : int
    chances : sequence of float, length n
        For each cluster compared, one over the number of clusters its
        tetrode has on the track (at least 2).

    Returns
    -------
    bool

    Examples
    --------
    Ten clusters on tetrodes of five, all nearest their own id, then two of
    ten, as many as chance gives:

    >>> joins_the_track(10, [0.2] * 10), joins_the_track(2, [0.2] * 10)
    (True, False)
    """
    if not len(chances):
        return False
    expected = float(np.sum(chances))
    return bool((same - expected) / (len(chances) - expected) >= MIN_AGREEMENT)


def _chance_of_as_many(same: int, tetrodes: Sequence[tuple[int, int]]) -> float:
    """The probability of ``same`` or more own ids if each tetrode was renumbered.

    A cluster has one id, so the clusters of a tetrode are not independent:
    each tetrode's are given distinct ids at random, every choice alike. Of
    ``n`` clusters among ``track`` ids, ``k`` keep their own in
    ``comb(n, k) sum_j (-1)^j comb(n - k, j) (track - k - j)! / track!`` of the
    choices. ``tetrodes`` holds each one's ``(n, track)``.
    """
    counts = np.ones(1)
    for n, track in tetrodes:
        kept = [
            math.comb(n, k)
            * sum(
                (-1) ** j * math.comb(n - k, j) / math.perm(track, k + j)
                for j in range(n - k + 1)
            )
            for k in range(n + 1)
        ]
        counts = np.convolve(counts, kept)
    return float(np.sum(counts[same:]))


def _identities(
    spikes: Mapping[int, _Spikes], trials: list[_Trial], rat: str
) -> list[_Identity]:
    """Each trial and region's clusters against the track's, by mean waveform.

    A cluster is compared with every cluster of its tetrode on the track, by
    the root mean square difference of the mean waveforms over the four
    channels and fifty samples, uV. Regions with no sorted cluster in a trial
    are left out.
    """
    track = next(i for i, t in enumerate(trials) if t.kind == "track1")
    found = []
    for index in range(len(trials)):
        if index == track:
            continue
        for region in ("CA1", "MEC"):
            same = alone = n_clusters = 0
            tetrodes = []
            nearer = []
            for tetrode, day in spikes.items():
                if _region(rat, tetrode) != region:
                    continue
                on_track = sorted(c for t, c in day.means if t == track)
                here = sorted(c for t, c in day.means if t == index)
                n_clusters += len(here)
                shared = [c for c in here if c in on_track]
                if len(on_track) == 1:
                    alone += len(shared)
                    continue
                if shared:
                    tetrodes.append((len(shared), len(on_track)))
                for cluster in shared:
                    wave = day.means[index, cluster]
                    apart = {
                        c: float(np.sqrt(np.mean((day.means[track, c] - wave) ** 2)))
                        for c in on_track
                    }
                    own = apart.pop(cluster)
                    nearest = min(apart, key=lambda c: apart[c])
                    if own <= apart[nearest]:
                        same += 1
                    else:
                        nearer.append(
                            _Nearer(tetrode, cluster, nearest, own, apart[nearest])
                        )
            if n_clusters:
                found.append(
                    _Identity(
                        index, region, same, tuple(tetrodes), alone, tuple(nearer),
                        n_clusters,
                    )
                )  # fmt: skip
    return found


def _later_epochs(trials: list[_Trial]) -> tuple[str, ...]:
    """The epochs of the day's trials other than the track, in order."""
    return tuple(EPOCHS[t.kind] for t in trials if t.kind != "track1")


def _unit_id(tetrode: int, cluster: int, later: tuple[str, ...]) -> str:
    """``T9_c5``, or ``T9_c5_rest`` for a cluster numbered as its own trial's.

    ``cluster`` is :func:`_apart_from_the_track`'s and ``later`` is
    :func:`_later_epochs`'.
    """
    number, tint = divmod(cluster, TRIAL_CLUSTERS)
    return f"T{tetrode}_c{tint}" + (f"_{later[number - 1]}" if number else "")


def _apart_from_the_track(
    spikes: Mapping[int, _Spikes],
    identities: list[_Identity],
    trials: list[_Trial],
    rat: str,
) -> dict[int, _Spikes]:
    """The day's spikes, each cluster that is not a track unit numbered apart.

    A cluster of the ``k``-th trial besides the track is ``k`` x
    :data:`TRIAL_CLUSTERS` plus its Tint id where that trial and region are not
    joined, or where it alone is kept apart; cluster 0 and unsorted spikes keep
    their number.
    """
    track = next(i for i, t in enumerate(trials) if t.kind == "track1")
    later = [i for i in range(len(trials)) if i != track]
    regions = {(one.trial, one.region) for one in identities if not one.joined}
    single = {
        (one.trial, near.tetrode, near.cluster)
        for one in identities
        for near in one.kept_apart
    }

    def number(index: int, tetrode: int, cluster: int) -> int:
        if cluster > 0 and (
            (index, _region(rat, tetrode)) in regions
            or (index, tetrode, cluster) in single
        ):
            return TRIAL_CLUSTERS * (later.index(index) + 1) + cluster
        return cluster

    apart = {}
    for tetrode, day in spikes.items():
        clusters = day.clusters.copy()
        for index, cluster in day.means:
            mine = (day.trial == index) & (day.clusters == cluster)
            clusters[mine] = number(index, tetrode, cluster)
        lost = tuple(
            one._replace(
                clusters=tuple(number(one.trial, tetrode, c) for c in one.clusters)
            )
            for one in day.lost
        )
        apart[tetrode] = day._replace(clusters=clusters, lost=lost)
    return apart


def read_session_lfp(
    sources: tuple[str | Path, ...],
    channels: tuple[str, ...],
    *,
    layout: Mapping[str, tuple[str, float, float]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Read ``.egf`` channels of the day's trials, in microvolts on the day's clock.

    Parameters
    ----------
    sources : tuple of path
        The fetched ``.egf`` files holding ``channels``.
    channels : tuple of str
        The LFP source's names, in the order of the returned columns.
    layout : Mapping[str, tuple of (str, float, float)]
        For each ``.egf`` file name: the channel it holds, its trial's start
        on the day's clock (s), and its microvolts per stored unit, from its
        trial's ``.set`` file, negative where the voltage was stored negated.

    Returns
    -------
    samples : ndarray, shape (n_time, n_channels)
        Microvolts: stored values x the file's microvolts per stored unit.
    times : ndarray, shape (n_time,)
        Seconds on the day's clock: sample ``k`` (from 1) of a trial at its
        start plus ``k / 4800``.

    Raises
    ------
    ValueError
        If a trial lacks one of ``channels``, or two channels of a trial differ
        in length.
    """
    by_trial: dict[float, dict[str, Path]] = {}
    for source in sources:
        path = Path(source)
        channel, start, _ = layout[path.name]
        by_trial.setdefault(start, {})[channel] = path
    columns, clocks = [], []
    for start in sorted(by_trial):
        held = by_trial[start]
        if missing := [name for name in channels if name not in held]:
            msg = f"the trial starting at {start:g} s has no .egf for {missing}"
            raise ValueError(msg)
        block = []
        for name in channels:
            path = held[name]
            samples, rate, _ = read_continuous(path)
            block.append(samples * layout[path.name][2])
        if len({len(column) for column in block}) != 1:
            msg = f"the channels of the trial at {start:g} s differ in length"
            raise ValueError(msg)
        columns.append(np.column_stack(block))
        clocks.append(start + np.arange(1, len(block[0]) + 1) / rate)
    return np.concatenate(columns), np.concatenate(clocks)


def _egf_channel(settings: Mapping[str, str], slot: int) -> int | None:
    """The recording channel (from 0) of EEG slot ``slot``; None if not saved."""
    if settings.get(f"saveEEG_ch_{slot}", "0") != "1":
        return None
    channel = int(settings.get(f"EEG_ch_{slot}", "0"))
    return channel - 1 if channel > 0 else None


def _channel_name(channel: int) -> str:
    """``"T9.1"`` for channel 32, counted from 0: tetrode 9, its first wire."""
    return f"T{channel // 4 + 1}.{channel % 4 + 1}"


def _described_wire(channel: int, rat: str) -> str:
    """``"tetrode 9 wire 1 (CA1)"`` for channel 32."""
    tetrode = channel // 4 + 1
    return f"tetrode {tetrode} wire {channel % 4 + 1} ({_region(rat, tetrode)})"


class _LFPSlot(NamedTuple):
    """One ``.egf`` file: its trial, the channel it is stored on and its input."""

    file: LFPFile
    trial: _Trial
    recorded_on: int
    input: ChannelInput

    @property
    def wire(self) -> str:
        """``"T10.1"``, or ``"T9.1-T10.1"`` for a difference of two wires."""
        name = _channel_name(self.input.wire)
        if self.input.minus is not None:
            name += f"-{_channel_name(self.input.minus)}"
        return name


def _lfp_slots(entry: SessionEntry, trials: list[_Trial]) -> list[_LFPSlot]:
    """What each of the day's ``.egf`` files recorded, from its trial's ``.set``."""
    slots = []
    for file in entry.lfp_files:
        name = Path(file.path).name
        stem, _, suffix = name.partition(".egf")
        trial = next(t for t in trials if t.stem == stem)
        slot = int(suffix or 1)
        channel = _egf_channel(trial.settings, slot)
        if channel is None:
            msg = (
                f"{name}: {stem}.set does not save EEG slot {slot} on a channel "
                f"(saveEEG_ch_{slot} {trial.settings.get(f'saveEEG_ch_{slot}')!r}, "
                f"EEG_ch_{slot} {trial.settings.get(f'EEG_ch_{slot}')!r}), so the "
                "channel this .egf holds is unknown"
            )
            raise ValueError(msg)
        try:
            source = channel_input(trial.settings, channel)
        except ValueError as exc:
            msg = f"{name}: {exc}"
            raise ValueError(msg) from exc
        slots.append(_LFPSlot(file, trial, channel, source))
    return slots


def _repeated_wires(slots: list[_LFPSlot]) -> dict[str, tuple[str, ...]]:
    """The wires recorded more than once in a trial: the channels each is stored on."""
    channels: dict[tuple[str, str], set[int]] = {}
    for slot in slots:
        held = channels.setdefault((slot.wire, slot.trial.stem), set())
        held.add(slot.recorded_on)
    repeated: dict[str, set[int]] = {}
    for (wire, _), held in channels.items():
        if len(held) > 1:
            repeated.setdefault(wire, set()).update(held)
    return {
        wire: tuple(_channel_name(channel) for channel in sorted(held))
        for wire, held in sorted(repeated.items())
    }


def _lfp_watch_out(slots: list[_LFPSlot], rat: str) -> tuple[str, ...]:
    """What the LFP channels are named for, and which of them are one wire."""
    moved = sorted(
        {
            (slot.wire, _channel_name(slot.recorded_on))
            for slot in slots
            if slot.input.wire != slot.recorded_on
        }
    )
    notes = []
    if moved:
        notes.append(
            "rec.lfp's channels are named by the wire they recorded, which the "
            ".set files' mode_ch and b_in_ch give (inferred), not by the channel "
            "they are stored on: "
            + ", ".join(f"{wire} is stored on {on}" for wire, on in moved)
            + ". Stored signs are undone, so every channel is the voltage at its "
            "wire."
        )
    for wire, stored_on in _repeated_wires(slots).items():
        tetrode = int(wire[1:].partition(".")[0])
        names = ", ".join(f"{wire}_via_{on}" for on in stored_on)
        notes.append(
            f"{names} are {len(stored_on)} recordings of one wire, {wire} in "
            f"{_region(rat, tetrode)}, each with its own gain and filter: use one of "
            "them. Coherence or phase between them compares a wire with itself."
        )
    return tuple(notes)


def _lfp_source(
    entry: SessionEntry, slots: list[_LFPSlot], rat: str, folder: Path
) -> LFPSource | None:
    """The day's ``.egf`` LFP, one channel per file; nothing fetched."""
    if not slots:
        return None
    layout: dict[str, tuple[str, float, float]] = {}
    files = []
    described: dict[str, str] = {}
    repeated = _repeated_wires(slots)
    for slot in slots:
        stored_on = _channel_name(slot.recorded_on)
        label = slot.wire
        if label in repeated:
            label += f"_via_{stored_on}"
        scale = microvolts_per_unit(slot.trial.settings, slot.recorded_on, 2)
        layout[Path(slot.file.path).name] = (
            label, slot.trial.start, slot.input.sign * scale,
        )  # fmt: skip
        files.append(replace(slot.file, channels=(label,)))
        text = _described_wire(slot.input.wire, rat)
        if slot.input.minus is not None:
            text += f" minus {_described_wire(slot.input.minus, rat)}"
        described.setdefault(
            label,
            f"{text}, stored {'negated ' if slot.input.sign < 0 else ''}on recording "
            f"channel {slot.recorded_on + 1} ({stored_on})",
        )
    return LFPSource(
        dataset=entry.info.dataset,
        files=tuple(files),
        sampling_rate=LFP_RATE,
        channels=dict(sorted(described.items())),
        unit="uV",
        unit_basis=Conversion(
            "LFP: stored little-endian int16 x 1000 ADC_fullscale_mv / (gain 32768), "
            "the gain of the slot's recording channel in its trial's .set, negated "
            "where that channel's mode_ch is a negated input; each channel is named "
            "by the wire its mode_ch and b_in_ch give",
            "inferred",
            "the scale is stated: the .set's ADC_fullscale_mv and "
            "gain_ch_<EEG_ch_n - 1> (the Barry lab's eeg_convert_to_volts, as "
            "ported; Neo's axonarawio gives the same scale). No Axona document "
            "found gives the modes: CMBHOME's dacq_set.m and ephysiopy's "
            "axonaIO.py list them alike (0 to 6: signal, reference, -signal, "
            "-reference, signal - reference, reference - signal, grounded), and "
            "scaNpix's loadSet.m takes the wire of modes 1 and 3 from b_in_ch. The "
            "files agree: on the track of R2217-2014-12-13, where neither "
            "saturates, T16.1 stored as -signal and T14.1 as -reference with "
            "reference T16.1 correlate at 1.00 with slope 1.00, and two more pairs "
            "with one reference at 0.98 and 1.00",
        ),
        times_basis=Conversion(
            "LFP times: sample k (from 1) of a trial at its start + k / 4800 s",
            "inferred",
            "the dacqUSB document times the k-th position sample at k / 50 s and "
            "gives no rule for .egf; the same rule is used, which is one sample "
            "(0.21 ms) from the other reading. Each .egf holds duration x 4800 "
            "samples",
        ),
        reader=functools.partial(read_session_lfp, layout=layout),
        ripple_channels=(),
        cache=folder.parents[1],
    )


def _units(
    spikes: Mapping[int, _Spikes], trials: list[_Trial], rat: str
) -> tuple[tuple[NDArray[np.float64], ...], pd.DataFrame]:
    """Every cluster from 1 up on any trial, its spikes over the day, and its table.

    ``spikes`` are numbered by :func:`_apart_from_the_track`.
    """
    import pandas as pd

    rows, trains = [], []
    later = _later_epochs(trials)
    for tetrode in sorted(spikes):
        day = spikes[tetrode]
        for cluster in np.unique(day.clusters[day.clusters > 0]):
            mine = day.clusters == cluster
            trains.append(day.times[mine])
            row = {
                "unit_id": _unit_id(tetrode, int(cluster), later),
                "brain_region": _region(rat, tetrode),
                "label": None,
                "electrode": f"T{tetrode}",
                "cluster": int(cluster),
            }
            for index, trial in enumerate(trials):
                row[f"n_spikes_{EPOCHS[trial.kind]}"] = int(
                    np.sum(mine & (day.trial == index))
                )
            rows.append(row)
    table = pd.DataFrame(rows).set_index("unit_id")
    return tuple(trains), table


def _identity_text(one: _Identity, trials: list[_Trial]) -> str:
    """One trial and region: what was compared, what chance gives, and the verdict."""
    n = len(one.chances)
    text = f"{EPOCHS[trials[one.trial].kind]}, {one.region}: "
    if not n:
        return text + "no cluster to compare, so no evidence; not joined"
    text += (
        f"{one.same} of {n} nearest their own id, {sum(one.chances):.1f} expected by "
        f"chance; {'joined' if one.joined else 'not joined'}"
    )
    chance = _chance_of_as_many(one.same, one.tetrodes)
    if one.joined and chance > 0.05:
        text += (
            f" on weak evidence (renumbered at random, as many would keep their "
            f"id with probability {chance:.2g})"
        )
    if one.kept_apart:
        text += f", but for {_kept_apart_text(one, trials)}"
    near = [n for n in one.nearer_another if not n.clearly]
    if one.joined and near:
        names = ", ".join(
            f"T{n.tetrode}_c{n.cluster} ({n.other:.1f} uV from c{n.nearest}, "
            f"{n.own:.1f} from its own)"
            for n in near
        )
        text += f"; joined though somewhat nearer another id: {names}"
    if one.joined and one.alone:
        text += (
            f"; {one.alone} more joined unchecked, the only cluster of their "
            "tetrode on the track"
        )
    return text


def _kept_apart_text(one: _Identity, trials: list[_Trial]) -> str:
    """Each cluster kept apart in a joined region: its unit and its distances."""
    epoch = EPOCHS[trials[one.trial].kind]
    return ", ".join(
        f"T{n.tetrode}_c{n.cluster}_{epoch} ({n.own:.1f} uV from the track's "
        f"c{n.cluster}, {n.other:.1f} from its c{n.nearest})"
        for n in one.kept_apart
    )


def _cluster_watch_out(
    identities: list[_Identity], trials: list[_Trial]
) -> tuple[str, ...]:
    """Which trials' clusters are the track's units, and on what evidence."""
    if not identities:
        return ()
    found = "; ".join(_identity_text(one, trials) for one in identities)
    return (
        "Each trial was cut on its own (every .cut is 'Exact_cut_for' one trial) "
        "and no file of the deposit says which cluster ids carry over, so a unit's "
        "identity across trials is inferred, for each trial and region, from how "
        "many clusters have a mean waveform nearest that of the same id on the "
        "track (root mean square difference over the four channels, among the "
        f"tetrode's clusters). {found}.",
    )


def _not_joined_warnings(
    identities: list[_Identity], trials: list[_Trial]
) -> list[str]:
    """What an analysis must not do where a trial's ids are not the track's."""
    notes = []
    for one in identities:
        epoch = EPOCHS[trials[one.trial].kind]
        if one.kept_apart:
            freed = ", ".join(f"T{n.tetrode}_c{n.cluster}" for n in one.kept_apart)
            notes.append(
                f"The {epoch}'s {one.region} clusters are the track's units of the "
                "same id, but for these, which are units of their own because their "
                "mean waveforms are much nearer another track cluster's: "
                f"{_kept_apart_text(one, trials)}. No spikes of the {epoch} "
                f"go to the track's {freed}, which is not silence: the cell may "
                "be there under another name. Leave these ids out of an analysis "
                f"that needs one cell in both, such as decoding the {epoch} with "
                "the track's rate maps."
            )
        if one.joined:
            continue
        notes.append(
            f"No {one.region} unit is followed from the track to the {epoch}: the "
            f"{epoch}'s cluster ids do not match the track's by waveform "
            f"({one.same} of {len(one.chances)} nearest their own id, "
            f"{sum(one.chances):.1f} expected by chance). Its {one.clusters} "
            f"{one.region} clusters are units of their own, named "
            f"T<tetrode>_c<cluster>_{epoch}, and the track's {one.region} units have "
            f"no spikes in the {epoch}, which is not silence. Do not decode the "
            f"{epoch} with the track's {one.region} rate maps, or carry a cell class "
            "from one to the other."
        )
    return notes


def _sorting_watch_out(
    spikes: Mapping[int, _Spikes], trials: list[_Trial]
) -> str | None:
    """Which trials leave which tetrodes unsorted."""
    parts = []
    for trial in trials:
        unsorted = sorted(set(trial.tetrodes) - set(trial.cuts))
        if unsorted:
            parts.append(f"{EPOCHS[trial.kind]}: tetrodes {unsorted}")
    if not parts:
        return None
    n_spikes = sum(int(np.sum(day.clusters == UNSORTED)) for day in spikes.values())
    return (
        f"Some tetrodes have no .cut in a trial ({'; '.join(parts)}): their "
        f"{n_spikes:,} spikes there are in rec.marks with cluster -1 and in no "
        "unit, so a unit's silence in that trial is not an absence of firing."
    )


def _lost_spikes_watch_out(tetrode: int, lost: _Lost, later: tuple[str, ...]) -> str:
    """What a tetrode file's zero-filled end leaves out, for the watch-outs."""
    units = (
        "No unit loses spikes: the .cut puts every lost spike in cluster 0, "
        "Tint's unassigned."
        if not lost.clusters
        else "Units "
        + ", ".join(_unit_id(tetrode, c, later) for c in lost.clusters)
        + " lose their spikes in that span; their silence there is not an "
        "absence of firing."
    )
    return (
        f"{lost.file} holds {lost.kept:,} of the {lost.kept + lost.lost:,} spikes "
        "its header counts: its bytes are zero from the next spike to the end of "
        "the file, where its data_end marker should be, so the rest were lost. T"
        f"{tetrode} has no detected spikes from {lost.start:.1f} to {lost.stop:.1f} "
        f"s on the day's clock. {units} In rec.marks, leave T{tetrode} out of "
        "that span: a clusterless decode would read the lost spikes as no firing."
    )


def _tracking_watch_outs(
    track: PositionTrack,
    times: NDArray[np.float64],
    positions: NDArray[np.float64],
    headings: NDArray[np.float64],
    distance: NDArray[np.float64],
    width: float,
) -> list[str]:
    """The findings of the track trial's tracking, each with its numbers."""
    notes = []
    big = np.mean(np.any(track.words[:, :2] == UNTRACKED, axis=1))
    little = np.mean(np.any(track.words[:, 2:4] == UNTRACKED, axis=1))
    notes.append(
        f"The big LED is not found in {big:.1%} of the track frames (1023 in the "
        f".pos file; positions are NaN there) and the little one in {little:.1%}: "
        f"both are found in {np.mean(np.isfinite(headings)):.1%} of frames."
    )
    tracked = np.isfinite(distance)
    off = float(np.mean(distance[tracked] > width / 2))
    notes.append(
        f"{off:.1%} of tracked samples lie beyond the {width:.3g} cm track_width of "
        "the fitted Z and fall in no bin of rec.env."
    )
    repeats = int(np.sum(np.diff(track.frame_counter.astype(np.int64)) == 0))
    if repeats:
        notes.append(
            f"The .pos frame counter repeats {repeats} times on the track: the "
            "dacqUSB document says to ignore it, and frame k is timed at k / 50 "
            "s, as the Barry lab's reader does."
        )
    if np.any(np.isfinite(headings)):
        offset, spread = heading_vs_movement(
            times, positions, headings, min_speed=HEADING_MIN_SPEED
        )
        notes.append(
            "No headings: where both LEDs are found, the direction from the little "
            "LED to the big one (the lab's front light, lightBearing_1 subtracted), "
            f"minus the direction of movement above {HEADING_MIN_SPEED:g} cm/s, has "
            f"a circular mean of {np.degrees(offset):+.0f} degrees and a median "
            f"spread of {np.degrees(spread):.0f} degrees, so it does not give the "
            "head's direction. params['little_led_positions'] keeps that LED."
        )
    return notes


def _paper_watch_out(session: str, n_ca1: int) -> str:
    """What the paper's Supplementary Table 1 says of this day, and how it is matched.

    ``n_ca1`` counts the CA1 units sorted on the track, where the paper found
    its place cells.
    """
    rat = session.split("-")[0]
    match = PAPER_SESSIONS.get(session)
    rows = PAPER_TABLE[rat]
    listed = "; ".join(
        f"session {k}: {p} place cells, {g} grid cells"
        for k, (p, g, _) in enumerate(rows, 1)
    )
    if match is None:
        # A session's place cells are among its CA1 units.
        ruled_out = [k for k, (p, _, _) in enumerate(rows, 1) if p > n_ca1]
        if ruled_out:
            left = [k for k in range(1, len(rows) + 1) if k not in ruled_out]
            fewer = " and ".join(f"{rows[k - 1][0]}" for k in ruled_out)
            return (
                f"This day is the paper's {rat} session "
                f"{' or '.join(map(str, left))} of {len(rows)} (inferred), and "
                f"which cannot be told: it has {n_ca1} CA1 units on the track, fewer than the "
                f"{fewer} place cells of session "
                f"{' and '.join(map(str, ruled_out))}. Supplementary Table 1 "
                f"lists {listed}."
            )
        return (
            f"Which of the paper's {len(rows)} {rat} sessions this day is cannot be "
            f"told: Supplementary Table 1 lists {listed}, and the day has {n_ca1} "
            "CA1 units on the track, which rules none of them out."
        )
    _, number, evidence = match
    place, grid, events = rows[number - 1]
    return (
        f"Taken as the paper's {rat} session {number} of {len(rows)} (inferred: "
        f"{evidence}). Supplementary Table 1 lists {place} place cells, {grid} grid "
        f"cells and {events} under 'Number of events' for it."
    )


def _session_notes(
    entry: SessionEntry,
    trials: list[_Trial],
    units: pd.DataFrame,
    track: PositionTrack,
    *,
    length: float,
    times: NDArray[np.float64],
    positions: NDArray[np.float64],
    headings: NDArray[np.float64],
    lab_speed: NDArray[np.float64],
    distance: NDArray[np.float64],
    width: float,
    spikes: dict[int, _Spikes],
    identities: list[_Identity],
    lost_spikes: list[str],
    runs: NDArray[np.float64],
    direction: NDArray[np.str_],
    stops: NDArray[np.float64],
    epochs: Mapping[str, NDArray[np.float64]],
) -> list[str]:
    """The day's watch-outs found in its files, in order.

    Parameters
    ----------
    entry : SessionEntry
    trials : list of _Trial
    units : pandas.DataFrame
        The units table.
    track : PositionTrack
        The track trial's ``.pos``.
    length : float
        The fitted Z's length, cm.
    times, positions, headings : ndarray
        The track trial's samples, s, cm and radians.
    lab_speed : ndarray, shape (n_time,)
        The Barry lab's speed (:func:`_lab_speed`), cm/s.
    distance : ndarray, shape (n_time,)
        Each sample's distance from the track, cm.
    width : float
        ``track_width``, cm.
    spikes : dict of int to _Spikes
        Each tetrode's spikes over the day.
    identities : list of _Identity
        Each trial and region's clusters against the track's.
    lost_spikes : list of str
        The zero-filled tetrode files' notes.
    runs, direction : ndarray
        The runs and their directions (:func:`run_intervals`).
    stops : ndarray, shape (n_stops, 2)
        The corner stops.
    epochs : mapping of str to ndarray
        The day's epochs, with ``engaged`` and ``disengaged``.

    Returns
    -------
    list of str
    """
    gaps = [
        f"{EPOCHS[b.kind]} starts {b.start - (a.start + a.duration):.0f} s after "
        f"{EPOCHS[a.kind]} ends"
        for a, b in pairwise(trials)
    ]
    notes = [
        _paper_watch_out(
            entry.session,
            int(
                np.sum((units["brain_region"] == "CA1") & (units["n_spikes_track"] > 0))
            ),
        ),
        "The rest and open-field trials are in other tracking windows than the "
        "track, so their positions are not in rec.positions: they are "
        "params['rest_times'] and params['rest_positions'] (and open_field_...), "
        "cm in that trial's own window. The trials are placed on one clock by "
        f"their .set trial_time, to the second ({'; '.join(gaps)}).",
        "Positions are on the camera's axes, whose y runs down the image: with "
        "y up, a plot is mirrored.",
        f"Lengths are {'longer' if length > STATED_LENGTH else 'shorter'} than "
        f"the stated apparatus: at the .pos header's pixels_per_metre "
        f"({track.pixels_per_metre:g}, the .set's tracker_pixels_per_metre), the "
        f"fitted Z is {length:.0f} cm from end to end, "
        f"{length / STATED_LENGTH:.2f} times the stated {ARM_LENGTH:g} + "
        f"{DIAGONAL_LENGTH:g} + {ARM_LENGTH:g} cm "
        f"({length * track.pixels_per_metre / 100:.0f} pixels). So a cm here is "
        f"{STATED_LENGTH / length:.2f} cm of the apparatus, and every threshold "
        "in cm (the 2 cm bins, a 30 cm band, speeds in cm/s) spans that much "
        "of it; positions are not rescaled. The lab's code converts pixels "
        "with the same header value, so the paper's 2 cm bins were most likely "
        "in these units (inferred).",
        *_tracking_watch_outs(track, times, positions, headings, distance, width),
    ]
    notes.extend(_not_joined_warnings(identities, trials))
    notes.extend(_cluster_watch_out(identities, trials))
    if (unsorted := _sorting_watch_out(spikes, trials)) is not None:
        notes.append(unsorted)
    notes.extend(lost_spikes)
    n_runs = len(runs)
    notes.append(
        f"{n_runs} runs from end to end ({np.sum(direction == 'outbound')} outbound, "
        f"{np.sum(direction == 'inbound')} inbound; the paper: 'rats completed 20 "
        "full laps'), each from leaving one end's 10 cm to reaching the other's."
    )
    durations = stops[:, 1] - stops[:, 0]
    if durations.size:
        notes.append(
            f"{durations.size} corner stops (rec.epochs['corner_stops']: within "
            f"{CORNER_ZONE:g} cm of a corner until {CORNER_LEAVE:g} cm away, our "
            f"choice), {np.mean(durations):.1f} s long on average (SD "
            f"{np.std(durations):.1f} s; Ólafsdóttir et al. 2017: 'mean pause "
            "duration = 10.71 s [SD = 16.49 s]', over their 24 sessions). "
            f"{len(epochs['engaged'])} engaged and {len(epochs['disengaged'])} "
            "disengaged sections, the paper's first and last 5 s of a stop and the "
            "time between."
        )
        speed = session_speed(times, positions)
        if speed is not None:
            inside = np.zeros(times.size, dtype=bool)
            for start, stop in stops:
                inside |= (times >= start) & (times <= stop)
            known = np.isfinite(speed[inside])
            slow = float(np.mean(speed[inside][known] < IMMOBILE_SPEED))
            lab_slow = float(np.mean(lab_speed[inside] < IMMOBILE_SPEED))
            notes.append(
                f"At the corners the speed (compute_speed's defaults) is unknown "
                f"in {1 - known.mean():.1%} of the stops' samples (the big LED "
                f"not found at or next to them) and below {IMMOBILE_SPEED:g} cm/s in "
                f"{slow:.1%} of the others: the head LED moves while the rat "
                "eats. The 2017 paper's events must stay below that speed, and "
                "ripple_detection leaves out an event with any sample of unknown "
                "speed. params['lab_speed'], the Barry lab's speed, is known at "
                f"every sample and below {IMMOBILE_SPEED:g} cm/s in "
                f"{lab_slow:.1%} of the stops' samples."
            )
    return notes


def load_session(
    entry: SessionEntry, path_or_stream: str | os.PathLike[str]
) -> Recording:
    """Read one recording day's files into a :class:`Recording`.

    Parameters
    ----------
    entry : SessionEntry
        The session's registry entry.
    path_or_stream : str or path
        The directory holding the fetched members.

    Returns
    -------
    Recording
        Unchecked; :func:`neurospatial.datasets.load` runs the checks.

    Raises
    ------
    ValueError
        If a trial lacks its ``.set`` or ``.pos``, two trials overlap, a cut
        file is for another trial or another number of spikes, the track
        trial's ``.set`` has no ``lightBearing_1`` angle, an ``.egf`` file's
        slot is not saved on a channel in its ``.set`` or the ``.set`` does not
        say which wire that channel recorded, or a file breaks its format.

    Warns
    -----
    UserWarning
        For each tetrode file whose end is zero-filled: which spikes it
        lost, and whether any unit loses spikes. For each trial and brain
        region whose cluster ids are not the track's, as a whole or for some
        clusters: which units are not followed across the two. The same notes
        are in the recording's watch-outs.
    """
    from neurospatial import Intervals

    folder = Path(path_or_stream)
    names = {Path(member.path).name for member in entry.members}
    trials = _trials(folder, names)
    rat = entry.session.split("-")[0]
    track_trial = next(t for t in trials if t.kind == "track1")
    track = read_position(track_trial.position)
    lab_speed = _lab_speed(track)
    times = track.times
    positions = _positions_cm(track, 0)
    little = _positions_cm(track, 1)
    bearing = _light_bearing(track_trial)
    headings = _headings(positions, little, bearing)
    env, nodes, width, placement = _declared_track(times, positions, entry.session)
    linear, distance = _linear(positions, nodes)
    segments = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    length = float(np.sum(segments))
    runs, direction = run_intervals(times, linear, length)
    train = alternate_within(direction)

    tetrodes = sorted({t for trial in trials for t in trial.tetrodes})
    as_cut = {t: _tetrode_spikes(trials, t) for t in tetrodes}
    identities = _identities(as_cut, trials, rat)
    spikes = _apart_from_the_track(as_cut, identities, trials, rat)
    spike_times, units = _units(spikes, trials, rat)
    lost_spikes = [
        _lost_spikes_watch_out(tetrode, lost, _later_epochs(trials))
        for tetrode, day in spikes.items()
        for lost in day.lost
    ]
    for note in (*lost_spikes, *_not_joined_warnings(identities, trials)):
        warnings.warn(note, UserWarning, stacklevel=3)  # load_session <- load <- user

    epochs: dict[str, NDArray[np.float64]] = {
        EPOCHS[t.kind]: np.array([[t.start, t.start + t.duration]]) for t in trials
    }
    epochs["outbound"] = runs[direction == "outbound"]
    epochs["inbound"] = runs[direction == "inbound"]
    corners = np.cumsum(segments)[:-1]
    stops, stop_direction, stop_corner = corner_stops(times, linear, corners)
    epochs["corner_stops"] = stops
    epochs["engaged"], epochs["disengaged"] = engagement_sections(stops)
    params: dict[str, Any] = {
        "bin_size": BIN_SIZE,
        "min_speed": MIN_SPEED,
        "bandwidth": BANDWIDTH,
        "dt": DT,
        "replay_dt": REPLAY_DT,
        "analysis_epochs": runs,
        "train_epochs": runs[train],
        "test_epochs": runs[~train],
        "track_nodes": nodes,
        "track_length": length,
        "track_width": width,
        "end_exclusion": END_EXCLUSION,
        "corner_exclusion": CORNER_EXCLUSION,
        "min_speed_2017": MIN_SPEED_2017,
        "immobile_speed": IMMOBILE_SPEED,
        "corner_stop_direction": stop_direction,
        "corner_stop_corner": stop_corner,
        "paper_session": (PAPER_SESSIONS.get(entry.session) or (None, None, ""))[:2],
        "little_led_positions": little,
        "lab_speed": lab_speed,
    }
    for trial in trials:
        if trial.kind == "track1":
            continue
        other = read_position(trial.position)
        name = EPOCHS[trial.kind]
        params[f"{name}_times"] = other.times + trial.start
        params[f"{name}_positions"] = _positions_cm(other, 0)

    files = {
        f"T{t}": tuple(
            (trial.tetrodes[t].name, f"{trial.stem}.set")
            for trial in trials
            if t in trial.tetrodes
        )
        for t in tetrodes
    }
    marks = SpikeMarks(
        electrodes=tuple(f"T{t}" for t in tetrodes),
        times=tuple(spikes[t].times for t in tetrodes),
        amplitudes=tuple(spikes[t].amplitudes for t in tetrodes),
        clusters=tuple(spikes[t].clusters for t in tetrodes),
        unit="uV",
        basis=Conversion(
            "marks: each channel's largest stored sample of the spike's 50 x "
            "1000 ADC_fullscale_mv / (gain_ch 128), in microvolts",
            "stated",
            "the dacqUSB document's tetrode layout (50 8-bit samples per "
            "channel); ephysiopy's axonaIO scales tetrode waveforms by "
            "ADC_fullscale_mv / 1000 / gain / 128 volts with the gains of "
            "channels 4 (tetrode - 1) to 4 (tetrode - 1) + 3",
        ),
        reader=functools.partial(read_waveforms, files=files),
        folder=folder,
        regions={f"T{t}": _region(rat, t) for t in tetrodes},
    )
    slots = _lfp_slots(entry, trials)
    notes = _session_notes(
        entry,
        trials,
        units,
        track,
        length=length,
        times=times,
        positions=positions,
        headings=headings,
        lab_speed=lab_speed,
        distance=distance,
        width=width,
        spikes=spikes,
        identities=identities,
        lost_spikes=lost_spikes,
        runs=runs,
        direction=direction,
        stops=stops,
        epochs=epochs,
    )
    return Recording(
        **entry.identity(path_or_stream),
        animal=f"rat {rat}",
        apparatus=entry.info.apparatus,
        brain_regions=entry.info.brain_regions,
        clock=(
            "the track trial's Axona clock, from its first sample; the rest and "
            "open-field trials placed by their .set start times"
        ),
        times=times,
        spike_times=spike_times,
        units=units,
        env=env,
        env_kind="inferred",
        env_source=(
            f"the stated Z-track (two {ARM_LENGTH:g} cm runways joined by a "
            f"{DIAGONAL_LENGTH:g} cm diagonal, {RUNWAY_WIDTH:g} cm wide; the "
            f"paper's Online Methods) fitted to the track samples, {BIN_SIZE:g} cm "
            "bins"
        ),
        track_width_quantile=TOLERANCE_QUANTILE if width > RUNWAY_WIDTH else None,
        positions=positions,
        position_units="cm",
        tracking="the head: the big of the two headstage LEDs, by the overhead camera",
        epochs=epochs,
        trials=Intervals.from_arrays(runs[:, 0], runs[:, 1], direction=direction),
        params=params,
        conversions=(
            Conversion(
                "spike_times: each tetrode file's big-endian 4-byte timestamps / "
                "its timebase (96 kHz), plus the trial's start",
                "stated",
                "the dacqUSB document: 'divided by 96000 to get a time in seconds'; "
                "each tetrode header's timebase",
            ),
            Conversion(
                "trial starts: the .set trial_time of the rest and open-field "
                "trials minus the track trial's, to the second",
                "inferred",
                "each Axona file's clock starts at 0 s; the .set files give each "
                "trial's start to the second and its duration, and the trials do "
                "not overlap",
            ),
            Conversion(
                "units: clusters 1 and up of each trial's Tint .cut; a trial's "
                "clusters are the track's units of the same id where the region's "
                "mean waveforms agree and their own is not much nearer another "
                "id's, and units of their own elsewhere",
                "inferred",
                "no file of the deposit says which ids carry over; "
                + (
                    "; ".join(_identity_text(one, trials) for one in identities)
                    or "only the track is sorted"
                ),
            ),
            Conversion(
                "positions: the big LED's pixels x 100 / pixels_per_metre "
                f"({track.pixels_per_metre:g}), cm; 1023 is NaN",
                "stated",
                "the .pos header's pixels_per_metre; the dacqUSB document: "
                "'If a position wasn't tracked ... the values for x and y will "
                "both be 0x3ff (= 1023)'",
            ),
            Conversion(
                "times: frame k (from 1) at k / 50 s, not the frame counter",
                "stated",
                "the Barry lab's reader (PythonSpkAnalysis d51c15a, "
                "postprocess_pos_data: times = np.arange(1, n_pos + 1) / "
                "sample_rate); the dacqUSB document says the counter 'should be "
                "ignored' and 'the Xth sample in the file was taken at time X/50 "
                "seconds', which does not say whether X counts from 0. "
                "ephysiopy's counter / 50 s puts frames 20 ms earlier",
            ),
            placement,
        ),
        watch_outs=(
            *WATCH_OUTS.get(entry.session, ()),
            *notes,
            *_lfp_watch_out(slots, rat),
        ),
        lfp=_lfp_source(entry, slots, rat, folder),
        marks=marks,
    )

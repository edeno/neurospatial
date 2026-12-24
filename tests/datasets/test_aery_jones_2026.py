"""Aery Jones et al. (2026), DANDI 001701: synthetic NWB files and the real session."""

from __future__ import annotations

import datetime
import itertools
import re

import numpy as np
import pytest

from neurospatial.datasets import DatasetCheckError, load
from neurospatial.datasets._checks import run_checks

#: The synthetic maze, cm: two junctions and a port 50 cm along each arm.
JUNCTIONS = {"west": np.array([30.0, 50.0]), "east": np.array([52.0, 50.0])}
ARM_ANGLES = {
    "northwest": 120.0,
    "southwest": -120.0,
    "northeast": 60.0,
    "southeast": -60.0,
}
PORTS = {
    arm: JUNCTIONS[arm.removeprefix("north").removeprefix("south")]
    + 50.0 * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    for arm, angle in ARM_ANGLES.items()
}
#: One lap of the synthetic path: every arm run out and back.
LAP = (
    PORTS["northwest"],
    JUNCTIONS["west"],
    JUNCTIONS["east"],
    PORTS["northeast"],
    JUNCTIONS["east"],
    PORTS["southeast"],
    JUNCTIONS["east"],
    JUNCTIONS["west"],
    PORTS["southwest"],
    JUNCTIONS["west"],
    PORTS["northwest"],
)
#: Running speed, cm/s; the first position sample, s; the neural recording, s.
SPEED = 20.0
START = 12.5
DURATION = 240.0
LFP_RATE = 625.0
MEC = "Entorhinal area medial part dorsal zone"


def _path(n_samples, rate, *, laps=LAP):
    """Positions along the lap at ``SPEED`` and the direction of movement."""
    corners = np.array(laps)
    lengths = np.linalg.norm(np.diff(corners, axis=0), axis=1)
    edges = np.r_[0.0, np.cumsum(lengths)]
    travelled = (SPEED * np.arange(n_samples) / rate) % edges[-1]
    leg = np.searchsorted(edges, travelled, side="right") - 1
    unit = np.diff(corners, axis=0)[leg] / lengths[leg, None]
    xy = corners[leg] + (travelled - edges[leg])[:, None] * unit
    return xy, np.arctan2(unit[:, 1], unit[:, 0])


def _write_session(
    path,
    *,
    rate=60.0,
    probes=("medial entorhinal cortex",),
    position_unit="centimeters",
    heading="movement",
    laps=LAP,
    lfp_duration=DURATION,
    last_spike=DURATION - 0.5,
):
    """An NWB file laid out as DANDI 001701's.

    ``probes`` gives each electrode group's location, ``probe_0`` first;
    ``heading`` is ``"movement"`` (radians, as the files hold), ``"degrees"``
    (what their unit claims), ``"offset"`` (turned 0.3 rad) or ``"random"``.
    Tracking covers ``START`` to ``DURATION`` at 60 frames/s whatever ``rate``
    is stored.
    """
    pynwb = pytest.importorskip("pynwb")
    from pynwb.behavior import CompassDirection, Position, SpatialSeries
    from pynwb.ecephys import LFP, ElectricalSeries
    from pynwb.file import Subject

    nwb = pynwb.NWBFile(
        "X Maze",
        "synthetic",
        datetime.datetime(2022, 2, 21, tzinfo=datetime.timezone.utc),
        subject=Subject(
            subject_id="Synthetic", species="Mus musculus", sex="M", genotype="WT"
        ),
    )
    n_samples = int((DURATION - START) * 60.0)
    xy, movement = _path(n_samples, 60.0, laps=laps)
    rng = np.random.default_rng(1)
    xy = xy + 1.0 * np.column_stack(
        [np.sin(np.arange(n_samples) / 41.0), np.cos(np.arange(n_samples) / 53.0)]
    )
    stored = {
        "movement": movement,
        "degrees": np.degrees(movement),
        "offset": np.angle(np.exp(1j * (movement + 0.3))),
        "random": rng.uniform(-np.pi, np.pi, n_samples),
    }[heading]
    xy[500:520] = np.nan  # the LEDs lost, in both series
    stored = stored.copy()
    stored[500:520] = np.nan
    behavior = nwb.create_processing_module("behavior", "behavior")
    position = Position(name="Position")
    position.add_spatial_series(
        SpatialSeries(
            name="position",
            description="position",
            data=xy,
            starting_time=START,
            rate=rate,
            reference_frame="(0,0) is bottom left corner",
            unit=position_unit,
        )
    )
    behavior.add(position)
    compass = CompassDirection(name="CompassDirection")
    compass.add_spatial_series(
        SpatialSeries(
            name="head direction",
            description="head direction",
            data=stored,
            starting_time=START,
            rate=rate,
            reference_frame="0 is east",
            unit="degrees",
        )
    )
    behavior.add(compass)
    locations = {
        "medial entorhinal cortex": [MEC, MEC, "Parasubiculum", "Above brain"],
        "hippocampus": ["cing", "CA1", "CA1", "alv"],
    }
    groups = []
    for index, location in enumerate(probes):
        # The files state a manufacturer, which pynwb deprecates: the loader
        # reads them where warnings are errors, as here.
        with pytest.warns(DeprecationWarning, match="'manufacturer' field"):
            device = nwb.create_device(
                name=f"Probe {index}",
                description="Neuropixel 1.0" if len(probes) == 1 else "Neuropixel 2.0",
                manufacturer="IMEC",
            )
        group = nwb.create_electrode_group(
            name=f"probe_{index}",
            description=f"electrode group for probe_{index}",
            location=location,
            device=device,
        )
        groups.append(group)
        for site in locations[location]:
            nwb.add_electrode(group=group, location=site)
    # As the authors' code does: a unit's row is its peak channel on its own
    # probe, so every unit of a second probe lands on the first probe's rows.
    for unit, row in enumerate((0, 1, 3, 2)):
        nwb.add_unit(
            spike_times=np.sort(rng.uniform(0.01, last_spike, 400 + unit)),
            electrodes=[row],
            electrode_group=groups[0],
        )
    for index in range(len(probes)):
        series = ElectricalSeries(
            name="LFP",
            data=30.0 * rng.standard_normal((int(lfp_duration * LFP_RATE), 1)),
            electrodes=nwb.create_electrode_table_region([0], "all electrodes"),
            starting_time=0.0,
            rate=LFP_RATE,
            conversion=1e6,
            filtering="2nd-order Butterworth 0.5-300Hz",
        )
        lfp = LFP(name="LFP")
        nwb.create_processing_module(f"probe_{index}_channel_{100 + index}", "LFP").add(
            lfp
        )
        lfp.add_electrical_series(series)
    with pynwb.NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    return START + np.arange(n_samples) / rate, xy, stored


@pytest.fixture
def entry(session_entry):
    return session_entry("aery_jones_2026")


@pytest.fixture
def synthetic(tmp_path):
    path = tmp_path / "session.nwb"
    times, xy, heading = _write_session(path)
    return path, times, xy, heading


def _watch_out(rec, text):
    (found,) = [w for w in rec.watch_outs if text in w]
    return found


def test_loads_positions_headings_units_and_epochs(synthetic, entry):
    from neurospatial.datasets import aery_jones_2026

    path, times, xy, heading = synthetic
    rec = run_checks(
        aery_jones_2026.load_session(entry, path), stated=entry.info.stated
    )
    assert rec.failed_checks == ()
    np.testing.assert_allclose(rec.times, times, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(rec.positions, xy)
    # Wrapped to [-π, π], which moves a value already inside by an ulp at most.
    np.testing.assert_allclose(rec.headings, heading, rtol=0, atol=1e-12)
    assert rec.position_units == "cm"
    np.testing.assert_array_equal(rec.epochs["tracking"], [[times[0], times[-1]]])
    np.testing.assert_array_equal(rec.epochs["before_tracking"], [[0.0, START]])
    np.testing.assert_array_equal(rec.params["analysis_epochs"], rec.epochs["tracking"])
    assert rec.trials is None
    assert rec.n_units == 4
    assert list(rec.units["peak_channel"]) == [0, 1, 3, 2]
    assert list(rec.units["brain_region"]) == [MEC, MEC, "Above brain", "Parasubiculum"]
    assert list(rec.units["electrode_group"]) == ["probe_0"] * 4
    assert "day 7 on the X-maze (match-to-sample" in rec.apparatus
    assert _watch_out(rec, "no trial table")
    outside = _watch_out(rec, "outside any brain area")
    assert outside.startswith("The file locates the electrodes of 1 of the 4 units")


def test_heading_labelled_degrees_is_read_as_radians(synthetic, entry, tmp_path):
    """The files' unit says degrees; the values are radians and follow the path."""
    from neurospatial.datasets import aery_jones_2026

    path, _, _, _ = synthetic
    rec = aery_jones_2026.load_session(entry, path)
    headings = next(c for c in rec.conversions if c.text.startswith("headings"))
    assert headings.basis == "inferred"
    assert "unit 'degrees'" in headings.evidence
    follows = _watch_out(rec, "heading minus the direction of movement")
    assert follows.startswith("Heading follows movement: ")
    assert "mean +0.00 rad" in follows or "mean -0.00 rad" in follows
    in_degrees = tmp_path / "degrees.nwb"
    _write_session(in_degrees, heading="degrees")
    with pytest.raises(ValueError, match="beyond π"):
        aery_jones_2026.load_session(entry, in_degrees)


@pytest.mark.parametrize(
    ("heading", "starts"),
    [
        ("offset", "The heading follows movement with an offset: "),
        ("random", "The heading does not follow movement in this session: "),
    ],
)
def test_heading_off_the_path_is_kept_and_reported(tmp_path, entry, heading, starts):
    from neurospatial.datasets import aery_jones_2026

    path = tmp_path / "session.nwb"
    _, _, stored = _write_session(path, heading=heading)
    rec = aery_jones_2026.load_session(entry, path)
    np.testing.assert_allclose(rec.headings, stored, rtol=0, atol=1e-12)
    found = _watch_out(rec, "heading minus the direction of movement")
    assert found.startswith(starts)
    if heading == "offset":
        assert "mean +0.30 rad" in found


def test_maze_is_fitted_to_the_path(synthetic, entry):
    """Junctions where the arms cross, ports 50 cm out, the paper's linear order."""
    from neurospatial.datasets import aery_jones_2026

    path, _, _, _ = synthetic
    rec = aery_jones_2026.load_session(entry, path)
    assert rec.env_kind == "inferred"
    for arm, port in PORTS.items():
        np.testing.assert_allclose(rec.env.regions[f"{arm}_port"].data, port, atol=1.5)
    fitted = next(c for c in rec.conversions if "four arms" in c.text)
    assert fitted.basis == "inferred"
    angles = re.search(r"arms at (.+) degrees", fitted.text).group(1).split(", ")
    np.testing.assert_allclose(
        [float(angle) for angle in angles], list(ARM_ANGLES.values()), atol=2.0
    )
    # Linearized as the paper's maze: northwest arm, 15 cm, southwest arm,
    # centre arm, northeast arm, 15 cm, southeast arm.
    linear = np.asarray(rec.env.to_linear(np.array(list(PORTS.values()))))
    centre = float(np.linalg.norm(JUNCTIONS["east"] - JUNCTIONS["west"]))
    np.testing.assert_allclose(
        linear, [0.0, 65.0, 115.0 + centre + 50.0, 180.0 + centre + 50.0], atol=3.0
    )
    assert (
        0.005
        < np.mean(np.asarray(rec.env.bin_at(rec.positions[tracked(rec)])) < 0)
        < 0.02
    )


def tracked(rec):
    return np.isfinite(rec.positions).all(axis=1)


def _last_spike(rec):
    return max(float(train[-1]) for train in rec.spike_times)


def test_an_unvisited_arm_refuses(tmp_path, entry):
    from neurospatial.datasets import aery_jones_2026

    path = tmp_path / "session.nwb"
    _write_session(path, laps=LAP[:8])  # the southwest arm is never entered
    with pytest.raises(ValueError, match="the southwest arm has 0 tracked samples"):
        aery_jones_2026.load_session(entry, path)


def test_two_probe_file_leaves_brain_regions_missing(tmp_path, entry):
    """Both probes' units point at the first probe's rows: no region is read."""
    from neurospatial.datasets import aery_jones_2026

    path = tmp_path / "session.nwb"
    _write_session(path, probes=("hippocampus", "medial entorhinal cortex"))
    rec = run_checks(
        aery_jones_2026.load_session(entry, path), stated=entry.info.stated
    )
    assert rec.units["brain_region"].isna().all()
    assert list(rec.units["peak_channel"]) == [0, 1, 3, 2]
    assert rec.brain_regions == entry.info.brain_regions
    found = _watch_out(rec, "brain regions cannot be read")
    assert "probe_0 (Neuropixel 2.0 in hippocampus)" in found
    assert "gives all 4 units to {'probe_0': 4}" in found
    assert not any("outside any brain area" in w for w in rec.watch_outs)
    assert list(rec.lfp.channels) == ["probe_0_channel_100", "probe_1_channel_101"]
    assert rec.lfp.ripple_channels == ("probe_0_channel_100",)


def test_a_truncated_camera_rate_is_reported_and_refused(tmp_path, entry):
    """60 frames/s stored as 59 Hz: tracking outlasts the spikes, and the rate check fails."""
    from neurospatial.datasets import aery_jones_2026

    path = tmp_path / "session.nwb"
    times, _, _ = _write_session(path, rate=59.0)
    rec = aery_jones_2026.load_session(entry, path)
    overrun = times[-1] - _last_spike(rec)
    assert overrun > 3.0
    found = _watch_out(rec, "The position clock is wrong in this session")
    assert f"{overrun:.1f} s after the last spike" in found
    assert "The stored rate, 59 Hz, is too low" in found
    with pytest.raises(DatasetCheckError, match="failed the 'units' check"):
        run_checks(rec, stated=entry.info.stated)


def test_lfp_is_read_as_stored_on_the_file_clock(synthetic, entry):
    from neurospatial.datasets import aery_jones_2026

    path, _, _, _ = synthetic
    rec = aery_jones_2026.load_session(entry, path)
    assert rec.lfp.unit == "uV"
    assert rec.lfp.unit_basis.basis == "inferred"
    assert rec.lfp.sampling_rate == LFP_RATE
    assert rec.lfp.ripple_channels == ()  # one probe, in entorhinal cortex
    assert rec.lfp.channels["probe_0_channel_100"].startswith(
        "channel 100 of probe_0, Neuropixel 1.0 in medial entorhinal cortex"
    )
    samples, times = aery_jones_2026._read_lfp((path,), ("probe_0_channel_100",))
    assert samples.shape == (int(DURATION * LFP_RATE), 1)
    # As stored: the series' conversion (1e6) is not applied.
    assert 25.0 < samples.std() < 35.0
    np.testing.assert_allclose(times[:3], [0.0, 1 / LFP_RATE, 2 / LFP_RATE])


def test_an_lfp_that_outlasts_the_spikes_is_not_offered(tmp_path, entry):
    """As in the one published file whose LFP is another day's."""
    from neurospatial.datasets import aery_jones_2026

    path = tmp_path / "session.nwb"
    _write_session(path, lfp_duration=DURATION + 60.0)
    rec = aery_jones_2026.load_session(entry, path)
    assert rec.lfp is None
    found = _watch_out(rec, "It is not this session's, and rec.lfp is None")
    last = _last_spike(rec)
    assert f"The file's LFP runs 300 s, {300 - last:.0f} s past the last spike" in found


def test_refuses_positions_not_in_cm(tmp_path, entry):
    from neurospatial.datasets import aery_jones_2026

    path = tmp_path / "session.nwb"
    _write_session(path, position_unit="pixels")
    with pytest.raises(ValueError, match="not cm"):
        aery_jones_2026.load_session(entry, path)


def test_the_schedule_names_each_day(session_entry, synthetic):
    from neurospatial.datasets import aery_jones_2026

    path, _, _, _ = synthetic
    late = session_entry("aery_jones_2026", "sub-AppleBottom_ses-AppleBottom-DY11-g1")
    rec = aery_jones_2026.load_session(late, path)
    assert "day 11 on the X-maze (nonmatch-to-sample" in rec.apparatus


@pytest.mark.realdata
def test_loads_default_session(session_entry, assert_default_session):
    """A one-probe mouse on day 7: 402 units, 276 in medial entorhinal cortex."""
    rec = load("aery_jones_2026")
    assert_default_session(rec, session_entry("aery_jones_2026"))
    assert rec.n_units == 402
    assert rec.units["brain_region"].value_counts().to_dict() == {
        MEC: 276,
        "Posterolateral visual area": 110,
        "Primary visual area": 15,
        "Above brain": 1,
    }
    assert rec.times.size == 77_072
    assert rec.sampling_rate == pytest.approx(60.0)
    np.testing.assert_allclose(rec.epochs["before_tracking"], [[0.0, 3.753741]])
    assert rec.tracked_fraction == pytest.approx(0.9853, abs=1e-4)
    assert rec.env.n_bins == 113
    np.testing.assert_allclose(
        rec.env.regions["southwest_port"].data, [9.4, 5.7], atol=0.05
    )
    np.testing.assert_allclose(
        rec.env.regions["northeast_port"].data, [75.4, 94.4], atol=0.05
    )
    follows = next(w for w in rec.watch_outs if "heading minus the direction" in w)
    assert "mean -0.08 rad, spread 9 degrees" in follows
    assert rec.lfp.ripple_channels == ()
    assert list(rec.lfp.channels) == ["probe_0_channel_163"]


@pytest.mark.realdata
def test_default_session_visits_the_west_ports_in_blocks_of_ten():
    """The sample arm switches every ten trials: that names west, and south first."""
    rec = load("aery_jones_2026")
    names = list(rec.env.regions)
    distance = np.stack(
        [
            np.linalg.norm(rec.positions - rec.env.regions[name].data, axis=1)
            for name in names
        ],
        axis=1,
    )
    distance = np.where(np.isnan(distance), np.inf, distance)
    near = np.where(distance.min(axis=1) < 10.0, distance.argmin(axis=1), -1)
    entered = near[np.r_[True, np.diff(near) != 0]]
    ports = [names[k] for k in entered[entered >= 0]]
    # A visit is a port reached after a different one.
    visits = [port for k, port in enumerate(ports) if k == 0 or port != ports[k - 1]]

    def runs(side):
        mine = [port for port in visits if port.endswith(f"{side}_port")]
        change = np.flatnonzero(
            np.r_[True, [a != b for a, b in itertools.pairwise(mine)], True]
        )
        return mine, np.diff(change)

    west, west_runs = runs("west")
    _, east_runs = runs("east")
    assert west[0] == "southwest_port"
    assert west_runs.tolist() == [9, 10, 10, 10, 10, 11, 10, 10, 11, 10, 1]
    assert np.median(east_runs) <= 2


@pytest.mark.realdata
def test_lfp_of_the_default_session_is_tens_of_microvolts():
    rec = load("aery_jones_2026")
    samples, times = rec.lfp.fetch()
    assert samples.shape == (807_409, 1)
    assert times[0] == 0.0
    assert times[-1] == pytest.approx(1291.85, abs=0.01)
    assert 30.0 < samples.std() < 45.0

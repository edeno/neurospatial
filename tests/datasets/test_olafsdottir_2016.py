"""Ólafsdóttir et al. (2016), Zenodo 5566548: a synthetic day in Axona files, and the real one."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from dataset_helpers import axona_file, axona_spike

from neurospatial.datasets import olafsdottir_2016
from neurospatial.datasets._axona import microvolts_per_unit
from neurospatial.datasets._catalog import Member, sessions
from neurospatial.datasets._checks import run_checks
from neurospatial.datasets._lfp import LFPFile

SESSION = "R2336-2015-11-01"
TRACK, REST = "20151101_R2336_track1", "20151101_R2336_sleepPOST"
PPM = 300.0
#: The synthetic Z's ends and corners in the camera's frame, cm: rotated 20 degrees.
ANGLE = np.radians(20.0)


def _z_nodes() -> np.ndarray:
    rise = np.sqrt(220.0**2 - 190.0**2)
    local = np.array([[0.0, rise], [190.0, rise], [0.0, 0.0], [190.0, 0.0]])
    rotation = np.array(
        [[np.cos(ANGLE), -np.sin(ANGLE)], [np.sin(ANGLE), np.cos(ANGLE)]]
    )
    return local @ rotation.T + np.array([60.0, 30.0])


def _common(stem: str, start: str, duration: int) -> tuple[str, ...]:
    return (
        "trial_date Sunday, 1 Nov 2015",
        f"trial_time {start}",
        f"comments {stem}",
        f"duration {duration}",
    )


def _write_set(path, start: str, duration: int, gains: dict[int, int]) -> None:
    lines = [*_common(path.stem, start, duration), "ADC_fullscale_mv 1500"]
    lines += [f"gain_ch_{ch} {gains.get(ch, 10000)}" for ch in range(64)]
    lines += ["lightBearing_1 0", "EEG_ch_1 33", "saveEEG_ch_1 1", "EEG_ch_2 0"]
    # EEG slot 1 is stored on channel 33 (T9.1), whose input is the negated
    # reference: the wire of channel 36 counted from 0, T10.1.
    lines += ["modeanalog32 1", "mode_ch_32 3", "b_in_ch_32 36"]
    path.write_text("\r\n".join(lines) + "\r\n", encoding="latin-1")


def _write_pos(path, start: str, duration: int, pixels: np.ndarray) -> None:
    """``pixels``: (n, 4) big x, y, little x, y, 1023 where not found."""
    words = np.zeros((len(pixels), 8), dtype=np.int64)
    words[:, :4] = pixels
    data = b"".join(
        int(k).to_bytes(4, "big") + row.astype(">u2").tobytes()
        for k, row in enumerate(words)
    )
    path.write_bytes(
        axona_file(
            *_common(path.stem, start, duration),
            "timebase 50 hz",
            "bytes_per_timestamp 4",
            "sample_rate 50.0 hz",
            "pos_format t,x1,y1,x2,y2,numpix1,numpix2",
            "bytes_per_coord 2",
            f"pixels_per_metre {PPM:g}",
            f"num_pos_samples {len(pixels)}",
            data=data,
        )
    )


def _write_tetrode(path, start: str, duration: int, stamps, waves) -> None:
    data = b"".join(
        axona_spike(wave, (stamp,) * 4)
        for stamp, wave in zip(stamps, waves, strict=True)
    )
    path.write_bytes(
        axona_file(
            *_common(path.stem, start, duration),
            "num_chans 4",
            "timebase 96000 hz",
            "bytes_per_timestamp 4",
            "samples_per_spike 50",
            "sample_rate 48000 hz",
            "bytes_per_sample 1",
            "spike_format t,ch1,t,ch2,t,ch3,t,ch4",
            f"num_spikes {len(stamps)}",
            data=data,
        )
    )


def _write_cut(path, trial: str, clusters) -> None:
    body = "  ".join(str(c) for c in clusters)
    path.write_text(
        f"n_clusters: 3\r\nn_channels: 4\r\n\r\nExact_cut_for: {trial} spikes: "
        f"{len(clusters)}\r\n  {body}",
        encoding="latin-1",
    )


def _write_egf(path, start: str, duration: int, values: np.ndarray) -> None:
    path.write_bytes(
        axona_file(
            *_common(path.stem, start, duration),
            "num_chans 1",
            "sample_rate 4800 Hz",
            "bytes_per_sample 2",
            f"num_EGF_samples {values.size}",
            data=values.astype("<i2").tobytes(),
        )
    )


def _laps(times: np.ndarray, nodes: np.ndarray, period: float) -> np.ndarray:
    """Positions shuttling end to end along the Z, one way per ``period`` s."""
    lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    total = lengths.sum()
    phase = (times % (2 * period)) / period
    along = np.where(phase < 1, phase, 2 - phase) * total
    edges = np.concatenate([[0.0], np.cumsum(lengths)])
    segment = np.clip(np.searchsorted(edges, along, side="right") - 1, 0, 2)
    t = (along - edges[segment]) / lengths[segment]
    return nodes[segment] + t[:, None] * (nodes[segment + 1] - nodes[segment])


@pytest.fixture(scope="module")
def day(tmp_path_factory):
    """A track trial of 60 s and a rest of 30 s two minutes after its start."""
    folder = tmp_path_factory.mktemp("olafsdottir_2016") / SESSION
    folder.mkdir()
    rng = np.random.default_rng(7)
    gains = {0: 12000, 1: 12000, 2: 6000, 3: 6000, 32: 9000, 33: 9000}
    for stem, start, duration in ((TRACK, "10:00:00", 60), (REST, "10:02:00", 30)):
        _write_set(folder / f"{stem}.set", start, duration, gains)
    times = np.arange(1, 3001) / 50.0
    cm = _laps(times, _z_nodes(), period=6.0)
    big = np.round(cm * PPM / 100.0)
    little = big - np.array([6.0, 0.0])
    pixels = np.column_stack([big, little])
    pixels[10] = [1023, 1023, 1023, 1023]
    pixels[20, 2:] = 1023
    _write_pos(folder / f"{TRACK}.pos", "10:00:00", 60, pixels)
    rest = np.full((1500, 4), 1023)
    rest[:, :2] = [40, 50]
    _write_pos(folder / f"{REST}.pos", "10:02:00", 30, rest)
    # A cluster has one mean waveform on the track and in the rest, so the
    # rest's ids are the track's.
    shapes = rng.integers(-60, 100, size=(3, 4, 50))
    spikes = {}
    for stem, duration in ((TRACK, 60), (REST, 30)):
        for tetrode in (1, 9):
            stamps = np.sort(rng.integers(0, duration * 96000, size=40))
            clusters = rng.integers(0, 3, size=40)
            waves = shapes[clusters] + rng.integers(-5, 6, size=(40, 4, 50))
            _write_tetrode(folder / f"{stem}.{tetrode}", "", duration, stamps, waves)
            if not (stem == REST and tetrode == 1):
                _write_cut(folder / f"{stem}_{tetrode}.cut", stem, clusters)
            spikes[stem, tetrode] = (stamps, waves, clusters)
    egf = {TRACK: np.arange(60 * 4800) % 2000 - 1000, REST: np.full(30 * 4800, 7)}
    for stem, values in egf.items():
        _write_egf(folder / f"{stem}.egf", "", len(values) // 4800, values)
    default = next(e for e in sessions("olafsdottir_2016") if e.default)
    members = tuple(
        Member(path=f"r2336/2015-11-01/{p.name}", sha256="0" * 64, size_bytes=1)
        for p in sorted(folder.iterdir())
        if not p.name.endswith(".egf")
    )
    lfp = tuple(
        LFPFile(
            path=f"{SESSION}/{stem}.egf",
            sha256=hashlib.sha256((folder / f"{stem}.egf").read_bytes()).hexdigest(),
            size_bytes=(folder / f"{stem}.egf").stat().st_size,
            url=default.url,
            member=f"r2336/2015-11-01/{stem}.egf",
        )
        for stem in (TRACK, REST)
    )
    entry = dataclasses.replace(
        default, session=SESSION, verified=False, members=members, lfp_files=lfp
    )
    rec = olafsdottir_2016.load_session(entry, folder)
    return rec, entry, folder, spikes, gains, cm, egf


def test_positions_are_the_big_led_in_cm_and_1023_is_nan(day):
    rec, _, _, _, _, cm, _ = day
    assert rec.position_units == "cm"
    np.testing.assert_array_equal(rec.times[:3], [0.02, 0.04, 0.06])
    expected = np.round(cm * PPM / 100.0) * 100.0 / PPM
    expected[10] = np.nan
    np.testing.assert_allclose(rec.positions, expected)


def test_no_headings_and_the_little_led_is_kept(day):
    rec, _, _, _, _, cm, _ = day
    assert rec.headings is None
    little = np.round(cm * PPM / 100.0) - np.array([6.0, 0.0])
    expected = little * 100.0 / PPM
    expected[[10, 20]] = np.nan
    np.testing.assert_allclose(rec.params["little_led_positions"], expected)
    # Where both LEDs are found, little-to-big points along +x, which the
    # synthetic path follows only on part of the Z: a watch-out gives the offset.
    assert any(text.startswith("No headings") for text in rec.watch_outs)


def test_spike_times_are_on_the_days_clock_and_units_join_the_trials(day):
    rec, _, _, spikes, _, _, _ = day
    stamps_track, _, ids_track = spikes[TRACK, 9]
    stamps_rest, _, ids_rest = spikes[REST, 9]
    train = rec.spike_times[list(rec.units.index).index("T9_c2")]
    expected = np.concatenate(
        [
            stamps_track[ids_track == 2] / 96000,
            120.0 + stamps_rest[ids_rest == 2] / 96000,
        ]
    )
    np.testing.assert_allclose(train, expected)
    row = rec.units.loc["T9_c2"]
    assert row["brain_region"] == "CA1"
    assert (row["n_spikes_track"], row["n_spikes_rest"]) == (
        np.sum(ids_track == 2),
        np.sum(ids_rest == 2),
    )
    assert rec.units.loc["T1_c1", "brain_region"] == "MEC"
    # Cluster 0 is Tint's unassigned spikes, never a unit.
    assert not any(name.endswith("_c0") for name in rec.units.index)
    # Tetrode 1 is unsorted in the rest: none of its units fire there.
    assert (rec.units.loc[["T1_c1", "T1_c2"], "n_spikes_rest"] == 0).all()


def _renumbered_rest(day, tmp_path):
    """The day with the rest's tetrode 9 cut again: its clusters 1 and 2 swapped."""
    _, entry, folder, spikes, *_ = day
    copy = tmp_path / folder.name
    shutil.copytree(folder, copy)
    swapped = np.array([0, 2, 1])[spikes[REST, 9][2]]
    _write_cut(copy / f"{REST}_9.cut", REST, swapped)
    return entry, copy, swapped


def test_clusters_renumbered_in_the_rest_are_units_of_their_own(day, tmp_path):
    """The rest's id 2 is the track's cell 1: one id is not one cell, so no join."""
    _, _, _, spikes, *_ = day
    entry, copy, swapped = _renumbered_rest(day, tmp_path)
    with pytest.warns(
        UserWarning, match="No CA1 unit is followed from the track to the rest"
    ) as caught:
        rec = olafsdottir_2016.load_session(entry, copy)
    assert len(caught) == 1
    assert str(caught[0].message) in rec.watch_outs
    assert list(rec.units.index) == [
        "T1_c1", "T1_c2", "T9_c1", "T9_c2", "T9_c1_rest", "T9_c2_rest",
    ]  # fmt: skip
    trains = dict(zip(rec.units.index, rec.spike_times, strict=True))
    track_times, _, track_ids = spikes[TRACK, 9]
    np.testing.assert_allclose(trains["T9_c2"], track_times[track_ids == 2] / 96000)
    np.testing.assert_allclose(
        trains["T9_c2_rest"], 120.0 + spikes[REST, 9][0][swapped == 2] / 96000
    )
    assert (rec.units.loc[["T9_c1", "T9_c2"], "n_spikes_rest"] == 0).all()
    assert (rec.units.loc[["T9_c1_rest", "T9_c2_rest"], "n_spikes_track"] == 0).all()
    assert rec.units.loc["T9_c1_rest", "brain_region"] == "CA1"


def test_each_units_electrode_and_cluster_select_its_marks(day, tmp_path):
    """The marks' contract holds where the rest is not joined: one id, one unit."""
    entry, copy, _ = _renumbered_rest(day, tmp_path)
    with pytest.warns(UserWarning, match="No CA1 unit is followed"):
        rec = olafsdottir_2016.load_session(entry, copy)
    for train, electrode, cluster in zip(
        rec.spike_times, rec.units["electrode"], rec.units["cluster"], strict=True
    ):
        k = rec.marks.electrodes.index(electrode)
        mine = rec.marks.clusters[k] == cluster
        np.testing.assert_array_equal(rec.marks.times[k][mine], train)


@pytest.mark.parametrize(
    ("same", "chances", "joined"),
    [
        # Counts of the deposit's days, their expected matches as equal chances.
        (46, [6.9 / 53] * 53, True),  # R2336-2015-11-01, rest, CA1
        (1, [1.5 / 29] * 29, False),  # R2217-2014-12-13, rest, CA1
        (4, [3.1 / 8] * 8, False),  # R2335-2015-10-26, open field, MEC
        (0, [], False),  # nothing to compare is no evidence that the ids hold
    ],
)
def test_ids_join_by_their_agreement_beyond_chance(same, chances, joined):
    assert olafsdottir_2016.joins_the_track(same, chances) is joined


def test_a_join_a_renumbering_would_often_give_is_called_weak(day):
    """Two of two on one tetrode of two clusters: a renumbering is a swap or none."""
    (text,) = [t for t in day[0].watch_outs if t.startswith("Each trial was cut")]
    assert "rest, CA1: 2 of 2 nearest their own id, 1.0 expected by chance" in text
    assert "joined on weak evidence (renumbered at random" in text
    assert "probability 0.5)" in text


@pytest.mark.parametrize(
    "tetrodes", [((2, 2),), ((3, 5),), ((4, 4), (1, 3)), ((2, 4), (3, 3), (2, 2))]
)
def test_the_chance_of_a_join_counts_the_renumberings_of_each_tetrode(tetrodes):
    """Against every way of giving each tetrode's clusters distinct track ids."""
    kept = [
        sum(sum(i == given for i, given in enumerate(ids)) for ids in renumbering)
        for renumbering in itertools.product(
            *(itertools.permutations(range(track), n) for n, track in tetrodes)
        )
    ]
    for same in range(sum(n for n, _ in tetrodes) + 1):
        assert olafsdottir_2016._chance_of_as_many(same, tetrodes) == pytest.approx(
            np.mean(np.array(kept) >= same), abs=1e-12
        )


def _with_more_tetrodes(day, tmp_path, rest_shapes):
    """The day with CA1 tetrodes 10 to 12, four clusters of 20 spikes in each trial.

    ``rest_shapes`` takes the clusters' track waveforms, (3, 4, 4, 50) by
    tetrode and cluster, and gives those of the same ids in the rest.
    """
    _, entry, folder, *_ = day
    copy = tmp_path / folder.name
    shutil.copytree(folder, copy)
    rng = np.random.default_rng(3)
    shapes = rng.integers(-60, 100, size=(3, 4, 4, 50)).astype(float)
    clusters = np.tile(np.arange(1, 5), 20)
    members = list(entry.members)
    trials = ((TRACK, 60, shapes), (REST, 30, rest_shapes(shapes.copy())))
    for stem, duration, means in trials:
        for k, tetrode in enumerate((10, 11, 12)):
            stamps = np.sort(rng.integers(0, duration * 96000, size=80))
            noise = rng.integers(-5, 6, size=(80, 4, 50))
            waves = np.round(means[k, clusters - 1]).astype(int) + noise
            files = (copy / f"{stem}.{tetrode}", copy / f"{stem}_{tetrode}.cut")
            _write_tetrode(files[0], "", duration, stamps, waves)
            _write_cut(files[1], stem, clusters)
            members += [
                Member(f"r2336/2015-11-01/{f.name}", sha256="0" * 64, size_bytes=1)
                for f in files
            ]
    return dataclasses.replace(entry, members=tuple(members)), copy


def test_one_renumbered_tetrode_is_kept_apart_among_good_ones(day, tmp_path):
    """Three ids of T10 are other cells in the rest; the region's other ids hold."""

    def renumbered(shapes):
        shapes[0, :3] = shapes[0, [1, 2, 0]]
        return shapes

    entry, copy = _with_more_tetrodes(day, tmp_path, renumbered)
    with pytest.warns(
        UserWarning, match="The rest's CA1 clusters are .* but for"
    ) as caught:
        rec = olafsdottir_2016.load_session(entry, copy)
    assert len(caught) == 1
    note = str(caught[0].message)
    assert note in rec.watch_outs
    apart = [name for name in rec.units.index if name.endswith("_rest")]
    assert apart == ["T10_c1_rest", "T10_c2_rest", "T10_c3_rest"]
    assert all(name in note for name in apart)
    assert "No spikes of the rest go to the track's T10_c1, T10_c2, T10_c3, " in note
    # The track's units of the freed ids keep their track spikes only, and no
    # cluster takes the name of the cell it resembles.
    counts = rec.units[["n_spikes_track", "n_spikes_rest"]]
    assert (counts.loc[["T10_c1", "T10_c2", "T10_c3"]] == [20, 0]).all(axis=None)
    assert (counts.loc[apart] == [0, 20]).all(axis=None)
    assert list(rec.units.loc[apart, "cluster"]) == [1001, 1002, 1003]
    # T10's fourth id and the other tetrodes' ids are joined.
    joined = ["T10_c4", *(f"T{t}_c{c}" for t in (11, 12) for c in (1, 2, 3, 4))]
    assert (counts.loc[joined] == [20, 20]).all(axis=None)
    k = rec.marks.electrodes.index("T10")
    for name in apart:
        train = rec.spike_times[list(rec.units.index).index(name)]
        mine = rec.marks.clusters[k] == rec.units.loc[name, "cluster"]
        np.testing.assert_array_equal(rec.marks.times[k][mine], train)


def test_a_cluster_about_as_near_another_id_stays_joined(day, tmp_path):
    """T11's cluster 3 lies between two track clusters, a little nearer the other."""

    def between(shapes):
        shapes[1, 2] = 0.45 * shapes[1, 2] + 0.55 * shapes[1, 3]
        return shapes

    entry, copy = _with_more_tetrodes(day, tmp_path, between)
    rec = olafsdottir_2016.load_session(entry, copy)
    assert not any(name.endswith("_rest") for name in rec.units.index)
    assert rec.units.loc["T11_c3", "n_spikes_rest"] == 20
    (text,) = [t for t in rec.watch_outs if t.startswith("Each trial was cut")]
    assert "joined though somewhat nearer another id: T11_c3 (" in text


def test_a_zero_filled_rest_file_keeps_its_spikes_before_and_warns(day, tmp_path):
    """Rest tetrode 9 zero from inside spike 21 to its end, data_end's place included.

    The units keep the rest spikes before it, the cut is read for the
    header's 40 spikes, and the warning and watch-out name the units that
    lose spikes and the span T9 has none.
    """
    import shutil

    from neurospatial.datasets._axona import read_header

    _, entry, folder, spikes, _, _, _ = day
    copy = tmp_path / folder.name
    shutil.copytree(folder, copy)
    rest_file = copy / f"{REST}.9"
    whole = rest_file.read_bytes()
    _, offset = read_header(rest_file)
    zero_from = offset + 20 * 216 + 3
    rest_file.write_bytes(whole[:zero_from] + bytes(len(whole) - zero_from))
    stamps, _, ids = spikes[REST, 9]
    losing = sorted({int(c) for c in ids[20:] if c > 0})
    with pytest.warns(
        UserWarning, match=rf"{REST}\.9 holds 20 of the 40 spikes"
    ) as caught:
        rec = olafsdottir_2016.load_session(entry, copy)
    note = str(caught[0].message)
    assert ", ".join(f"T9_c{c}" for c in losing) in note
    assert (
        f"T9 has no detected spikes from {120 + stamps[19] / 96000:.1f} to 150.0 s"
        in note
    )
    assert note in rec.watch_outs
    train = rec.spike_times[list(rec.units.index).index("T9_c2")]
    rest = train[train >= 120.0]
    np.testing.assert_allclose(rest, 120.0 + stamps[:20][ids[:20] == 2] / 96000)
    marks = rec.marks.times[rec.marks.electrodes.index("T9")]
    assert np.sum(marks >= 120.0) == 20


def _with_set_line(day, tmp_path, stem: str, old: str, new: str):
    """A copy of the day folder whose ``stem.set`` has ``old`` replaced by ``new``."""
    import shutil

    _, entry, folder, *_ = day
    copy = tmp_path / folder.name
    shutil.copytree(folder, copy)
    path = copy / f"{stem}.set"
    text = path.read_text(encoding="latin-1")
    assert old in text
    path.write_text(text.replace(old, new), encoding="latin-1")
    return entry, copy


@pytest.mark.parametrize(
    ("new", "shown"),
    [("", "None"), ("lightBearing_1 north\n", "'north'")],
    ids=["missing", "not a number"],
)
def test_a_track_set_without_a_light_bearing_is_refused(day, tmp_path, new, shown):
    """Missing is not 0 degrees: the bearing is the light's angle from the head."""
    entry, copy = _with_set_line(day, tmp_path, TRACK, "lightBearing_1 0\n", new)
    with pytest.raises(
        ValueError, match=rf"{TRACK}\.set: lightBearing_1 is {shown}, not an angle"
    ):
        olafsdottir_2016.load_session(entry, copy)


def test_an_egf_of_an_unsaved_eeg_slot_is_refused(day, tmp_path):
    """An .egf whose .set slot is not saved holds an unknown channel: refused, not skipped."""
    entry, copy = _with_set_line(
        day, tmp_path, REST, "saveEEG_ch_1 1", "saveEEG_ch_1 0"
    )
    with pytest.raises(
        ValueError,
        match=rf"{REST}\.egf: {REST}\.set does not save EEG slot 1 on a channel "
        r"\(saveEEG_ch_1 '0', EEG_ch_1 '33'\)",
    ):
        olafsdottir_2016.load_session(entry, copy)


def test_epochs_place_the_rest_by_its_start_time(day):
    rec = day[0]
    np.testing.assert_array_equal(rec.epochs["track"], [[0.0, 60.0]])
    np.testing.assert_array_equal(rec.epochs["rest"], [[120.0, 150.0]])
    np.testing.assert_allclose(rec.params["rest_times"][[0, -1]], [120.02, 150.0])
    np.testing.assert_allclose(rec.params["rest_positions"][0], [40 / 3, 50 / 3])


def test_marks_hold_every_spike_with_its_peaks_in_microvolts(day):
    rec, _, _, spikes, _, _, _ = day
    k = rec.marks.electrodes.index("T1")
    stamps, waves, ids = spikes[TRACK, 1]
    _, waves_rest, _ = spikes[REST, 1]
    scale = 1000 * 1500 / (np.array([12000, 12000, 6000, 6000]) * 128)
    np.testing.assert_allclose(
        rec.marks.amplitudes[k][:40], waves.max(axis=2) * scale, rtol=1e-6
    )
    np.testing.assert_allclose(rec.marks.times[k][:40], stamps / 96000)
    # The rest's tetrode 1 has no cut: its spikes are marked unsorted.
    np.testing.assert_array_equal(rec.marks.clusters[k], np.r_[ids, np.full(40, -1)])
    assert rec.marks.n_spikes == 160
    full = rec.marks.waveforms("T1")
    np.testing.assert_allclose(full[40:], waves_rest * scale[None, :, None], rtol=1e-6)
    assert any("tetrodes [1]" in text for text in rec.watch_outs)


def test_marks_select_keeps_the_spikes_of_the_intervals(day):
    rec = day[0]
    times, amplitudes = rec.marks.select("T9", epochs=rec.epochs["rest"])
    assert times.size == 40
    assert amplitudes.shape == (40, 4)
    assert times.min() >= 120.0


def test_the_fitted_z_is_the_stated_one_from_the_start_end(day):
    rec = day[0]
    nodes = rec.params["track_nodes"]
    truth = _z_nodes()
    # Corners within a cm (pixels are 1/3 cm); ends where 99.5% of a runway's samples
    # stop, so up to 0.5% of a 190 cm runway, about 1 cm, short, and a pixel.
    np.testing.assert_allclose(nodes[1:3], truth[1:3], atol=1.0)
    np.testing.assert_allclose(nodes[[0, 3]], truth[[0, 3]], atol=2.5)
    assert rec.params["track_length"] == pytest.approx(600.0, abs=8.0)
    assert rec.env.is_linearized_track
    assert rec.env_kind == "inferred"


def test_runs_go_end_to_end_with_their_direction(day):
    rec = day[0]
    # 60 s of 6 s one-way runs: 10 runs, the first leaving the start end.
    assert len(rec.trials) == 10
    assert rec.trials.direction.tolist()[:2] == ["outbound", "inbound"]
    assert len(rec.epochs["outbound"]) == len(rec.epochs["inbound"]) == 5


def test_train_and_test_runs_each_hold_both_directions(day):
    """CA1 cells fire by direction: a split by direction tests no held-out decoding."""
    rec = day[0]
    train, test = rec.params["train_epochs"], rec.params["test_epochs"]
    # 10 runs of 6 s, alternately outbound and inbound.
    outbound = {start for start, _ in rec.epochs["outbound"]}
    n_outbound = [sum(start in outbound for start, _ in e) for e in (train, test)]
    assert ([len(train), len(test)], n_outbound) == ([6, 4], [3, 2])
    # Every run is in one of the two, and each is in time order.
    np.testing.assert_array_equal(
        np.unique(np.concatenate([train, test]), axis=0), rec.params["analysis_epochs"]
    )
    assert np.all(np.diff(train[:, 0]) > 0)
    assert np.all(np.diff(test[:, 0]) > 0)


def test_checks_pass_on_the_synthetic_day(day):
    rec, entry, *_ = day
    checked = run_checks(rec, stated=entry.info.stated)
    assert checked.failed_checks == ()


def test_lfp_reader_gives_microvolts_on_the_days_clock(day):
    """Slot 1 is stored negated on T9.1, with T9.1's gain, and recorded T10.1."""
    rec, _, folder, _, gains, _, egf = day
    assert dict(rec.lfp.channels) == {
        "T10.1": "tetrode 10 wire 1 (CA1), stored negated on recording channel 33 (T9.1)"
    }
    sources = tuple(folder / f"{stem}.egf" for stem in (TRACK, REST))
    samples, times = rec.lfp.reader(sources, ("T10.1",))
    scale = 1000 * 1500 / (gains[32] * 32768)
    np.testing.assert_allclose(samples[: 4800 * 60, 0], egf[TRACK] * -scale)
    np.testing.assert_allclose(samples[4800 * 60 :, 0], 7 * -scale)
    assert times[0] == pytest.approx(1 / 4800)
    assert times[4800 * 60] == pytest.approx(120.0 + 1 / 4800)
    assert (
        microvolts_per_unit({"ADC_fullscale_mv": "1500", "gain_ch_32": "9000"}, 32, 2)
        == scale
    )


def _with_a_second_egf(day, tmp_path, mode: int, b_in: int):
    """The day with EEG slot 2 saved on channel 1 (T1.1, MEC) in both trials.

    Its input is ``mode`` with reference ``b_in``, its gain 12000, and its
    files hold the voltage of slot 1's, stored for a mode 1 (unnegated) input.
    """
    _, entry, folder, _, gains, _, egf = day
    copy = tmp_path / folder.name
    shutil.copytree(folder, copy)
    second = []
    for stem in (TRACK, REST):
        path = copy / f"{stem}.set"
        text = path.read_text(encoding="latin-1")
        text = text.replace("EEG_ch_2 0", "EEG_ch_2 1\nsaveEEG_ch_2 1")
        text += f"mode_ch_0 {mode}\nb_in_ch_0 {b_in}\n"
        path.write_text(text, encoding="latin-1")
        stored = np.round(-egf[stem] * gains[0] / gains[32]).astype(np.int64)
        _write_egf(copy / f"{stem}.egf2", "", stored.size // 4800, stored)
        first = next(f for f in entry.lfp_files if f.path.endswith(f"{stem}.egf"))
        second.append(
            dataclasses.replace(first, path=f"{first.path}2", member=f"{first.member}2")
        )
    entry = dataclasses.replace(entry, lfp_files=(*entry.lfp_files, *second))
    return entry, copy


def test_two_channels_that_recorded_one_wire_are_named_so(day, tmp_path):
    """Slot 2, on an MEC tetrode's channel, recorded the CA1 wire T10.1 as slot 1 did."""
    entry, copy = _with_a_second_egf(day, tmp_path, mode=1, b_in=36)
    rec = olafsdottir_2016.load_session(entry, copy)
    names = ("T10.1_via_T1.1", "T10.1_via_T9.1")
    assert tuple(rec.lfp.channels) == names
    assert all("tetrode 10 wire 1 (CA1)" in t for t in rec.lfp.channels.values())
    assert "MEC" not in " ".join(rec.lfp.channels.values())
    (note,) = [t for t in rec.watch_outs if "recordings of one wire" in t]
    assert note.startswith(
        "T10.1_via_T1.1, T10.1_via_T9.1 are 2 recordings of one wire, T10.1 in CA1"
    )
    samples, _ = rec.lfp.reader(
        tuple(copy / Path(file.path).name for file in rec.lfp.files), names
    )
    # One wire, one voltage: opposite stored signs and other gains are undone,
    # to within the rounding of a stored unit.
    unit = 1000 * 1500 / (12000 * 32768)
    np.testing.assert_allclose(samples[:, 0], samples[:, 1], atol=0.51 * unit)


def test_a_difference_of_two_wires_is_named_for_both(day, tmp_path):
    """Mode 5 stores reference - signal: T1.1 minus T10.1, negated."""
    entry, copy = _with_a_second_egf(day, tmp_path, mode=5, b_in=36)
    rec = olafsdottir_2016.load_session(entry, copy)
    assert rec.lfp.channels["T1.1-T10.1"] == (
        "tetrode 1 wire 1 (MEC) minus tetrode 10 wire 1 (CA1), stored negated on "
        "recording channel 1 (T1.1)"
    )
    assert not any("recordings of one wire" in t for t in rec.watch_outs)


def test_an_egf_of_a_grounded_channel_is_refused(day, tmp_path):
    entry, copy = _with_set_line(day, tmp_path, REST, "mode_ch_32 3", "mode_ch_32 6")
    with pytest.raises(ValueError, match=rf"{REST}\.egf: mode_ch_32 is 6: .* grounded"):
        olafsdottir_2016.load_session(entry, copy)


def test_lfp_fetched_into_another_cache_needs_no_other_file(day, tmp_path):
    """Only the ``.egf`` files are fetched there, not the trials' ``.set`` files."""
    rec, _, folder, *_ = day
    names = [Path(file.path).name for file in rec.lfp.files]
    here = rec.lfp.reader(tuple(folder / name for name in names), ("T10.1",))
    held = tmp_path / rec.lfp.dataset / SESSION
    held.mkdir(parents=True)
    for name in names:
        shutil.copy(folder / name, held)
    there = rec.lfp.fetch(cache=tmp_path)
    for expected, found in zip(here, there, strict=True):
        np.testing.assert_array_equal(found, expected)


def test_runways_along_the_x_axis_are_one_direction_across_0_and_180_degrees():
    """R2142's runways run along the camera's x axis, split between 1 and 179 degrees.

    Either half alone is smaller than the diagonal's bin, which then took the
    runways' place and gave a Z with a 15 cm diagonal and no runs.
    """
    angle = np.radians(
        np.r_[np.full(400, 1.0), np.full(300, 179.0), np.full(500, 41.0)]
    )
    runway, diagonal = np.degrees(olafsdottir_2016._axial_peaks(angle))
    assert (runway, diagonal) == pytest.approx((2.5, 42.5))


def test_corner_stops_and_their_engaged_sections():
    """A stop runs from arriving within 20 cm to the last sample before 40 cm away."""
    times = np.arange(0.0, 40.0, 0.5)
    # Out to the corner at 100 cm, 13 s there (head swinging to 30 cm off and
    # back), on to 200 cm, then back to stop 1 s at the corner.
    linear = np.interp(
        times, [0, 5, 18, 23, 30, 31, 40], [0, 100, 100, 200, 100, 100, 0]
    )
    linear[np.isclose(times, 10.0)] = 130.0
    rows, direction, corner = olafsdottir_2016.corner_stops(
        times, linear, np.array([100.0])
    )
    np.testing.assert_allclose(rows, [[4.0, 19.0], [29.0, 32.5]])
    assert direction.tolist() == ["outbound", "inbound"]
    assert corner.tolist() == [1, 1]
    engaged, disengaged = olafsdottir_2016.engagement_sections(rows)
    np.testing.assert_allclose(engaged, [[4.0, 9.0], [14.0, 19.0], [29.0, 32.5]])
    np.testing.assert_allclose(disengaged, [[9.0, 14.0]])


def test_run_intervals_skip_a_return_to_the_same_end():
    times = np.arange(8.0)
    linear = np.array([1.0, 50.0, 4.0, 60.0, 99.0, 50.0, 97.0, np.nan])
    rows, direction = olafsdottir_2016.run_intervals(times, linear, 100.0)
    np.testing.assert_array_equal(rows, [[2.0, 4.0]])
    assert direction.tolist() == ["outbound"]


def test_a_day_with_fewer_ca1_units_than_a_sessions_place_cells_is_not_it():
    """R2192-2014-09-17 holds 71 CA1 units; session 1 lists 72 place cells."""
    note = olafsdottir_2016._paper_watch_out("R2192-2014-09-17", 71)
    assert note.startswith("This day is the paper's R2192 session 2 or 3 of 3")
    assert "fewer than the 72 place cells of session 1" in note
    note = olafsdottir_2016._paper_watch_out("R2192-2014-10-01", 93)
    assert "which rules none of them out" in note


def test_lab_speed_is_the_runs_speed_where_both_leds_are_found_or_lost(day):
    """The synthetic laps run 600 cm per 6 s: 100 cm/s between the turns.

    Frame 10 loses both LEDs and frame 20 the little one; the lab's code fills
    them, so the speed is defined at every frame.
    """
    rec = day[0]
    speed = rec.params["lab_speed"]
    assert speed.shape == rec.times.shape
    assert np.all(np.isfinite(speed))
    # Mid-run, well over half a boxcar from a turn at an end (every 6 s).
    mid_run = np.abs((rec.times % 6.0) - 3.0) < 2.0
    np.testing.assert_allclose(np.median(speed[mid_run]), 100.0, rtol=0.01)


def _position_track(words: np.ndarray):
    """A 50 Hz ``.pos`` record of ``words`` (n, 8) at 300 pixels per metre."""
    from neurospatial.datasets._axona import PositionTrack

    return PositionTrack(
        times=np.arange(1, len(words) + 1) / 50.0,
        words=words.astype(np.uint16),
        frame_counter=np.arange(len(words), dtype=np.uint32),
        sample_rate=50.0,
        pixels_per_metre=PPM,
        header={},
    )


def test_lab_speed_drops_a_jump_faster_than_2_m_per_s():
    """A tracker glitch 1 m away for one frame leaves the speed unchanged.

    One LED moves 1 pixel a frame, 1/3 cm at 50 Hz: 16.7 cm/s.
    """
    n = 200
    words = np.zeros((n, 8), dtype=np.int64)
    words[:, 0], words[:, 1], words[:, 2:4] = 100 + np.arange(n), 200, 1023
    glitched = words.copy()
    glitched[100, 0] += PPM
    clean = olafsdottir_2016._lab_speed(_position_track(words))
    speed = olafsdottir_2016._lab_speed(_position_track(glitched))
    np.testing.assert_allclose(speed, clean)
    # The boxcar repeats the edges, so it slows the first and last 10 frames.
    np.testing.assert_allclose(speed[20:-20], 100.0 / PPM * 50.0)


def test_lab_speed_swaps_back_leds_the_tracker_swapped():
    """Big and little LED 10 pixels apart; on frame 50 the tracker swaps them.

    The big LED's pixel count there is far below its mean, as when the little
    light is taken for the big one, so the lab's code swaps the frame back and
    the head moves steadily. The little LED is lost in the first 30 frames, so
    the head weights it 0.75 and the big one 1, and an unswapped frame moves
    the head; its 10-pixel jump is slower than the 2 m/s jump filter (12
    pixels a frame), which would keep it.
    """
    n = 120
    words = np.zeros((n, 8), dtype=np.int64)
    words[:, 0], words[:, 1] = 100 + np.arange(n), 200
    words[:, 2], words[:, 3] = 90 + np.arange(n), 200
    words[:, 4], words[:, 5] = 40, 10
    words[:30, 2:4], words[:30, 5] = 1023, 0
    swapped = words.copy()
    swapped[50, :6] = words[50, [2, 3, 0, 1, 5, 4]]
    clean = olafsdottir_2016._lab_speed(_position_track(words))
    speed = olafsdottir_2016._lab_speed(_position_track(swapped))
    np.testing.assert_allclose(speed, clean)
    # Past the lost frames, held at the little LED's first position, and the
    # boxcar's 10 frames on.
    np.testing.assert_allclose(speed[40:-20], 100.0 / PPM * 50.0)


def test_session_members_keep_what_a_load_reads():
    names = [
        "r2217/2014-12-13/20141213_R2217_track1.4",
        "r2217/2014-12-13/20141213_R2217_track1_4.cut",
        "r2217/2014-12-13/20141213_R2217_track1.clu.4",
        "r2217/2014-12-13/20141213_R2217_track1.pos",
        "r2217/2014-12-13/20141213_R2217_track1.egf3",
        "r2217/2014-12-13/20141213_R2217_track1.eeg",
        "r2217/2014-12-13/20141213_R2117_screening.set",
        "r2217/2014-12-13/20141218_R2117_screening_cell_info.mat",
        "r2142/2014-08-06/20140806_R2142_sleepPOST.cut",
        "r2337/2015-11-27/20151127_R2337_screening_6.ut",
        "README.txt",
    ]
    days = olafsdottir_2016.session_members(names)
    assert list(days) == ["R2142-2014-08-06", "R2217-2014-12-13"]
    load, lfp = days["R2217-2014-12-13"]
    assert [n.split("/")[-1] for n in load] == [
        "20141213_R2117_screening.set",
        "20141213_R2217_track1.4",
        "20141213_R2217_track1.pos",
        "20141213_R2217_track1_4.cut",
    ]
    assert [n.split("/")[-1] for n in lfp] == ["20141213_R2217_track1.egf3"]
    assert days["R2142-2014-08-06"] == ([], [])


@pytest.fixture(scope="module")
def rec():
    from neurospatial.datasets import load

    return load("olafsdottir_2016")


#: Days whose load warns of spikes lost from a deposit file: R2192-2014-10-01's
#: rest tetrode 4 file is zeros from inside spike 18,052 to its end (the
#: registry's SHA-256: the deposit's own file).
LOST_SPIKES = {
    "R2192-2014-10-01": r"20141001_R2192_sleepPOST\.4 holds 18,051 of the 63,801"
}


#: Trials whose cluster ids are not the track's, by day: (epoch, region, its
#: clusters nearest their own id, clusters compared, sorted clusters). Every other
#: sorted trial and region of the deposit is joined, but for KEPT_APART's clusters.
NOT_JOINED = {
    "R2142-2014-08-06": ("open_field", "MEC", 3, 11, 19),
    "R2217-2014-12-13": ("rest", "CA1", 1, 29, 30),
    "R2217-2014-12-18": ("open_field", "MEC", 7, 34, 95),
    "R2335-2015-10-26": ("open_field", "MEC", 4, 8, 44),
    "R2337-2015-11-27": ("open_field", "CA1", 5, 42, 44),
}


#: Clusters of a joined trial and region whose waveform is much nearer another
#: track id of their tetrode, by day: units of their own.
KEPT_APART = {
    "R2192-2014-09-17": ("T3_c1_rest", "T3_c4_rest", "T9_c5_rest", "T15_c4_rest"),
    "R2192-2014-10-01": (
        "T2_c2_rest", "T2_c3_rest", "T2_c6_rest", "T6_c1_rest",
        "T10_c6_rest", "T11_c14_rest", "T15_c5_rest",
    ),
    "R2217-2014-12-13": ("T6_c1_rest", "T4_c1_open_field"),
    "R2217-2014-12-18": ("T5_c7_rest",),
    "R2335-2015-10-26": ("T11_c1_rest", "T12_c3_rest"),
    "R2336-2015-11-01": ("T15_c15_rest",),
    "R2337-2015-11-27": ("T12_c7_rest",),
}  # fmt: skip


def _load_day(day):
    """``load`` of a deposit day, expecting its warnings and no other."""
    from neurospatial.datasets import load

    expected = []
    if day in NOT_JOINED:
        epoch, region, *_ = NOT_JOINED[day]
        expected.append(f"No {region} unit is followed from the track to the {epoch}")
    if day in LOST_SPIKES:
        expected.append(LOST_SPIKES[day])
    groups = {
        ("MEC" if int(tetrode) <= 8 else "CA1", epoch)
        for tetrode, epoch in (
            re.fullmatch(r"T(\d+)_c\d+_(\w+)", name).groups()
            for name in KEPT_APART.get(day, ())
        )
    }
    expected += [
        f"The {epoch}'s {region} clusters are the track's units of the same id, but"
        for region, epoch in groups
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rec = load("olafsdottir_2016", day)
    found = [str(one.message) for one in caught]
    assert len(found) == len(expected), found
    for pattern in expected:
        assert any(re.search(pattern, text) for text in found), pattern
    return rec


@pytest.mark.realdata
def test_only_the_clusters_that_keep_the_tracks_ids_are_joined():
    """Every day: the units, and which of them are not followed from the track."""
    for entry in sessions("olafsdottir_2016"):
        rec = _load_day(entry.session)
        assert rec.n_units == entry.n_units, entry.session
        assert rec.failed_checks == ()
        apart = rec.units[rec.units.index.str.count("_") > 1]
        single = KEPT_APART.get(entry.session, ())
        assert set(single) <= set(apart.index), entry.session
        whole = apart.drop(index=list(single))
        if entry.session not in NOT_JOINED:
            assert whole.empty, entry.session
            continue
        epoch, region, same, compared, clusters = NOT_JOINED[entry.session]
        assert len(whole) == clusters
        assert set(whole["brain_region"]) == {region}
        assert whole.index.str.endswith(f"_{epoch}").all()
        (note,) = [t for t in rec.watch_outs if t.startswith("No ")
                   and "is followed" in t]  # fmt: skip
        assert f"({same} of {compared} nearest their own id" in note


@pytest.mark.realdata
def test_every_lfp_channel_is_named_by_the_wire_its_set_file_gives():
    """The deposit's channels by day; R2142's MEC slot on T10.1 recorded CA1."""
    wires = {
        "R2142-2014-08-06": {"T16.2": "MEC", "T5.2_via_T1.2": "CA1",
                             "T5.2_via_T10.1": "CA1", "T5.2_via_T8.3": "CA1"},
        "R2217-2014-12-18": {"T15.1_via_T16.3": "CA1", "T15.1_via_T16.4": "CA1",
                             "T16.1_via_T14.1": "CA1", "T16.1_via_T16.1": "CA1",
                             "T16.2": "CA1", "T8.1": "MEC", "T9.2": "CA1"},
        "R2336-2015-11-01": {"T1.1": "MEC", "T10.1": "CA1", "T16.1": "CA1"},
    }  # fmt: skip
    for day, expected in wires.items():
        rec = _load_day(day)
        found = {
            name: next(r for r in ("CA1", "MEC") if f"({r})" in text)
            for name, text in rec.lfp.channels.items()
        }
        assert found == expected, day
        shared = {n.partition("_via_")[0] for n in expected if "_via_" in n}
        notes = [t for t in rec.watch_outs if "recordings of one wire" in t]
        assert len(notes) == len(shared), day


@pytest.mark.realdata
def test_a_deposit_file_zero_filled_loses_unsorted_spikes_only():
    """R2192-2014-10-01's rest tetrode 4 file is zeros from inside spike 18,052 on.

    Its SHA-256 is the registry's, so the deposit holds it so. The zeros
    begin on a 4,096-byte boundary and cut one spike in half: storage lost the
    bytes. Tetrode 4 is sorted in no trial of the day, so no unit loses
    spikes; the marks of T4 stop 45,750 spikes early, which the watch-out says.
    """
    rec = _load_day("R2192-2014-10-01")
    assert rec.failed_checks == ()
    assert not any(name.startswith("T4_") for name in rec.units.index)
    marks = rec.marks.times[rec.marks.electrodes.index("T4")]
    rest = rec.epochs["rest"][0]
    in_rest = marks[marks >= rest[0]]
    assert (in_rest.size, round(float(in_rest[-1]), 1)) == (18_051, 3410.0)
    assert any("T4 has no detected spikes from 3410.0 to 7152.0 s" in w
               for w in rec.watch_outs)  # fmt: skip


@pytest.mark.realdata
def test_unsorted_spikes_put_r2335s_second_open_field_on_the_clock():
    """R2335-2015-10-26's second open field, five hours on, has no sorted unit.

    Its spikes are in rec.marks only; the clock check counts them, so the day
    loads without an accepted failure.
    """
    rec = _load_day("R2335-2015-10-26")
    assert rec.failed_checks == ()
    start, stop = rec.epochs["open_field_2"][0]
    assert max(float(train.max()) for train in rec.spike_times if train.size) < start
    marks = np.concatenate(rec.marks.times)
    inside = (marks >= start) & (marks <= stop)
    assert inside.sum() > 0

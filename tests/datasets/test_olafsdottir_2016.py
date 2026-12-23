"""Ólafsdóttir et al. (2016), Zenodo 5566548: a synthetic day in Axona files, and the real one."""

from __future__ import annotations

import dataclasses
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pytest
from dataset_helpers import axona_file, axona_spike

from neurospatial._intervals import run_sample_bounds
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
    spikes = {}
    for stem, duration in ((TRACK, 60), (REST, 30)):
        for tetrode in (1, 9):
            stamps = np.sort(rng.integers(0, duration * 96000, size=40))
            waves = rng.integers(-60, 100, size=(40, 4, 50))
            clusters = rng.integers(0, 3, size=40)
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


def test_checks_pass_on_the_synthetic_day(day):
    rec, entry, *_ = day
    checked = run_checks(rec, stated=entry.info.stated)
    assert checked.failed_checks == ()


def test_lfp_reader_gives_microvolts_on_the_days_clock(day):
    rec, _, folder, _, gains, _, egf = day
    assert set(rec.lfp.channels) == {"T9.1"}
    sources = tuple(folder / f"{stem}.egf" for stem in (TRACK, REST))
    samples, times = rec.lfp.reader(sources, ("T9.1",))
    scale = 1000 * 1500 / (gains[32] * 32768)
    np.testing.assert_allclose(samples[: 4800 * 60, 0], egf[TRACK] * scale)
    np.testing.assert_allclose(samples[4800 * 60 :, 0], 7 * scale)
    assert times[0] == pytest.approx(1 / 4800)
    assert times[4800 * 60] == pytest.approx(120.0 + 1 / 4800)
    assert (
        microvolts_per_unit({"ADC_fullscale_mv": "1500", "gain_ch_32": "9000"}, 32, 2)
        == scale
    )


def test_lfp_fetched_into_another_cache_needs_no_other_file(day, tmp_path):
    """Only the ``.egf`` files are fetched there, not the trials' ``.set`` files."""
    rec, _, folder, *_ = day
    names = [Path(file.path).name for file in rec.lfp.files]
    here = rec.lfp.reader(tuple(folder / name for name in names), ("T9.1",))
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


# --------------------------------------------------------------------------
# The real default session
# --------------------------------------------------------------------------

#: The worked result's criterion, fixed in writing before any analysis: the
#: share of candidates judged replay lies within 10 points of the paper's
#: pooled 1,826 of 4,382.
PAPER_SHARE = 1826 / 4382
SHARE_BAND = (PAPER_SHARE - 0.10, PAPER_SHARE + 0.10)
SEED = 2026
#: The paper's line fit, as its Supplementary Software runs it: a band of 15
#: bins (30 cm at 2 cm) either side of the line.
CODE_BAND_BINS = 15
#: Events of the code-against-preset comparison: the first N_COMPARED, in time
#: order, of N_DRAWN drawn with SEED.
N_DRAWN, N_COMPARED = 150, 30
#: On those events, per variant of the code: replay by both, by the code alone,
#: by the preset alone.
CODE_COMPARISON = {
    "code": (20, 1, 0),
    "speed_200": (20, 1, 0),
    "every_line": (20, 1, 0),
    "median_off_track": (20, 2, 0),
    "mean_over_bins": (20, 1, 0),
}


@pytest.fixture(scope="module")
def rec():
    from neurospatial.datasets import load

    return load("olafsdottir_2016")


def _rate_map_positions(rec):
    """Positions with the paper's excluded ends and corners NaN."""
    params = rec.params
    nodes = params["track_nodes"]
    linear, _ = olafsdottir_2016._linear(rec.positions, nodes)
    corners = np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))[:-1]
    keep = (linear > params["end_exclusion"]) & (
        linear < params["track_length"] - params["end_exclusion"]
    )
    for corner in corners:
        keep &= np.abs(linear - corner) > params["corner_exclusion"]
    positions = rec.positions.copy()
    positions[~keep] = np.nan
    return positions


def _rate_maps(rec, unit_ids, min_speed=None, speed=None):
    """Outbound and inbound rate maps of ``unit_ids``, as the paper builds them.

    ``min_speed`` defaults to the 2016 paper's 3 cm/s; the 2017 paper's is 10.
    ``speed``, cm/s at each sample, is gated; None gates compute_spatial_rates'
    own speed (compute_speed's defaults).
    """
    from neurospatial import compute_spatial_rates

    names = list(rec.units.index)
    trains = [rec.spike_times[names.index(unit)] for unit in unit_ids]
    positions = _rate_map_positions(rec)
    return {
        direction: compute_spatial_rates(
            rec.env,
            trains,
            rec.times,
            positions,
            method="binned",
            bandwidth=rec.params["bandwidth"],
            speed=speed,
            min_speed=rec.params["min_speed"] if min_speed is None else min_speed,
            epochs=rec.epochs[direction],
            unit_ids=np.asarray(unit_ids),
        )
        for direction in ("outbound", "inbound")
    }


def _place_cells(rec, min_speed=None, min_field=20.0, speed=None):
    """CA1 units with a field of ``min_field`` cm or more above their mean rate, peak above 1 Hz.

    The 2016 paper's rule is a field whose "peak firing rate exceeded 1 Hz and
    was at least 20 cm long"; the field as contiguous bins above the cell's
    mean rate on the track is the 2017 paper's, whose fields are "20 contiguous
    bins" of 2 cm (``min_field=40``). Our choice, fixed before the run: a mean
    track rate above 5 Hz is an interneuron (both papers: "narrow waveforms and
    high firing rates", no numbers). ``min_speed`` and ``speed`` as in
    ``_rate_maps``.
    """
    ca1 = [u for u in rec.units.index if rec.units.loc[u, "brain_region"] == "CA1"]
    track = rec.epochs["track"][0]
    mean = rec.units.loc[ca1, "n_spikes_track"].to_numpy() / (track[1] - track[0])
    maps = _rate_maps(rec, ca1, min_speed, speed)
    order = np.argsort(rec.env.to_linear(rec.env.bin_centers))
    min_bins = int(np.ceil(min_field / rec.params["bin_size"]))
    place = []
    for k, unit in enumerate(ca1):
        if mean[k] > 5.0:
            continue
        for result in maps.values():
            rate = np.asarray(result.firing_rates[k])[order]
            above = np.nan_to_num(rate, nan=-np.inf) > mean[k]
            if (
                np.nanmax(rate) > 1.0
                and np.diff(run_sample_bounds(above), axis=1).max(initial=0) >= min_bins
            ):
                place.append(unit)
                break
    return ca1, place


@pytest.fixture(scope="module")
def place(rec):
    return _place_cells(rec)


@pytest.fixture(scope="module")
def candidates(rec, place):
    """``literature_methods.olafsdottir_2016`` on the rest, at 1 kHz."""
    pytest.importorskip("ripple_detection.literature_methods")
    from ripple_detection.literature_methods import Recording, run_method

    from neurospatial.datasets._ripple import spike_counts

    ca1, cells = place
    names = list(rec.units.index)
    rest = rec.epochs["rest"][0]
    grid = rest[0] + np.arange(int((rest[1] - rest[0]) * 1000)) / 1000.0
    counts = spike_counts(
        [rec.spike_times[names.index(u)] for u in ca1], grid, sampling_rate=1000.0
    )
    signals = Recording.from_arrays(
        grid, 1000.0, multiunit=counts, place_cells=np.isin(ca1, cells)
    )
    table = run_method("olafsdottir_2016", signals)
    return table[["start_time", "end_time"]].to_numpy()


def _event_inputs(rec, cells, start, stop, *, closed=True):
    """An event's spike counts in 10 ms bins and their centres.

    The detector's bounds are samples of its 1 ms grid, both inside the event,
    so counts run to one sample past ``stop``; the authors' code
    (decode_calcPosterior.m) likewise bins spikes to the event's last ms.
    ``closed=False`` stops at ``stop``, as the 2016 run fixed beforehand did.
    """
    from neurospatial.datasets._ripple import event_rows

    names = list(rec.units.index)
    trains = [rec.spike_times[names.index(u)] for u in cells]
    dt = rec.params["replay_dt"]
    end = stop + 0.001 if closed else stop
    return event_rows(trains, start, end, time_bin=dt, step=dt)


def _judge_rest(rec, cells, candidates, method, *, closed):
    """Each candidate's verdict, p-value and template by ``method``.

    ``closed`` counts spikes to the event's last 1 ms sample; the run fixed
    beforehand stopped one sample short.
    """
    from neurospatial.decoding import decode_position
    from neurospatial.replay import detect_replay

    maps = _rate_maps(rec, cells)
    dt = rec.params["replay_dt"]
    rows = []
    for k, (start, stop) in enumerate(candidates):
        counts, centres = _event_inputs(rec, cells, start, stop, closed=closed)
        posteriors = {
            name: decode_position(
                rec.env, counts, model, dt=dt, times=centres
            ).posterior
            for name, model in maps.items()
        }
        result = detect_replay(
            rec.env,
            posteriors,
            centres,
            replay_method=method,
            spike_counts=counts,
            encoding_models=maps,
            dt=dt,
            rng=SEED + k,
        )
        rows.append((result.is_replay, result.p_value, result.template))
    return rows


#: OLAFSDOTTIR_2016 as packaged when the run fixed beforehand was made: the
#: line fit of Davidson et al. (2 m/s, the median band mass off the track,
#: time bins without spikes kept).
FIRST_RUN_2016 = {
    "score_options": {"band": 30.0, "max_speed": 5000.0, "min_speed": 200.0},
    "empty_time_bins": "keep",
}


@pytest.fixture(scope="module")
def judged(rec, place, candidates):
    """Each candidate's OLAFSDOTTIR_2016 verdict, p-value and template."""
    from neurospatial.replay.methods import OLAFSDOTTIR_2016

    return _judge_rest(rec, place[1], candidates, OLAFSDOTTIR_2016, closed=True)


@pytest.mark.realdata
def test_worked_result_share_of_candidates_judged_replay(judged):
    """Not met: 61.5% against 31.7 to 51.7%, with the preset following the paper's code."""
    replay = np.array([row[0] for row in judged])
    share = replay.mean()
    assert (int(replay.sum()), len(replay)) == (688, 1118)
    assert share == pytest.approx(
        olafsdottir_2016.WORKED_RESULT["attempted"]["value"], abs=5e-4
    )
    assert not SHARE_BAND[0] <= share <= SHARE_BAND[1]


@pytest.mark.realdata
def test_worked_result_as_first_run(rec, place, candidates):
    """The run fixed beforehand, with the preset as then packaged: 681 (60.9%)."""
    from neurospatial.replay.methods import OLAFSDOTTIR_2016

    first = dataclasses.replace(OLAFSDOTTIR_2016, **FIRST_RUN_2016)
    rows = _judge_rest(rec, place[1], candidates, first, closed=False)
    assert sum(row[0] for row in rows) == 681


# --------------------------------------------------------------------------
# The paper's Supplementary Software, ported for comparison only
# --------------------------------------------------------------------------

_EPS8 = np.finfo(float).eps ** 8


def _code_posterior(rates, counts, dt):
    """decode_calcPosterior.m: Poisson, rates + eps^8, empty time bins 0; (n_pos, n_time)."""
    lam = (np.nan_to_num(rates, nan=0.0) + _EPS8) * dt
    log = counts @ np.log(lam) - lam.sum(axis=0)[None, :]
    log -= log.max(axis=1, keepdims=True)
    post = np.exp(log)
    post /= post.sum(axis=1, keepdims=True)
    post[counts.sum(axis=1) == 0] = 0.0
    return post.T


def _matlab_round(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _code_line_score(
    p, dt, bin_size, *, min_speed=100.0, third=True, off_track="zero", empty="zero"
):
    """lineTraj_decode.m's best line, and the variants it differs from neurospatial by.

    The code: speeds of 100 to 5000 cm/s in 50 cm/s steps, a band of 15 bins
    either side of round(x * slope) + c, zero beyond the track, lines on the
    posterior for under a third of its columns dropped, the best band mass
    over the summed probability. ``min_speed=200`` is the paper's text,
    ``third=False`` keeps every line, ``off_track="median"`` gives a column off
    the track the median band mass over the track (Davidson et al.), and
    ``empty="mean"`` divides by every time bin.
    """
    n_pos, n_time = p.shape
    speeds = np.arange(-5000.0, 5001.0, 50.0)
    speeds = speeds[np.abs(speeds) >= min_speed]
    cum = np.vstack([np.zeros((1, n_time)), np.cumsum(p, axis=0)])
    x = np.arange(n_time)
    band = CODE_BAND_BINS
    if off_track == "median":
        centres = np.arange(n_pos)
        median = np.median(
            cum[np.clip(centres + band + 1, 0, n_pos)]
            - cum[np.clip(centres - band, 0, n_pos)],
            axis=0,
        )
    best = -np.inf
    for speed in speeds:
        rows = _matlab_round(x * speed / bin_size * dt).astype(int)
        offsets = np.arange(-rows.max() - band - 1, n_pos - rows.min() + band + 1)
        line = offsets[:, None] + rows[None, :]
        on = (line >= 0) & (line < n_pos)
        mass = (
            cum[np.clip(line + band + 1, 0, n_pos), x[None, :]]
            - cum[np.clip(line - band, 0, n_pos), x[None, :]]
        )
        if off_track == "median":
            mass = np.where(on, mass, median[None, :])
        score = mass.sum(axis=1)
        kept = on.sum(axis=1) >= (n_time / 3 if third else 1)
        if kept.any():
            best = max(best, score[kept].max())
    total = p.sum() if empty == "zero" else n_time
    return best / total if np.isfinite(best) and total > 0 else np.nan


def _code_p(rates, counts, dt, bin_size, rng, **variant):
    """The score's p against 100 maps each rotated by 1 to n - 1 bins (the Methods).

    Counted as OLAFSDOTTIR_2016 counts: k / n, k the shuffles scoring at least
    as high (ties counted), shuffles without a line left out of n.
    """
    observed = _code_line_score(
        _code_posterior(rates, counts, dt), dt, bin_size, **variant
    )
    null = np.array(
        [
            _code_line_score(
                _code_posterior(
                    np.stack(
                        [
                            np.roll(r, s)
                            for r, s in zip(
                                rates,
                                rng.integers(1, rates.shape[1], len(rates)),
                                strict=True,
                            )
                        ]
                    ),
                    counts,
                    dt,
                ),
                dt,
                bin_size,
                **variant,
            )
            for _ in range(100)
        ]
    )
    defined = null[np.isfinite(null)]
    if not np.isfinite(observed) or defined.size == 0:
        return np.nan
    return np.sum(defined >= observed) / defined.size


CODE_VARIANTS = {
    "code": {},
    "speed_200": {"min_speed": 200.0},
    "every_line": {"third": False},
    "median_off_track": {"off_track": "median"},
    "mean_over_bins": {"empty": "mean"},
}


@pytest.fixture(scope="module")
def compared(rec, place, candidates, judged):
    """On N_COMPARED events drawn with SEED: the preset's verdict and each code variant's."""
    _, cells = place
    maps = _rate_maps(rec, cells)
    order = np.argsort(rec.env.to_linear(rec.env.bin_centers))
    arrays = {name: np.asarray(m.firing_rates)[:, order] for name, m in maps.items()}
    dt, bin_size = rec.params["replay_dt"], rec.params["bin_size"]
    drawn = np.random.default_rng(SEED).choice(len(candidates), N_DRAWN, replace=False)
    pick = np.sort(drawn)[:N_COMPARED]
    rows = []
    for k in pick:
        counts, _ = _event_inputs(rec, cells, *candidates[k])
        row = {"ours": judged[k][0]}
        for name, variant in CODE_VARIANTS.items():
            p = min(
                _code_p(
                    arrays[d],
                    counts,
                    dt,
                    bin_size,
                    np.random.default_rng([SEED, int(k), i]),
                    **variant,
                )
                for i, d in enumerate(arrays)
            )
            row[name] = bool(p < 0.2)
        rows.append(row)
    return rows


@pytest.mark.realdata
def test_the_papers_code_against_the_preset(compared):
    """Verdicts both ways, and what each of the code's choices changes."""
    ours = np.array([row["ours"] for row in compared])
    counts = {}
    for name in CODE_VARIANTS:
        theirs = np.array([row[name] for row in compared])
        counts[name] = (
            int(np.sum(theirs & ours)),
            int(np.sum(theirs & ~ours)),
            int(np.sum(~theirs & ours)),
        )
    assert counts == CODE_COMPARISON


@pytest.mark.realdata
@pytest.mark.parametrize(
    ("session", "n_ca1", "n_place", "paper_session"),
    [
        ("R2336-2015-11-01", 56, 52, 2),
        ("R2336-2015-11-04", 71, 59, 1),
        ("R2337-2015-11-27", 72, 49, 1),
        ("R2337-2015-12-01", 46, 43, 2),
    ],
)
def test_days_matched_to_the_papers_sessions(session, n_ca1, n_place, paper_session):
    """A day holds at least as many CA1 units as its session's place cells."""
    from neurospatial.datasets import load

    day = load("olafsdottir_2016", session)
    ca1, cells = _place_cells(day)
    assert (len(ca1), len(cells)) == (n_ca1, n_place)
    assert day.params["paper_session"] == (session.split("-")[0], paper_session)
    place_cells, *_ = olafsdottir_2016.PAPER_TABLE[session.split("-")[0]][
        paper_session - 1
    ]
    assert n_ca1 >= place_cells


# --------------------------------------------------------------------------
# Ólafsdóttir, Carpenter & Barry 2017 (Neuron 96:925-935): awake replay at the
# track's corners. The constants down to SEED_2017 were written and committed
# before any candidate event of a track trial was detected or judged.
# --------------------------------------------------------------------------

#: The paper: "We identified a total of 149 engaged replay events and 364
#: disengaged replay events ... the percentage of putative events qualifying as
#: replay events for the two categories was not different (36.88% versus
#: 38.60%, p = 0.28)". 149 / 404 = 36.88% and 364 / 943 = 38.60% to the
#: hundredth, so 404 engaged and 943 disengaged putative trajectory events
#: (inferred), and 513 of 1,347 pooled: 38.1%.
PAPER_2017_PUTATIVE = {"engaged": 404, "disengaged": 943}
PAPER_2017_REPLAY = {"engaged": 149, "disengaged": 364}
PAPER_2017_SHARE = 513 / 1347
#: Criterion A, the worked result, fixed before the run: pooled over the
#: included days, the share of putative trajectory events judged replay lies
#: within 10 points of the paper's pooled 38.1% (28.1% to 48.1%). The engaged
#: and disengaged shares are reported and pinned, with no criterion of their own.
SHARE_2017_BAND = (PAPER_2017_SHARE - 0.10, PAPER_2017_SHARE + 0.10)
#: Criterion B, fixed before the run, the paper's main finding ("Engaged events
#: showed a robust bias to reactivate spatial firing congruent with an animal's
#: current direction of travel (62.26% versus chance ...)", disengaged 52.19%,
#: "engaged versus disengaged, p < 0.0001"): pooled over the included days, the
#: engaged reactivation events are congruent more often than the cell-ID
#: shuffle's chance and more often than the disengaged events, each by the
#: paper's bootstrap (10,000 resamples of the events; more than 97.5% of the
#: resampled shares above chance, more than 97.5% of the resampled
#: engaged-minus-disengaged differences above 0).
PAPER_2017_CONGRUENT = {"engaged": 0.6226, "disengaged": 0.5219}
N_BOOTSTRAP = 10_000
N_CELL_SHUFFLES = 100
#: Which deposit days enter: the paper's inclusion rule, "Sessions where the
#: median decoding error during track running ... did not exceed 30cm ... were
#: included". Here: place cells' outbound and inbound rate maps over every run
#: (the paper's 2017 maps: 2 cm bins, Gaussian of sigma 10 cm, ends and corners
#: left out, speed above 10 cm/s); each run decoded in 500 ms bins with its own
#: direction's maps; the error is the distance along the track from the MAP
#: bin to the animal at the bin's centre, over bins where the animal runs
#: faster than 10 cm/s; a day enters if the median is 30 cm or less. The
#: paper's other exclusion (R2336 day 4, R2198 day 8: headstages disconnected
#: in the rest) cannot be applied: the deposit does not number days, and
#: neither R2336 rest is short (6,484 and 7,553 s).
DECODING_ERROR_LIMIT = 30.0
DECODING_DT = 0.5
RUN_SPEED_2017 = 10.0
#: Our choices, fixed before the run, where the paper states none:
#: - place cells as in the 2016 worked result (field of 20 contiguous bins
#:   above the mean track rate, peak above 1 Hz, in either direction's map;
#:   interneurons a mean track rate above 5 Hz), on the 2017 maps (10 cm/s);
#: - speed: ``rec``'s session speed (compute_speed's defaults), on the 1 ms
#:   grid by linear interpolation (``_ripple._speed_on_grid``);
#: - multi-unit activity: every CA1 unit at 1 kHz over the track trial, the
#:   detector's place cells selected from them; its mean and SD are over the
#:   whole track trial, and ``behavior_intervals`` keeps the events wholly
#:   inside one section (``literature_methods.olafsdottir_2017``,
#:   ``analysis="arm"`` for reactivation and ``"trajectory"`` for trajectory
#:   events);
#: - corner stops, engaged and disengaged sections: ``rec.epochs``'
#:   ``"engaged"`` and ``"disengaged"`` (the loader's corner stops: within 20 cm
#:   of a corner along the track, a stop ending when the animal is 40 cm away);
#: - trajectory events judged by OLAFSDOTTIR_2017 as packaged, each direction's
#:   posterior (10 ms bins, place cells) scored on its own, the direction with
#:   the higher score kept with its own p ("events were classified as either
#:   outbound or inbound depending on which produced the higher best-fit
#:   line"), replay at p < 0.025, rng 2017 + the event's index;
#: - reactivation events decoded from the event's summed spikes (one bin as
#:   long as the event) with each direction's maps; the arm of the 6 (3 arms x
#:   2 directions) with the most summed posterior is the event's; congruent
#:   when its direction is the one the animal arrived at the corner running;
#:   the cell-ID shuffle reassigns each active place cell's count to a place
#:   cell silent in the event, without replacement, 100 times, rng 2017 + the
#:   event's index; chance is the mean shuffled congruent share.
SEED_2017 = 2017

#: Corrected after the results of the run fixed above were seen. Place fields:
#: the 2017 STAR Methods ask for "firing greater than its mean rate for 20
#: contiguous bins" of 2 cm, 40 cm. The run fixed above took the 2016 paper's
#: 20 cm (10 bins), though its written rule says 20 contiguous bins; its results
#: are kept beside the corrected ones (``PRE_REGISTERED_*``). The reactivation
#: decode: the Methods sum each arm's probability over the two directions'
#: posteriors "to identify which arm was being expressed most strongly", and
#: normalize "such that it summed to one" only in the trajectory analysis, so
#: the two directions are compared on one scale, as ``decode_jointly`` does.
#: The decode fixed above normalized each direction's posterior apart, which
#: misreads the Methods; it is kept and reported.
MIN_FIELD_2017 = 40.0
PRE_REGISTERED_MIN_FIELD_2017 = 20.0
#: Corrected after the results above were seen, on a decision of the
#: maintainer after an audit: every speed of the analysis (the 10 cm/s gate of
#: the rate maps, the running bins of the decoding error and the 3 cm/s rule
#: of the candidates) is the Barry lab's, ``rec.params["lab_speed"]`` (the
#: lab's ``postprocess_pos_data``: jumps over 2 m/s dropped, gaps filled, a
#: 0.4 s boxcar, the two LEDs weighted), as the paper's lab computes speed.
#: The run fixed above took the session speed (compute_speed's defaults),
#: unknown wherever the big LED is not found; the corrected 40 cm run with the
#: session speed is kept beside it (``speed="session"``).

# The analysis of the 2017 paper, as fixed above and corrected.

#: Every deposit day, in the registry's order.
DAYS = (
    "R2142-2014-08-06",
    "R2192-2014-09-17",
    "R2192-2014-10-01",
    "R2217-2014-12-13",
    "R2217-2014-12-18",
    "R2335-2015-10-26",
    "R2336-2015-11-01",
    "R2336-2015-11-04",
    "R2337-2015-11-27",
    "R2337-2015-12-01",
)


#: Days whose load warns of spikes lost from a deposit file: R2192-2014-10-01's
#: rest tetrode 4 file is zeros from inside spike 18,052 to its end (the
#: registry's SHA-256: the deposit's own file).
LOST_SPIKES = {
    "R2192-2014-10-01": r"20141001_R2192_sleepPOST\.4 holds 18,051 of the 63,801"
}


def _load_day(day):
    """``load`` of a deposit day, expecting its lost-spikes warning if it has one."""
    from neurospatial.datasets import load

    if day not in LOST_SPIKES:
        return load("olafsdottir_2016", day)
    with pytest.warns(UserWarning, match=LOST_SPIKES[day]):
        return load("olafsdottir_2016", day)


def _along_track(rec, points):
    """Distance along the fitted Z from its start, cm; NaN where untracked."""
    return olafsdottir_2016._linear(points, rec.params["track_nodes"])[0]


def _nearest_sample(times, at):
    after = np.clip(np.searchsorted(times, at), 1, times.size - 1)
    return np.where(at - times[after - 1] <= times[after] - at, after - 1, after)


def _speed_2017(rec, speed):
    """The speed of each sample for ``speed="lab"``; None (compute_speed's) for ``"session"``."""
    return rec.params["lab_speed"] if speed == "lab" else None


def _decoding_error(rec, cells, maps, speed=None):
    """The 2017 inclusion measure: median running decoding error along the track, cm.

    ``speed``, cm/s at each sample, picks the running bins; None takes
    compute_speed's defaults.
    """
    from neurospatial.behavior import compute_speed
    from neurospatial.datasets._ripple import event_rows
    from neurospatial.decoding import decode_position

    names = list(rec.units.index)
    trains = [rec.spike_times[names.index(u)] for u in cells]
    if speed is None:
        speed = compute_speed(rec.times, rec.positions)
    animal = _along_track(rec, rec.positions)
    bin_along = _along_track(rec, rec.env.bin_centers)
    errors = []
    for direction, model in maps.items():
        for start, stop in rec.epochs[direction]:
            n_bins = int((stop - start) // DECODING_DT)
            if n_bins == 0:
                continue
            counts, centres = event_rows(
                trains,
                start,
                start + n_bins * DECODING_DT,
                time_bin=DECODING_DT,
                step=DECODING_DT,
            )
            decoded = decode_position(
                rec.env, counts, model, dt=DECODING_DT, times=centres
            ).map_bin
            at = _nearest_sample(rec.times, centres)
            keep = (
                (speed[at] > RUN_SPEED_2017) & np.isfinite(animal[at]) & (decoded >= 0)
            )
            errors.append(np.abs(bin_along[decoded[keep]] - animal[at][keep]))
    return float(np.median(np.concatenate(errors)))


def _candidates_2017(rec, ca1, cells, *, speed, unknown_speed_slow=False):
    """``literature_methods.olafsdottir_2017`` on the track trial, per analysis and section.

    ``speed`` is ``"lab"``, the Barry lab's speed of each frame
    (``rec.params["lab_speed"]``), or ``"session"``, the session speed (NaN
    where the big LED is not found at or next to a sample); either linear
    between frames on the 1 ms grid. ``unknown_speed_slow`` counts a sample of
    unknown speed as slow: the detector leaves out an event with any such
    sample, and this measures how many that rule removes.
    """
    from ripple_detection.literature_methods import Recording, run_method

    from neurospatial.datasets._ripple import _speed_on_grid, spike_counts

    names = list(rec.units.index)
    track = rec.epochs["track"][0]
    grid = track[0] + np.arange(round((track[1] - track[0]) * 1000)) / 1000.0
    counts = spike_counts(
        [rec.spike_times[names.index(u)] for u in ca1], grid, sampling_rate=1000.0
    )
    if speed == "lab":
        on_grid = np.interp(
            grid, rec.times, rec.params["lab_speed"], left=np.nan, right=np.nan
        )
    else:
        on_grid = _speed_on_grid(rec, grid)
    if unknown_speed_slow:
        on_grid = np.nan_to_num(on_grid, nan=0.0)
    signals = Recording.from_arrays(
        grid,
        1000.0,
        multiunit=counts,
        place_cells=np.isin(ca1, cells),
        speed=on_grid,
    )
    found = {}
    for analysis in ("arm", "trajectory"):
        for section in ("engaged", "disengaged"):
            rows = rec.epochs[section]
            if len(rows) == 0:
                found[analysis, section] = np.empty((0, 2))
                continue
            table = run_method(
                "olafsdottir_2017", signals, behavior_intervals=rows, analysis=analysis
            )
            found[analysis, section] = table[["start_time", "end_time"]].to_numpy()
    return found


def _judge_trajectory(rec, cells, maps, events):
    """OLAFSDOTTIR_2017 on each event, the direction with the higher score kept.

    Returns (is_replay, p_value, direction) per event.
    """
    from neurospatial.decoding import decode_position
    from neurospatial.replay import detect_replay
    from neurospatial.replay.methods import OLAFSDOTTIR_2017

    dt = rec.params["replay_dt"]
    rows = []
    for k, (start, stop) in enumerate(events):
        counts, centres = _event_inputs(rec, cells, start, stop)
        best = None
        for direction, model in maps.items():
            posterior = decode_position(
                rec.env, counts, model, dt=dt, times=centres
            ).posterior
            result = detect_replay(
                rec.env,
                posterior,
                centres,
                replay_method=OLAFSDOTTIR_2017,
                spike_counts=counts,
                encoding_models=model,
                dt=dt,
                rng=SEED_2017 + k,
            )
            if best is None or result.score > best[0].score:
                best = (result, direction)
        rows.append((bool(best[0].is_replay), float(best[0].p_value), best[1]))
    return rows


def _arm_masses(rec, maps, counts, duration, *, jointly=False):
    """Each row's summed posterior on the 3 arms of each direction, shape (n, 6).

    ``jointly=True`` decodes both directions in one posterior
    (``decode_jointly``), so the six arms are compared on one scale, as the
    Methods' sum per arm across the two directions needs. ``jointly=False``,
    the decode fixed before the run, normalizes each direction's posterior to
    sum to 1 apart, which cannot say which direction the spikes match.
    """
    from neurospatial.decoding import decode_jointly, decode_position

    corners = np.cumsum(
        np.linalg.norm(np.diff(rec.params["track_nodes"], axis=0), axis=1)
    )[:-1]
    arm = np.searchsorted(corners, _along_track(rec, rec.env.bin_centers))
    if jointly:
        joint = decode_jointly(rec.env, counts, maps, dt=duration)
        posteriors = [joint.joint(name) for name in maps]
    else:
        posteriors = [
            decode_position(rec.env, counts, model, dt=duration).posterior
            for model in maps.values()
        ]
    return np.concatenate(
        [
            np.stack([posterior[:, arm == a].sum(axis=1) for a in range(3)], axis=1)
            for posterior in posteriors
        ],
        axis=1,
    )


def _reactivations(rec, cells, maps, events, *, jointly=False):
    """Each reactivation event's congruence and its cell-ID shuffle's congruent share.

    Returns (congruent, chance) per event; chance is NaN when fewer place cells
    are silent than active, so no shuffle exists. ``jointly`` as in
    ``_arm_masses``.
    """
    names = list(rec.units.index)
    trains = [rec.spike_times[names.index(u)] for u in cells]
    stops = rec.epochs["corner_stops"]
    arrived = rec.params["corner_stop_direction"]
    directions = np.array(list(maps))
    rows = []
    for k, (start, stop) in enumerate(events):
        end = stop + 0.001
        counts = np.array(
            [[np.searchsorted(t, end) - np.searchsorted(t, start) for t in trains]]
        )
        which = np.flatnonzero((stops[:, 0] <= start) & (stops[:, 1] >= stop))[0]
        observed = bool(
            directions[
                _arm_masses(rec, maps, counts, end - start, jointly=jointly).argmax(
                    axis=1
                )
                // 3
            ][0]
            == arrived[which]
        )
        active = np.flatnonzero(counts[0] > 0)
        silent = np.flatnonzero(counts[0] == 0)
        if silent.size < active.size:
            rows.append((observed, np.nan))
            continue
        rng = np.random.default_rng(SEED_2017 + k)
        shuffled = np.zeros((N_CELL_SHUFFLES, len(cells)), dtype=np.int64)
        for i in range(N_CELL_SHUFFLES):
            shuffled[i, rng.choice(silent, active.size, replace=False)] = counts[
                0, active
            ]
        chosen = (
            _arm_masses(rec, maps, shuffled, end - start, jointly=jointly).argmax(
                axis=1
            )
            // 3
        )
        rows.append((observed, float(np.mean(directions[chosen] == arrived[which]))))
    return rows


def _analysis_2017(rec, min_field, *, speed, joint=True):
    """The 2017 analysis of a loaded day, with place fields of ``min_field`` cm.

    ``speed`` as in ``_candidates_2017``. ``joint=False`` leaves out the joint
    reactivation decode and the count of candidates the unknown-speed rule
    removes.
    """
    per_sample = _speed_2017(rec, speed)
    ca1, cells = _place_cells(rec, RUN_SPEED_2017, min_field, per_sample)
    maps = _rate_maps(rec, cells, RUN_SPEED_2017, per_sample)
    out = {
        "n_place": len(cells),
        "decoding_error": _decoding_error(rec, cells, maps, per_sample),
    }
    if out["decoding_error"] > DECODING_ERROR_LIMIT:
        return out
    found = _candidates_2017(rec, ca1, cells, speed=speed)
    for section in ("engaged", "disengaged"):
        out[f"trajectory_{section}"] = _judge_trajectory(
            rec, cells, maps, found["trajectory", section]
        )
        out[f"arm_separate_{section}"] = _reactivations(
            rec, cells, maps, found["arm", section]
        )
        if joint:
            out[f"arm_joint_{section}"] = _reactivations(
                rec, cells, maps, found["arm", section], jointly=True
            )
    if joint:
        relaxed = _candidates_2017(
            rec, ca1, cells, speed=speed, unknown_speed_slow=True
        )
        out["candidates"] = {key: (len(found[key]), len(relaxed[key])) for key in found}
    return out


def _day_2017(session):
    """The 2017 analysis of one deposit day: corrected, at the session speed, as first run."""
    rec = _load_day(session)
    out = _analysis_2017(rec, MIN_FIELD_2017, speed="lab")
    out["session_speed"] = _analysis_2017(rec, MIN_FIELD_2017, speed="session")
    out["pre_registered"] = _analysis_2017(
        rec, PRE_REGISTERED_MIN_FIELD_2017, speed="session", joint=False
    )
    return out


def _direction_read_while_running(rec, cells, maps, *, jointly):
    """Share of 500 ms running bins whose 6-arm argmax names the running direction."""
    from neurospatial.datasets._ripple import event_rows

    names = list(rec.units.index)
    trains = [rec.spike_times[names.index(u)] for u in cells]
    directions = np.array(list(maps))
    hits = []
    for direction in directions:
        for start, stop in rec.epochs[direction]:
            n_bins = int((stop - start) // DECODING_DT)
            if n_bins == 0:
                continue
            counts, _ = event_rows(
                trains,
                start,
                start + n_bins * DECODING_DT,
                time_bin=DECODING_DT,
                step=DECODING_DT,
            )
            counts = counts[counts.sum(axis=1) > 0]
            if len(counts):
                masses = _arm_masses(rec, maps, counts, DECODING_DT, jointly=jointly)
                hits.append(directions[masses.argmax(axis=1) // 3] == direction)
    hits = np.concatenate(hits)
    return int(hits.sum()), hits.size


def _pooled(days, key):
    """Rows of ``key`` over the days, in the days' order."""
    return [row for result in days.values() for row in result.get(key, [])]


def _congruence(days, key):
    """Congruent counts, chance and the paper's bootstrap, per section, pooled.

    Returns, per section, (congruent, events, chance to 4 places, share of
    resamples above chance), and under ``"difference"`` the share of
    resampled engaged-minus-disengaged differences above 0.
    """
    rng = np.random.default_rng(SEED_2017)
    out, resampled = {}, {}
    for section in ("engaged", "disengaged"):
        rows = _pooled(days, f"{key}_{section}")
        congruent = np.array([row[0] for row in rows], dtype=float)
        chance = float(np.nanmean([row[1] for row in rows]))
        boot = rng.choice(congruent, size=(N_BOOTSTRAP, congruent.size)).mean(axis=1)
        resampled[section] = boot
        out[section] = (
            int(congruent.sum()),
            congruent.size,
            round(chance, 4),
            float(np.mean(boot > chance)),
        )
    out["difference"] = float(
        np.mean(resampled["engaged"] - resampled["disengaged"] > 0)
    )
    return out


#: Measured on every deposit day by the corrected analysis, at the lab's
#: speed: its place cells and median running decoding error, cm. A day enters
#: when the error is 30 cm or less.
MEASURED_DAYS_2017 = {
    "R2142-2014-08-06": (26, 14.44),
    "R2192-2014-09-17": (65, 5.09),
    "R2192-2014-10-01": (64, 5.86),
    "R2217-2014-12-13": (53, 6.87),
    "R2217-2014-12-18": (35, 11.52),
    "R2335-2015-10-26": (24, 20.54),
    "R2336-2015-11-01": (45, 7.74),
    "R2336-2015-11-04": (59, 6.95),
    "R2337-2015-11-27": (46, 9.42),
    "R2337-2015-12-01": (39, 7.85),
}
#: The same at the session speed (40 cm fields), as recorded before the lab's
#: speed was taken: all 10 entered.
SESSION_SPEED_DAYS_2017 = {
    "R2142-2014-08-06": (26, 15.82),
    "R2192-2014-09-17": (65, 5.24),
    "R2192-2014-10-01": (64, 5.73),
    "R2217-2014-12-13": (53, 6.99),
    "R2217-2014-12-18": (36, 11.56),
    "R2335-2015-10-26": (24, 22.71),
    "R2336-2015-11-01": (46, 7.98),
    "R2336-2015-11-04": (59, 6.67),
    "R2337-2015-11-27": (45, 10.41),
    "R2337-2015-12-01": (40, 7.98),
}
#: The same, as first run (fields of 20 cm, session speed): all 10 entered too.
PRE_REGISTERED_DAYS_2017 = {
    "R2142-2014-08-06": (28, 13.94),
    "R2192-2014-09-17": (67, 5.15),
    "R2192-2014-10-01": (70, 5.41),
    "R2217-2014-12-13": (55, 6.97),
    "R2217-2014-12-18": (36, 11.56),
    "R2335-2015-10-26": (26, 22.15),
    "R2336-2015-11-01": (52, 7.96),
    "R2336-2015-11-04": (61, 6.62),
    "R2337-2015-11-27": (49, 8.81),
    "R2337-2015-12-01": (42, 8.02),
}
#: Pooled over the days, per section: trajectory events judged replay by
#: OLAFSDOTTIR_2017 (p = k / n < 0.025, the paper's rule: at most 2 of 100
#: shuffles as high); by the preset's count when these runs were first made,
#: (k + 1) / (n + 1) < 0.025, at most 1 as high (p <= 0.01 now); and the
#: putative events. At the lab's speed (corrected), at the session speed, and
#: as first run.
MEASURED_TRAJECTORY_2017 = {
    "engaged": (65, 59, 151),
    "disengaged": (153, 134, 412),
}
SESSION_SPEED_TRAJECTORY_2017 = {
    "engaged": (24, 21, 73),
    "disengaged": (103, 78, 299),
}
PRE_REGISTERED_TRAJECTORY_2017 = {
    "engaged": (24, 19, 63),
    "disengaged": (94, 78, 262),
}
#: Pooled over the days, per analysis: candidates as detected, and with a
#: sample of unknown speed counted as slow. At the lab's speed no sample's
#: speed is unknown; at the session speed the rule removes events.
MEASURED_UNKNOWN_SPEED_2017 = {"arm": (1757, 1757), "trajectory": (563, 563)}
SESSION_SPEED_UNKNOWN_2017 = {"arm": (1236, 2213), "trajectory": (372, 613)}


@pytest.fixture(scope="module")
def days_2017():
    """The 2017 analysis of every deposit day (10 loaded)."""
    pytest.importorskip("ripple_detection.literature_methods")
    return {day: _day_2017(day) for day in DAYS}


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


def _pre_registered(days):
    """The analysis of each day as first run, with 20 cm fields."""
    return {day: result["pre_registered"] for day, result in days.items()}


def _session_speed(days):
    """The corrected analysis of each day at the session speed."""
    return {day: result["session_speed"] for day, result in days.items()}


def _trajectory(days):
    """Per section: judged replay by the preset, by its first count, putative."""
    measured = {}
    for section in ("engaged", "disengaged"):
        rows = _pooled(days, f"trajectory_{section}")
        measured[section] = (
            sum(row[0] for row in rows),
            # (k + 1) / 101 < 0.025, k <= 1 of 100: p = k / 100 <= 0.01.
            sum(row[1] <= 0.01 + 1e-12 for row in rows),
            len(rows),
        )
    return measured


def _share(measured):
    """Pooled share judged replay by the preset."""
    return sum(m[0] for m in measured.values()) / sum(m[2] for m in measured.values())


def _unknown_speed(days):
    """Pooled candidates per analysis: as detected, and unknown speed as slow."""
    return {
        analysis: tuple(
            sum(
                result["candidates"][analysis, section][i]
                for result in days.values()
                for section in ("engaged", "disengaged")
            )
            for i in (0, 1)
        )
        for analysis in ("arm", "trajectory")
    }


def _as_record(congruence):
    """``_congruence``'s result in ``AWAKE_CONTENT``'s layout."""
    sections = ("engaged", "disengaged")
    return {
        **{section: congruence[section][:2] for section in sections},
        "chance": {section: congruence[section][2] for section in sections},
        "above_chance": {section: congruence[section][3] for section in sections},
        "engaged_above_disengaged": congruence["difference"],
    }


@pytest.mark.realdata
def test_2017_every_day_enters_by_its_decoding_error(days_2017):
    """The paper's 30 cm rule: at the lab's speed, the session speed and as first run."""
    for days, pinned in (
        (days_2017, MEASURED_DAYS_2017),
        (_session_speed(days_2017), SESSION_SPEED_DAYS_2017),
        (_pre_registered(days_2017), PRE_REGISTERED_DAYS_2017),
    ):
        measured = {
            day: (result["n_place"], round(result["decoding_error"], 2))
            for day, result in days.items()
        }
        assert measured == pinned
    assert all(
        error <= DECODING_ERROR_LIMIT for _, error in MEASURED_DAYS_2017.values()
    )


@pytest.mark.realdata
def test_2017_worked_result_share_of_trajectory_events_judged_replay(days_2017):
    """Criterion A, fixed before the run, against the paper's pooled 38.1%.

    The record holds the run at the lab's speed; the session-speed run and the
    run as first made (20 cm fields) are pinned beside it, each also counted
    as the preset counted shuffles when they were first made.
    """
    measured = _trajectory(days_2017)
    assert measured == MEASURED_TRAJECTORY_2017
    assert _trajectory(_session_speed(days_2017)) == SESSION_SPEED_TRAJECTORY_2017
    assert _trajectory(_pre_registered(days_2017)) == PRE_REGISTERED_TRAJECTORY_2017
    share = _share(measured)
    record = olafsdottir_2016.AWAKE_RESULT
    assert record["attempted"]["value"] == round(share, 3)
    # Met only after the results were seen, so not reproduced (see the record).
    assert SHARE_2017_BAND[0] <= share <= SHARE_2017_BAND[1]
    assert record["status"] == "not possible yet"


@pytest.mark.realdata
def test_2017_congruence_decoded_jointly(days_2017):
    """Criterion B, fixed before the run, on the Methods' decode: one scale for both directions.

    ``decode_jointly`` puts the two directions' maps in one posterior, so the
    six arms' summed probabilities compare as the Methods compare them. At the
    lab's speed, and at the session speed as recorded before.
    """
    record = olafsdottir_2016.AWAKE_CONTENT
    measured = _congruence(days_2017, "arm_joint")
    assert _as_record(measured) == record["decoded_jointly"]
    session = _congruence(_session_speed(days_2017), "arm_joint")
    assert _as_record(session) == record["session_speed_decoded_jointly"]
    met = measured["engaged"][3] > 0.975 and measured["difference"] > 0.975
    assert met is record["met"]


@pytest.mark.realdata
def test_2017_congruence_pre_registered_separately_normalized(days_2017):
    """The decode fixed before the run: each direction's posterior normalized apart.

    At the session speed with the corrected 40 cm fields, and as first run with
    20 cm fields.
    """
    record = olafsdottir_2016.AWAKE_CONTENT
    measured = _congruence(_session_speed(days_2017), "arm_separate")
    assert _as_record(measured) == record["pre_registered_separately_normalized"]
    first = _congruence(_pre_registered(days_2017), "arm_separate")
    assert _as_record(first) == record["pre_registered_run"]


@pytest.mark.realdata
def test_2017_events_with_an_unknown_speed_are_left_out(days_2017):
    """The detector leaves out an event with any sample of unknown speed.

    Pooled candidates per analysis, as detected and with such samples counted
    as slow. The lab's speed is known at every sample, so it leaves none out;
    the session speed's unknown samples remove events. The trajectory events
    as detected are the putative events judged.
    """
    measured = _unknown_speed(days_2017)
    assert measured == MEASURED_UNKNOWN_SPEED_2017
    assert all(found == relaxed for found, relaxed in measured.values())
    assert _unknown_speed(_session_speed(days_2017)) == SESSION_SPEED_UNKNOWN_2017
    for counts, trajectory in (
        (measured, MEASURED_TRAJECTORY_2017),
        (SESSION_SPEED_UNKNOWN_2017, SESSION_SPEED_TRAJECTORY_2017),
    ):
        assert counts["trajectory"][0] == sum(m[2] for m in trajectory.values())


@pytest.mark.realdata
def test_separate_decodes_cannot_tell_the_running_direction(rec):
    """Why the separately normalized decode finds no congruence: it reads no direction.

    On the default day's runs, in 500 ms bins with spikes, the arm of 6 with
    the most posterior names the running direction about as often as a coin
    when each direction's posterior is normalized apart, and far more often
    decoded jointly.
    """
    lab = rec.params["lab_speed"]
    _, cells = _place_cells(rec, RUN_SPEED_2017, MIN_FIELD_2017, lab)
    maps = _rate_maps(rec, cells, RUN_SPEED_2017, lab)
    separate = _direction_read_while_running(rec, cells, maps, jointly=False)
    joint = _direction_read_while_running(rec, cells, maps, jointly=True)
    recorded = olafsdottir_2016.AWAKE_CONTENT["direction_while_running"]
    assert (separate, joint) == (recorded["separately"], recorded["jointly"])

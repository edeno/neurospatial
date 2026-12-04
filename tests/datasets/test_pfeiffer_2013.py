"""Pfeiffer & Foster (2013), one session in Maboudi et al. 2018's repository.

Synthetic tests write a tiny gzip pickle laid out as ``openfield.nel`` is: nelpy
objects (stand-in classes of the same module and name), NumPy arrays and
scalars reached through ``dill``'s ``_import_module`` and ``_get_attr``, protocol
3. Real-data tests read the deposited file.
"""

from __future__ import annotations

import gzip
import io
import pickle

import numpy as np
import pytest
from dataset_helpers import (
    DillAttribute,
    DillModule,
    dumps_as_dill,
    meets,
    nelpy_object,
)

from neurospatial.datasets import load, pfeiffer_2013
from neurospatial.datasets._catalog import _read
from neurospatial.datasets._checks import run_checks
from neurospatial.datasets._pickled import (
    DillUnpickler,
    InertObject,
    inert_fields,
    pickle_imports,
    read_dill_pickle,
)

SESSION = "rat1_day1"


def _session_object(classes, *, n_units=4, significant=(0, 2)):
    """A ResultsContainer holding one Rat1/Day1 session, as openfield.nel does."""
    rng = np.random.default_rng(0)
    times = 100.0 + np.arange(20_000) / 50.0  # 400 s at 50 Hz
    loop = 2 * np.pi * times / 37.0
    xy = np.vstack([190.0 + 95.0 * np.sin(loop), 100.0 + 95.0 * np.sin(1.3 * loop)])
    trains = np.empty(n_units, dtype=object)
    for unit in range(n_units):
        trains[unit] = np.sort(rng.uniform(times[0], times[-1], 50 + unit))
    windows = np.array([[150.0, 150.2], [200.0, 200.1], [250.0, 250.3]])
    epochs = classes["EpochArray"]
    st = nelpy_object(
        classes["SpikeTrainArray"],
        _unit_ids=list(range(1, n_units + 1)),
        _unit_labels=[str(unit) for unit in range(1, n_units + 1)],
        _time=trains,
        _fs=30000,
        _support=nelpy_object(epochs, _time=np.array([[times[0], times[-1]]])),
    )
    st.iloc = nelpy_object(classes["ItemGetter_iloc"], obj=st)
    pos = nelpy_object(
        classes["AnalogSignalArray"],
        _time=times,
        _ydata=xy,
        _fs=np.float64(50.0),
        _support=nelpy_object(epochs, _time=np.array([[times[0], times[-1]]])),
    )
    day = {
        "st": st,
        "pos": pos,
        "ExcitatoryNeuronIDs": np.arange(1, n_units, dtype=np.uint8),
        "InhibitoryNeuronIDs": np.array([n_units], dtype=np.uint8),
        "BradRippleStartEndTimes": nelpy_object(epochs, _time=windows),
        "BradSignificantRippleIDs": np.array(significant, dtype=np.uint16),
    }
    return nelpy_object(
        classes["ResultsContainer"],
        ratdays=[("Rat1", "Day1")],
        data={"Rat1": {"Day1": day}},
        description="example session in open field",
        _index=0,
    )


def _write(path, obj, dill):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as stream:
        stream.write(dumps_as_dill(obj, dill))
    return path


@pytest.fixture
def written(tmp_path, nelpy_and_dill):
    classes, dill = nelpy_and_dill
    path = _write(tmp_path / "openfield.nel", _session_object(classes), dill)
    return path, classes, dill


def _registry():
    return {
        "dataset": "pfeiffer_2013",
        "paper": "Pfeiffer & Foster (2013)",
        "paper_citation": "Pfeiffer BE. A paper.",
        "species": "rat",
        "brain_regions": ["dorsal CA1"],
        "apparatus": "2 m arena",
        "license": "not stated",
        "archive": {"name": "GitHub", "citation": "The data."},
        "stated": {
            "sampling_rate": {"value": 50.0, "basis": "inferred", "source": "file"},
            "position_span": {
                "value": [160.0, 240.0],
                "basis": "stated",
                "source": "Methods",
            },
        },
        "sessions": [
            {
                "session": SESSION,
                "archive": "GitHub",
                "url": "https://example.org/openfield.nel",
                "file_name": "openfield.nel",
                "sha256": "0" * 64,
                "size_bytes": 1,
                "verified": False,
                "default": True,
            }
        ],
    }


def _load(path):
    entry = _read(_registry(), "pfeiffer_2013.json")[0]
    return run_checks(pfeiffer_2013.load_session(entry, path), stated=entry.info.stated)


def test_the_stand_in_pickle_has_the_files_imports(written, nelpy_and_dill):
    """The synthetic file names the globals the real one does, and no others."""
    path, _, _ = written
    expected = {
        "dill.dill._get_attr",
        "dill.dill._import_module",
        "numpy.dtype",
        "numpy.ndarray",
        "nelpy.auxiliary._results.ResultsContainer",
        "nelpy.core._analogsignalarray.AnalogSignalArray",
        "nelpy.core._epocharray.EpochArray",
        "nelpy.core._spiketrain.ItemGetter_iloc",
        "nelpy.core._spiketrain.SpikeTrainArray",
    }
    assert pickle_imports(gzip.decompress(path.read_bytes())) == expected


def test_reads_the_session_as_inert_containers(written):
    path, _, _ = written
    root = read_dill_pickle(path, pfeiffer_2013.NELPY_CLASSES)
    assert isinstance(root, InertObject)
    assert root.qualified_name == "nelpy.auxiliary._results.ResultsContainer"
    day = inert_fields(root)["data"]["Rat1"]["Day1"]
    position = inert_fields(day["pos"])
    assert position["_ydata"].shape == (2, 20_000)
    assert position["_fs"] == np.float64(50.0)
    trains = inert_fields(day["st"])
    # The self-reference through the item getter is kept, not run.
    assert inert_fields(trains["iloc"])["obj"] is day["st"]


def test_loads_spikes_positions_labels_and_events(written):
    path, _, _ = written
    rec = _load(path)
    assert rec.failed_checks == ()
    assert rec.n_units == 4
    assert list(rec.units.index) == [1, 2, 3, 4]
    assert list(rec.units["label"]) == ["excitatory"] * 3 + ["inhibitory"]
    assert rec.position_units == "cm"
    # x and y are the stored rows, as samples.
    loop = 2 * np.pi * rec.times / 37.0
    np.testing.assert_array_equal(rec.positions[:, 0], 190.0 + 95.0 * np.sin(loop))
    np.testing.assert_array_equal(
        rec.positions[:, 1], 100.0 + 95.0 * np.sin(1.3 * loop)
    )
    assert rec.events["ripples"].shape == (3, 2)
    np.testing.assert_array_equal(rec.params["significant"], [True, False, True])
    np.testing.assert_array_equal(
        rec.events["significant_ripples"], rec.events["ripples"][[0, 2]]
    )
    np.testing.assert_array_equal(rec.epochs["session"], [[100.0, rec.times[-1]]])


def test_declares_the_stated_two_metre_square_on_the_samples(written):
    path, _, _ = written
    rec = _load(path)
    assert rec.env.units == "cm"
    # 2 cm bins covering the 2 m square, placed where the samples are.
    np.testing.assert_allclose(rec.env.bin_sizes.sum(), 200.0**2, rtol=0.03)
    assert np.all(rec.env.bin_at(rec.positions) >= 0)
    assert rec.conversions[-1].text.startswith(
        "environment: the stated 200 x 200 cm arena centred at"
    )


def test_position_gaps_are_counted_and_kept(tmp_path, nelpy_and_dill):
    classes, dill = nelpy_and_dill
    obj = _session_object(classes)
    position = obj.data["Rat1"]["Day1"]["pos"]
    keep = np.ones(position._time.size, dtype=bool)
    keep[1000:1010] = False  # one interval of 0.22 s
    position._time = position._time[keep]
    position._ydata = position._ydata[:, keep]
    rec = _load(_write(tmp_path / "gaps.nel", obj, dill))
    assert rec.times.size == keep.sum()
    finding = next(text for text in rec.watch_outs if "position interval" in text)
    assert finding.startswith("1 position interval is longer than 2 median")
    assert "the longest 0.220 s" in finding


def test_unit_lists_that_do_not_partition_the_units_are_refused(
    tmp_path, nelpy_and_dill
):
    classes, dill = nelpy_and_dill
    obj = _session_object(classes)
    obj.data["Rat1"]["Day1"]["InhibitoryNeuronIDs"] = np.array([3], dtype=np.uint8)
    with pytest.raises(ValueError, match="1 in both, 1 in neither"):
        _load(_write(tmp_path / "bad.nel", obj, dill))


def test_a_file_of_another_session_names_the_sessions_it_holds(
    tmp_path, nelpy_and_dill
):
    """The refusal reads the file's ``data``, not a ``ratdays`` key it may lack."""
    classes, dill = nelpy_and_dill
    obj = _session_object(classes)
    obj.data = {"Rat2": {"Day3": obj.data["Rat1"]["Day1"]}}
    del obj.ratdays
    with pytest.raises(
        ValueError,
        match=r"expected one session Rat1/Day1; the file's 'data' holds "
        r"\{'Rat2': \['Day3'\]\}",
    ):
        _load(_write(tmp_path / "other.nel", obj, dill))


def test_the_times_evidence_uses_the_sessions_own_stated_rate(written):
    """A session row's own ``stated`` block replaces the dataset's in the evidence."""
    path, _, _ = written
    registry = _registry()
    registry["sessions"][0]["stated"] = {
        "sampling_rate": {"value": 25.0, "basis": "inferred", "source": "row"}
    }
    entry = _read(registry, "pfeiffer_2013.json")[0]
    rec = pfeiffer_2013.load_session(entry, path)
    (times,) = [c for c in rec.conversions if c.text.startswith("times, spike_times")]
    assert "a median 40.0 ms apart" in times.evidence


def test_significant_ids_beyond_the_windows_are_refused(tmp_path, nelpy_and_dill):
    classes, dill = nelpy_and_dill
    obj = _session_object(classes, significant=(1, 3))  # 1-based would reach 3
    with pytest.raises(ValueError, match="0-based indices into 3 windows"):
        _load(_write(tmp_path / "bad.nel", obj, dill))


class _Exploit:
    def __reduce__(self):
        return (print, ("ran",))


def test_a_malicious_global_is_refused_before_anything_runs(
    tmp_path, nelpy_and_dill, capsys
):
    classes, dill = nelpy_and_dill
    obj = _session_object(classes)
    obj.data["Rat1"]["Day1"]["payload"] = _Exploit()
    path = _write(tmp_path / "evil.nel", obj, dill)
    with pytest.raises(pickle.UnpicklingError, match=r"imports \['builtins\.print'\]"):
        read_dill_pickle(path, pfeiffer_2013.NELPY_CLASSES)
    assert capsys.readouterr().out == ""


def test_a_module_reached_through_dill_is_refused(tmp_path, nelpy_and_dill):
    """``_import_module('os')`` names no global, so only the unpickler can refuse it."""
    _, dill = nelpy_and_dill

    class DillLike(pickle.Pickler):
        def reducer_override(self, value):
            if isinstance(value, DillModule):
                return dill._import_module, (value.name,)
            if isinstance(value, DillAttribute):
                return dill._get_attr, (value.module, value.name)
            return NotImplemented

    stream = io.BytesIO()
    DillLike(stream, protocol=3).dump({"x": DillAttribute(DillModule("os"), "system")})
    blob = stream.getvalue()
    assert pickle_imports(blob) == {"dill.dill._get_attr", "dill.dill._import_module"}
    with pytest.raises(pickle.UnpicklingError, match=r"_import_module\('os'\)"):
        DillUnpickler(io.BytesIO(blob), ()).load()
    stream = io.BytesIO()
    DillLike(stream, protocol=3).dump(
        {"x": DillAttribute(DillModule("numpy.core.multiarray"), "frombuffer")}
    )
    with pytest.raises(pickle.UnpicklingError, match="'frombuffer'"):
        DillUnpickler(io.BytesIO(stream.getvalue()), ()).load()


def test_a_class_outside_the_list_is_refused(written):
    path, _, _ = written
    allowed = pfeiffer_2013.NELPY_CLASSES - {"nelpy.core._epocharray.EpochArray"}
    with pytest.raises(pickle.UnpicklingError, match=r"_epocharray\.EpochArray"):
        read_dill_pickle(path, allowed)


def test_an_object_scalar_is_refused(nelpy_and_dill):
    """``scalar`` reads raw bytes only into a numeric dtype."""
    _, dill = nelpy_and_dill
    blob = dumps_as_dill({"x": np.float64(1.5)}, dill)
    assert DillUnpickler(io.BytesIO(blob), ()).load() == {"x": 1.5}
    forged = blob.replace(b"f8", b"O8")
    with pytest.raises(pickle.UnpicklingError, match="refusing scalar"):
        DillUnpickler(io.BytesIO(forged), ()).load()


@pytest.mark.realdata
def test_loads_default_session(session_entry, assert_default_session):
    """Rat 1 day 1: the paper's 212 units, 203 excitatory and 9 inhibitory."""
    rec = load("pfeiffer_2013")
    assert_default_session(rec, session_entry("pfeiffer_2013"))
    assert rec.units["label"].value_counts().to_dict() == {
        "excitatory": 203,
        "inhibitory": 9,
    }
    assert sum(train.size for train in rec.spike_times) == 1_201_998
    assert rec.events["ripples"].shape == (322, 2)
    assert int(rec.params["significant"].sum()) == 110
    assert round(rec.sampling_rate, 2) == 57.43
    span = np.ptp(rec.positions, axis=0)
    np.testing.assert_allclose(span, [198.6, 191.6], atol=0.05)
    # Every sample lies in the declared arena.
    assert np.all(rec.env.bin_at(rec.positions) >= 0)


def _agreement(verdicts, labels, *, digits=3):
    """The confusion counts, agreement and Cohen's kappa, computed here by hand.

    Agreement and kappa are rounded to ``digits``, or exact when it is None.
    """
    both = int(np.sum(verdicts & labels))
    ours_only = int(np.sum(verdicts & ~labels))
    his_only = int(np.sum(~verdicts & labels))
    neither = int(np.sum(~verdicts & ~labels))
    n = verdicts.size
    agreement = (both + neither) / n
    chance = (
        (both + ours_only) * (both + his_only)
        + (his_only + neither) * (ours_only + neither)
    ) / n**2
    kappa = (agreement - chance) / (1 - chance)
    if digits is not None:
        agreement, kappa = round(agreement, digits), round(kappa, digits)
    return {
        "judged": int(verdicts.sum()),
        "both": both,
        "ours_only": ours_only,
        "his_only": his_only,
        "neither": neither,
        "agreement": agreement,
        "kappa": kappa,
    }


def test_agreement_matches_a_hand_count():
    verdicts = np.array([True, True, False, False])
    labels = np.array([True, False, True, False])
    assert _agreement(verdicts, labels) == {
        "judged": 2,
        "both": 1,
        "ours_only": 1,
        "his_only": 1,
        "neither": 1,
        "agreement": 0.5,
        "kappa": 0.0,
    }


def test_preset_notes_point_to_the_pinned_agreement():
    """The presets' notes name the dataset that pins the agreement, not its numbers."""
    from neurospatial.replay.methods import PFEIFFER_FOSTER_2013, PFEIFFER_FOSTER_2015

    presets = pfeiffer_2013.JUDGING_CHECK["presets"]
    for method in (PFEIFFER_FOSTER_2013, PFEIFFER_FOSTER_2015):
        row = presets[method.name]
        notes = " ".join(method.notes)
        assert "pfeiffer_2013 dataset" in notes
        assert f"{row['agreement']:.1%}" not in notes
        assert "tests/datasets" not in notes


@pytest.fixture(scope="module")
def detected():
    """ripple_detection's pfeiffer_2013 on the session's spikes at 1 kHz (about 12 GB)."""
    pytest.importorskip("ripple_detection.literature_methods")
    from ripple_detection.literature_methods import Recording as Signals
    from ripple_detection.literature_methods import run_method

    from neurospatial.datasets._ripple import _speed_on_grid, spike_counts

    rec = load("pfeiffer_2013")
    rate = 1000.0
    start, stop = rec.epochs["session"][0]
    grid = start + np.arange(int(np.floor((stop - start) * rate)) + 1) / rate
    pyramidal = (rec.units["label"] == "excitatory").to_numpy()
    speed = _speed_on_grid(rec, grid)
    signals = Signals.from_arrays(
        grid,
        rate,
        multiunit=spike_counts(rec.spike_times, grid, sampling_rate=rate),
        speed=speed,
        pyramidal=pyramidal,
    )
    found = run_method("pfeiffer_2013", signals)
    del signals
    return rec, grid, speed, found[["start_time", "end_time"]].to_numpy()


@pytest.mark.realdata
def test_population_detector_against_his_windows(detected):
    """Both ways, as DETECTION_CHECK records; the LFP detectors cannot run."""
    rec, _, _, ours = detected
    record = pfeiffer_2013.DETECTION_CHECK
    his = rec.events["ripples"]
    significant = rec.params["significant"]
    assert len(ours) == record["detected"]
    assert (int(meets(his, ours).sum()), len(his)) == record["his_overlapped"]
    assert (int(meets(ours, his).sum()), len(ours)) == record["ours_overlapped"]
    assert (
        int(meets(his[significant], ours).sum()),
        int(significant.sum()),
    ) == record["significant_overlapped"]
    assert rec.lfp is None
    assert set(record["not_run"]) == {"pfeiffer_2013_ripples", "pfeiffer_2015"}


@pytest.mark.realdata
def test_his_missed_windows_are_not_population_bursts(detected):
    """The cause DETECTION_CHECK names, recomputed from the spikes independently."""
    from scipy.ndimage import gaussian_filter1d

    rec, grid, speed, ours = detected
    record = pfeiffer_2013.DETECTION_CHECK
    excitatory = [
        train
        for train, label in zip(rec.spike_times, rec.units["label"], strict=True)
        if label == "excitatory"
    ]
    spikes = np.concatenate(excitatory)
    histogram = np.histogram(spikes, np.append(grid, grid[-1] + 1e-3))[0]
    smoothed = gaussian_filter1d(histogram.astype(np.float64), 10.0)
    stopped = speed < pfeiffer_2013.MIN_SPEED
    z = (smoothed - smoothed[stopped].mean()) / smoothed[stopped].std()
    missed = rec.events["ripples"][~meets(rec.events["ripples"], ours)]
    peaks, fastest = [], []
    for start, stop in missed:
        first, last = np.searchsorted(grid, [start, stop])
        peaks.append(z[first : max(last, first + 1)].max())
        fastest.append(np.nanmax(speed[first : max(last, first + 1)]))
    assert int(np.sum(np.array(peaks) <= 3.0)) == record["missed_below_3_sd"]
    assert (
        int(np.sum(np.array(fastest) >= pfeiffer_2013.MIN_SPEED))
        == record["missed_reaching_5_cm_s"]
    )


def _decode_and_judge(rec, trains, rates, *, prior=None, presets=None):
    """Decode each of the 322 windows with ``rates``; judge it by each preset.

    Returns the verdicts by preset name and, per window, each row's MAP bin
    and its posterior mass.
    """
    from neurospatial.datasets._ripple import event_rows
    from neurospatial.decoding import decode_position
    from neurospatial.replay import detect_replay
    from neurospatial.replay.methods import PFEIFFER_FOSTER_2013, PFEIFFER_FOSTER_2015

    params = rec.params
    if presets is None:
        presets = (PFEIFFER_FOSTER_2013, PFEIFFER_FOSTER_2015)
    verdicts = {method.name: [] for method in presets}
    maps = []
    for start, stop in rec.events["ripples"]:
        counts, centres = event_rows(
            trains,
            float(start),
            float(stop),
            time_bin=params["event_time_bin"],
            step=params["event_time_step"],
        )
        decoded = decode_position(
            rec.env,
            counts,
            rates,
            dt=params["event_time_bin"],
            times=centres,
            prior=prior,
        )
        for method in presets:
            verdicts[method.name].append(
                detect_replay(rec.env, decoded.posterior, centres, replay_method=method)
            )
        posterior = np.asarray(decoded.posterior)
        maps.append((posterior.argmax(axis=1), posterior.max(axis=1)))
    return verdicts, maps


#: nelpy 0.1.2's TuningCurve2D floors its rate map at minbgrate, default 0.01 Hz
#: ("background firing rate"), when it is built and before ``.smooth``
#: (nelpy/auxiliary/_tuningcurve.py at tag 0.1.2, lines 112-113 and 150).
NELPY_MIN_RATE = 0.01


def _unsmoothed_rate(unsmoothed, floor=NELPY_MIN_RATE):
    """Spike counts over occupancy, (n_units, n_bins), as nelpy builds it.

    Unvisited bins are NaN in ``unsmoothed``; nelpy divides by 1 where the
    occupancy is 0 (Krause's code: nan_to_num), so they are 0, and then every
    bin below ``floor`` Hz is raised to it.
    """
    rate = np.nan_to_num(np.asarray(unsmoothed.firing_rates))
    return np.maximum(rate, floor)


def _gaussian_smoothed_rate(rec, rate):
    """``rate`` (n_units, n_bins) smoothed with the 4 cm Gaussian.

    ``Environment.compute_gaussian_kernel``'s weights, each bin's renormalized
    to sum to 1 over the arena's bins: no rate is taken from beyond the walls.
    """
    weights = rec.env.compute_gaussian_kernel(bandwidth=rec.params["bandwidth"])
    return (rate @ weights.T) / weights.sum(axis=1)


@pytest.fixture(scope="module")
def judged():
    """Each of the 322 windows decoded once and judged by both presets (about 1 min).

    The place fields JUDGING_CHECK records, as in code by Pfeiffer's
    collaborators on his data (Maboudi et al. 2018 through nelpy; Krause &
    Drugowitsch 2022): spike counts divided by occupancy, unvisited bins 0,
    every bin floored at nelpy's 0.01 Hz, then the rate smoothed with a 4 cm
    Gaussian, and all bins decoded. The papers' rule then keeps the
    excitatory units whose field peaks above 1 Hz.
    """
    from neurospatial import compute_spatial_rates

    rec = load("pfeiffer_2013")
    params = rec.params
    trains = [
        train
        for train, label in zip(rec.spike_times, rec.units["label"], strict=True)
        if label == "excitatory"
    ]
    unsmoothed = compute_spatial_rates(
        rec.env,
        trains,
        rec.times,
        rec.positions,
        method="binned",
        bandwidth=None,
        min_speed=params["min_speed"],
    )
    rates = _gaussian_smoothed_rate(rec, _unsmoothed_rate(unsmoothed))
    placed = rates.max(axis=1) > pfeiffer_2013.MIN_PEAK_RATE
    kept = [train for train, keep in zip(trains, placed, strict=True) if keep]
    verdicts, maps = _decode_and_judge(rec, kept, rates[placed])
    return rec, trains, placed, unsmoothed, rates[placed], verdicts, maps


@pytest.mark.realdata
def test_presets_against_his_labels(judged):
    """The confusion tables JUDGING_CHECK records, for both presets."""
    rec, trains, _, unsmoothed, rates, verdicts, _ = judged
    record = pfeiffer_2013.JUDGING_CHECK
    labels = rec.params["significant"]
    assert (len(rates), len(trains)) == record["n_units"]
    # Every bin is decoded, the 3,679 the rat never visited above 5 cm/s too.
    assert np.all(np.isfinite(rates))
    visited = int(np.sum(np.asarray(unsmoothed.occupancy) > 0))
    assert (visited, rec.env.n_bins) == record["visited_bins"]
    for name, results in verdicts.items():
        is_replay = np.array([result.is_replay for result in results])
        assert _agreement(is_replay, labels) == record["presets"][name], name


@pytest.mark.realdata
def test_worked_result_criterion(judged):
    """Fixed before any window was decoded: 80% agreement and kappa >= 0.6.

    Met with the recorded place fields, a reading chosen after three others
    had been seen; the run fixed beforehand was not (``test_kernel_sensitivity``
    pins every reading), so the status stays "not possible yet".
    """
    rec, _, _, _, _, verdicts, _ = judged
    labels = rec.params["significant"]
    is_replay = np.array([r.is_replay for r in verdicts["pfeiffer_foster_2015"]])
    measured = _agreement(is_replay, labels)
    exact = _agreement(is_replay, labels, digits=None)
    assert (exact["agreement"] >= 0.8 and exact["kappa"] >= 0.6) is True
    assert f"kappa {exact['kappa']:.4f}" in pfeiffer_2013.WORKED_RESULT["why"]
    record = pfeiffer_2013.WORKED_RESULT
    assert record["status"] == "not possible yet"
    assert record["attempted"]["value"] == measured["agreement"]
    criterion = record["attempted"]["criterion"]
    sensitivity = pfeiffer_2013.JUDGING_CHECK["kernel_sensitivity_2015"]
    readings = (
        sensitivity["binned"],
        sensitivity["gaussian_kde"],
        sensitivity["rate_gaussian_all_bins_no_floor"],
        measured,
    )
    for row in readings:
        assert f"{row['agreement']:.1%}, kappa {row['kappa']}" in criterion


@pytest.mark.realdata
def test_his_labels_we_reject_decode_to_short_paths(judged):
    """What JUDGING_CHECK finds: those paths are short by the mean and by the MAP."""
    rec, _, _, _, _, verdicts, maps = judged
    record = pfeiffer_2013.JUDGING_CHECK["his_only_2015"]
    labels = rec.params["significant"]
    centers = rec.env.bin_centers
    short_distance, short_length, map_distance, mean_distance = 0, 0, [], []
    peak_his_only, peak_both = [], []
    for result, (map_bins, mass), labelled in zip(
        verdicts["pfeiffer_foster_2015"], maps, labels, strict=True
    ):
        if labelled:
            (peak_both if result.is_replay else peak_his_only).append(np.median(mass))
        if not labelled or result.is_replay:
            continue
        if result.segment is None:  # no time bin starts a segment
            short_length += 1
            continue
        segments = result.segments
        bins = int(segments.time_bin_counts[result.segment])
        short_length += bins < 11
        short_distance += bins >= 11
        first, stop = segments.segments[result.segment]  # rows [first, stop)
        ends = centers[map_bins[[first, stop - 1]]]
        map_distance.append(float(np.linalg.norm(ends[1] - ends[0])))
        mean_distance.append(float(segments.start_to_end_distances[result.segment]))
    measured = {
        "short_of_80_cm": short_distance,
        "short_of_11_bins": short_length,
        "mean_distance_median": round(float(np.median(mean_distance)), 1),
        "map_distance_median": round(float(np.median(map_distance)), 1),
        "map_reaching_80_cm": int(np.sum(np.array(map_distance) >= 80.0)),
        "peak_posterior_median": round(float(np.median(peak_his_only)), 3),
        "peak_posterior_median_both": round(float(np.median(peak_both)), 3),
    }
    assert measured == record


def _grid_smoothed(rec, values, *, mode):
    """``values`` (..., n_bins) smoothed on the arena's 2 cm lattice by scipy.

    ``gaussian_filter`` with its default truncation at 4 SD; lattice cells
    outside the arena hold 0, and ``mode`` sets what lies beyond the lattice.
    The sampled, truncated kernel a MATLAB or SciPy user would write.
    """
    from scipy.ndimage import gaussian_filter

    params = rec.params
    centers = rec.env.bin_centers
    position = (centers - centers.min(axis=0)) / params["bin_size"]
    index = np.round(position).astype(int)
    # The arena's bins are cells of one axis-aligned lattice.
    np.testing.assert_allclose(position, index, atol=1e-9)
    assert len(np.unique(index, axis=0)) == rec.env.n_bins
    grid = np.zeros((*values.shape[:-1], *(index.max(axis=0) + 1)))
    grid[..., index[:, 0], index[:, 1]] = values
    sigma = params["bandwidth"] / params["bin_size"]
    lead = (0.0,) * (values.ndim - 1)
    return gaussian_filter(grid, (*lead, sigma, sigma), mode=mode)[
        ..., index[:, 0], index[:, 1]
    ]


@pytest.mark.realdata
def test_kernel_sensitivity(judged):
    """PFEIFFER_FOSTER_2015 against his labels with eleven readings of the place fields.

    All use 5 cm/s and 4 cm, and the units whose field peaks above 1 Hz: all
    203 excitatory units in ``binned`` and the counts-and-occupancy rows, 202
    in the ``rate_`` rows. Rate smoothed after dividing: ``binned`` (the run
    fixed beforehand: the package's diffusion kernel, averaged over visited
    bins), ``rate_gaussian`` (the recorded fields, from the ``judged``
    fixture; ``_no_floor`` without nelpy's 0.01 Hz floor) and
    ``rate_truncated_gaussian`` (scipy's ``gaussian_filter`` with its
    defaults, the call in Pfeiffer's collaborators' code). Counts
    and occupancy smoothed apart, then divided: ``gaussian_kde``,
    ``diffusion_kde`` and scipy's ``truncated_gaussian``. ``_all_bins`` rows
    decode the unvisited bins too; the others leave them out of the prior.
    Also pins both presets under ``gaussian_kde`` and without the floor
    (recorded earlier) and the kappa differences the docs give.
    """
    from neurospatial import compute_spatial_rates
    from neurospatial.replay.methods import PFEIFFER_FOSTER_2015

    rec, trains, placed, unsmoothed, rates, verdicts, _ = judged
    kept = [train for train, keep in zip(trains, placed, strict=True) if keep]
    params = rec.params
    labels = params["significant"]
    record = pfeiffer_2013.JUDGING_CHECK

    def place_fields(method, bandwidth):
        fields = compute_spatial_rates(
            rec.env,
            trains,
            rec.times,
            rec.positions,
            method=method,
            bandwidth=bandwidth,
            min_speed=params["min_speed"],
        )
        # Every unit peaks above 1 Hz in these fields: the papers' rule keeps all.
        peaks = np.nanmax(np.asarray(fields.firing_rates), axis=1)
        assert np.all(peaks > pfeiffer_2013.MIN_PEAK_RATE)
        return fields

    def tables(found):
        return {
            name: _agreement(np.array([r.is_replay for r in results]), labels)
            for name, results in found.items()
        }

    def judged_2015(rates, prior=None, units=trains):
        found, _ = _decode_and_judge(
            rec, units, rates, prior=prior, presets=(PFEIFFER_FOSTER_2015,)
        )
        return np.array([r.is_replay for r in found[PFEIFFER_FOSTER_2015.name]])

    occupancy = np.asarray(unsmoothed.occupancy)
    unfloored = _unsmoothed_rate(unsmoothed, floor=0.0)
    rate = _unsmoothed_rate(unsmoothed)
    spikes = unfloored * occupancy
    np.testing.assert_allclose(spikes, np.round(spikes), atol=1e-9)
    truncated = _grid_smoothed(rec, spikes, mode="constant") / _grid_smoothed(
        rec, occupancy, mode="constant"
    )
    assert np.all(np.isfinite(truncated))
    assert np.all(truncated.max(axis=1) > pfeiffer_2013.MIN_PEAK_RATE)
    # The rate rows decode the units the recorded fields keep.
    rate_truncated = _grid_smoothed(rec, rate[placed], mode="reflect")
    assert np.all(rate_truncated.max(axis=1) > pfeiffer_2013.MIN_PEAK_RATE)
    visited = occupancy > 0
    # Unvisited bins out of the prior, as the rate results' support is.
    out = visited * rec.env.bin_sizes
    gaussian_kde = tables(
        _decode_and_judge(
            rec, trains, place_fields("gaussian_kde", params["bandwidth"])
        )[0]
    )
    assert gaussian_kde == record["presets_gaussian_kde"]
    no_floor = _gaussian_smoothed_rate(rec, unfloored[placed])
    # Without the floor, the papers' 1 Hz rule keeps the same units.
    assert np.all(
        (
            _gaussian_smoothed_rate(rec, unfloored).max(axis=1)
            > pfeiffer_2013.MIN_PEAK_RATE
        )
        == placed
    )
    no_floor_presets = tables(_decode_and_judge(rec, kept, no_floor)[0])
    assert no_floor_presets == record["presets_no_floor"]
    measured = {
        "binned": _agreement(
            judged_2015(place_fields("binned", params["bandwidth"])), labels
        ),
        "rate_gaussian": _agreement(
            judged_2015(np.where(visited, rates, 0.0), out, units=kept), labels
        ),
        "rate_gaussian_all_bins": tables(verdicts)[PFEIFFER_FOSTER_2015.name],
        "rate_gaussian_no_floor": _agreement(
            judged_2015(np.where(visited, no_floor, 0.0), out, units=kept), labels
        ),
        "rate_gaussian_all_bins_no_floor": no_floor_presets[PFEIFFER_FOSTER_2015.name],
        "rate_truncated_gaussian": _agreement(
            judged_2015(np.where(visited, rate_truncated, 0.0), out, units=kept),
            labels,
        ),
        "rate_truncated_gaussian_all_bins": _agreement(
            judged_2015(rate_truncated, units=kept), labels
        ),
        "gaussian_kde": gaussian_kde[PFEIFFER_FOSTER_2015.name],
        "diffusion_kde": _agreement(
            judged_2015(place_fields("diffusion_kde", params["bandwidth"])), labels
        ),
        "truncated_gaussian": _agreement(
            judged_2015(np.where(visited, truncated, 0.0), out), labels
        ),
        "truncated_gaussian_all_bins": _agreement(judged_2015(truncated), labels),
    }
    assert measured == record["kernel_sensitivity_2015"]

    def kappa(name):
        return measured[name]["kappa"]

    effects = {
        # The same kernel and unvisited bins, no floor, the order of smoothing
        # changed.
        "order_gaussian": kappa("gaussian_kde") - kappa("rate_gaussian_no_floor"),
        "order_diffusion": kappa("diffusion_kde") - kappa("binned"),
        # The same rate fields, the unvisited bins decoded too.
        "unvisited_decoded_gaussian": (
            kappa("rate_gaussian_all_bins") - kappa("rate_gaussian")
        ),
        "unvisited_decoded_truncated_gaussian": (
            kappa("rate_truncated_gaussian_all_bins") - kappa("rate_truncated_gaussian")
        ),
        "unvisited_decoded_gaussian_no_floor": (
            kappa("rate_gaussian_all_bins_no_floor") - kappa("rate_gaussian_no_floor")
        ),
        # The same rate fields and units, nelpy's 0.01 Hz floor added.
        "floor_gaussian_all_bins": (
            kappa("rate_gaussian_all_bins") - kappa("rate_gaussian_all_bins_no_floor")
        ),
        "floor_gaussian": kappa("rate_gaussian") - kappa("rate_gaussian_no_floor"),
    }
    assert {k: round(v, 3) for k, v in effects.items()} == record["kappa_effects_2015"]

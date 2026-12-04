"""SpikeMarks: its construction contract, epoch selection and waveform reads."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from neurospatial import InputError
from neurospatial.datasets import Conversion
from neurospatial.datasets._marks import UNSORTED, SpikeMarks

_TIMES = np.array([0.5, 1.0, 2.0, 4.0, 7.0, 8.0])


def _waves(folder: Any, electrode: str) -> np.ndarray:
    """Waveforms of the right shape for electrode ``T1``: one per spike."""
    return np.zeros((_TIMES.size, 4, 8), np.float32)


def _short_waves(folder: Any, electrode: str) -> np.ndarray:
    """One waveform too few for electrode ``T1``."""
    return np.zeros((_TIMES.size - 1, 4, 8), np.float32)


def _fields(**changes: Any) -> dict[str, Any]:
    """Valid SpikeMarks fields: electrode T1, six spikes, four channels."""
    fields: dict[str, Any] = {
        "electrodes": ("T1",),
        "times": (_TIMES,),
        "amplitudes": (np.arange(_TIMES.size * 4, dtype=np.float32).reshape(-1, 4),),
        "clusters": (np.full(_TIMES.size, UNSORTED),),
        "unit": "uV",
        "basis": Conversion("marks: peaks (synthetic)", "stated", "the test"),
        "reader": _waves,
        "folder": ".",
    }
    fields.update(changes)
    return fields


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"electrodes": ()}, "electrodes: give each electrode once"),
        (
            {
                "electrodes": ("T1", "T1"),
                "times": (_TIMES, _TIMES),
                "amplitudes": (np.ones((6, 4)), np.ones((6, 4))),
                "clusters": (np.zeros(6), np.zeros(6)),
            },
            "electrodes: give each electrode once",
        ),
        ({"times": ()}, "1 electrodes, 0 time arrays"),
        ({"times": (_TIMES[::-1],)}, r"times\['T1'\]: not a sorted, finite 1-D"),
        (
            {"times": (np.array([0.5, np.nan, 2.0, 4.0, 7.0, 8.0]),)},
            r"times\['T1'\]: not a sorted, finite 1-D",
        ),
        ({"times": (_TIMES[None, :],)}, r"times\['T1'\]: not a sorted, finite 1-D"),
        (
            {"amplitudes": (np.ones(6, np.float32),)},
            r"amplitudes\['T1'\]: shape \(6,\), not \(n_spikes, n_channels\)",
        ),
        (
            {"amplitudes": (np.ones((5, 4), np.float32),)},
            r"amplitudes\['T1'\]: shape \(5, 4\)",
        ),
        ({"clusters": (np.zeros(5),)}, r"clusters\['T1'\]: shape \(5,\), not \(6,\)"),
        ({"regions": {"T9": "CA1"}}, r"regions: \['T9'\] are not electrodes"),
        ({"unit": " "}, "unit: empty"),
        ({"basis": "peaks"}, "basis: not a Conversion"),
    ],
)
def test_each_broken_field_is_refused_by_name(changes, match):
    with pytest.raises(InputError, match=match):
        SpikeMarks(**_fields(**changes))


def test_every_problem_is_listed_at_once():
    with pytest.raises(InputError) as info:
        SpikeMarks(**_fields(unit="", basis=None, regions={"T9": "CA1"}))
    text = str(info.value)
    assert "unit: empty" in text
    assert "basis: not a Conversion" in text
    assert "regions: ['T9']" in text


@pytest.mark.parametrize(
    "epochs",
    [
        np.array([[0.0, 3.0], [6.0, 9.0]]),
        np.array([[6.0, 9.0], [0.0, 3.0]]),  # unsorted rows
        np.array([[0.0, 3.0], [2.0, 2.5], [6.0, 9.0]]),  # a row inside another
    ],
)
def test_select_keeps_the_spikes_of_the_epochs_in_any_row_order(epochs):
    """Rows in any order, or nested, select the spikes of their union."""
    marks = SpikeMarks(**_fields())
    times, amplitudes = marks.select("T1", epochs=epochs)
    np.testing.assert_array_equal(times, [0.5, 1.0, 2.0, 7.0, 8.0])
    np.testing.assert_array_equal(amplitudes, marks.amplitudes[0][[0, 1, 2, 4, 5]])


def test_select_with_overlapping_rows_keeps_every_spike_of_their_union():
    """[[0, 9], [2, 3]]: the second row lies inside the first; nothing is dropped."""
    marks = SpikeMarks(**_fields())
    times, _ = marks.select("T1", epochs=[[0.0, 9.0], [2.0, 3.0]])
    np.testing.assert_array_equal(times, _TIMES)


def test_select_windows_are_half_open():
    marks = SpikeMarks(**_fields())
    times, _ = marks.select("T1", epochs=[[1.0, 4.0]])
    np.testing.assert_array_equal(times, [1.0, 2.0])


def test_select_without_epochs_keeps_every_spike():
    marks = SpikeMarks(**_fields())
    times, amplitudes = marks.select("T1")
    np.testing.assert_array_equal(times, _TIMES)
    assert amplitudes.shape == (6, 4)


def test_select_refuses_an_inverted_row():
    marks = SpikeMarks(**_fields())
    with pytest.raises(ValueError, match="Invalid time window"):
        marks.select("T1", epochs=[[3.0, 1.0]])


def test_select_of_an_unknown_electrode_is_refused():
    marks = SpikeMarks(**_fields())
    with pytest.raises(
        InputError, match=r"(?s)No electrode 'T2'.*the marks hold \['T1'\]"
    ):
        marks.select("T2")


def test_waveforms_of_the_wrong_shape_are_refused():
    marks = SpikeMarks(**_fields(reader=_short_waves))
    with pytest.raises(InputError, match=r"shape \(5, 4, 8\), not \(6, 4, n_samples\)"):
        marks.waveforms("T1")


def test_waveforms_are_read_in_the_marks_shape():
    marks = SpikeMarks(**_fields())
    assert marks.waveforms("T1").shape == (6, 4, 8)

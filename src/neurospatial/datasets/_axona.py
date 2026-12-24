"""Readers for the files of an Axona dacqUSB recording and its Tint cluster cuts.

Fixed-layout binaries, so no Axona library is needed. Each data file opens with
ASCII ``key value`` lines and ends its header with ``data_start``; the binary
data follow at once and are closed by ``\\r\\ndata_end\\r\\n``. The ``.set``
file is ASCII only. Each function reads one file and returns what it stores,
in seconds and in the file's own values, with the header that describes them;
choosing a scale, a frame or a rule for missing samples is the loader's
(:func:`microvolts_per_unit` gives the scale the ``.set`` file states).

Sources read for the layouts: Axona's "dacqUSB Data File Formats" document
(the tetrode, ``.eeg``/``.egf`` and ``.pos`` sections), and for what that
document leaves out, three open readers, read and not run: ephysiopy's
``axonaIO.py`` (MIT, github.com/rhayman/ephysiopy at 06a057a: tetrode
waveforms as signed bytes scaled by ``ADC_fullscale_mv / 1000 / gain / 128``,
with the gains of channels ``4 (tetrode - 1)`` to ``4 (tetrode - 1) + 3``),
the Barry lab's ``barrylab.io.axona`` (MIT, github.com/Barry-lab/PythonSpkAnalysis
at d51c15a: ``.egf`` little-endian ``int16``, ``.eeg`` signed bytes, the gain of
EEG slot ``n`` keyed by ``EEG_ch_n`` minus 1, cluster ids after ``spikes:`` in a
``.cut`` file) and Neo's ``axonarawio.py`` (BSD-3, 0.14.1: microvolts per stored
unit ``1000 ADC_fullscale_mv / (gain 2^(8 bytes - 1))``).

What a recording channel's input was, ``mode_ch_n`` and ``b_in_ch_n`` in the
``.set`` file, is in no Axona document found. :func:`channel_input` follows
open readers that agree on it, read and not run: CMBHOME's ``dacq_set.m``
(github.com/hasselmonians/CMBHOME at 01ddb2e) and ephysiopy's ``axonaIO.py``
list the modes, and the scaNpix toolbox's ``loadSet.m``
(github.com/LaurenzMuessig/scaNpix at 9a45d55) finds the wire of modes 1 and 3.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "AxonaSpikes",
    "ChannelInput",
    "PositionTrack",
    "channel_input",
    "microvolts_per_unit",
    "read_continuous",
    "read_cut",
    "read_header",
    "read_position",
    "read_set",
    "read_tetrode",
    "tetrode_channels",
]

#: The marker that ends every data file's header; the data follow at once.
DATA_START = b"data_start"
#: The marker after every data file's binary data.
DATA_END = b"\r\ndata_end\r\n"
#: Channels per tetrode, and the 4-byte timestamp each channel's block opens with.
CHANNELS = 4
TIMESTAMP_BYTES = 4
#: A position word holding this marks a spot the tracker did not find.
UNTRACKED = 1023
#: Words per position record after its 4-byte frame counter.
POSITION_WORDS = 8

_SPIKE_FORMAT = "t,ch1,t,ch2,t,ch3,t,ch4"


def _fields(text: str) -> dict[str, str]:
    """The ``key value`` lines of a header: each first word and the rest of its line."""
    fields = {}
    for line in text.splitlines():
        key, _, value = line.strip().partition(" ")
        if key:
            fields[key] = value.strip()
    return fields


def read_header(path: str | os.PathLike[str]) -> tuple[dict[str, str], int]:
    """A data file's header and where its binary data start.

    Parameters
    ----------
    path : str or path
        A tetrode (``.1`` to ``.32``), ``.pos``, ``.eeg`` or ``.egf`` file.

    Returns
    -------
    header : dict of str to str
        Each header key and the rest of its line, stripped.
    offset : int
        The byte offset of the first data byte, just past ``data_start``.

    Raises
    ------
    ValueError
        If the file has no ``data_start`` marker.
    """
    with Path(path).open("rb") as stream:
        head = stream.read(1 << 16)
    at = head.find(DATA_START)
    if at < 0:
        msg = f"{Path(path).name}: no 'data_start' in its first 64 kB; not an Axona data file"
        raise ValueError(msg)
    return _fields(head[:at].decode("latin-1")), at + len(DATA_START)


def read_set(path: str | os.PathLike[str]) -> dict[str, str]:
    """The ``key value`` lines of a ``.set`` file, the trial's hardware settings.

    Parameters
    ----------
    path : str or path

    Returns
    -------
    dict of str to str
        For example ``"gain_ch_32" -> "10000"``, ``"ADC_fullscale_mv" ->
        "1500"``, ``"trial_time" -> "09:30:49"``.
    """
    return _fields(Path(path).read_text(encoding="latin-1"))


def _number(header: dict[str, str], key: str, path: str | os.PathLike[str]) -> float:
    """The number a header ``key`` opens with: ``"96000 hz"`` gives 96000.0."""
    try:
        return float(header[key].split()[0])
    except (KeyError, IndexError, ValueError) as exc:
        msg = f"{Path(path).name}: header has no number for {key!r}"
        raise ValueError(msg) from exc


def _data(path: str | os.PathLike[str], offset: int, n_bytes: int) -> bytes:
    """``n_bytes`` of data from ``offset``, checked to end the file with ``data_end``.

    The file must be exactly its header, ``n_bytes`` and the end marker long:
    bytes past the marker, or fewer data bytes, mean the header does not
    describe the file.
    """
    expected = offset + n_bytes + len(DATA_END)
    actual = Path(path).stat().st_size
    if actual != expected:
        msg = (
            f"{Path(path).name}: the header's counts give {n_bytes} data bytes, so "
            f"with its header and end marker the file should be {expected} bytes, "
            f"but it is {actual}"
        )
        raise ValueError(msg)
    with Path(path).open("rb") as stream:
        stream.seek(offset)
        data = stream.read(n_bytes + len(DATA_END))
    if data[n_bytes:] != DATA_END:
        msg = (
            f"{Path(path).name}: the file is the length its header gives, but its "
            f"last {len(DATA_END)} bytes are not the end marker 'data_end'"
        )
        raise ValueError(msg)
    return data[:n_bytes]


def _records_before_zeros(
    path: str | os.PathLike[str], offset: int, n_records: int, record_bytes: int
) -> bytes | None:
    """The whole records before a zero-filled end, or None if the file has none.

    A zero-filled end: the file is exactly as long as its header,
    ``n_records`` and its end marker give, and its bytes are zero from some
    point to its end, the marker's included; the bytes from there were lost
    and the file filled to its length. The record the zeros begin inside is
    left out with the lost ones, since its zero bytes cannot be told from
    lost ones.
    """
    n_bytes = n_records * record_bytes
    if Path(path).stat().st_size != offset + n_bytes + len(DATA_END):
        return None
    with Path(path).open("rb") as stream:
        stream.seek(offset)
        data = stream.read(n_bytes + len(DATA_END))
    if len(data) != n_bytes + len(DATA_END) or any(data[n_bytes:]):
        return None
    nonzero = np.flatnonzero(np.frombuffer(data, dtype=np.uint8))
    zero_from = int(nonzero[-1]) + 1 if nonzero.size else 0
    return data[: zero_from // record_bytes * record_bytes]


class AxonaSpikes(NamedTuple):
    """What a tetrode file stores for each detected spike.

    Attributes
    ----------
    times : ndarray, shape (n_spikes,)
        Seconds from the start of the trial: the timestamp / ``timebase``.
    waveforms : ndarray of int8, shape (n_spikes, 4, n_samples)
        Each channel's stored samples, in the file's own units; see
        :func:`microvolts_per_unit`.
    sample_rate : float
        The waveforms' sampling rate, Hz.
    header : dict of str to str
    n_lost : int
        Spikes the header counts that the file no longer holds: those from
        where a zero-filled end begins (0 for a whole file). The spikes kept
        are the first ``num_spikes - n_lost``.
    """

    times: NDArray[np.float64]
    waveforms: NDArray[np.int8]
    sample_rate: float
    header: dict[str, str]
    n_lost: int = 0


def read_tetrode(path: str | os.PathLike[str]) -> AxonaSpikes:
    """Read a tetrode file (``.1`` to ``.32``) recorded in unit mode.

    Each spike is four blocks, one per channel in order, of a 4-byte
    big-endian timestamp and ``samples_per_spike`` signed bytes (the dacqUSB
    document: "216 bytes per spike, structured as 54 bytes per channel").

    A file of the stated length whose bytes are zero from some point to its
    end, where ``data_end`` should be, lost those bytes: its spikes wholly
    before the first zero are kept, and ``n_lost`` counts the rest. The spike
    the zeros begin inside is among the lost, since its zero bytes cannot be
    told from lost ones.

    Parameters
    ----------
    path : str or path

    Returns
    -------
    AxonaSpikes

    Raises
    ------
    ValueError
        If the header does not describe that layout (4 channels, 4-byte
        timestamps, 1-byte samples, ``spike_format t,ch1,t,ch2,t,ch3,t,ch4``),
        the file is not exactly its header, ``num_spikes`` spikes and
        ``data_end`` long, its ``data_end`` is missing and its bytes are not
        zero from some point to its end, or the four channels of a spike
        carry different timestamps.
    """
    header, offset = read_header(path)
    layout = {
        "num_chans": _number(header, "num_chans", path) == CHANNELS,
        "bytes_per_timestamp": _number(header, "bytes_per_timestamp", path)
        == TIMESTAMP_BYTES,
        "bytes_per_sample": _number(header, "bytes_per_sample", path) == 1,
        "spike_format": header.get("spike_format") == _SPIKE_FORMAT,
    }
    if not all(layout.values()):
        wrong = [key for key, ok in layout.items() if not ok]
        msg = (
            f"{Path(path).name}: header fields {wrong} do not describe four "
            "channels of 4-byte timestamps and 1-byte samples"
        )
        raise ValueError(msg)
    n_spikes = int(_number(header, "num_spikes", path))
    n_samples = int(_number(header, "samples_per_spike", path))
    block = np.dtype([("t", ">i4"), ("samples", "i1", (n_samples,))])
    spike_bytes = CHANNELS * block.itemsize
    n_stated = n_spikes
    try:
        data = _data(path, offset, n_stated * spike_bytes)
    except ValueError:
        kept = _records_before_zeros(path, offset, n_stated, spike_bytes)
        if kept is None:
            raise
        data = kept
        n_spikes = len(kept) // spike_bytes
    records = np.frombuffer(data, dtype=block).reshape(n_spikes, CHANNELS)
    stamps = records["t"]
    if not np.array_equal(stamps, np.repeat(stamps[:, :1], CHANNELS, axis=1)):
        n_bad = int(np.sum(np.any(stamps != stamps[:, :1], axis=1)))
        msg = (
            f"{Path(path).name}: {n_bad} spikes carry different timestamps per channel"
        )
        raise ValueError(msg)
    timebase = _number(header, "timebase", path)
    return AxonaSpikes(
        times=stamps[:, 0].astype(np.float64) / timebase,
        waveforms=np.ascontiguousarray(records["samples"]),
        sample_rate=_number(header, "sample_rate", path),
        header=header,
        n_lost=n_stated - n_spikes,
    )


class PositionTrack(NamedTuple):
    """What a ``.pos`` file stores for each video frame.

    Attributes
    ----------
    times : ndarray, shape (n_frames,)
        Seconds from the start of the trial: frame ``k``, counted from 1, at
        ``k / sample_rate``, as the Barry lab's own reader times them
        (``postprocess_pos_data`` in ``barrylab/io/_position.py``, PythonSpkAnalysis
        at d51c15a: ``times = np.arange(1, n_pos + 1) / sample_rate``). The
        dacqUSB document says the frame counter "should be ignored" and that
        "the Xth sample in the file was taken at time X/50 seconds", which
        does not settle whether X counts from 0 or 1. ephysiopy (06a057a,
        ``AxonaTrial.load_pos_data``) divides the frame counter by the rate
        instead; the counter starts at 0 in every cached Ólafsdóttir ``.pos``
        file, so its times are one frame (20 ms at 50 Hz) earlier.
    words : ndarray of uint16, shape (n_frames, 8)
        The eight big-endian words after each frame counter. In two-spot mode
        (``pos_format t,x1,y1,x2,y2,numpix1,numpix2``): big spot x, y, little
        spot x, y, the pixels of each spot, the total tracked pixels, unused.
        :data:`UNTRACKED` (1023) in x and y marks a spot not found.
    frame_counter : ndarray of uint32, shape (n_frames,)
        The camera's frame counter, kept for checks only.
    sample_rate : float
        Frames per second, Hz.
    pixels_per_metre : float
        The header's ``pixels_per_metre``.
    header : dict of str to str
    """

    times: NDArray[np.float64]
    words: NDArray[np.uint16]
    frame_counter: NDArray[np.uint32]
    sample_rate: float
    pixels_per_metre: float
    header: dict[str, str]


def read_position(path: str | os.PathLike[str]) -> PositionTrack:
    """Read a ``.pos`` file: one 20-byte record per video frame.

    Parameters
    ----------
    path : str or path

    Returns
    -------
    PositionTrack

    Raises
    ------
    ValueError
        If the header does not describe 4-byte frame counters and 2-byte
        words, or the file is not exactly its header, ``num_pos_samples``
        records and ``data_end``.
    """
    header, offset = read_header(path)
    if (
        _number(header, "bytes_per_timestamp", path) != TIMESTAMP_BYTES
        or _number(header, "bytes_per_coord", path) != 2
    ):
        msg = f"{Path(path).name}: not 4-byte frame counters and 2-byte words"
        raise ValueError(msg)
    n_frames = int(_number(header, "num_pos_samples", path))
    record = np.dtype([("counter", ">u4"), ("words", ">u2", (POSITION_WORDS,))])
    records = np.frombuffer(
        _data(path, offset, n_frames * record.itemsize), dtype=record
    )
    rate = _number(header, "sample_rate", path)
    return PositionTrack(
        times=np.arange(1, n_frames + 1, dtype=np.float64) / rate,
        words=records["words"].astype(np.uint16),
        frame_counter=records["counter"].astype(np.uint32),
        sample_rate=rate,
        pixels_per_metre=_number(header, "pixels_per_metre", path),
        header=header,
    )


def read_continuous(
    path: str | os.PathLike[str],
) -> tuple[NDArray[np.int16], float, dict[str, str]]:
    """Read an ``.eeg`` or ``.egf`` file (``.eegN``, ``.egfN``): one channel of LFP.

    ``bytes_per_sample`` 1 is signed bytes (``.eeg``, 250 Hz), 2 is
    little-endian ``int16`` (``.egf``, 4.8 kHz); the dacqUSB document gives
    the rates and sizes, and the Barry lab's reader the byte order.

    Parameters
    ----------
    path : str or path

    Returns
    -------
    samples : ndarray of int16, shape (n_samples,)
        The stored values, in the file's own units; see
        :func:`microvolts_per_unit`.
    sample_rate : float
        Hz.
    header : dict of str to str

    Raises
    ------
    ValueError
        If ``bytes_per_sample`` is neither 1 nor 2, or the file is not
        exactly its header, the header's sample count and ``data_end``.
    """
    header, offset = read_header(path)
    width = int(_number(header, "bytes_per_sample", path))
    if width not in (1, 2):
        msg = f"{Path(path).name}: bytes_per_sample {width}, not 1 or 2"
        raise ValueError(msg)
    key = "num_EEG_samples" if "num_EEG_samples" in header else "num_EGF_samples"
    n_samples = int(_number(header, key, path))
    dtype = np.dtype("i1") if width == 1 else np.dtype("<i2")
    data = _data(path, offset, n_samples * width)
    samples = np.frombuffer(data, dtype=dtype).astype(np.int16)
    return samples, _number(header, "sample_rate", path), header


def read_cut(path: str | os.PathLike[str]) -> tuple[NDArray[np.int64], str]:
    """Read a Tint ``.cut`` file: the cluster of each spike of one tetrode file.

    After the cluster boundaries, a line ``Exact_cut_for: <trial> spikes: <n>``
    is followed by ``n`` cluster ids, one per spike in the tetrode file's
    order. Cluster 0 holds the spikes assigned to no cell.

    Parameters
    ----------
    path : str or path

    Returns
    -------
    clusters : ndarray of int, shape (n_spikes,)
    trial : str
        The trial (file stem) the cut was made for.

    Raises
    ------
    ValueError
        If the file has no ``Exact_cut_for:`` line, that line is not
        ``Exact_cut_for: <trial> spikes: <n>`` with an integer ``n``, an id is
        not an integer, or the file holds a different number of ids from the
        count it states.
    """
    name = Path(path).name
    tokens = Path(path).read_text(encoding="latin-1").split()
    if "Exact_cut_for:" not in tokens:
        msg = f"{name}: no 'Exact_cut_for:' line; not a Tint cut file"
        raise ValueError(msg)
    at = tokens.index("Exact_cut_for:")
    line = tokens[at + 1 : at + 4]
    if len(line) < 3 or line[1] != "spikes:":
        msg = (
            f"{name}: 'Exact_cut_for: {' '.join(line)}' is not "
            "'Exact_cut_for: <trial> spikes: <n>'"
        )
        raise ValueError(msg)
    trial, _, count = line
    try:
        n_stated = int(count)
        clusters = np.array(tokens[at + 4 :], dtype=np.int64)
    except ValueError as exc:
        msg = (
            f"{name}: after 'Exact_cut_for: {trial} spikes:' the count and the "
            f"cluster ids must be integers ({exc})"
        )
        raise ValueError(msg) from exc
    if clusters.size != n_stated:
        msg = f"{name}: states {n_stated} spikes but holds {clusters.size} cluster ids"
        raise ValueError(msg)
    return clusters, trial


def tetrode_channels(tetrode: int) -> tuple[int, int, int, int]:
    """The four recording channels of a tetrode, numbered from 0 as ``gain_ch_N``.

    Tetrode 1 is channels 0 to 3, tetrode 2 channels 4 to 7, and so on.

    Examples
    --------
    >>> tetrode_channels(10)
    (36, 37, 38, 39)
    """
    first = CHANNELS * (int(tetrode) - 1)
    return (first, first + 1, first + 2, first + 3)


class ChannelInput(NamedTuple):
    """The voltage a recording channel stored: which wire, and with what sign.

    Attributes
    ----------
    wire : int
        The channel, numbered from 0, whose voltage was recorded; it need not
        be the recording channel's own.
    minus : int or None
        The channel subtracted from it; None where a wire was recorded alone.
    sign : int
        What the stored values are multiplied by, 1 or -1, to give the voltage
        of ``wire`` (minus that of ``minus``).
    """

    wire: int
    minus: int | None
    sign: int


#: ``mode_ch_n`` by its number, for the channel's own wire A and the reference
#: input B: whether the wire recorded is B, whether the other is subtracted, and
#: the sign that gives a wire's voltage. B - A is A - B with the other sign.
_MODES = {
    0: (False, False, 1),  # A
    1: (True, False, 1),  # B
    2: (False, False, -1),  # -A
    3: (True, False, -1),  # -B
    4: (False, True, 1),  # A - B
    5: (False, True, -1),  # B - A
}
_GROUNDED = 6


def channel_input(settings: dict[str, str], channel: int) -> ChannelInput:
    """What one recording channel recorded, from the ``.set`` file.

    dacqUSB can record on a channel its own wire (A), a reference input (B),
    either of them negated, or their difference: ``mode_ch_<channel>`` 0 to 5
    is A, B, -A, -B, A - B and B - A, and 6 is grounded. B is
    ``b_in_ch_<channel>``: a channel, numbered from 0, where the file says
    ``modeanalog32 1`` ("free referencing"), and otherwise an entry of the
    trial's reference list, ``ref_<b_in>``, which holds the channel. Inferred
    from open readers; the module's docstring names them.

    Parameters
    ----------
    settings : dict of str to str
        The trial's ``.set`` file (:func:`read_set`).
    channel : int
        The recording channel, numbered from 0.

    Returns
    -------
    ChannelInput

    Raises
    ------
    ValueError
        If the ``.set`` file lacks the channel's mode or reference, the mode
        is not 0 to 6, or the channel is grounded, which records no wire.

    Examples
    --------
    Channel 32 records the wire of channel 36, negated:

    >>> settings = {"mode_ch_32": "3", "b_in_ch_32": "36", "modeanalog32": "1"}
    >>> channel_input(settings, 32)
    ChannelInput(wire=36, minus=None, sign=-1)
    """

    def number(key: str) -> int:
        try:
            return int(settings[key])
        except (KeyError, ValueError) as exc:
            msg = (
                f"the .set file gives no {key} (it is {settings.get(key)!r}), so "
                f"what recording channel {channel} (from 0) recorded is unknown"
            )
            raise ValueError(msg) from exc

    mode = number(f"mode_ch_{channel}")
    if mode == _GROUNDED:
        msg = f"mode_ch_{channel} is 6: the channel was grounded and records no wire"
        raise ValueError(msg)
    if mode not in _MODES:
        msg = f"mode_ch_{channel} is {mode}, not one of the known modes 0 to 6"
        raise ValueError(msg)
    from_reference, difference, sign = _MODES[mode]
    if not (from_reference or difference):
        return ChannelInput(channel, None, sign)
    reference = number(f"b_in_ch_{channel}")
    if settings.get("modeanalog32", "0") != "1":
        reference = number(f"ref_{reference}")
    if from_reference:
        return ChannelInput(reference, None, sign)
    return ChannelInput(channel, reference, sign)


def microvolts_per_unit(
    settings: dict[str, str], channel: int, bytes_per_sample: int
) -> float:
    """Microvolts per stored unit of one recording channel, from the ``.set`` file.

    ``1000 * ADC_fullscale_mv / (gain_ch_<channel> * 2 ** (8 * bytes_per_sample
    - 1))``: the stored value's full scale is the converter's full scale over
    the channel's amplifier gain. It has no sign: a channel can store a negated
    voltage (:func:`channel_input`).

    Parameters
    ----------
    settings : dict of str to str
        The trial's ``.set`` file (:func:`read_set`).
    channel : int
        The recording channel, numbered from 0 (:func:`tetrode_channels`; for
        EEG slot ``n``, the ``.set`` file's ``EEG_ch_n`` minus 1).
    bytes_per_sample : int
        1 for tetrode waveforms and ``.eeg``, 2 for ``.egf``.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If the ``.set`` file lacks ``ADC_fullscale_mv`` or the channel's gain,
        or the gain is not positive.

    Examples
    --------
    >>> settings = {"ADC_fullscale_mv": "1500", "gain_ch_36": "10000"}
    >>> round(microvolts_per_unit(settings, 36, 1), 4)
    1.1719
    """
    try:
        full_scale = float(settings["ADC_fullscale_mv"])
        gain = float(settings[f"gain_ch_{channel}"])
    except (KeyError, ValueError) as exc:
        msg = f"the .set file gives no ADC_fullscale_mv or gain_ch_{channel}"
        raise ValueError(msg) from exc
    if gain <= 0:
        msg = f"gain_ch_{channel} is {gain:g}; a gain must be positive"
        raise ValueError(msg)
    return 1000.0 * full_scale / (gain * 2.0 ** (8 * bytes_per_sample - 1))

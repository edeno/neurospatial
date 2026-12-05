"""File writers and comparisons the dataset tests share.

- ``dill`` pickles of ``nelpy`` objects, as Maboudi et al. 2018 deposit them
  (the stand-in classes come from the ``nelpy_and_dill`` fixture).
- Axona data files, from their documented layout.
- Whether intervals overlap.
"""

from __future__ import annotations

import io
import pickle
import sys
import types

import numpy as np

from neurospatial.datasets._axona import DATA_END


class DillAttribute:
    """What dill pickles NumPy's ``multiarray.<name>`` as: ``_get_attr(module, name)``."""

    def __init__(self, module, name):
        self.module, self.name = module, name

    def __call__(self, *args):  # pragma: no cover - a reduce callable, never called
        raise AssertionError


class DillModule:
    """What dill pickles a module as: ``_import_module(name)``."""

    def __init__(self, name):
        self.name = name


def install_nelpy_and_dill(monkeypatch, qualified_names):
    """Stand-in ``nelpy`` classes and ``dill`` helpers, importable by pickle while dumping.

    Returns
    -------
    classes : dict of str to type
        Each stand-in class by its name.
    dill : module
        The stand-in ``dill.dill``, with ``_import_module`` and ``_get_attr``.
    """
    classes = {}
    for qualified in sorted(qualified_names):
        module_name, name = qualified.rsplit(".", 1)
        parts = module_name.split(".")
        for depth in range(1, len(parts) + 1):
            prefix = ".".join(parts[:depth])
            if prefix not in sys.modules:
                monkeypatch.setitem(sys.modules, prefix, types.ModuleType(prefix))
        cls = type(name, (), {"__module__": module_name, "__qualname__": name})
        setattr(sys.modules[module_name], name, cls)
        classes[name] = cls
    dill = types.ModuleType("dill.dill")

    def _import_module(name):  # pragma: no cover - only pickled, never called
        raise AssertionError

    def _get_attr(module, name):  # pragma: no cover - only pickled, never called
        raise AssertionError

    for function in (_import_module, _get_attr):
        function.__module__ = "dill.dill"
        function.__qualname__ = function.__name__
        setattr(dill, function.__name__, function)
    monkeypatch.setitem(sys.modules, "dill", types.ModuleType("dill"))
    monkeypatch.setitem(sys.modules, "dill.dill", dill)
    return classes, dill


def dumps_as_dill(obj, dill):
    """Pickle ``obj`` as dill does: NumPy's reconstructors through ``_get_attr``."""
    multiarray = DillModule("numpy.core.multiarray")

    class DillLike(pickle.Pickler):
        def reducer_override(self, value):
            if isinstance(value, DillModule):
                return dill._import_module, (value.name,)
            if isinstance(value, DillAttribute):
                return dill._get_attr, (value.module, value.name)
            if isinstance(value, np.ndarray):
                _, args, state = value.__reduce__()
                return DillAttribute(multiarray, "_reconstruct"), args, state
            if isinstance(value, np.generic):
                _, args = value.__reduce__()
                return DillAttribute(multiarray, "scalar"), args
            return NotImplemented

    stream = io.BytesIO()
    DillLike(stream, protocol=3).dump(obj)
    return stream.getvalue()


def nelpy_object(cls, **state):
    """An instance of stand-in class ``cls`` with ``state`` as its attributes."""
    obj = cls.__new__(cls)
    obj.__dict__.update(state)
    return obj


def axona_file(*lines: str, data: bytes = b"", end: bytes = DATA_END) -> bytes:
    """An Axona data file: CRLF header lines, data_start, the data, data_end."""
    head = "".join(f"{line}\r\n" for line in lines).encode("latin-1")
    return head + b"data_start" + data + end


def axona_spike(samples: np.ndarray, stamps: tuple[int, ...]) -> bytes:
    """One tetrode spike: per channel a big-endian timestamp then its signed bytes."""
    return b"".join(
        int(s).to_bytes(4, "big", signed=True) + samples[k].astype("i1").tobytes()
        for k, s in enumerate(stamps)
    )


def meets(rows, others, *, closed=False) -> np.ndarray:
    """Which (n, 2) ``rows`` overlap any of (m, 2) ``others``; ``closed`` counts a touch.

    Open: a row and another share time, ``other_start < stop`` and
    ``other_stop > start``. Closed: they share time or touch. Rows of
    positive length (open) or any length (closed).
    """
    before, after = ("right", "left") if closed else ("left", "right")
    started = np.searchsorted(np.sort(others[:, 0]), rows[:, 1], side=before)
    ended = np.searchsorted(np.sort(others[:, 1]), rows[:, 0], side=after)
    return started > ended

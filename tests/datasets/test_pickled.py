"""Stand-ins for the functions, types and containers a dill pickle names."""

from __future__ import annotations

import gzip
import io
import pickle

import numpy as np
import pytest

from neurospatial.datasets._pickled import (
    DillUnpickler,
    InertObject,
    InertStandIn,
    SpikeUnpickler,
    pickle_imports,
    read_dill_pickle,
)

# A dill-style pickle, written opcode by opcode: {"f": a function built by
# _create_function from a code object _load_type("CodeType") makes, with its
# module's namespace; "d": a deque of 1 and 2}.
_STREAM = (
    b"\x80\x02}("
    b"Vf\n"
    b"cdill.dill\n_create_function\n("
    b"cdill.dill\n_load_type\n(VCodeType\ntR(K\x01K\x02tR"
    b"chmmlearn.base\n__dict__\n"
    b"tR"
    b"Vd\n"
    b"ccollections\ndeque\n)R(K\x01K\x02e"
    b"u."
)
_STAND_INS = {
    "dill.dill._create_function",
    "dill.dill._load_type",
    "hmmlearn.base.__dict__",
    "collections.deque",
}


def test_the_stream_names_what_dill_names():
    assert pickle_imports(_STREAM) == _STAND_INS


def test_stand_ins_hold_the_parts_and_run_nothing():
    found = DillUnpickler(io.BytesIO(_STREAM), (), _STAND_INS).load()
    function, deque = found["f"], found["d"]
    assert isinstance(function, InertStandIn)
    assert function.qualified_name == "dill.dill._create_function"
    code, namespace = function.args
    assert isinstance(code, InertStandIn)
    assert code.args == (1, 2)
    assert namespace.qualified_name == "hmmlearn.base.__dict__"
    assert deque.items == [1, 2]


def test_without_stand_ins_the_function_is_refused(tmp_path):
    with pytest.raises(pickle.UnpicklingError, match="_create_function"):
        DillUnpickler(io.BytesIO(_STREAM), ()).load()
    path = tmp_path / "file.nel"
    path.write_bytes(gzip.compress(_STREAM))
    with pytest.raises(pickle.UnpicklingError, match=r"refusing file\.nel"):
        read_dill_pickle(path, ())
    assert read_dill_pickle(path, (), _STAND_INS)["d"].items == [1, 2]


def test_a_stand_in_is_not_a_class_of_the_file():
    """Listing a name as a stand-in does not let another name through."""
    stream = _STREAM.replace(b"collections\ndeque", b"os\nsystem")
    with pytest.raises(pickle.UnpicklingError, match=r"os\.system"):
        DillUnpickler(io.BytesIO(stream), (), _STAND_INS).load()


def test_an_inert_class_the_pickle_calls_keeps_its_arguments():
    """REDUCE calls the class itself: its arguments are kept and nothing else runs."""
    stream = b"\x80\x02cnelpy.x\nThing\nK\x01K\x02\x86R."
    found = DillUnpickler(io.BytesIO(stream), {"nelpy.x.Thing"}).load()
    assert isinstance(found, InertObject)
    assert found.qualified_name == "nelpy.x.Thing"
    assert found.args == (1, 2)
    assert found.state is None


def _array_pickle():
    holder = np.empty((), dtype=object)
    holder[()] = {0: np.array([0.5, 1.5])}
    return pickle.dumps(holder, protocol=3)


# Each stream applies BUILD to an allow-listed function. Run on a plain
# function, it would change that function for the rest of the process.
_BUILD_ON_ALLOWED = {
    # dtype.__defaults__ = (True, True): every later dtype would be refused
    "dtype defaults": (
        SpikeUnpickler,
        b"\x80\x02cnumpy\ndtype\nN}V__defaults__\n\x88\x88\x86s\x86b.",
    ),
    # {"x": 1} written into _reconstruct's __dict__
    "reconstruct dict": (
        SpikeUnpickler,
        b"\x80\x02cnumpy._core.multiarray\n_reconstruct\n}Vx\nK\x01sb.",
    ),
    # dill's _get_attr hands out _reconstruct; set its __kwdefaults__
    "dill reconstruct kwdefaults": (
        lambda stream: DillUnpickler(stream, ()),
        b"\x80\x02cdill.dill\n_get_attr\ncdill.dill\n_import_module\n"
        b"Vnumpy.core.multiarray\n\x85RV_reconstruct\n\x86R"
        b"N}V__kwdefaults__\n}Vx\nK\x01ss\x86b.",
    ),
    "dill dtype defaults": (
        lambda stream: DillUnpickler(stream, ()),
        b"\x80\x02cnumpy\ndtype\nN}V__defaults__\n\x88\x88\x86s\x86b.",
    ),
}


@pytest.mark.parametrize("name", sorted(_BUILD_ON_ALLOWED))
def test_a_pickle_cannot_change_an_allowed_function(name):
    """BUILD on an allow-listed function is refused, and later reads still work."""
    unpickler, stream = _BUILD_ON_ALLOWED[name]
    with pytest.raises(pickle.UnpicklingError, match="refusing to set"):
        unpickler(io.BytesIO(stream)).load()
    out = SpikeUnpickler(io.BytesIO(_array_pickle())).load()
    np.testing.assert_array_equal(out[()][0], [0.5, 1.5])


def test_a_dill_pickle_with_an_unlisted_dtype_is_refused():
    """``dtype("c16", False, True)``, as NumPy pickles a complex array's dtype."""
    stream = b"\x80\x02cnumpy\ndtype\nVc16\n\x89\x88\x87R."
    with pytest.raises(pickle.UnpicklingError, match=r"refusing dtype 'c16'"):
        DillUnpickler(io.BytesIO(stream), ()).load()
    listed = b"\x80\x02cnumpy\ndtype\nVf8\n\x89\x88\x87R."
    assert DillUnpickler(io.BytesIO(listed), ()).load() == np.dtype("f8")

"""Reading a MATLAB file leaves the reader's pandas settings alone."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
import scipy.io as sio

# pandas 3.1 deprecates the option and warns whenever it is read or set.
DEPRECATED = "The 'future.infer_string' option is deprecated"

PROBE = """
import sys
import warnings

import pandas as pd

DEPRECATED = {deprecated!r}


def option():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=DEPRECATED)
        return pd.options.future.infer_string


with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=DEPRECATED)
    pd.options.future.infer_string = {setting}
from neurospatial.datasets._load import _require
from neurospatial.datasets._matio import load_mat

warnings.filterwarnings("error", message=DEPRECATED)
{first_import}
assert option() is {setting}
assert load_mat(sys.argv[1])["x"].ravel().tolist() == [1.0, 2.0]
assert option() is {setting}
"""


@pytest.mark.skipif(
    importlib.util.find_spec("matio") is None, reason="needs the datasets extra"
)
@pytest.mark.parametrize("setting", [False, True])
@pytest.mark.parametrize(
    "first_import",
    ["pass", '_require("matio", "a dataset")'],
    ids=["read-first", "load-checks-the-extra-first"],
)
def test_first_import_keeps_pandas_string_inference(tmp_path, setting, first_import):
    """``import matio`` turns the option on; each setting survives it.

    ``load`` imports matio to check the extra before any file is read, and a
    direct ``load_session`` meets it at the first read. A subprocess, since the
    import acts once and only on a fresh interpreter. The option's pandas 3.1
    deprecation warning is an error there, so the guard must not raise it.
    """
    path = tmp_path / "small.mat"
    sio.savemat(path, {"x": np.array([1.0, 2.0])})
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            PROBE.format(
                setting=setting, first_import=first_import, deprecated=DEPRECATED
            ),
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@contextmanager
def _option_warning_silenced():
    """Read or set the option without its pandas 3.1 deprecation warning."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=DEPRECATED)
        yield


@pytest.mark.parametrize("setting", [False, True])
def test_a_reader_setting_the_option_keeps_the_callers_setting(
    tmp_path, monkeypatch, setting
):
    """A reader that turns string inference on leaves the caller's setting.

    With warnings as errors, on every pandas version: pandas 3.0 and 3.1
    both still let the option be turned off, and 3.1 warns that it is
    deprecated whenever it is read or set, which the guard silences.
    """
    from neurospatial.datasets import _load

    (tmp_path / "sets_infer_string.py").write_text(
        "import pandas as pd\npd.options.future.infer_string = True\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "sets_infer_string", raising=False)
    with _option_warning_silenced():
        before = pd.options.future.infer_string
        pd.options.future.infer_string = setting
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _load._require("sets_infer_string", "a dataset")
        assert "sets_infer_string" in sys.modules
        with _option_warning_silenced():
            assert pd.options.future.infer_string is setting
    finally:
        with _option_warning_silenced():
            pd.options.future.infer_string = before
        sys.modules.pop("sets_infer_string", None)

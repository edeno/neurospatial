"""Reading a MATLAB file leaves the reader's pandas settings alone."""

from __future__ import annotations

import importlib.util
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import scipy.io as sio

# pandas 3 always infers str and deprecates the option it used to turn on.
PANDAS_3 = int(pd.__version__.split(".")[0]) >= 3

PROBE = """
import sys

import pandas as pd

pd.options.future.infer_string = {setting}
from neurospatial.datasets._load import _require
from neurospatial.datasets._matio import load_mat

{first_import}
assert pd.options.future.infer_string is {setting}
assert load_mat(sys.argv[1])["x"].ravel().tolist() == [1.0, 2.0]
assert pd.options.future.infer_string is {setting}
"""


@pytest.mark.skipif(
    importlib.util.find_spec("matio") is None, reason="needs the datasets extra"
)
@pytest.mark.skipif(PANDAS_3, reason="pandas 3 cannot turn string inference off")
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
    import acts once and only on a fresh interpreter.
    """
    path = tmp_path / "small.mat"
    sio.savemat(path, {"x": np.array([1.0, 2.0])})
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            PROBE.format(setting=setting, first_import=first_import),
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(
    not PANDAS_3,
    reason="the option is deprecated only from pandas 3",
)
def test_a_reader_setting_the_deprecated_option_imports_under_pandas_3(
    tmp_path, monkeypatch
):
    """From pandas 3 mat-io's setting changes nothing, so its warning is silenced."""
    import warnings

    from neurospatial.datasets import _load

    (tmp_path / "sets_infer_string.py").write_text(
        "import pandas as pd\npd.options.future.infer_string = True\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "sets_infer_string", raising=False)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _load._require("sets_infer_string", "a dataset")
    sys.modules.pop("sets_infer_string", None)

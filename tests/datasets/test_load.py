"""load() and fetch_all() on a synthetic dataset: registry, fetch, loader, checks."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import sys
import types
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pytest

from neurospatial import InputError
from neurospatial.datasets import (
    DatasetCheckError,
    DownloadWarning,
    _catalog,
    _load,
    fetch_all,
    load,
)
from neurospatial.datasets._catalog import _read
from neurospatial.datasets._checks import run_checks
from neurospatial.datasets._load import fetch_session
from neurospatial.datasets._summary import summary_text

DATASET = "synthetic_2026"
#: Sessions of the synthetic dataset: the second has spikes off the clock.
SESSIONS = ("s1", "clock_off")


def _registry(files: dict[str, Path]) -> dict:
    return {
        "dataset": DATASET,
        "paper": "Synthetic et al. (2026)",
        "paper_citation": "Synthetic A (2026) A simulated session.",
        "species": "simulated rat",
        "brain_regions": ["CA1"],
        "apparatus": "1 m square box",
        "license": "CC0-1.0",
        "archive": {"name": "Synthetic 0", "citation": "Synthetic 0 archive."},
        "stated": {
            "sampling_rate": {
                "value": 100.0,
                "basis": "stated",
                "source": "the simulation",
            },
            "position_span": {
                "value": [80.0, 120.0],
                "basis": "stated",
                "source": "the simulated 1 m box",
            },
        },
        "sessions": [
            {
                "session": session,
                "archive": "Synthetic 0",
                "url": path.as_uri(),
                "file_name": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": path.stat().st_size,
                "verified": session == "s1",
                "default": session == "s1",
                "n_units": 6,
                "verification": "checked against the simulation" * (session == "s1"),
            }
            for session, path in files.items()
        ],
    }


def _downloading():
    """Expect a download's DownloadWarning (pytest turns warnings into errors)."""
    return pytest.warns(DownloadWarning, match="^Downloading ")


@pytest.fixture
def synthetic(monkeypatch, tmp_path, square_recording):
    """A registered synthetic dataset whose files are local and whose loader is fake.

    The loader returns the conftest square session with the entry's identity;
    for ``clock_off`` its spikes are shifted 1000 s past the tracking.
    """
    archive = tmp_path / "archive"
    archive.mkdir()
    files = {}
    for session in SESSIONS:
        files[session] = archive / f"{session}.bin"
        files[session].write_bytes(session.encode() * 100)
    registry = tmp_path / "registry"
    registry.mkdir()
    written = _registry(files)
    (registry / f"{DATASET}.json").write_text(json.dumps(written))
    monkeypatch.setattr(_catalog, "REGISTRY", registry)

    calls = []

    def load_session(entry, path_or_stream):
        calls.append((entry.session, Path(path_or_stream)))
        shift = 1000.0 if entry.session == "clock_off" else 0.0
        return dataclasses.replace(
            square_recording,
            **entry.identity(path_or_stream),
            spike_times=tuple(t + shift for t in square_recording.spike_times),
            watch_outs=("the dataset's own pitfall",),
        )

    module = types.ModuleType(f"neurospatial.datasets.{DATASET}")
    module.REQUIRES = ()
    module.WATCH_OUTS = {"s1": ("the dataset's own pitfall",)}
    module.load_session = load_session
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return types.SimpleNamespace(
        cache=tmp_path / "cache",
        calls=calls,
        files=files,
        archive=archive,
        registry=written,
        registry_path=registry / f"{DATASET}.json",
    )


def _add_session(synthetic, row: dict) -> None:
    """Add a session row to the synthetic registry."""
    synthetic.registry["sessions"].append(row)
    synthetic.registry_path.write_text(json.dumps(synthetic.registry))


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_load_gives_the_default_session_checked(synthetic, square_stated):
    with _downloading():
        rec = load(DATASET, cache=synthetic.cache)
    assert rec.session == "s1"
    assert rec.verified
    cached = synthetic.cache / DATASET / "s1.bin"
    assert synthetic.calls == [("s1", cached)]
    assert cached.read_bytes() == synthetic.files["s1"].read_bytes()
    assert rec.provenance.url == synthetic.files["s1"].as_uri()
    fetched = datetime.fromisoformat(rec.provenance.fetched_at)
    mtime = datetime.fromtimestamp(cached.stat().st_mtime, timezone.utc)
    assert abs((fetched - mtime).total_seconds()) < 1
    # load() is the loader's recording checked once with the registry's facts.
    unchecked = dataclasses.replace(rec, watch_outs=("the dataset's own pitfall",))
    assert rec.watch_outs == run_checks(unchecked, stated=square_stated).watch_outs


def test_accepted_failure_travels(synthetic):
    with pytest.raises(DatasetCheckError) as caught, _downloading():
        load(DATASET, "clock_off", cache=synthetic.cache)
    assert caught.value.checks == ("clock",)
    assert "accept_failed_checks=('clock',)" in str(caught.value)

    rec = load(
        DATASET, "clock_off", cache=synthetic.cache, accept_failed_checks=("clock",)
    )
    assert rec.failed_checks == ("clock",)
    assert rec.watch_outs[0].startswith("failed the clock check, loaded with")
    assert rec.watch_outs[1] == "the dataset's own pitfall"
    watch_out = summary_text(rec).split("\nWatch out", 1)[1].splitlines()
    assert watch_out[1].startswith("  ! failed the clock check")
    # Accepting a check that does not fail changes nothing.
    with _downloading():
        plain = load(DATASET, "s1", cache=synthetic.cache)
    accepted = load(
        DATASET, "s1", cache=synthetic.cache, accept_failed_checks=("clock", "units")
    )
    assert accepted.failed_checks == plain.failed_checks == ()
    assert accepted.watch_outs == plain.watch_outs


def test_unknown_names_are_refused_before_any_download(synthetic, no_download):
    with pytest.raises(InputError, match=r"(?s)No dataset 'nope'.*synthetic_2026"):
        load("nope")
    with pytest.raises(InputError, match=r"(?s)no session 'sX'.*s1, clock_off"):
        load(DATASET, "sX")
    with pytest.raises(InputError, match="accept_failed_checks"):
        load(DATASET, accept_failed_checks=("speed",))


def test_stream_needs_a_dandi_asset(synthetic):
    with pytest.raises(InputError, match="cannot be streamed"):
        load(DATASET, stream=True)


def test_missing_extra_names_the_install(
    synthetic, monkeypatch, without_pynwb, no_download
):
    """Without the datasets extra, load says how to install it, before downloading."""
    monkeypatch.setattr(
        sys.modules[f"neurospatial.datasets.{DATASET}"], "REQUIRES", ("pynwb",)
    )
    with pytest.raises(ImportError, match=r"pip install 'neurospatial\[datasets\]'"):
        load(DATASET, cache=synthetic.cache)


@pytest.mark.parametrize(
    "dataset", ["grosmark_2016", "peyrache_2015", "sargolini_2006", "valero_2022"]
)
def test_nwb_dataset_without_the_extra_names_the_install(
    dataset, tmp_path, without_pynwb, no_download
):
    """Each NWB dataset, loaded without pynwb, says how to install it, first."""
    with pytest.raises(ImportError, match=r"pip install 'neurospatial\[datasets\]'"):
        load(dataset, cache=tmp_path)


def test_load_warns_of_a_download_with_its_size_and_url(synthetic):
    """A download is a DownloadWarning at the user's load(); a cached load is not."""
    with pytest.warns(DownloadWarning) as caught:
        load(DATASET, "s1", cache=synthetic.cache)
    (warning,) = caught
    url = synthetic.files["s1"].as_uri()
    assert str(warning.message) == (
        f"Downloading {DATASET} session s1: 200 B from {url} into "
        f"{synthetic.cache / DATASET}"
    )
    assert warning.filename == __file__  # stacklevel: the caller's line
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load(DATASET, "s1", cache=synthetic.cache)


def test_download_warning_reaches_stderr_without_logging_setup(synthetic, tmp_path):
    """A plain script, logging unconfigured, prints the notice on stderr."""
    import subprocess

    script = tmp_path / "script.py"
    script.write_text(
        "import json, sys, types\n"
        "from pathlib import Path\n"
        "from neurospatial.datasets import _catalog, _load\n"
        f"_catalog.REGISTRY = Path({str(synthetic.registry_path.parent)!r})\n"
        "entry = _catalog.sessions('synthetic_2026')[0]\n"
        f"_load.fetch_session(entry, cache=Path({str(tmp_path / 'fresh')!r}))\n"
    )
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=True
    )
    assert "DownloadWarning: Downloading synthetic_2026 session s1: 200 B" in (
        result.stderr
    )


def test_fetch_all_downloads_every_session(synthetic, caplog):
    with pytest.warns(DownloadWarning) as caught:
        paths = fetch_all(DATASET, cache=synthetic.cache)
    assert [path.name for path in paths] == ["s1.bin", "clock_off.bin"]
    assert all(
        path.read_bytes() == synthetic.files[path.stem].read_bytes() for path in paths
    )
    total, *each = (str(w.message) for w in caught)
    assert "2 sessions, 1.1 kB in all; 2 to download (1.1 kB)" in total
    assert [text.split(":")[0] for text in each] == [
        f"Downloading {DATASET} session s1",
        f"Downloading {DATASET} session clock_off",
    ]
    with caplog.at_level(logging.INFO, logger="neurospatial.datasets"):
        assert fetch_all(DATASET, cache=synthetic.cache) == paths
    assert "0 to download (0 B)" in caplog.text


def test_fetch_all_refuses_without_room(synthetic, monkeypatch):
    usage = types.SimpleNamespace(total=10_000, used=9_000, free=1_000)
    monkeypatch.setattr(_load.shutil, "disk_usage", lambda path: usage)
    with (
        pytest.raises(
            OSError, match=r"Storing .* needs 1.1 kB for 2 sessions.*1 kB free"
        ),
        pytest.warns(DownloadWarning, match="2 to download"),
    ):
        fetch_all(DATASET, cache=synthetic.cache)
    assert not (synthetic.cache / DATASET).exists()


def test_fetch_all_needs_room_only_for_the_members_it_keeps(synthetic, monkeypatch):
    """Two 40 B members of a 1 MB CRCNS archive need 80 B of disk, not 1 MB."""
    from neurospatial.datasets._fetch import crcns_url

    registry = synthetic.registry
    first = registry["sessions"][0]
    registry["sessions"] = [
        {
            **first,
            "url": crcns_url("hc-3/top/s.tar.gz"),
            "size_bytes": 1_000_000,
            "members": [
                {"path": f"top/s/{name}", "sha256": "0" * 64, "size_bytes": 40}
                for name in ("s.clu.1", "s.res.1")
            ],
        }
    ]
    synthetic.registry_path.write_text(json.dumps(registry))
    fetched = []
    monkeypatch.setattr(
        _load, "fetch_session", lambda entry, *, cache: fetched.append(entry.session)
    )
    announced = r"1 to download \(1 MB\)"

    def with_free(free):
        usage = types.SimpleNamespace(total=10_000, used=0, free=free)
        monkeypatch.setattr(_load.shutil, "disk_usage", lambda path: usage)

    with_free(79)
    with (
        pytest.raises(OSError, match=r"needs 80 B.*79 B free"),
        pytest.warns(DownloadWarning, match=announced),
    ):
        fetch_all(DATASET, cache=synthetic.cache)
    assert fetched == []
    with_free(80)
    with pytest.warns(DownloadWarning, match=announced):
        fetch_all(DATASET, cache=synthetic.cache)
    assert fetched == [first["session"]]


def test_fetch_all_refuses_a_stream_only_session_before_downloading(synthetic):
    """A session too large to download refuses fetch_all, which downloads nothing."""
    synthetic.registry["archive"]["stream_only"] = "each file is 40 GB"
    synthetic.registry_path.write_text(json.dumps(synthetic.registry))
    with pytest.raises(
        InputError,
        match=r"cannot download 2 of its sessions \(s1, clock_off\): each file is 40 GB",
    ):
        fetch_all(DATASET, cache=synthetic.cache)
    assert not (synthetic.cache / DATASET).exists()


@pytest.fixture
def zipped(synthetic):
    """A session read from two of the three members of a local zip."""
    import zipfile

    members = {
        "Session/behavior.mat": b"behavior" * 200,
        "Session/units.mat": b"units" * 300,
        "Session/video.avi": b"video" * 5000,
    }
    path = synthetic.archive / "Session.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    used = ("Session/behavior.mat", "Session/units.mat")
    _add_session(
        synthetic,
        {
            "session": "zipped",
            "archive": "Synthetic 1",
            "url": path.as_uri(),
            "file_name": path.name,
            "sha256": _digest(path.read_bytes()),
            "size_bytes": path.stat().st_size,
            "verified": False,
            "default": False,
            "members": [
                {
                    "path": name,
                    "sha256": _digest(members[name]),
                    "size_bytes": len(members[name]),
                }
                for name in used
            ],
        },
    )
    return types.SimpleNamespace(path=path, members=members, used=used)


def test_session_of_several_files_fetches_each_into_its_folder(synthetic, tmp_path):
    """Members with a URL of their own are whole files, each verified."""
    contents = {"trial001.npz": b"first", "return001.npz": b"second"}
    for name, data in contents.items():
        (tmp_path / name).write_bytes(data)
    registry = _registry({})
    registry["sessions"] = [
        {
            "session": "day1",
            "archive": "Synthetic 0",
            "url": "https://example.org/dataset",
            "file_name": "day1",
            "sha256": "0" * 64,
            "size_bytes": sum(map(len, contents.values())),
            "verified": False,
            "default": True,
            "members": [
                {
                    "path": name,
                    "sha256": _digest(data),
                    "size_bytes": len(data),
                    "url": (tmp_path / name).as_uri(),
                }
                for name, data in contents.items()
            ],
        }
    ]
    entry = _read(registry, f"{DATASET}.json")[0]
    assert entry.download_bytes == 11
    with _downloading():
        folder = fetch_session(entry, cache=tmp_path / "cache")
    assert folder == tmp_path / "cache" / DATASET / "day1"
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == contents


def test_zip_member_session_fetches_only_its_members(synthetic, zipped):
    from neurospatial.datasets import catalog

    with _downloading():
        rec = load(DATASET, "zipped", cache=synthetic.cache)
    folder = synthetic.cache / DATASET / "zipped"
    assert synthetic.calls == [("zipped", folder)]
    assert sorted(path.name for path in folder.iterdir()) == [
        "behavior.mat",
        "units.mat",
    ]
    for name in zipped.used:
        assert (folder / Path(name).name).read_bytes() == zipped.members[name]
    # Provenance names the zip; the catalog gives what a load downloads.
    assert rec.provenance.url == zipped.path.as_uri()
    assert rec.provenance.sha256 == _digest(zipped.path.read_bytes())
    assert rec.provenance.size_bytes == zipped.path.stat().st_size
    row = catalog().set_index("session").loc["zipped"]
    assert row["size_bytes"] == sum(len(zipped.members[n]) for n in zipped.used)


def test_zip_member_with_another_checksum_is_refused(synthetic, zipped):
    synthetic.registry["sessions"][-1]["members"][0]["sha256"] = "0" * 64
    synthetic.registry_path.write_text(json.dumps(synthetic.registry))
    with pytest.raises(ValueError, match="SHA-256"), _downloading():
        load(DATASET, "zipped", cache=synthetic.cache)
    assert synthetic.calls == []


def test_fetch_all_counts_zip_members(synthetic, zipped, caplog):
    used = sum(len(zipped.members[name]) for name in zipped.used)
    files = sum(path.stat().st_size for path in synthetic.files.values())
    with pytest.warns(DownloadWarning) as caught:
        paths = fetch_all(DATASET, cache=synthetic.cache)
    assert paths[-1] == synthetic.cache / DATASET / "zipped"
    assert f"3 sessions, {_load._size(files + used)} in all" in str(caught[0].message)
    with caplog.at_level(logging.INFO, logger="neurospatial.datasets"):
        fetch_all(DATASET, cache=synthetic.cache)
    assert "0 to download (0 B)" in caplog.text


def test_session_from_another_archive_keeps_its_license(synthetic):
    """A row from a second archive gives its own license, citation and archive."""
    from neurospatial.datasets import catalog

    path = synthetic.files["s1"]
    _add_session(
        synthetic,
        {
            "session": "tutorial",
            "archive": "OSF abcde",
            "url": path.as_uri(),
            "file_name": "tutorial.bin",
            "sha256": _digest(path.read_bytes()),
            "size_bytes": path.stat().st_size,
            "verified": False,
            "default": False,
            "license": "not stated",
            "data_citation": "Someone. Tutorial files. OSF.",
        },
    )
    with _downloading():
        rec = load(DATASET, "tutorial", cache=synthetic.cache)
    assert rec.license == "not stated"
    assert rec.citation == (
        "Synthetic A (2026) A simulated session. Data: Someone. Tutorial files. OSF."
    )
    assert rec.provenance.archive == "OSF abcde"
    table = catalog().set_index("session")
    assert table.loc["tutorial", "license"] == "not stated"
    assert table.loc["s1", "license"] == "CC0-1.0"
    assert table.loc["s1", "citation"].endswith("Data: Synthetic 0 archive.")


def test_module_absent_below_its_python_says_so(
    synthetic, monkeypatch, block_import, no_download
):
    """mat-io installs only on Python 3.11+: on 3.10 the error says that."""
    module = sys.modules[f"neurospatial.datasets.{DATASET}"]
    monkeypatch.setattr(module, "REQUIRES", ("matio",))
    block_import("matio")
    monkeypatch.setattr(_load, "_python_version", lambda: (3, 10))
    with pytest.raises(
        ImportError, match=r"only on Python 3\.11 or later.*Python 3\.10"
    ):
        load(DATASET, cache=synthetic.cache)
    # On 3.11 and later the usual install hint is given.
    monkeypatch.setattr(_load, "_python_version", lambda: (3, 11))
    with pytest.raises(ImportError, match=r"pip install 'neurospatial\[datasets\]'"):
        load(DATASET, cache=synthetic.cache)


def test_importing_a_reader_keeps_the_pandas_settings(tmp_path, monkeypatch):
    """mat-io turns on pandas' string dtype on import; the session keeps its own."""
    import pandas as pd

    (tmp_path / "flips_a_pandas_option.py").write_text(
        "import pandas as pd\n"
        "pd.options.future.infer_string = not pd.options.future.infer_string\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "flips_a_pandas_option", raising=False)
    before = pd.get_option("future.infer_string")

    _load._require("flips_a_pandas_option", "a dataset")

    assert pd.get_option("future.infer_string") == before
    sys.modules.pop("flips_a_pandas_option", None)


def test_download_warning_counts_a_crcns_archive_only_for_a_missing_member(tmp_path):
    """A .tar.gz is streamed from its start: one missing member costs the archive."""
    from neurospatial.datasets._fetch import crcns_url

    registry = json.loads(
        (Path(_load.__file__).parent / "registry" / "forli_2025.json").read_text(
            encoding="utf-8"
        )
    )
    row = registry["sessions"][0]
    row.pop("asset_id", None)
    row.update(url=crcns_url("hc-3/top/s.tar.gz"), size_bytes=1000)
    row["members"] = [
        {"path": "top/s/s.res.1", "sha256": "a" * 64, "size_bytes": 10},
        {
            "path": "t.zip",
            "sha256": "b" * 64,
            "size_bytes": 7,
            "url": "https://x/t.zip",
        },
    ]
    entry = _read(registry, "forli_2025.json")[0]
    folder = tmp_path / entry.info.dataset / entry.session
    assert _load._missing_bytes(tmp_path, entry) == 1007
    folder.mkdir(parents=True)
    (folder / "s.res.1").write_bytes(b"0" * 10)
    assert _load._missing_bytes(tmp_path, entry) == 7
    (folder / "t.zip").write_bytes(b"0" * 7)
    assert _load._missing_bytes(tmp_path, entry) == 0

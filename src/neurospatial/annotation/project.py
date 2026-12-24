"""Portable annotation drafts with an embedded reference frame.

Projects preserve editable pixel coordinates, including unfinished geometry.
Geometry validity is checked when exporting an annotation, rather than when
saving work in progress.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from typing import Any, cast, get_args
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from neurospatial._results import read_only_copy
from neurospatial._validation import (
    check_writable,
    validate_choice,
    validate_finite_scalar,
    validate_instance,
    validate_integer_at_least,
    validate_mapping,
)
from neurospatial.annotation._types import (
    AnnotationMode,
    MultipleBoundaryStrategy,
    RegionType,
    WallFit,
)
from neurospatial.ops.transforms import VideoCalibration
from neurospatial.regions import Region
from neurospatial.regions.core import (
    _freeze_metadata,
    _require_json_metadata,
    _thaw_metadata,
)

__all__ = ["AnnotationProject", "AnnotationShape"]

_SHAPE_TYPES = frozenset({"polygon", "path", "line", "rectangle", "ellipse"})
_VERSION = 2
_FORMAT = "neurospatial.annotation"


@dataclass(frozen=True, eq=False)
class AnnotationShape:
    """One editable shape in pixel ``(x, y)`` coordinates.

    Parameters
    ----------
    vertices : array-like, shape (n_vertices, 2)
        Finite pixel coordinates, owned as a read-only copy. Unfinished and
        self-intersecting shapes are allowed in a draft.
    shape_type : {"polygon", "path", "line", "rectangle", "ellipse"}
        Drawing primitive, retained on resume.
    name : str
        Editable label; empty labels are allowed in drafts.
    role : {"environment", "hole", "region", "wall", "landmark"}
        Scientific meaning of the shape.
    identifier : str
        Stable nonempty ring identity; generated when omitted.
    parent_id : str
        Identity of the exterior ring for an interior ring, or an empty string.
    metadata : mapping
        JSON attributes with string keys, recursively copied and made
        read-only. Numbers must be finite, as in Region metadata; record a
        missing value as ``None``.
    """

    vertices: NDArray[np.float64]
    _: KW_ONLY
    shape_type: str = "polygon"
    name: str = ""
    role: RegionType = "region"
    identifier: str = field(default_factory=lambda: uuid4().hex)
    parent_id: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Own coordinates and metadata without requiring valid geometry."""
        vertices = read_only_copy(self.vertices, np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 2:
            msg = "Shape vertices must have shape (n_vertices, 2)."
            raise ValueError(msg)
        if not np.all(np.isfinite(vertices)):
            msg = "Shape vertices must contain finite pixel coordinates."
            raise ValueError(msg)
        if self.shape_type not in _SHAPE_TYPES:
            msg = f"Unknown shape_type {self.shape_type!r}."
            raise ValueError(msg)
        if self.role not in get_args(RegionType):
            msg = f"Unknown annotation role {self.role!r}."
            raise ValueError(msg)
        for name in ("name", "identifier", "parent_id"):
            if not isinstance(getattr(self, name), str):
                msg = f"Shape {name} must be a string."
                raise ValueError(msg)
        if not self.identifier:
            msg = "Shape identifier must be nonempty."
            raise ValueError(msg)
        metadata = _thaw_metadata(
            validate_mapping(
                self.metadata,
                name="metadata",
                owner="AnnotationShape",
                hint="give a mapping of JSON values",
            )
        )
        # Refused now rather than when the draft becomes a Region.
        _require_json_metadata(metadata)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "metadata", _freeze_metadata(metadata))

    def __eq__(self, other: object) -> bool:
        """Compare by value, metadata included."""
        if not isinstance(other, AnnotationShape):
            return NotImplemented
        return self is other or (
            (self.identifier, self.parent_id, self.name, self.role, self.shape_type)
            == (
                other.identifier,
                other.parent_id,
                other.name,
                other.role,
                other.shape_type,
            )
            and np.array_equal(self.vertices, other.vertices)
            and _metadata_json(self.metadata) == _metadata_json(other.metadata)
        )

    def __hash__(self) -> int:
        """Hash by identity of the ring, consistent with value equality."""
        return hash(self.identifier)

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Reconstruct immutable metadata and arrays after pickle or deepcopy."""
        return (
            _restore_shape,
            (
                self.vertices,
                {
                    "shape_type": self.shape_type,
                    "name": self.name,
                    "role": self.role,
                    "identifier": self.identifier,
                    "parent_id": self.parent_id,
                    "metadata": _thaw_metadata(self.metadata),
                },
            ),
        )


def _metadata_json(metadata: Mapping[str, Any]) -> str:
    return json.dumps(_thaw_metadata(metadata), sort_keys=True)


def _restore_shape(
    vertices: NDArray[np.float64], settings: dict[str, Any]
) -> AnnotationShape:
    return AnnotationShape(vertices, **settings)


def _checked_calibration(
    calibration: VideoCalibration,
    frame_size: tuple[int, int],
    *,
    owner: str = "AnnotationProject",
) -> VideoCalibration:
    """Return ``calibration`` after checking it was measured on this frame size.

    VideoCalibration is immutable and validates its transform, so the project
    can share it instead of copying it.
    """
    validate_instance(
        calibration,
        VideoCalibration,
        name="calibration",
        owner=owner,
        hint="pass a VideoCalibration or None",
    )
    if calibration.frame_size_px != frame_size:
        msg = (
            "Calibration frame_size_px must match the reference frame "
            f"(width, height) {frame_size}."
        )
        raise ValueError(msg)
    return calibration


@dataclass(frozen=True, eq=False, init=False)
class AnnotationProject:
    """A resumable annotation draft, independent of the original video.

    Parameters
    ----------
    frame : ndarray of uint8, shape (height, width, 3)
        RGB reference image, owned as a read-only copy.
    shapes : sequence of AnnotationShape
        Editable shapes in pixel coordinates, including incomplete drafts.
    video_path : str or Path or None
        Optional provenance; the video is not opened when loading a project.
    frame_index : int
        Nonnegative index of the reference frame in the source video.
    calibration : VideoCalibration or None
        Pixel-to-physical transform matching the reference frame dimensions.
        The project owns a copy and the property returns independent copies.
    mode : {"environment", "regions", "both"}
        Annotation workflow to resume.
    bin_size : float or None
        Positive bin width for environment export, in calibrated units or pixels.
    simplify_tolerance : float or None
        Nonnegative simplification tolerance used during export.
    multiple_boundaries : {"last", "first", "error"}
        Export policy when multiple environment boundaries are drawn.
    wall_fit : {"snap", "split"}
        How drawn walls are fitted to the bins on export, as in
        :meth:`Environment.from_polygon <neurospatial.Environment.from_polygon>`.
    point_regions : sequence of Region
        Uniquely named ``kind="point"`` regions in pixel ``(x, y)``
        coordinates, such as goal locations. The editor neither shows nor
        changes them; exports hold them next to the drawn regions.

    Notes
    -----
    ``save`` writes one atomic NPZ file containing arrays and versioned JSON.
    Loading never enables pickle and does not require the original video.
    """

    frame: NDArray[np.uint8]
    shapes: tuple[AnnotationShape, ...]
    video_path: str | None
    frame_index: int
    mode: AnnotationMode
    bin_size: float | None
    simplify_tolerance: float | None
    multiple_boundaries: MultipleBoundaryStrategy
    wall_fit: WallFit
    point_regions: tuple[Region, ...]
    _calibration: VideoCalibration | None = field(repr=False)

    def __init__(
        self,
        frame: NDArray[np.uint8],
        *,
        shapes: Sequence[AnnotationShape] = (),
        video_path: str | Path | None = None,
        frame_index: int = 0,
        calibration: VideoCalibration | None = None,
        mode: AnnotationMode = "both",
        bin_size: float | None = None,
        simplify_tolerance: float | None = None,
        multiple_boundaries: MultipleBoundaryStrategy = "last",
        wall_fit: WallFit = "snap",
        point_regions: Sequence[Region] = (),
    ) -> None:
        """Validate a structurally complete snapshot of an editable draft."""
        frame = read_only_copy(frame)
        if (
            frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or min(frame.shape[:2]) == 0
        ):
            msg = "Project frame must be a nonempty RGB uint8 image (height, width, 3)."
            raise ValueError(msg)
        frame_index = validate_integer_at_least(
            frame_index, 0, name="frame_index", owner="AnnotationProject"
        )
        given_path: object = video_path  # as the caller passed it
        if given_path is not None and not isinstance(given_path, (str, Path)):
            msg = (
                "AnnotationProject: video_path must be a str, Path or None, got "
                f"{type(given_path).__name__}."
            )
            raise TypeError(msg)
        if mode not in get_args(AnnotationMode):
            msg = f"Unknown annotation mode {mode!r}."
            raise ValueError(msg)
        if multiple_boundaries not in get_args(MultipleBoundaryStrategy):
            msg = f"Unknown multiple_boundaries policy {multiple_boundaries!r}."
            raise ValueError(msg)
        validate_choice(
            wall_fit, get_args(WallFit), name="wall_fit", owner="AnnotationProject"
        )
        validate_finite_scalar(
            bin_size, name="bin_size", positive=True, none_allowed=True
        )
        validate_finite_scalar(
            simplify_tolerance,
            name="simplify_tolerance",
            positive=False,
            none_allowed=True,
        )
        shapes_tuple = tuple(shapes)
        if any(not isinstance(shape, AnnotationShape) for shape in shapes_tuple):
            msg = "shapes must contain AnnotationShape objects."
            raise ValueError(msg)
        identities = {shape.identifier: shape for shape in shapes_tuple}
        if len(identities) != len(shapes_tuple):
            msg = "Shape identifiers must be unique within a project."
            raise ValueError(msg)
        for shape in shapes_tuple:
            if shape.parent_id:
                parent = identities.get(shape.parent_id)
                if parent is None:
                    msg = f"Shape {shape.identifier!r} references missing parent {shape.parent_id!r}."
                    raise ValueError(msg)
                if parent is shape or parent.parent_id:
                    msg = "Interior rings must reference a top-level exterior ring."
                    raise ValueError(msg)
                if (
                    shape.shape_type != "polygon"
                    or parent.shape_type != "polygon"
                    or shape.role != parent.role
                ):
                    msg = "Interior rings must be polygons with the same role as their parent."
                    raise ValueError(msg)
        point_regions = tuple(point_regions)
        for region in point_regions:
            validate_instance(
                region,
                Region,
                name="point_regions",
                owner="AnnotationProject",
                hint="give regions with kind='point'",
            )
            if region.kind != "point" or region.n_dims != 2:
                msg = (
                    "point_regions must hold regions with kind='point' and one "
                    f"(x, y) pixel position each, got {region!r}."
                )
                raise ValueError(msg)
        if len({region.name for region in point_regions}) != len(point_regions):
            msg = "point_regions must have unique names."
            raise ValueError(msg)
        owned_calibration = (
            None
            if calibration is None
            else _checked_calibration(calibration, (frame.shape[1], frame.shape[0]))
        )
        for name, stored_value in (
            ("frame", frame),
            ("shapes", shapes_tuple),
            ("video_path", None if given_path is None else str(given_path)),
            ("frame_index", int(frame_index)),
            ("mode", mode),
            ("bin_size", None if bin_size is None else float(bin_size)),
            (
                "simplify_tolerance",
                None if simplify_tolerance is None else float(simplify_tolerance),
            ),
            ("multiple_boundaries", multiple_boundaries),
            ("wall_fit", wall_fit),
            ("point_regions", point_regions),
            ("_calibration", owned_calibration),
        ):
            object.__setattr__(self, name, stored_value)

    @property
    def calibration(self) -> VideoCalibration | None:
        """Return the pixel-to-cm calibration, or None for a pixel-unit project."""
        return self._calibration

    def _replace(self, **changes: Any) -> AnnotationProject:
        """Return a validated project with some settings or shapes changed."""
        settings = {
            "shapes": self.shapes,
            "video_path": self.video_path,
            "frame_index": self.frame_index,
            "calibration": self._calibration,
            "mode": self.mode,
            "bin_size": self.bin_size,
            "simplify_tolerance": self.simplify_tolerance,
            "multiple_boundaries": self.multiple_boundaries,
            "wall_fit": self.wall_fit,
            "point_regions": self.point_regions,
        }
        return AnnotationProject(self.frame, **(settings | changes))

    def save(self, path: str | Path, *, overwrite: bool = False) -> None:
        """Atomically save to exactly ``path``, preserving any filename suffix.

        Parameters
        ----------
        path : str or Path
            Destination file. Its directory must already exist.
        overwrite : bool, default=False
            Replace an existing file. The replacement happens only after the
            complete archive is written.

        Raises
        ------
        FileExistsError
            If ``path`` exists and ``overwrite`` is False.
        """
        path = Path(path)
        check_writable(
            [path], overwrite=overwrite, what="annotation project", argument="path"
        )
        document = {
            "format": _FORMAT,
            "version": _VERSION,
            "video_path": self.video_path,
            "frame_index": self.frame_index,
            "calibration": None
            if self._calibration is None
            else self._calibration.to_dict(),
            "mode": self.mode,
            "bin_size": self.bin_size,
            "simplify_tolerance": self.simplify_tolerance,
            "multiple_boundaries": self.multiple_boundaries,
            "wall_fit": self.wall_fit,
            "shapes": [
                {
                    "shape_type": shape.shape_type,
                    "name": shape.name,
                    "role": shape.role,
                    "identifier": shape.identifier,
                    "parent_id": shape.parent_id,
                    "metadata": _thaw_metadata(shape.metadata),
                }
                for shape in self.shapes
            ],
            "point_regions": [
                {
                    "name": region.name,
                    "data": np.asarray(region.data).tolist(),
                    "metadata": _thaw_metadata(region.metadata),
                }
                for region in self.point_regions
            ],
        }
        metadata = np.frombuffer(json.dumps(document).encode("utf-8"), dtype=np.uint8)
        arrays: dict[str, Any] = {
            f"shape_{i}": shape.vertices for i, shape in enumerate(self.shapes)
        }
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                np.savez_compressed(
                    stream, frame=self.frame, metadata=metadata, **arrays
                )
                stream.flush()
                os.fsync(stream.fileno())
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> AnnotationProject:
        """Load a project without the source video or pickle deserialization.

        Raises
        ------
        ValueError
            If the project version is unsupported or the archive is corrupt.
        OSError
            If the file cannot be opened.
        """
        # Open outside the corruption handler to retain useful filesystem errors.
        with Path(path).open("rb") as stream:
            try:
                with np.load(stream, allow_pickle=False) as archive:
                    raw = archive["metadata"]
                    if raw.dtype != np.uint8 or raw.ndim != 1:
                        msg = "metadata must be a UTF-8 byte array"
                        raise ValueError(msg)
                    document = json.loads(raw.tobytes().decode("utf-8"))
                    if (
                        not isinstance(document, dict)
                        or document.get("format") != _FORMAT
                    ):
                        msg = "unrecognized project format"
                        raise ValueError(msg)
                    version = document.get("version")
                    if type(version) is not int or version != _VERSION:
                        msg = (
                            f"Unsupported annotation project version {version!r}; "
                            f"supported version is {_VERSION}. Another version of "
                            "neurospatial saved this file: open it with that "
                            "version, or annotate the video again."
                        )
                        raise _UnsupportedVersionError(msg)
                    _require_keys(
                        document,
                        {
                            "format",
                            "version",
                            "video_path",
                            "frame_index",
                            "calibration",
                            "mode",
                            "bin_size",
                            "simplify_tolerance",
                            "multiple_boundaries",
                            "wall_fit",
                            "shapes",
                            "point_regions",
                        },
                    )
                    rows = document["shapes"]
                    if not isinstance(rows, list):
                        msg = "shapes must be a list"
                        raise ValueError(msg)
                    expected = {
                        "frame",
                        "metadata",
                        *[f"shape_{i}" for i in range(len(rows))],
                    }
                    if set(archive.files) != expected or len(archive.files) != len(
                        expected
                    ):
                        msg = "archive arrays do not match the shape records"
                        raise ValueError(msg)
                    shapes = []
                    for i, row in enumerate(rows):
                        _require_keys(
                            row,
                            {
                                "shape_type",
                                "name",
                                "role",
                                "identifier",
                                "parent_id",
                                "metadata",
                            },
                        )
                        shapes.append(AnnotationShape(archive[f"shape_{i}"], **row))
                    points = []
                    for row in document["point_regions"]:
                        _require_keys(row, {"name", "data", "metadata"})
                        points.append(
                            Region(row["name"], "point", row["data"], row["metadata"])
                        )
                    calibration = document["calibration"]
                    if calibration is not None:
                        _require_keys(
                            calibration, {"transform_px_to_cm", "frame_size_px"}
                        )
                        calibration = VideoCalibration.from_dict(calibration)
                    return cls(
                        archive["frame"],
                        shapes=shapes,
                        video_path=document["video_path"],
                        frame_index=document["frame_index"],
                        calibration=calibration,
                        mode=document["mode"],
                        bin_size=document["bin_size"],
                        simplify_tolerance=document["simplify_tolerance"],
                        multiple_boundaries=cast(
                            "MultipleBoundaryStrategy", document["multiple_boundaries"]
                        ),
                        wall_fit=document["wall_fit"],
                        point_regions=points,
                    )
            except _UnsupportedVersionError:
                raise
            except (
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                IndexError,
                UnicodeError,
                BadZipFile,
                EOFError,
            ) as exc:
                msg = f"Corrupt annotation project {str(path)!r}: {exc}"
                raise ValueError(msg) from exc

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Rebuild owned arrays and nested metadata after pickle or deepcopy."""
        return (
            _restore_project,
            (
                self.frame,
                {
                    "shapes": self.shapes,
                    "video_path": self.video_path,
                    "frame_index": self.frame_index,
                    "calibration": self.calibration,
                    "mode": self.mode,
                    "bin_size": self.bin_size,
                    "simplify_tolerance": self.simplify_tolerance,
                    "multiple_boundaries": self.multiple_boundaries,
                    "wall_fit": self.wall_fit,
                    "point_regions": self.point_regions,
                },
            ),
        )


def _restore_project(
    frame: NDArray[np.uint8], settings: dict[str, Any]
) -> AnnotationProject:
    return AnnotationProject(frame, **settings)


class _UnsupportedVersionError(ValueError):
    """Recognized archive whose schema requires a different reader."""


def _require_keys(value: Any, keys: set[str]) -> None:
    if not isinstance(value, dict) or set(value) != keys:
        msg = f"expected fields {sorted(keys)}"
        raise ValueError(msg)

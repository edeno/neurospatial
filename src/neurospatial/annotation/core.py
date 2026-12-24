"""Main annotation entry point."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np

from neurospatial._validation import (
    check_writable,
    validate_finite_scalar,
    validate_instance,
)
from neurospatial.annotation._types import (
    AnnotationConfig,
    MultipleBoundaryStrategy,
    RegionType,
    WallFit,
)

# Module logger for debug output
# Enable with: logging.getLogger("neurospatial.annotation.core").setLevel(logging.DEBUG)
logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import napari
    from numpy.typing import NDArray
    from shapely.geometry import LineString, Polygon

    from neurospatial.annotation._boundary_inference import BoundaryConfig
    from neurospatial.annotation._napari_widget import _AnnotationWidget
    from neurospatial.annotation.project import AnnotationProject
    from neurospatial.annotation.segmentation import SegmentationProvider
    from neurospatial.environment import Environment
    from neurospatial.landmarks import Landmarks
    from neurospatial.ops.transforms import VideoCalibration
    from neurospatial.regions import Region, Regions


__all__ = ["AnnotationResult", "annotate_project", "annotate_video"]


class AnnotationResult(NamedTuple):
    """Result from an annotation session.

    Attributes
    ----------
    environment : Environment or None
        Discretized environment if boundary was annotated, else None. It
        holds the regions, the walls (clipped to the boundary) and the
        landmarks.
    regions : Regions
        All annotated regions (excluding environment boundary), and the point
        regions the session was started with.
    walls : dict of str to LineString
        Each drawn wall by name, as drawn. Pass them to
        ``OpenArena(polygon, walls=walls)`` to build another environment.
        When no environment is built (``mode="regions"``, or no boundary was
        drawn), they are kept here unattached to any environment.
    landmarks : Landmarks
        The drawn landmarks; attach them with ``env.with_landmarks``.
    calibration : VideoCalibration or None
        The pixel-to-cm calibration the outputs use, including one applied
        or cleared in the editor; None when outputs are in pixels. Map pixel
        tracking into the environment with
        ``calibration.transform_px_to_cm(positions_px)``.

    """

    environment: Environment | None
    regions: Regions
    walls: dict[str, LineString]
    landmarks: Landmarks
    calibration: VideoCalibration | None


def annotate_video(
    video_path: str | Path,
    *,
    config: AnnotationConfig | None = None,
    initial_regions: Mapping[str, Region] | None = None,
    calibration: VideoCalibration | None = None,
    mode: Literal["environment", "regions", "both"] = "both",
    bin_size: float | None = None,
    wall_fit: WallFit = "snap",
    initial_boundary: Polygon | NDArray[np.float64] | None = None,
    boundary_config: BoundaryConfig | None = None,
    # Individual params (can be overridden by config)
    frame_index: int | None = None,
    simplify_tolerance: float | None = None,
    multiple_boundaries: MultipleBoundaryStrategy | None = None,
    show_positions: bool | None = None,
    project_path: str | Path | None = None,
    overwrite: bool = False,
    autosave_interval: float | None = 30.0,
    segmentation_provider: SegmentationProvider | None = None,
) -> AnnotationResult:
    """Launch interactive napari annotation on a video frame.

    Opens a napari viewer with the specified video frame. Users can draw
    polygons to define an environment boundary and/or named regions, paths
    for named walls, and named landmarks: an ellipse marks a point (a reward
    port or a cue), a path a line (a monitor) and a polygon an area (an
    object). Press M to cycle through these. An ellipse drawn as a boundary,
    hole or region becomes a 128-sided polygon on that ellipse. After closing the viewer,
    annotations are converted to Regions, walls and Landmarks, and optionally
    an Environment that holds all of them.

    Parameters
    ----------
    video_path : str or Path
        Path to video file (any format supported by OpenCV).
    config : AnnotationConfig, optional
        Configuration for annotation UI settings. Groups frame_index,
        simplify_tolerance, multiple_boundaries, and show_positions.
        Individual parameters override config values if both provided.
    initial_regions : mapping of str to Region, optional
        Pre-existing regions to display for editing, such as ``env.regions``,
        in cm with a calibration and in video pixels (y down) without one. A
        polygon whose ``metadata["role"]`` is ``"environment"`` or ``"hole"``
        opens as that part of the boundary; any other polygon opens as a
        region and keeps its own metadata, including a role such as
        ``"reward"``. Point regions cannot be edited or seen here; they are
        returned as given, next to the drawn regions. A region drawn with the
        name of a point region is refused until it is renamed.
    calibration : VideoCalibration, optional
        Pixel-to-cm transform. If provided, output coordinates are in cm.
        If None, coordinates remain in pixels.
    mode : {"environment", "regions", "both"}, default="both"
        What to annotate:
        - "environment": Only expect environment boundary
        - "regions": Only expect named regions
        - "both": Expect both boundary and regions
    bin_size : float, optional
        Bin size for environment discretization. Required if mode is
        "environment" or "both".
    wall_fit : {"snap", "split"}, default="snap"
        What to do with a bin that a drawn wall divides, as in
        :meth:`Environment.from_polygon <neurospatial.Environment.from_polygon>`:
        ``"snap"`` keeps every bin and moves the wall onto the nearest bin
        edges; ``"split"`` keeps the wall where it was drawn and cuts each bin
        it crosses. ``"snap"`` refuses a wall that separates no two bin
        centers, such as the outline of a pillar smaller than a bin or a wall
        traced just inside the boundary. It is stored with the project:
        reopen the draft with ``annotate_project(path, wall_fit="split")`` to
        change it.
    initial_boundary : Polygon or NDArray, optional
        Pre-drawn boundary for editing. Can be:

        - Shapely Polygon: Used directly as boundary
        - NDArray (n, 2): Position data to infer boundary from

        If None, user draws boundary manually.
    boundary_config : BoundaryConfig, optional
        Configuration for boundary inference when initial_boundary is an array.
        If None, uses BoundaryConfig defaults (alpha_shape, 2% buffer, 1% simplify).
    frame_index : int, optional
        Which frame to display for annotation. Overrides config.frame_index.
        Default is 0 (first frame).
    simplify_tolerance : float, optional
        Tolerance for polygon simplification using Douglas-Peucker algorithm.
        Removes vertices that deviate less than this distance from the simplified line.
        Overrides config.simplify_tolerance.

        Units depend on calibration:
        - With calibration: environment units (typically cm)
        - Without calibration: pixels

        Recommended values:
        - For cm: 1.0-2.0 (removes hand-drawn jitter)
        - For pixels: 2.0-5.0
    multiple_boundaries : {"last", "first", "error"}, optional
        How to handle multiple environment boundaries.
        Overrides config.multiple_boundaries. Default is "last".

        - "last": Use the last drawn boundary (default). A warning is emitted.
        - "first": Use the first drawn boundary. A warning is emitted.
        - "error": Raise ValueError if multiple boundaries are drawn.
    show_positions : bool, optional
        If True and initial_boundary is an array, show positions as a
        Points layer for reference while editing.
        Overrides config.show_positions. Default is False.

    project_path : str or Path, optional
        Save the editable draft, including its reference image, to this file.
        Use :func:`annotate_project` to resume an existing project. Without a
        path, saving is available in the UI.
    overwrite : bool, default=False
        Start a new project over an existing ``project_path``.
    autosave_interval : float or None, default=30.0
        Seconds between draft saves when a project path is set. Must be finite
        and positive; None disables periodic saves.
    segmentation_provider : SegmentationProvider, optional
        Provider for interactive outline proposals. The default CPU region
        grower needs no model download and suits a floor whose color differs
        clearly from its surroundings. For dark or low-contrast video, use
        Meta's SAM 2.1 Large with
        ``SegmentAnythingProvider.from_sam2("sam2.1_hiera_large.pt")``; see the
        video annotation guide for installing it. Proposals require explicit
        acceptance.

    Returns
    -------
    AnnotationResult
        Named tuple containing:
        - environment: Environment or None
        - regions: Regions collection
        - walls: dict of wall name to LineString; kept here unattached
          when no environment is built
        - landmarks: Landmarks collection

    Raises
    ------
    ValueError
        If bin_size is not provided when mode requires environment creation,
        if ``autosave_interval`` is not positive and finite, or if an initial
        polygon region has metadata keys that are not strings.
    FileExistsError
        If ``project_path`` exists and ``overwrite`` is False. Resume it with
        :func:`annotate_project` instead.
    FileNotFoundError
        If the folder for ``project_path`` or the video file does not exist.
    IndexError
        If ``frame_index`` is outside the video's frames.
    OSError
        If OpenCV cannot decode the frame at ``frame_index`` (a corrupt
        frame, a missing codec, or a frame count the container overstates);
        re-encoding the video usually fixes it.
    RuntimeError
        If the drawn annotations cannot be saved, for example multiple
        environment boundaries with ``multiple_boundaries="error"``, and the
        user discards them. The editor shows the problem first and lets the
        user keep editing.
    ImportError
        If napari is not installed.

    Examples
    --------
    Simple annotation (pixel coordinates):

    >>> from neurospatial.annotation import annotate_video  # doctest: +SKIP
    >>> result = annotate_video("experiment.mp4", bin_size=10.0)  # doctest: +SKIP
    >>> print(result.environment)  # doctest: +SKIP
    >>> print(result.regions)  # doctest: +SKIP

    With calibration (cm coordinates):

    >>> from neurospatial.ops.transforms import (  # doctest: +SKIP
    ...     VideoCalibration,
    ...     calibrate_from_scale_bar,
    ... )
    >>> transform = calibrate_from_scale_bar(
    ...     (0, 0), (200, 0), 100.0, (640, 480)
    ... )  # doctest: +SKIP
    >>> calib = VideoCalibration(transform, (640, 480))  # doctest: +SKIP
    >>> result = annotate_video(
    ...     "experiment.mp4", calibration=calib, bin_size=2.0
    ... )  # doctest: +SKIP

    Notes
    -----
    This function blocks until the napari viewer is closed. The viewer runs
    in the same Python process, and the function returns only after the user
    closes it via the "Done" button or window close. Escape keeps napari's
    normal behavior for canceling the current drawing or selection.

    In a script, the call also waits for any other Qt window that is still
    open, such as another napari viewer: Qt's event loop ends with the last one.
    With ``%gui qt`` in IPython it waits only for its own window.

    If multiple environment boundaries are drawn, only the last one is used
    and a warning is emitted.

    Environments with Holes
    ^^^^^^^^^^^^^^^^^^^^^^^
    Users can draw "hole" polygons inside the environment boundary to create
    excluded areas. Press M to cycle to hole mode (red) after drawing the
    boundary. Holes are subtracted from the boundary using Shapely's
    difference operation before creating the Environment.

    Coordinate Systems
    ^^^^^^^^^^^^^^^^^^
    - Napari shapes: (row, col) with origin at top-left
    - Video pixels: (x, y) with origin at top-left
    - Environment: (x, y) with origin at bottom-left (if calibrated)

    See Also
    --------
    regions_from_labelme : Import from LabelMe JSON
    regions_from_cvat : Import from CVAT XML
    AnnotationConfig : Configuration dataclass for annotation settings.

    """
    # Resolve config with individual parameter overrides
    resolved = _resolve_config_params(
        config,
        frame_index,
        simplify_tolerance,
        multiple_boundaries,
        show_positions,
    )
    logger.debug(
        "Resolved config: frame_index=%d, simplify_tolerance=%s, "
        "multiple_boundaries=%s, show_positions=%s",
        resolved.frame_index,
        resolved.simplify_tolerance,
        resolved.multiple_boundaries,
        resolved.show_positions,
    )

    # Validate parameters early (before expensive imports)
    _validate_annotate_params(mode, bin_size)
    _validate_autosave_interval(autosave_interval)
    if project_path is not None:
        _check_project_folder(project_path)
        check_writable(
            [Path(project_path)],
            overwrite=overwrite,
            what="annotation project",
            argument="project_path",
            alternative="or resume it with annotate_project(project_path)",
        )
    _require_napari()

    # Convert to Path and load video frame
    video_path = Path(video_path)
    logger.debug("Loading video frame %d from %s", resolved.frame_index, video_path)
    frame = _load_video_frame(video_path, resolved.frame_index)
    logger.debug("Loaded frame with shape %s", frame.shape)
    from neurospatial.annotation.project import AnnotationProject

    # Validates the calibration and settings against the frame before editing.
    project = AnnotationProject(
        frame,
        video_path=video_path,
        frame_index=resolved.frame_index,
        calibration=calibration,
        mode=mode,
        bin_size=bin_size,
        simplify_tolerance=resolved.simplify_tolerance,
        multiple_boundaries=resolved.multiple_boundaries,
        wall_fit=wall_fit,
    )

    # Process initial boundary (from polygon or positions)
    boundary_polygon, positions_for_display = _process_initial_boundary(
        initial_boundary,
        boundary_config,
        resolved.show_positions,
    )

    # Handle conflict: initial_boundary takes precedence over env regions in initial_regions
    if boundary_polygon is not None and initial_regions is not None:
        initial_regions = _filter_environment_regions(initial_regions)
    if initial_regions is not None:
        project = project._replace(
            point_regions=_point_regions_px(initial_regions, calibration)
        )

    return _run_annotation_editor(
        project,
        restore_shapes=False,
        project_path=project_path,
        project_saved=False,
        autosave_interval=autosave_interval,
        segmentation_provider=segmentation_provider,
        boundary_polygon=boundary_polygon,
        positions_for_display=positions_for_display,
        initial_regions=initial_regions,
    )


def annotate_project(
    project: AnnotationProject | str | Path,
    *,
    wall_fit: WallFit | None = None,
    project_path: str | Path | None = None,
    overwrite: bool = False,
    autosave_interval: float | None = 30.0,
    segmentation_provider: SegmentationProvider | None = None,
) -> AnnotationResult:
    """Resume an editable annotation project without the original video.

    The embedded RGB frame, pixel geometry, calibration, labels and export
    settings are restored before the annotation controls are created. Invalid
    draft polygons remain editable; export succeeds after they are repaired.

    Parameters
    ----------
    project : AnnotationProject or str or Path
        In-memory draft or saved project file. The source video is never opened.
    wall_fit : {"snap", "split"}, optional
        How drawn walls are fitted to the bins; see :func:`annotate_video`.
        By default the project's own setting. A value given here replaces it,
        also in later saves.
    project_path : str or Path, optional
        Destination for draft saves. When resuming a file, defaults to that file.
        For an in-memory project, choose a destination in the UI or pass one here.
    overwrite : bool, default=False
        Save over an existing ``project_path`` other than the resumed file.
    autosave_interval : float or None, default=30.0
        Seconds between saves to the current project path. Must be positive
        and finite; None disables periodic saves.
    segmentation_provider : SegmentationProvider, optional
        Outline proposal provider; defaults to the CPU region grower. For dark
        or low-contrast video, pass
        ``SegmentAnythingProvider.from_sam2("sam2.1_hiera_large.pt")``.

    Returns
    -------
    AnnotationResult
        Validated regions, walls, landmarks and optional discretized environment
        using the session's current calibration and bin size.

    Raises
    ------
    ValueError
        If the project is corrupt, has an unsupported version, requires a
        missing bin size, or autosave settings are invalid. Invalid geometry
        must be edited before export.
    TypeError
        If ``project`` is neither an ``AnnotationProject`` nor a path.
    FileExistsError
        If ``project_path`` names an existing file other than the project
        being resumed, and ``overwrite`` is False.
    FileNotFoundError
        If the folder for ``project_path`` does not exist.
    ImportError
        If napari is not installed.

    Examples
    --------
    >>> from neurospatial.annotation import annotate_project
    >>> result = annotate_project("arena.project")  # doctest: +SKIP

    Notes
    -----
    This function blocks until the napari viewer is closed.
    In a script, the call also waits for any other Qt window that is still
    open, such as another napari viewer: Qt's event loop ends with the last one.
    With ``%gui qt`` in IPython it waits only for its own window.

    See Also
    --------
    annotate_video : Start a new annotation from a video frame.
    AnnotationProject : Portable editable draft with its reference frame.
    """
    from neurospatial.annotation._project_layer import _validate_shapes_for_display
    from neurospatial.annotation.project import AnnotationProject

    _validate_autosave_interval(autosave_interval)
    source: Path | None = None
    if isinstance(project, (str, Path)):
        source = Path(project)
        draft = AnnotationProject.load(source)
        if project_path is None:
            project_path = source
    else:
        draft = validate_instance(
            project,
            AnnotationProject,
            name="project",
            owner="annotate_project()",
            hint="pass an AnnotationProject or a project file path",
        )
    if wall_fit is not None:
        draft = draft._replace(wall_fit=wall_fit)
    project_saved = (
        source is not None
        and project_path is not None
        and Path(project_path).exists()
        and Path(project_path).samefile(source)
    )
    if project_path is not None:
        _check_project_folder(project_path)
    if project_path is not None and not project_saved:
        check_writable(
            [Path(project_path)],
            overwrite=overwrite,
            what="annotation project",
            argument="project_path",
            alternative="or resume that file with annotate_project",
        )
    _validate_annotate_params(draft.mode, draft.bin_size)
    _validate_shapes_for_display(draft.shapes)
    _require_napari()
    return _run_annotation_editor(
        draft,
        restore_shapes=True,
        project_path=project_path,
        project_saved=project_saved,
        autosave_interval=autosave_interval,
        segmentation_provider=segmentation_provider,
    )


def _check_project_folder(project_path: str | Path) -> None:
    """Fail before editing when draft saves could not reach the destination."""
    folder = Path(project_path).parent
    if not folder.is_dir():
        msg = (
            f"The folder for project_path does not exist: {folder}. Create it, "
            "or choose another project_path."
        )
        raise FileNotFoundError(msg)


def _require_napari() -> None:
    """Fail before loading frames or creating a viewer without the GUI extra."""
    try:
        import napari  # noqa: F401 - verify the optional GUI dependency
    except ImportError as exc:
        msg = (
            "napari is required for interactive annotation. "
            "Install with: pip install napari[all]"
        )
        raise ImportError(msg) from exc


def _validate_autosave_interval(autosave_interval: float | None) -> None:
    """Reject invalid timer settings before importing or creating a viewer."""
    validate_finite_scalar(
        autosave_interval, name="autosave_interval", positive=True, none_allowed=True
    )


def _run_annotation_editor(
    project: AnnotationProject,
    *,
    restore_shapes: bool,
    project_path: str | Path | None,
    project_saved: bool,
    autosave_interval: float | None,
    segmentation_provider: SegmentationProvider | None,
    boundary_polygon: Polygon | None = None,
    positions_for_display: NDArray[np.float64] | None = None,
    initial_regions: Mapping[str, Region] | None = None,
) -> AnnotationResult:
    """Run the common editor and export from its current scientific settings.

    ``restore_shapes`` restores the project's shapes into the editor, as when
    resuming; a new project starts from the initial regions and boundary.
    """
    from neurospatial.annotation._session import run_annotation_session
    from neurospatial.annotation._workflow import AnnotationProjectSession

    viewer, shapes, controls = _setup_annotation_viewer(
        Path(project.video_path or "Annotation project"),
        project.frame,
        project.mode,
        boundary_polygon,
        positions_for_display,
        initial_regions,
        project.calibration,
        draft=project if restore_shapes else None,
        n_point_regions=len(project.point_regions),
    )
    try:
        session = AnnotationProjectSession(
            viewer,
            shapes,
            controls,
            project,
            project_path=project_path,
            project_saved=project_saved,
            autosave_interval=autosave_interval,
            segmentation_provider=segmentation_provider,
        )
    except Exception:
        viewer.close()
        raise

    def prepare_result() -> AnnotationResult:
        session.finish_edits()
        _validate_annotate_params(project.mode, session.bin_size)
        result = _process_annotation_results(
            shapes,
            project.mode,
            session.bin_size,
            session.calibration,
            session.simplify_tolerance,
            project.multiple_boundaries,
            wall_fit=project.wall_fit,
            point_regions=project.point_regions,
        )
        try:
            session.save_if_path()
        except Exception as exc:
            # A valid result outweighs its draft file. The warning appears
            # before the editor closes, so the user can still Save As.
            warnings.warn(
                f"The annotations are valid, but the draft could not be saved "
                f"to {session.project_path}: {exc}. Choose Keep Editing and use "
                "Save As to keep a draft, or return the results without one.",
                UserWarning,
                stacklevel=2,
            )
        return result

    try:
        return run_annotation_session(viewer, prepare_result)
    finally:
        session.dispose()


def _point_regions_px(
    regions: Mapping[str, Region], calibration: VideoCalibration | None
) -> list[Region]:
    """The point regions among ``regions``, moved to video pixels.

    Napari shapes cannot be points, so a project carries these beside its
    shapes, in pixels like them.
    """
    points = {name: r for name, r in regions.items() if r.kind == "point"}
    for name, region in points.items():
        if region.n_dims != 2:
            msg = (
                f"initial_regions: point region '{name}' has {region.n_dims} "
                "coordinate(s), but video annotation is 2-D. Pass its (x, y) "
                "position, or leave it out."
            )
            raise ValueError(msg)
    return [
        _moved_point(
            region,
            name,
            None if calibration is None else calibration.transform_cm_to_px,
        )
        for name, region in points.items()
    ]


def _moved_point(
    region: Region,
    name: str,
    transform: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
    coord_system: str = "pixels",
) -> Region:
    """Return a point region in another frame, keeping its own metadata.

    Only a recorded ``coord_system`` is updated, since the numbers change.
    """
    from neurospatial.regions import Region

    point = np.asarray(region.data, dtype=np.float64)
    if transform is not None:
        point = transform(point[np.newaxis])[0]
    metadata = dict(region.metadata)
    if "coord_system" in metadata:
        metadata["coord_system"] = coord_system
    return Region(name, "point", point, metadata)


def _editor_role(region: Region) -> RegionType:
    """What an existing polygon region is in the editor.

    Region metadata is the user's own: only the roles "environment" and "hole"
    name a part of the boundary. A polygon with any other recorded role, such
    as "reward", is a region, and keeps that role in its metadata.
    """
    role = region.metadata.get("role")
    if role == "environment":
        return "environment"
    return "hole" if role == "hole" else "region"


def _add_initial_regions(
    shapes_layer: napari.layers.Shapes,
    regions: Mapping[str, Region],
    calibration: VideoCalibration | None,
) -> None:
    """Add existing regions to shapes layer for editing.

    Transforms region polygon coordinates back to napari pixel space and adds
    them to the shapes layer with appropriate features (name, role) for editing.

    Parameters
    ----------
    shapes_layer : napari.layers.Shapes
        The shapes layer to add regions to. Must be an initialized napari
        Shapes layer.
    regions : Regions
        Existing regions to display. Only polygon regions are added; the
        project carries point regions to the result (``_point_regions_px``).
    calibration : VideoCalibration or None
        If provided, transforms cm coordinates back to pixels for display.
        The inverse of the calibration transform is used.

    Notes
    -----
    This function modifies the shapes_layer in place.

    """
    from neurospatial.annotation._draft import add_polygons

    add_polygons(
        shapes_layer,
        [
            (region.data, name, _editor_role(region), region.metadata)
            for name, region in regions.items()
            if region.kind == "polygon"
        ],
        calibration,
    )


def _add_positions_layer(
    viewer: napari.Viewer,
    positions: NDArray[np.float64],
    calibration: VideoCalibration | None,
) -> None:
    """Add positions as semi-transparent Points layer for reference.

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer.
    positions : NDArray[np.float64]
        Position data. NaN/Inf values are automatically filtered.
        Coordinate system depends on calibration:

        - With calibration: environment units (cm), Y-up origin
        - Without calibration: video pixels (x, y), Y-down origin
    calibration : VideoCalibration, optional
        Transform from environment coords (cm) to video pixels.

    Notes
    -----
    Mirrors the pattern in add_initial_boundary_to_shapes for consistency.

    """
    # Filter out NaN/Inf values (common in tracking data for lost frames)
    valid_mask = np.all(np.isfinite(positions), axis=1)
    coords = positions[valid_mask].copy()

    if len(coords) == 0:
        return  # No valid positions to display

    # Transform to pixels if calibration provided
    # NOTE: transform_cm_to_px handles Y-flip internally - don't double-flip!
    if calibration is not None:
        coords = calibration.transform_cm_to_px(coords)

    # Convert to napari (row, col) order
    coords_rc = coords[:, ::-1]

    # Subsample if too many points (for performance)
    if len(coords_rc) > 5000:
        step = len(coords_rc) // 5000
        coords_rc = coords_rc[::step]

    viewer.add_points(
        coords_rc,
        name="Trajectory (reference)",
        size=8,
        face_color="cyan",
        border_color="darkblue",
        border_width=0.5,
        opacity=0.5,
        blending="translucent",
    )


def _filter_environment_regions(
    regions: Mapping[str, Region],
) -> Mapping[str, Region]:
    """Filter out environment regions and warn if any were found.

    This function is called when both initial_boundary and initial_regions
    are provided. The initial_boundary takes precedence, so environment
    regions in initial_regions are removed.

    Parameters
    ----------
    regions : Regions
        The regions collection to filter.

    Returns
    -------
    mapping of str to Region
        ``regions`` itself, or a new Regions collection without the
        environment regions.

    """
    from neurospatial.regions import Regions

    env_regions = [
        name for name, r in regions.items() if r.metadata.get("role") == "environment"
    ]

    if env_regions:
        warnings.warn(
            f"Both initial_boundary and environment regions in initial_regions "
            f"({env_regions}) provided. Using initial_boundary; ignoring "
            f"environment regions from initial_regions.",
            UserWarning,
            stacklevel=3,
        )
        # Filter out environment regions
        return Regions(
            r for r in regions.values() if r.metadata.get("role") != "environment"
        )

    return regions


# ---------------------------------------------------------------------------
# Helper functions for annotate_video() decomposition
# ---------------------------------------------------------------------------


def _resolve_config_params(
    config: AnnotationConfig | None,
    frame_index: int | None,
    simplify_tolerance: float | None,
    multiple_boundaries: MultipleBoundaryStrategy | None,
    show_positions: bool | None,
) -> AnnotationConfig:
    """Merge config with individual parameter overrides.

    Individual parameters take precedence over config values. If no config
    is provided, uses AnnotationConfig defaults.

    Parameters
    ----------
    config : AnnotationConfig or None
        Base configuration object.
    frame_index, simplify_tolerance, multiple_boundaries, show_positions
        Individual parameter overrides (None means use config value).

    Returns
    -------
    AnnotationConfig
        Resolved configuration with all values set.

    """
    # Start with defaults or provided config
    base = config if config is not None else AnnotationConfig()

    # Override with individual params if provided
    return AnnotationConfig(
        frame_index=frame_index if frame_index is not None else base.frame_index,
        simplify_tolerance=(
            simplify_tolerance
            if simplify_tolerance is not None
            else base.simplify_tolerance
        ),
        multiple_boundaries=(
            multiple_boundaries
            if multiple_boundaries is not None
            else base.multiple_boundaries
        ),
        show_positions=(
            show_positions if show_positions is not None else base.show_positions
        ),
    )


def _validate_annotate_params(
    mode: Literal["environment", "regions", "both"],
    bin_size: float | None,
) -> None:
    """Validate annotation parameters before expensive imports.

    Parameters
    ----------
    mode : {"environment", "regions", "both"}
        Annotation mode.
    bin_size : float or None
        Bin size for environment discretization.

    Raises
    ------
    ValueError
        If bin_size is required but not provided.

    """
    if mode in ("environment", "both") and bin_size is None:
        msg = (
            f"bin_size is required when mode={mode!r}. "
            "Provide bin_size for environment discretization."
        )
        raise ValueError(
            msg,
        )


def _load_video_frame(video_path: Path, frame_index: int) -> NDArray[np.uint8]:
    """Load a single frame from a video file.

    Parameters
    ----------
    video_path : Path
        Path to video file.
    frame_index : int
        Frame index to load.

    Returns
    -------
    NDArray[np.uint8]
        RGB frame array with shape (H, W, 3).

    Raises
    ------
    FileNotFoundError
        If video file does not exist.
    IndexError
        If frame_index is out of range.
    OSError
        If OpenCV cannot decode the frame although it is in range.

    """
    if not video_path.exists():
        msg = f"Video file not found: {video_path}"
        raise FileNotFoundError(msg)

    from neurospatial._video_io import _VideoReader

    # Use the reader as a context manager so its resources (e.g. the prefetch
    # thread pool) are always released, even when frame_index is out of range.
    with _VideoReader(str(video_path)) as reader:
        # Check the range here: a frame inside it that fails to decode raises
        # the reader's own OSError, which is not an indexing mistake.
        if not 0 <= frame_index < reader.n_frames:
            msg = (
                f"frame_index={frame_index} is out of range. "
                f"Video '{video_path.name}' contains {reader.n_frames} frames "
                f"(valid indices: 0 to {reader.n_frames - 1}).\n\n"
                f"frame_index specifies which video frame to use for annotation "
                "(0 = first frame)."
            )
            raise IndexError(
                msg,
            )
        return reader[frame_index]


def _process_initial_boundary(
    initial_boundary: Polygon | NDArray[np.float64] | None,
    boundary_config: BoundaryConfig | None,
    show_positions: bool,
) -> tuple[Polygon | None, NDArray[np.float64] | None]:
    """Process initial boundary into polygon and optional positions for display.

    Parameters
    ----------
    initial_boundary : Polygon, NDArray, or None
        Pre-drawn boundary or position data to infer boundary from.
    boundary_config : BoundaryConfig or None
        Configuration for boundary inference when initial_boundary is an array.
    show_positions : bool
        If True and initial_boundary is an array, return positions for display.

    Returns
    -------
    boundary_polygon : Polygon or None
        The boundary polygon (either provided directly or inferred).
    positions_for_display : NDArray or None
        Position data for display layer (only if show_positions=True and
        initial_boundary was an array).

    """
    if initial_boundary is None:
        return None, None

    if isinstance(initial_boundary, np.ndarray):
        from neurospatial.annotation._boundary_inference import boundary_from_positions

        boundary_polygon = boundary_from_positions(
            initial_boundary,
            config=boundary_config,
        )
        positions_for_display = initial_boundary if show_positions else None
        return boundary_polygon, positions_for_display
    # Assume Shapely Polygon
    return initial_boundary, None


def _setup_annotation_viewer(
    video_path: Path,
    frame: NDArray[np.uint8],
    mode: Literal["environment", "regions", "both"],
    boundary_polygon: Polygon | None,
    positions_for_display: NDArray[np.float64] | None,
    initial_regions: Mapping[str, Region] | None,
    calibration: VideoCalibration | None,
    *,
    draft: AnnotationProject | None = None,
    n_point_regions: int = 0,
) -> tuple[napari.Viewer, napari.layers.Shapes, _AnnotationWidget]:
    """Create and configure napari viewer for annotation.

    Parameters
    ----------
    video_path : Path
        Path to video file (for window title).
    frame : NDArray[np.uint8]
        Video frame to display.
    mode : {"environment", "regions", "both"}
        Annotation mode.
    boundary_polygon : Polygon or None
        Initial boundary polygon to display.
    positions_for_display : NDArray or None
        Position data for reference Points layer.
    initial_regions : mapping of str to Region, or None
        Pre-existing regions to display.
    calibration : VideoCalibration or None
        Coordinate transform for conversions.

    Returns
    -------
    viewer : napari.Viewer
        Configured napari viewer.
    shapes : napari.layers.Shapes
        Shapes layer for annotations.
    controls : _AnnotationWidget
        Annotation controls. ``controls.flush_pending()`` finishes pending
        widget edits before an annotation result is built.

    """
    import napari

    from neurospatial.annotation._napari_widget import (
        add_initial_boundary_to_shapes,
        create_annotation_widget,
        setup_shapes_layer_for_annotation,
    )

    # Create viewer with reasonable default size
    viewer = napari.Viewer(title=f"Annotate: {video_path.name}")
    viewer.window.resize(1400, 900)
    viewer.add_image(frame, name="video_frame", rgb=True)

    # Determine initial mode based on user intent
    initial_annotation_mode: RegionType = (
        "region" if mode == "regions" else "environment"
    )

    # Add positions layer FIRST so it appears below shapes
    if positions_for_display is not None:
        _add_positions_layer(viewer, positions_for_display, calibration)

    # Add shapes layer with annotation settings
    shapes = setup_shapes_layer_for_annotation(
        viewer,
        initial_mode=initial_annotation_mode,
    )

    # Add initial regions (order matters for feature preservation)
    if initial_regions is not None:
        _add_initial_regions(shapes, initial_regions, calibration)

    # Add initial boundary (prepends to front and reorders)
    if boundary_polygon is not None:
        add_initial_boundary_to_shapes(
            shapes,
            boundary_polygon,
            calibration=calibration,
        )
        # Start in vertex editing mode for immediate adjustment
        shapes.mode = "direct"

    # Restore ring identities, primitive types and labels before widget state is
    # initialized, so reopening cannot rename or reclassify saved shapes.
    if draft is not None:
        from neurospatial.annotation._project_layer import restore_shapes

        restore_shapes(draft.shapes, shapes)
        if draft.shapes:
            shapes.mode = "direct"

    # Add annotation control widget
    widget = create_annotation_widget(
        viewer,
        "Annotations",
        initial_mode=initial_annotation_mode,
        n_point_regions=n_point_regions,
    )
    viewer.window.add_dock_widget(
        widget,
        name="Annotation Controls",
        area="right",
    )

    # Set initial status bar
    viewer.status = "Annotation mode: M=cycle roles; Save Project keeps your draft; Done returns results"

    return viewer, shapes, widget


def _process_annotation_results(
    shapes: napari.layers.Shapes,
    mode: Literal["environment", "regions", "both"],
    bin_size: float | None,
    calibration: VideoCalibration | None,
    simplify_tolerance: float | None,
    multiple_boundaries: MultipleBoundaryStrategy,
    *,
    wall_fit: WallFit = "snap",
    point_regions: Sequence[Region] = (),
) -> AnnotationResult:
    """Convert napari shapes to AnnotationResult.

    Parameters
    ----------
    shapes : napari.layers.Shapes
        Shapes layer containing annotations.
    mode : {"environment", "regions", "both"}
        Annotation mode.
    bin_size : float or None
        Bin size for environment discretization.
    calibration : VideoCalibration or None
        Coordinate transform.
    simplify_tolerance : float or None
        Polygon simplification tolerance.
    multiple_boundaries : MultipleBoundaryStrategy
        How to handle multiple environment boundaries.
    wall_fit : {"snap", "split"}
        How drawn walls are fitted to the bins.
    point_regions : sequence of Region
        Point regions in pixels that the result holds beside the drawn ones.

    Returns
    -------
    AnnotationResult
        Result containing environment and regions.

    Raises
    ------
    ValueError
        If a drawn shape is invalid, or a drawn region has the name of a
        point region.

    """
    from neurospatial.annotation._napari_widget import get_annotation_data
    from neurospatial.annotation.converters import (
        _drafts_to_regions,
        env_from_boundary_region,
        shapes_to_walls_and_landmarks,
    )
    from neurospatial.landmarks import Landmarks
    from neurospatial.regions import Regions

    points = [
        _moved_point(
            region,
            region.name,
            None if calibration is None else calibration.transform_px_to_cm,
            "pixels" if calibration is None else "cm",
        )
        for region in point_regions
    ]

    # Get annotation data from shapes layer
    shapes_data, names, roles, shape_types = get_annotation_data(shapes)
    logger.debug(
        "Processing %d shapes: names=%s, roles=%s",
        len(shapes_data),
        names,
        roles,
    )

    # Handle empty annotations
    if not shapes_data:
        returned = (
            f"only the {len(points)} point region(s) you started with"
            if points
            else "empty result"
        )
        logger.debug("No annotations drawn, returning %s", returned)
        warnings.warn(
            f"No annotations were drawn. Returning {returned}.",
            UserWarning,
            stacklevel=3,  # Points to annotate_video() caller
        )
        return AnnotationResult(
            environment=None,
            regions=Regions(points),
            walls={},
            landmarks=Landmarks(),
            calibration=calibration,
        )

    from neurospatial.annotation._draft import polygon_drafts
    from neurospatial.annotation.converters import _validate_drawn_shapes

    _validate_drawn_shapes(shapes_data, names, roles, shape_types, calibration)
    walls, landmarks = shapes_to_walls_and_landmarks(
        shapes_data, names, roles, shape_types, calibration=calibration
    )
    # Convert the area shapes to regions
    regions, env_boundary, holes = _drafts_to_regions(
        polygon_drafts(shapes, shapes_data, names, roles),
        calibration=calibration,
        simplify_tolerance=simplify_tolerance,
        multiple_boundaries=multiple_boundaries,
    )

    taken = [point.name for point in points if point.name in regions]
    if taken:
        msg = (
            f"Region name(s) {taken} are already used by point regions passed in "
            "initial_regions, which the result keeps. Rename the drawn regions: "
            "select one, edit its name and press Enter."
        )
        raise ValueError(msg)
    regions = Regions([*regions.values(), *points])

    # Warn about mode mismatch: environment boundary drawn but mode="regions"
    if mode == "regions" and env_boundary is not None:
        warnings.warn(
            "An environment boundary was drawn but mode='regions' was specified. "
            "The boundary will be ignored. Use mode='both' or mode='environment' "
            "to include the boundary in the result.",
            UserWarning,
            stacklevel=3,
        )

    # Warn if holes exist but no environment boundary
    if holes and env_boundary is None:
        warnings.warn(
            f"{len(holes)} hole(s) were drawn but no environment boundary exists. "
            "Holes are only meaningful when an environment boundary is defined.",
            UserWarning,
            stacklevel=3,
        )

    # Build environment if requested and boundary exists
    environment = None
    if mode in ("environment", "both") and env_boundary is not None:
        assert bin_size is not None  # Validated earlier
        logger.debug("Building environment with bin_size=%s", bin_size)
        environment = env_from_boundary_region(
            env_boundary, bin_size, holes=holes, walls=walls, wall_fit=wall_fit
        )
        logger.debug(
            "Created environment with %d bins, attaching %d regions",
            environment.n_bins,
            len(regions),
        )
        # Attach regions and landmarks to environment
        environment = environment.with_regions(regions).with_landmarks(landmarks)

    logger.debug(
        "Annotation complete: environment=%s, regions=%d, walls=%d, landmarks=%d",
        "created" if environment else "None",
        len(regions),
        len(walls),
        len(landmarks),
    )
    return AnnotationResult(
        environment=environment,
        regions=regions,
        walls=walls,
        landmarks=landmarks,
        calibration=calibration,
    )

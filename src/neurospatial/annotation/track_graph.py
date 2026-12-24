"""Track graph annotation entry point.

This module provides the public API for interactive track graph annotation,
allowing users to build track graphs on video frames using napari.

The output integrates with `Environment.from_graph()` for creating 1D
linearized track environments.

Examples
--------
>>> # Annotate track graph on video frame
>>> from neurospatial.annotation import annotate_track_graph
>>> result = annotate_track_graph("maze.mp4")  # doctest: +SKIP
>>> env = result.to_environment(bin_size=2.0)  # doctest: +SKIP

>>> # With calibration for pixel-to-cm conversion
>>> from neurospatial.ops.transforms import VideoCalibration
>>> result = annotate_track_graph("maze.mp4", calibration=calib)  # doctest: +SKIP
>>> # node_positions now in cm

"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

# Re-export TrackGraphResult from helpers module for public API
from neurospatial._exceptions import _format_error
from neurospatial.annotation._track_helpers import (
    TrackGraphResult,
    prepare_track_graph_result,
)
from neurospatial.annotation._track_state import TrackBuilderState
from neurospatial.annotation._track_widget import (
    _clear_edge_preview,
    _handle_click,
    _handle_key,
    _sync_layers_from_state,
    create_track_widget,
    edge_paths,
    setup_track_layers,
)
from neurospatial.annotation.project import _checked_calibration

if TYPE_CHECKING:
    from napari.utils.events import Event
    from numpy.typing import NDArray

    from neurospatial.annotation._track_types import TrackGraphMode
    from neurospatial.ops.transforms import VideoCalibration

__all__ = [
    "TrackGraphResult",
    "annotate_track_graph",
]


def _apply_initial_edges(
    state: TrackBuilderState,
    initial_edges: list[tuple[int, int]],
) -> None:
    """Add caller-supplied ``initial_edges`` to ``state``.

    ``TrackBuilderState.add_edge`` returns ``False`` when an edge references a
    non-existent node, is a self-loop, or duplicates an existing edge. Such an
    entry raises rather than being dropped.

    Parameters
    ----------
    state : TrackBuilderState
        The builder state to add edges to.
    initial_edges : list of tuple of int
        Edge connections as ``(node_i, node_j)`` tuples.

    Raises
    ------
    ValueError
        If an edge references a non-existent node, is a self-loop, or
        duplicates an existing edge.
    """
    for node1, node2 in initial_edges:
        if not state.add_edge(node1, node2):
            msg = _format_error(
                f"Invalid initial edge ({node1}, {node2}).",
                why=f"edges must reference existing nodes (0..{len(state.nodes) - 1}), "
                "must not be self-loops, and must not duplicate an existing edge.",
                fix="remove or correct that entry in initial_edges.",
            )
            raise ValueError(msg)


def _same_paths(
    actual: list[NDArray[np.float64]], reference: list[NDArray[np.float64]]
) -> bool:
    """Whether layer paths equal the reference paths at layer precision.

    Shapes stores coordinates in its display dtype (currently float32).
    Comparing the exact representable endpoints still detects a one-ULP
    geometry edit without rejecting ordinary rounding.
    """
    return len(actual) == len(reference) and all(
        np.array_equal(path, np.asarray(ref, dtype=path.dtype))
        for path, ref in zip(actual, reference, strict=True)
    )


def annotate_track_graph(
    video_path: str | Path | None = None,
    *,
    image: NDArray[np.uint8] | None = None,
    frame_index: int = 0,
    calibration: VideoCalibration | None = None,
    initial_nodes: NDArray[np.float64] | None = None,
    initial_edges: list[tuple[int, int]] | None = None,
    initial_node_labels: list[str] | None = None,
) -> TrackGraphResult:
    """Launch interactive napari annotation to build a track graph.

    Opens a napari viewer with a video frame or image as background.
    Users can:

    - Click to add nodes (waypoints on the track)
    - Click two nodes to create edges (two-click pattern)
    - Delete nodes/edges as needed
    - Designate start node for linearization

    Parameters
    ----------
    video_path : str or Path, optional
        Path to video file. Extracts frame at frame_index.
        Either video_path or image must be provided.
    image : NDArray, optional
        Background image array (H, W, 3) RGB uint8.
        Use this for static images or pre-loaded frames.
        Either video_path or image must be provided.
    frame_index : int, default=0
        Which frame to extract from video (ignored if image provided).
    calibration : VideoCalibration, optional
        Pixel-to-cm transform. If provided, output coordinates are in cm. It
        must have been measured on frames of this size: its ``frame_size_px``
        is the (width, height) of the video frame or ``image``.
    initial_nodes : NDArray, optional
        Pre-existing node positions to display for editing.
        Shape: (n_nodes, 2) with (x, y) coordinates.
    initial_edges : list of tuple, optional
        Pre-existing edge connections as (node_i, node_j) tuples. Any entry
        that references a non-existent node, is a self-loop, or duplicates
        another edge is invalid and raises ``ValueError``.
    initial_node_labels : list of str, optional
        Labels for initial nodes (e.g., ["start", "junction", "goal"]).

    Returns
    -------
    TrackGraphResult
        Named tuple with track_graph, node_positions, edges, edge_order,
        edge_spacing, node_labels, start_node, and pixel_positions.

    Raises
    ------
    ValueError
        If neither video_path nor image is provided, if ``calibration`` was
        measured on another frame size, or if an entry of ``initial_edges`` is
        invalid.
    IndexError
        If frame_index is out of range for the video.
    ImportError
        If napari is not installed.
    FileNotFoundError
        If video_path does not exist.
    RuntimeError
        If the drawn graph cannot be saved, for example a single node, and the
        user discards it. The editor shows the problem first and lets the user
        keep editing.

    Warns
    -----
    UserWarning
        If the returned track is in separate pieces, or a node has no edge. The
        editor shows this first and lets the user keep editing.

    Examples
    --------
    >>> # From video file
    >>> from neurospatial.annotation import annotate_track_graph
    >>> result = annotate_track_graph("maze.mp4")  # doctest: +SKIP
    >>> env = result.to_environment(bin_size=2.0)  # doctest: +SKIP

    >>> # From static image
    >>> import numpy as np
    >>> img = np.zeros((480, 640, 3), dtype=np.uint8)
    >>> result = annotate_track_graph(image=img)  # doctest: +SKIP

    >>> # With calibration (convert pixels to cm)
    >>> from neurospatial.ops.transforms import VideoCalibration
    >>> result = annotate_track_graph("maze.mp4", calibration=calib)  # doctest: +SKIP
    >>> # node_positions now in cm

    Notes
    -----
    This function blocks until the napari viewer is closed. The viewer runs
    in the same Python process, and the function returns only after the user
    closes it (via the "Save and Close" button or window close).

    In a script, the call also waits for any other Qt window that is still
    open, such as another napari viewer: Qt's event loop ends with the last one.
    With ``%gui qt`` in IPython it waits only for its own window.

    Keyboard Shortcuts
    ^^^^^^^^^^^^^^^^^^
    Uses napari's default Points layer keybindings plus custom additions:

    **napari defaults:**
    - 2: Add mode (click to add nodes)
    - 3: Select mode (click to select, Delete to remove)
    - 4: Pan/Zoom mode

    **Custom additions:**
    - E: Edge mode (click two nodes to connect)
    - Shift+S: Set selected node as start
    - Ctrl+Z: Undo
    - Ctrl+Shift+Z: Redo
    - Escape: Cancel edge creation

    See Also
    --------
    TrackGraphResult : Result container with to_environment() method
    Environment.from_graph : Create Environment from track graph

    """
    # 1. Validate inputs
    if video_path is None and image is None:
        msg = (
            "Either video_path or image must be provided. "
            "Provide a video path to extract a frame, or pass an image array directly."
        )
        raise ValueError(
            msg,
        )

    # 2. Import napari (lazy to allow module to work without it)
    try:
        import napari
    except ImportError as e:
        msg = (
            "napari is required for interactive annotation. "
            "Install with: pip install napari[all]"
        )
        raise ImportError(
            msg,
        ) from e

    # 3. Load background image
    if video_path is not None:
        from neurospatial._video_io import _VideoReader

        video_path = Path(video_path)
        if not video_path.exists():
            msg = f"Video file not found: {video_path}"
            raise FileNotFoundError(msg)

        reader = _VideoReader(str(video_path))
        if frame_index >= reader.n_frames:
            msg = (
                f"Frame index {frame_index} is out of range for video '{video_path.name}'. "
                f"Video has {reader.n_frames} frames (indices 0-{reader.n_frames - 1})."
            )
            raise IndexError(
                msg,
            )
        frame = reader[frame_index]  # (H, W, 3) RGB uint8
    else:
        # image must be non-None since we validated at function start
        assert image is not None  # Help mypy understand the validation
        frame = image

    if calibration is not None:
        _checked_calibration(
            calibration,
            (frame.shape[1], frame.shape[0]),
            owner="annotate_track_graph",
        )

    # 4. Create napari viewer with video frame as bottom layer
    viewer = napari.Viewer(title="Track Graph Builder")
    viewer.add_image(frame, name="video_frame", rgb=True)

    # 5. Initialize state (with optional initial data)
    state = TrackBuilderState()
    if initial_nodes is not None:
        for i, pos in enumerate(initial_nodes):
            label = None
            if initial_node_labels is not None and i < len(initial_node_labels):
                label = initial_node_labels[i]
            state.add_node(float(pos[0]), float(pos[1]), label=label)

    if initial_edges is not None:
        _apply_initial_edges(state, initial_edges)

    # 6. Add track graph layers (edges, then nodes)
    edges_layer, nodes_layer = setup_track_layers(viewer)

    # 7. Add control widget
    # TrackGraphWidget is a wrapper class; pass the internal QWidget to napari
    widget = create_track_widget(
        viewer, edges_layer, nodes_layer, state, calibration=calibration
    )
    viewer.window.add_dock_widget(
        widget._widget,
        name="Track Graph Builder",
        area="right",
    )

    # 8. Sync napari layer changes back to state
    # When using napari's default "2" add mode, points are added directly to layer.data
    # We need to sync these back to our state so they persist.

    pending_removal: tuple[int, ...] = ()

    def _sync_layer_to_state(event: Event | None = None) -> None:
        """Apply completed native napari edits; ignore before-action events."""
        nonlocal pending_removal
        action = str(getattr(event, "action", ""))
        if action in {"adding", "changing", "removing"}:
            if action == "removing":
                pending_removal = tuple(getattr(event, "data_indices", ()))
            return
        new_nodes = [(float(col), float(row)) for row, col in nodes_layer.data]
        removed: tuple[int, ...] = ()
        if len(new_nodes) < len(state.nodes):
            indices = tuple(getattr(event, "data_indices", ()))
            # Native remove events identify the old rows. A data assignment
            # reports all remaining rows instead, so use the ordered survivors.
            if (
                action == "removed"
                and not pending_removal
                and len(indices) == len(state.nodes) - len(new_nodes)
            ):
                removed = indices
            elif pending_removal and len(pending_removal) == len(state.nodes) - len(
                new_nodes
            ):
                removed = pending_removal
            else:
                # Coordinate-only assignments carry no identities. Accept only
                # a unique ordered subsequence of the authoritative node list.
                earliest = []
                cursor = 0
                for node in new_nodes:
                    while cursor < len(state.nodes) and state.nodes[cursor] != node:
                        cursor += 1
                    if cursor == len(state.nodes):
                        break
                    earliest.append(cursor)
                    cursor += 1
                latest = []
                cursor = len(state.nodes) - 1
                for node in reversed(new_nodes):
                    while cursor >= 0 and state.nodes[cursor] != node:
                        cursor -= 1
                    if cursor < 0:
                        break
                    latest.append(cursor)
                    cursor -= 1
                if len(earliest) != len(new_nodes) or earliest != latest[::-1]:
                    pending_removal = ()
                    widget.sync_from_state()
                    msg = (
                        "Cannot identify surviving nodes in this data assignment. "
                        "Select nodes and use remove_selected() for deletion, or "
                        "move and delete nodes in separate edits."
                    )
                    raise ValueError(msg)
                surviving = set(earliest)
                removed = tuple(
                    i for i in range(len(state.nodes)) if i not in surviving
                )
        pending_removal = ()
        state._apply_node_edit(new_nodes, removed_indices=removed)
        widget.sync_from_state()

    # Connect to layer data change events
    nodes_layer.events.data.connect(_sync_layer_to_state)

    pending_edge_removal: tuple[int, ...] = ()

    def _sync_edges_to_state(event: Event | None = None) -> None:
        """Accept native deletion; restore edits that cannot represent graph edges."""
        nonlocal pending_edge_removal
        action = str(getattr(event, "action", ""))
        if action in {"adding", "changing", "removing"}:
            if action == "removing":
                pending_edge_removal = tuple(getattr(event, "data_indices", ()))
            return
        expected = edge_paths(state)
        removed = pending_edge_removal
        pending_edge_removal = ()
        if action == "removed" and not removed:
            removed = tuple(getattr(event, "data_indices", ()))
        # Preview paths carry no graph identity and never enter command history.
        deleted = tuple(index for index in removed if index < len(expected))
        survivors = [
            path for index, path in enumerate(expected) if index not in deleted
        ]
        preview_index = edges_layer.metadata.get("_track_preview_index")
        # Shape indices in a removal event refer to the old rows.
        if preview_index is not None and preview_index not in removed:
            preview_index -= sum(index < preview_index for index in removed)
        actual = [
            path
            for index, path in enumerate(edges_layer.data)
            if index != preview_index
        ]
        if deleted and action == "removed" and _same_paths(actual, survivors):
            state._delete_edges(deleted)
        elif not _same_paths(actual, expected):
            message = (
                "Track edges must connect node positions. Move nodes to change "
                "edge geometry, or use E to connect two nodes. The edge edit "
                "was restored."
            )
            viewer.status = message
        widget.sync_from_state()

    edges_layer.events.data.connect(_sync_edges_to_state)

    # Sync napari layer mode changes back to state
    def _sync_mode_to_state(
        event: Event | None = None,  # noqa: ARG001  # napari callback signature
    ) -> None:  # napari callback signature
        """Sync napari layer mode changes to TrackBuilderState."""
        # Pan/zoom has no mode of its own: it leaves the current one in place.
        native_modes: dict[str, TrackGraphMode] = {
            "add": "add_node",
            "select": "delete",  # Select mode is used for delete
        }
        new_mode = native_modes.get(nodes_layer.mode, state.mode)
        if new_mode != state.mode:
            widget.set_mode(new_mode)

    nodes_layer.events.mode.connect(_sync_mode_to_state)

    # 9. Setup keyboard shortcuts (only for things napari doesn't provide)
    # Work WITH napari's defaults:
    #   - 2 = Add mode (napari default for adding points)
    #   - 3 = Select mode (napari default for selecting/deleting)
    #   - 4 = Pan/Zoom mode (napari default)
    # Only add custom keybindings for functionality napari doesn't provide:
    #   - E = Edge mode (click two nodes to connect)
    #   - Ctrl+Z / Ctrl+Shift+Z = Undo/Redo
    #   - Shift+S = Set start node
    #   - Escape = Cancel edge creation

    # Mouse click handler for edge mode
    @nodes_layer.mouse_drag_callbacks.append  # type: ignore[misc, unused-ignore]
    def on_click(
        layer: Any,  # noqa: ARG001  # napari callback signature
        event: Any,  # napari callback signature
    ) -> None:  # napari callback signature  # napari callback signature
        """Handle mouse clicks for edge creation mode."""
        # Only handle single clicks (not drags) in add_edge mode
        if state.mode != "add_edge":
            return
        # Only respond to click (not drag)
        if event.type != "mouse_press":
            return

        # Get click position in data coordinates
        position = event.position
        _handle_click(state, nodes_layer, edges_layer, position)
        widget.sync_from_state()

        # Update status based on edge creation progress
        if state.edge_start_node is not None:
            viewer.status = f"Edge start: Node {state.edge_start_node} - click another node to connect"
        else:
            viewer.status = "Mode: Edge - click two nodes to connect (Escape to cancel)"

    @nodes_layer.bind_key("e", overwrite=True)  # type: ignore[misc, unused-ignore]
    def set_add_edge_mode(
        layer: Any,  # noqa: ARG001  # napari callback signature
    ) -> None:  # napari callback signature  # napari callback signature
        """Switch to edge mode - click two nodes to connect them."""
        widget.set_mode("add_edge")

    @viewer.bind_key("Control-z")  # type: ignore[misc, unused-ignore]
    def undo_action(viewer: Any) -> None:
        """Undo last action."""
        result = _handle_key(state, "Z", modifiers=["Control"])
        if result == "undo":
            _sync_layers_from_state(state, nodes_layer, edges_layer)
            widget.sync_from_state()
            viewer.status = "Undo"

    @viewer.bind_key("Control-Shift-z")  # type: ignore[misc, unused-ignore]
    def redo_action(viewer: Any) -> None:
        """Redo last undone action."""
        result = _handle_key(state, "Z", modifiers=["Control", "Shift"])
        if result == "redo":
            _sync_layers_from_state(state, nodes_layer, edges_layer)
            widget.sync_from_state()
            viewer.status = "Redo"

    @viewer.bind_key("Shift-s")  # type: ignore[misc, unused-ignore]
    def set_start_node(viewer: Any) -> None:
        """Set selected node as start."""
        # Get selected node from layer
        if len(nodes_layer.selected_data) == 1:
            selected_idx = next(iter(nodes_layer.selected_data))
            result = _handle_key(
                state,
                "S",
                modifiers=["Shift"],
                selected_node=selected_idx,
            )
            if result == "set_start":
                _sync_layers_from_state(state, nodes_layer, edges_layer)
                widget.sync_from_state()
                viewer.status = f"Node {selected_idx} set as start"
        else:
            viewer.status = "Select exactly one node first (press 3), then Shift+S"

    @viewer.bind_key("Escape")  # type: ignore[misc, unused-ignore]
    def cancel_edge(viewer: Any) -> None:
        """Cancel edge creation in progress."""
        result = _handle_key(state, "Escape")
        if result == "cancel":
            _clear_edge_preview(edges_layer)
            _sync_layers_from_state(state, nodes_layer, edges_layer)
            viewer.status = "Edge creation cancelled"

    # 10. Start in add mode (need to add nodes before connecting them)
    widget.set_mode("add_node")

    # Validate the complete result before the window closes.
    from neurospatial.annotation._session import run_annotation_session

    return run_annotation_session(
        viewer, partial(prepare_track_graph_result, state, calibration)
    )

"""Track graph builder widget and layer setup for napari.

This module provides napari layers and widgets for interactively building
track graphs on video frames. The track graph can be used with
`Environment.from_graph()` to create 1D linearized track environments.

Notes
-----
This module requires napari to be installed. All napari-dependent code
is imported lazily to allow the rest of the annotation module to work
without napari.

"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    import napari
    from napari.layers import Points, Shapes
    from numpy.typing import NDArray

    from neurospatial.annotation._track_state import TrackBuilderState
    from neurospatial.annotation._track_types import TrackGraphMode
    from neurospatial.ops.transforms import VideoCalibration


# =============================================================================
# Colorblind-Safe Color Palette
# =============================================================================
# Based on Tab10 colormap, verified for colorblind accessibility
# See: https://jfly.uni-koeln.de/color/

NODE_COLOR: str = "#1f77b4"
"""Blue - Default color for track nodes."""

EDGE_COLOR: str = "#ff7f0e"
"""Orange - Color for track edges."""

START_NODE_COLOR: str = "#2ca02c"
"""Green - Color for the designated start node."""

SELECTED_COLOR: str = "#d62728"
"""Red - Highlight color for selected items."""

PREVIEW_COLOR: str = "#7f7f7f"
"""Gray - Color for edge preview line (dashed)."""


# =============================================================================
# Layer Setup
# =============================================================================


def setup_track_layers(viewer: napari.Viewer) -> tuple[Shapes, Points]:
    """Create napari layers for track graph annotation.

    Creates two layers in the viewer:
    1. Shapes layer for track edges (middle z-order)
    2. Points layer for track nodes (top z-order, interactive)

    The layers are ordered so that nodes are on top and clickable,
    while edges appear below for visual clarity.

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer instance to add layers to.

    Returns
    -------
    edges_layer : napari.layers.Shapes
        Shapes layer for drawing track edges as paths.
    nodes_layer : napari.layers.Points
        Points layer for placing track nodes.

    Examples
    --------
    >>> import napari
    >>> viewer = napari.Viewer()  # doctest: +SKIP
    >>> edges, nodes = setup_track_layers(viewer)  # doctest: +SKIP
    >>> nodes.add([[100, 100], [200, 150]])  # Add waypoints  # doctest: +SKIP
    >>> edges.add_paths([[[100, 100], [200, 150]]])  # Connect them  # doctest: +SKIP

    """
    # Edges layer (middle - below nodes for clickability)
    # Uses Shapes with path type for line segments between nodes
    edges_layer = viewer.add_shapes(
        name="Track Edges",
        shape_type="path",
        edge_color=EDGE_COLOR,
        edge_width=3,
    )

    # Nodes layer (top - interactive, clickable)
    # Points layer for track waypoints
    # Use border_width_is_relative=False for absolute pixel border widths
    nodes_layer = viewer.add_points(
        name="Track Nodes",
        size=15,
        face_color=NODE_COLOR,
        border_color="white",
        border_width=2,
        border_width_is_relative=False,
    )

    # Make selection more prominent (bright yellow border, thicker)
    nodes_layer.current_border_color = "yellow"
    nodes_layer.current_border_width = 4

    return edges_layer, nodes_layer


# =============================================================================
# Constants
# =============================================================================

# Size constants for nodes
DEFAULT_NODE_SIZE: float = 15.0
"""Default size for track nodes in pixels."""

START_NODE_SIZE: float = 20.0
"""Larger size for start node (for visibility)."""

# Click detection threshold
CLICK_THRESHOLD: float = 20.0
"""Distance threshold for detecting clicks on nodes (pixels)."""

# Per editor mode: the napari mode of the nodes layer in which a click does what
# the mode says, and the message shown on entering it. In "pan_zoom" napari itself
# does nothing with a click, which leaves it to the editor's own edge handler.
_MODES: dict[TrackGraphMode, tuple[str, str]] = {
    "add_node": ("add", "Mode: Add - click to place nodes (press E to connect them)"),
    "add_edge": (
        "pan_zoom",
        "Mode: Edge - click a node to start, then another to connect",
    ),
    "delete": ("select", "Mode: Delete - select nodes, then press Delete"),
}


# =============================================================================
# Color Utilities
# =============================================================================


def _hex_to_rgba(hex_color: str) -> np.ndarray:
    """Convert hex color string to RGBA array.

    Parameters
    ----------
    hex_color : str
        Hex color string (e.g., "#1f77b4" or "#1f77b4ff").

    Returns
    -------
    np.ndarray
        RGBA array with values in [0, 1], shape (4,).

    """
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 6:
        r = int(hex_color[0:2], 16) / 255.0
        g = int(hex_color[2:4], 16) / 255.0
        b = int(hex_color[4:6], 16) / 255.0
        a = 1.0
    elif len(hex_color) == 8:
        r = int(hex_color[0:2], 16) / 255.0
        g = int(hex_color[2:4], 16) / 255.0
        b = int(hex_color[4:6], 16) / 255.0
        a = int(hex_color[6:8], 16) / 255.0
    else:
        msg = f"Invalid hex color: {hex_color}"
        raise ValueError(msg)
    return np.array([r, g, b, a], dtype=np.float64)


# =============================================================================
# Layer Synchronization
# =============================================================================


def edge_paths(state: TrackBuilderState) -> list[NDArray[np.float64]]:
    """Return each edge as a napari ``(row, col)`` path between its two nodes."""
    return [
        np.array([state.nodes[a][::-1], state.nodes[b][::-1]], dtype=np.float64)
        for a, b in state.edges
    ]


def _sync_layers_from_state(
    state: TrackBuilderState,
    nodes_layer: Points,
    edges_layer: Shapes,
) -> None:
    """Synchronize napari layers with TrackBuilderState.

    Updates the nodes and edges layers to reflect the current state.
    The start node is highlighted with a different color and larger size.

    Parameters
    ----------
    state : TrackBuilderState
        The current state containing nodes and edges.
    nodes_layer : napari.layers.Points
        The Points layer for track nodes.
    edges_layer : napari.layers.Shapes
        The Shapes layer for track edges.

    Notes
    -----
    Coordinates are converted from state (x, y) format to napari (row, col)
    format by swapping axes: napari uses (y, x) ordering.

    """
    # State is authoritative during redraws, including widget edits and undo.
    edges_layer.metadata.pop("_track_preview_index", None)
    if len(nodes_layer.data) != len(state.nodes):
        # Nodes were renumbered, so a selected number may now be another node.
        nodes_layer.selected_data = set()
    with nodes_layer.events.data.blocker(), edges_layer.events.data.blocker():
        # Convert state nodes (x, y) to napari (row, col) = (y, x)
        if state.nodes:
            # Stack as (row, col) = (y, x)
            node_data = np.array([(y, x) for x, y in state.nodes], dtype=np.float64)

            # Build per-node colors (as RGBA arrays) and sizes
            n_nodes = len(state.nodes)
            node_rgba = _hex_to_rgba(NODE_COLOR)
            start_rgba = _hex_to_rgba(START_NODE_COLOR)

            # Create color array (n_nodes, 4)
            face_colors = np.tile(node_rgba, (n_nodes, 1))
            sizes = np.full(n_nodes, DEFAULT_NODE_SIZE, dtype=np.float64)

            # Highlight start node
            if state.start_node is not None and 0 <= state.start_node < n_nodes:
                face_colors[state.start_node] = start_rgba
                sizes[state.start_node] = START_NODE_SIZE

            # Build node labels for hover text
            node_labels = []
            for i in range(n_nodes):
                label = f"Node {i}"
                if i < len(state.node_labels) and state.node_labels[i]:
                    label += f" ({state.node_labels[i]})"
                if i == state.start_node:
                    label += " [START]"
                node_labels.append(label)

            # Update nodes layer
            nodes_layer.data = node_data
            nodes_layer.face_color = face_colors
            nodes_layer.size = sizes

            # Set features for hover info (shown in status bar)
            nodes_layer.features = {"label": node_labels}

            # Set text to show node IDs on the points
            nodes_layer.text = {
                "string": "{label}",
                "size": 10,
                "color": "white",
                "anchor": "upper_left",
            }
        else:
            # Clear nodes layer
            nodes_layer.data = np.empty((0, 2), dtype=np.float64)
            nodes_layer.features = {}
            nodes_layer.text = None

        # Convert edges to paths for shapes layer
        if state.edges and state.nodes:
            paths = edge_paths(state)
            edge_labels = [
                f"Edge {i}: {n1} → {n2}" for i, (n1, n2) in enumerate(state.edges)
            ]

            if paths:
                # Clear and re-add all paths
                edges_layer.data = []
                edges_layer.add_paths(paths)

                # Set features for hover info (shown in status bar)
                edges_layer.features = {"label": edge_labels}
            else:
                edges_layer.data = []
                edges_layer.features = {}
        else:
            # Clear edges layer
            edges_layer.data = []
            edges_layer.features = {}


# =============================================================================
# Click Handlers
# =============================================================================


def _handle_click(
    state: TrackBuilderState,
    nodes_layer: Points,
    edges_layer: Shapes,
    position: tuple[float, float],
    threshold: float = CLICK_THRESHOLD,
) -> None:
    """Handle mouse click based on current mode.

    In add_node mode: adds a new node at the click position.
    In delete mode: deletes the nearest node within threshold.
    In add_edge mode: implements two-click edge creation pattern.

    Parameters
    ----------
    state : TrackBuilderState
        The current state to modify.
    nodes_layer : napari.layers.Points
        The Points layer for track nodes.
    edges_layer : napari.layers.Shapes
        The Shapes layer for track edges.
    position : tuple[float, float]
        Click position as (row, col) in napari coordinates.
    threshold : float, optional
        Distance threshold for node detection (default: CLICK_THRESHOLD).

    """
    # Convert napari (row, col) to state (x, y)
    row, col = position
    x, y = col, row  # Swap: x = col, y = row

    if state.mode == "add_node":
        state.add_node(x, y)
        _sync_layers_from_state(state, nodes_layer, edges_layer)

    elif state.mode == "delete":
        nearest_idx = state.find_nearest_node(x, y, threshold)
        if nearest_idx is not None:
            state.delete_node(nearest_idx)
            _sync_layers_from_state(state, nodes_layer, edges_layer)

    elif state.mode == "add_edge":
        # Find nearest node to click position
        nearest_idx = state.find_nearest_node(x, y, threshold)

        if nearest_idx is None:
            # Click away from any node - do nothing
            return

        if state.edge_start_node is None:
            # First click - select start node for edge
            state.edge_start_node = nearest_idx
        else:
            # Second click - create edge
            if state.edge_start_node != nearest_idx:
                # Different node - create edge
                state.add_edge(state.edge_start_node, nearest_idx)
            # Clear edge start regardless (even for self-loop attempt)
            state.edge_start_node = None
            _clear_edge_preview(edges_layer)
            _sync_layers_from_state(state, nodes_layer, edges_layer)


# =============================================================================
# Edge Preview
# =============================================================================


def _show_edge_preview(
    state: TrackBuilderState,
    edges_layer: Shapes,
    cursor_position: tuple[float, float],
) -> None:
    """Show preview line from edge start node to cursor position.

    Parameters
    ----------
    state : TrackBuilderState
        The current state containing edge_start_node.
    edges_layer : napari.layers.Shapes
        The Shapes layer to add preview to.
    cursor_position : tuple[float, float]
        Current cursor position as (row, col) in napari coordinates.

    """
    if state.edge_start_node is None or state.edge_start_node >= len(state.nodes):
        return

    # Get start node position
    x1, y1 = state.nodes[state.edge_start_node]
    # Convert to napari (row, col)
    start_point = [y1, x1]

    # End point is cursor position (already in napari coords)
    end_point = list(cursor_position)

    # Create preview path
    preview_path = np.array([start_point, end_point], dtype=np.float64)

    # Remove previous preview if exists
    _clear_edge_preview(edges_layer)

    # Add new preview path with preview color
    with edges_layer.events.data.blocker():
        edges_layer.add_paths([preview_path], edge_color=PREVIEW_COLOR)
    edges_layer.metadata["_track_preview_index"] = len(edges_layer.data) - 1


def _clear_edge_preview(edges_layer: Shapes) -> None:
    """Remove the edge preview line from the edges layer.

    Parameters
    ----------
    edges_layer : napari.layers.Shapes
        The Shapes layer containing the preview.

    """
    preview_index = edges_layer.metadata.pop("_track_preview_index", None)
    if preview_index is not None and preview_index < len(edges_layer.data):
        with edges_layer.events.data.blocker():
            edges_layer.data = [
                path
                for index, path in enumerate(edges_layer.data)
                if index != preview_index
            ]


# =============================================================================
# Edge Creation Cancel
# =============================================================================


def _cancel_edge_creation(state: TrackBuilderState) -> None:
    """Cancel in-progress edge creation.

    Parameters
    ----------
    state : TrackBuilderState
        The current state to modify.

    """
    state.edge_start_node = None


# =============================================================================
# 1D Preview
# =============================================================================


def _show_1d_preview(
    state: TrackBuilderState,
    show: bool = True,
    *,
    calibration: VideoCalibration | None = None,
) -> Any | None:
    """Show a 1D linearized preview of the track graph.

    Creates a matplotlib figure showing how the track will appear after
    linearization, using the current edge order and spacing settings.

    Parameters
    ----------
    state : TrackBuilderState
        The current state containing nodes, edges, and linearization settings.
    show : bool, optional
        If True, calls plt.show() to display immediately. Default is True.

    Returns
    -------
    matplotlib.axes.Axes or None
        The axes object containing the plot, or None if the state is invalid
        (needs at least 2 nodes and 1 edge).

    Notes
    -----
    Uses `track_linearization.plot_graph_as_1D()` for visualization.
    Respects `edge_order_override` and `edge_spacing_override` if set.

    """
    import matplotlib.pyplot as plt

    # Validate state has enough data for a preview
    if len(state.nodes) < 2 or len(state.edges) < 1:
        return None

    from neurospatial.annotation._track_helpers import build_track_graph_result

    result = build_track_graph_result(state, calibration)
    track_graph = result.track_graph
    edge_order = result.edge_order
    edge_spacing = result.edge_spacing

    # Import and use track_linearization plotting
    try:
        from track_linearization import plot_graph_as_1D
    except ImportError:
        # Fallback if track_linearization not available
        _fig, ax = plt.subplots(figsize=(10, 2))
        ax.text(
            0.5,
            0.5,
            "track_linearization not installed",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        if show:
            plt.show()
        return ax

    # Create the 1D preview plot
    return plot_graph_as_1D(
        track_graph,
        edge_order=edge_order,
        edge_spacing=edge_spacing,
        draw_edge_labels=True,
        figsize=(10, 2),
        show=show,
    )


def _can_preview(state: TrackBuilderState) -> bool:
    """Check if state has enough data to show a preview.

    Parameters
    ----------
    state : TrackBuilderState
        The current state to check.

    Returns
    -------
    bool
        True if state has at least 2 nodes and 1 edge.

    """
    return len(state.nodes) >= 2 and len(state.edges) >= 1


# =============================================================================
# Keyboard Shortcuts
# =============================================================================


def _handle_key(
    state: TrackBuilderState,
    key: str,
    modifiers: Sequence[str] | None = None,
    selected_node: int | None = None,
) -> str | None:
    """Handle keyboard shortcut.

    Parameters
    ----------
    state : TrackBuilderState
        The current state to modify.
    key : str
        The key pressed ("Z", "S" or "Escape").
    modifiers : Sequence[str], optional
        Modifier keys held (e.g., ["Control"], ["Control", "Shift"]).
    selected_node : int, optional
        Index of currently selected node (for Shift+S).

    Returns
    -------
    str or None
        Action taken: "undo", "redo", "cancel", "set_start", or None.

    """
    if modifiers is None:
        modifiers = []

    key_upper = key.upper()
    has_control = "Control" in modifiers
    has_shift = "Shift" in modifiers

    # Undo/Redo (Ctrl+Z, Ctrl+Shift+Z)
    if key_upper == "Z" and has_control:
        if has_shift:
            state.redo()
            return "redo"
        state.undo()
        return "undo"

    # Cancel (Escape)
    if key == "Escape":
        _cancel_edge_creation(state)
        return "cancel"

    # Set start node (Shift+S)
    if (
        key_upper == "S"
        and has_shift
        and not has_control
        and selected_node is not None
        and 0 <= selected_node < len(state.nodes)
    ):
        state.set_start_node(selected_node)
        return "set_start"

    return None


# =============================================================================
# Control Widget
# =============================================================================


def create_track_widget(
    viewer: napari.Viewer,
    edges_layer: Shapes,
    nodes_layer: Points,
    state: TrackBuilderState,
    *,
    calibration: VideoCalibration | None = None,
) -> TrackGraphWidget:
    """Create the track graph builder control widget.

    Creates a Qt widget with controls for building track graphs interactively.
    The widget includes:

    - Mode selector (add_node, add_edge, delete)
    - Node and edge list views
    - Node label input
    - Set Start Node button
    - Delete buttons
    - Validation status
    - Save and Close button
    - Help text panel

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer instance.
    edges_layer : napari.layers.Shapes
        The Shapes layer for track edges.
    nodes_layer : napari.layers.Points
        The Points layer for track nodes.
    state : TrackBuilderState
        The shared state object (modified in place by handlers).
    calibration : VideoCalibration, optional
        Pixel-to-centimeter transform for the result, preview and gap units.
        None keeps pixel coordinates.

    Returns
    -------
    TrackGraphWidget
        The control widget (QWidget subclass).

    Examples
    --------
    >>> import napari  # doctest: +SKIP
    >>> viewer = napari.Viewer()  # doctest: +SKIP
    >>> edges, nodes = setup_track_layers(viewer)  # doctest: +SKIP
    >>> state = TrackBuilderState()  # doctest: +SKIP
    >>> widget = create_track_widget(viewer, edges, nodes, state)  # doctest: +SKIP
    >>> viewer.window.add_dock_widget(widget)  # doctest: +SKIP

    """
    return TrackGraphWidget(
        viewer, edges_layer, nodes_layer, state, calibration=calibration
    )


class TrackGraphWidget:
    """Control widget for track graph annotation.

    This class wraps a Qt widget and provides the interface for
    interacting with the track graph builder.

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer instance.
    edges_layer : napari.layers.Shapes
        The Shapes layer for track edges.
    nodes_layer : napari.layers.Points
        The Points layer for track nodes.
    state : TrackBuilderState
        The shared state object.
    calibration : VideoCalibration, optional
        Pixel-to-centimeter transform for the result, preview and gap units.
        None keeps pixel coordinates.

    """

    def __init__(
        self,
        viewer: napari.Viewer,
        edges_layer: Shapes,
        nodes_layer: Points,
        state: TrackBuilderState,
        *,
        calibration: VideoCalibration | None = None,
    ) -> None:
        from qtpy.QtWidgets import (
            QComboBox,
            QDoubleSpinBox,
            QGroupBox,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QListWidget,
            QPushButton,
            QVBoxLayout,
            QWidget,
        )

        self._viewer = viewer
        self._edges_layer = edges_layer
        self._nodes_layer = nodes_layer
        self._state = state
        self._saved = False
        self._calibration = calibration

        # Create main widget
        self._widget = QWidget()
        layout = QVBoxLayout()
        layout.setSpacing(4)  # Tighter spacing
        self._widget.setLayout(layout)

        # Workflow hint - step by step guidance
        workflow_label = QLabel(
            "<b>1.</b> Click to add nodes at track waypoints<br>"
            "<b>2.</b> Press <b>E</b> and click nodes to connect them<br>"
            "<b>3.</b> Select a node and click <b>Set as Start</b>",
        )
        workflow_label.setStyleSheet(
            "color: #333; background-color: #f8f8f8; "
            "padding: 6px; border-radius: 3px; font-size: 12px;",
        )
        layout.addWidget(workflow_label)

        # Mode selector (inline, no group box)
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("Mode:"))
        self._mode_combo = QComboBox()
        self._mode_combo.addItems(["add_node", "add_edge", "delete"])
        self._mode_combo.setCurrentText(state.mode)
        self._mode_combo.currentTextChanged.connect(self.set_mode)
        # Choosing the mode already shown ends panning (key 4), so it counts too.
        self._mode_combo.textActivated.connect(self.set_mode)
        self._mode_combo.setToolTip(
            "add_node: Click to place nodes\n"
            "add_edge: Click two nodes to connect\n"
            "delete: Select and delete nodes/edges",
        )
        mode_layout.addWidget(self._mode_combo)
        mode_layout.addStretch()
        layout.addLayout(mode_layout)

        # Contextual help - changes based on current mode
        self._contextual_help = QLabel("Click on the image to place nodes.")
        self._contextual_help.setWordWrap(True)
        self._contextual_help.setStyleSheet(
            "background-color: #e8f4fd; color: #1a5490; padding: 8px; "
            "border-radius: 4px; font-size: 12px; border: 1px solid #b8d4e8;",
        )
        layout.addWidget(self._contextual_help)

        # Hidden status label (kept for API compatibility but not shown)
        self._status_label = QLabel(f"Mode: {state.mode}")
        self._status_label.hide()

        # Node list group
        node_group = QGroupBox("Nodes")
        node_layout = QVBoxLayout()
        node_group.setLayout(node_layout)

        self._node_combo = QComboBox()
        self._node_combo.currentIndexChanged.connect(self._on_node_selected)
        nodes_layer.selected_data.events.items_changed.connect(
            self._show_node_selected_on_image
        )
        node_layout.addWidget(self._node_combo)

        # Node label input
        label_layout = QHBoxLayout()
        self._label_input = QLineEdit()
        self._label_input.setPlaceholderText("Node label...")
        label_layout.addWidget(self._label_input)

        self._apply_label_btn = QPushButton("Apply Label")
        self._apply_label_btn.setToolTip(
            "Name the selected node (e.g., 'start', 'goal')",
        )
        self._apply_label_btn.clicked.connect(self._on_apply_label)
        label_layout.addWidget(self._apply_label_btn)
        node_layout.addLayout(label_layout)

        # Node buttons
        node_btn_layout = QHBoxLayout()

        self._set_start_btn = QPushButton("Set as Start")
        self._set_start_btn.setToolTip(
            "Mark this node as the start for linearization (Shift+S)",
        )
        self._set_start_btn.clicked.connect(self._on_set_start)
        node_btn_layout.addWidget(self._set_start_btn)

        self._delete_node_btn = QPushButton("Delete Node")
        self._delete_node_btn.setToolTip("Remove the selected node and its edges")
        self._delete_node_btn.clicked.connect(self._on_delete_node)
        node_btn_layout.addWidget(self._delete_node_btn)

        node_layout.addLayout(node_btn_layout)
        layout.addWidget(node_group)

        # Edge list group
        edge_group = QGroupBox("Edges")
        edge_layout = QVBoxLayout()
        edge_group.setLayout(edge_layout)

        self._edge_combo = QComboBox()
        self._edge_combo.currentIndexChanged.connect(self._on_edge_selected)
        edge_layout.addWidget(self._edge_combo)

        self._delete_edge_btn = QPushButton("Delete Edge")
        self._delete_edge_btn.setToolTip("Remove the selected edge connection")
        self._delete_edge_btn.clicked.connect(self._on_delete_edge)
        edge_layout.addWidget(self._delete_edge_btn)

        layout.addWidget(edge_group)

        # Edge Order group (collapsible - advanced feature)
        # A checkable QGroupBox only *disables* its children when unchecked; to
        # get a real collapse we hold all advanced controls in a container widget
        # whose visibility we toggle, so unchecking hides them rather than
        # leaving them visible-but-greyed-out.
        edge_order_group = QGroupBox("Edge Order (Advanced)")
        edge_order_group.setCheckable(True)
        edge_order_group.setChecked(False)  # Collapsed by default
        edge_order_group.setToolTip(
            "Advanced: reorder edges and set spacing for 1D linearization",
        )
        edge_order_group_layout = QVBoxLayout()
        edge_order_group.setLayout(edge_order_group_layout)

        edge_order_content = QWidget()
        edge_order_layout = QVBoxLayout()
        edge_order_layout.setContentsMargins(0, 0, 0, 0)
        edge_order_content.setLayout(edge_order_layout)
        edge_order_group_layout.addWidget(edge_order_content)

        # Edge order list widget
        self._edge_order_list = QListWidget()
        self._edge_order_list.setMaximumHeight(80)  # Compact
        self._edge_order_list.currentRowChanged.connect(self._show_selected_gap)
        edge_order_layout.addWidget(self._edge_order_list)

        # Move buttons
        move_btn_layout = QHBoxLayout()

        self._move_up_btn = QPushButton("▲")
        self._move_up_btn.setMaximumWidth(40)
        # Icon-only button: expose an accessible name and tooltip so the
        # control is identifiable to screen readers and on hover.
        self._move_up_btn.setToolTip("Move the selected edge earlier in the order")
        self._move_up_btn.setAccessibleName("Move edge up")
        self._move_up_btn.clicked.connect(self._on_move_up)
        move_btn_layout.addWidget(self._move_up_btn)

        self._move_down_btn = QPushButton("▼")
        self._move_down_btn.setMaximumWidth(40)
        self._move_down_btn.setToolTip("Move the selected edge later in the order")
        self._move_down_btn.setAccessibleName("Move edge down")
        self._move_down_btn.clicked.connect(self._on_move_down)
        move_btn_layout.addWidget(self._move_down_btn)

        self._reset_to_auto_btn = QPushButton("Auto")
        self._reset_to_auto_btn.clicked.connect(self._on_reset_to_auto)
        move_btn_layout.addWidget(self._reset_to_auto_btn)

        move_btn_layout.addStretch()
        edge_order_layout.addLayout(move_btn_layout)

        # Edge spacing input
        spacing_layout = QHBoxLayout()
        self._spacing_label = QLabel()
        spacing_layout.addWidget(self._spacing_label)

        self._edge_spacing_spin = QDoubleSpinBox()
        self._edge_spacing_spin.setRange(0.0, 1000.0)
        self._edge_spacing_spin.setDecimals(1)
        self._edge_spacing_spin.setSingleStep(1.0)
        self._edge_spacing_spin.setValue(0.0)
        spacing_layout.addWidget(self._edge_spacing_spin)

        self._apply_spacing_btn = QPushButton("Set")
        self._apply_spacing_btn.setMaximumWidth(40)
        self._apply_spacing_btn.clicked.connect(self._on_apply_spacing)
        spacing_layout.addWidget(self._apply_spacing_btn)

        edge_order_layout.addLayout(spacing_layout)

        # Real collapse: hide/show the advanced controls with the group's
        # checkbox instead of leaving them visible-but-disabled when unchecked.
        edge_order_content.setVisible(edge_order_group.isChecked())
        edge_order_group.toggled.connect(edge_order_content.setVisible)

        layout.addWidget(edge_order_group)

        # Preview button
        self._preview_btn = QPushButton("Preview 1D")
        self._preview_btn.setToolTip("Show how the track will be linearized")
        self._preview_btn.clicked.connect(self._on_preview)
        layout.addWidget(self._preview_btn)

        # Validation status (compact)
        self._validation_label = QLabel("")
        self._validation_label.setWordWrap(True)
        layout.addWidget(self._validation_label)

        # Save and Close button - prominent
        self._save_btn = QPushButton("✓ Save and Close")
        self._save_btn.setToolTip("Save track graph and close the viewer")
        self._save_btn.setStyleSheet("font-weight: bold; padding: 8px;")
        self._save_btn.clicked.connect(self._on_save)
        layout.addWidget(self._save_btn)

        # Initial sync
        self.sync_from_state()

    # -------------------------------------------------------------------------
    # Properties for test access
    # -------------------------------------------------------------------------

    @property
    def mode_selector(self) -> _ModeSelector:
        """Mode selector accessor for tests."""
        return _ModeSelector(self._mode_combo)

    @property
    def node_list(self) -> _NodeList:
        """Node list accessor for tests."""
        return _NodeList(self._node_combo, self._state)

    @property
    def edge_list(self) -> _EdgeList:
        """Edge list accessor for tests."""
        return _EdgeList(self._edge_combo, self._state)

    @property
    def status_label(self) -> _StatusLabel:
        """Status label accessor for tests."""
        return _StatusLabel(self._status_label)

    @property
    def set_start_button(self) -> _Button:
        """Set start button accessor for tests."""
        return _Button(self._set_start_btn)

    @property
    def delete_node_button(self) -> _Button:
        """Delete node button accessor for tests."""
        return _Button(self._delete_node_btn)

    @property
    def delete_edge_button(self) -> _Button:
        """Delete edge button accessor for tests."""
        return _Button(self._delete_edge_btn)

    @property
    def node_label_input(self) -> _LineEdit:
        """Node label input accessor for tests."""
        return _LineEdit(self._label_input)

    @property
    def apply_label_button(self) -> _Button:
        """Apply label button accessor for tests."""
        return _Button(self._apply_label_btn)

    @property
    def edge_order_list(self) -> _EdgeOrderList:
        """Edge order list accessor for tests."""
        return _EdgeOrderList(self._edge_order_list, self._state, self)

    @property
    def move_up_button(self) -> _Button:
        """Move up button accessor for tests."""
        return _Button(self._move_up_btn)

    @property
    def move_down_button(self) -> _Button:
        """Move down button accessor for tests."""
        return _Button(self._move_down_btn)

    @property
    def reset_to_auto_button(self) -> _Button:
        """Reset to auto button accessor for tests."""
        return _Button(self._reset_to_auto_btn)

    @property
    def edge_spacing_input(self) -> _EdgeSpacingInput:
        """Edge spacing input accessor for tests."""
        return _EdgeSpacingInput(self._edge_spacing_spin, self._state)

    @property
    def apply_edge_spacing_button(self) -> _Button:
        """Apply edge spacing button accessor for tests."""
        return _Button(self._apply_spacing_btn)

    @property
    def preview_button(self) -> _PreviewButton:
        """Preview Linearization button accessor for tests."""
        return _PreviewButton(self._preview_btn, self._state)

    # -------------------------------------------------------------------------
    # QWidget compatibility
    # -------------------------------------------------------------------------

    def findChildren(self, type_: type, name: str | None = None) -> Any:  # noqa: N802
        """Proxy to underlying widget's findChildren."""
        return self._widget.findChildren(type_, name)

    def __getattr__(self, name: str) -> Any:
        """Proxy attribute access to underlying widget."""
        return getattr(self._widget, name)

    # -------------------------------------------------------------------------
    # Event handlers
    # -------------------------------------------------------------------------

    def set_mode(self, mode: TrackGraphMode) -> None:
        """Enter a mode, so that the next click on the image does what it says.

        The dropdown, the E key and napari's own mode keys and buttons all come
        here. A half-made edge is dropped.
        """
        layer_mode, message = _MODES[mode]
        # Set first: the layer's mode event reads it back.
        self._state.mode = mode
        self._state.edge_start_node = None
        # Clicks and the E key reach only the active layer.
        self._viewer.layers.selection.active = self._nodes_layer
        self._nodes_layer.mode = layer_mode
        self.sync_from_state()
        self._viewer.status = message

    def _on_node_selected(self, idx: int) -> None:
        """Handle node selection in dropdown - highlight in viewer."""
        if idx >= 0 and idx < len(self._state.nodes):
            # napari highlights the selection in every mode, so keep the mode.
            self._nodes_layer.selected_data = {idx}

    def _show_node_selected_on_image(self, _event: Any = None) -> None:
        """Name a node selected on the image in the dropdown the buttons use."""
        combo = self._node_combo
        selected = {i for i in self._nodes_layer.selected_data if i < combo.count()}
        if selected and combo.currentIndex() not in selected:
            combo.blockSignals(True)
            combo.setCurrentIndex(min(selected))
            combo.blockSignals(False)

    def _on_edge_selected(self, idx: int) -> None:
        """Handle edge selection in dropdown - highlight in viewer."""
        if idx >= 0 and idx < len(self._state.edges):
            # Select the edge in napari's Shapes layer
            self._edges_layer.selected_data = {idx}
            # Also switch to select mode so user can see selection clearly
            self._edges_layer.mode = "select"

    def _on_set_start(self) -> None:
        """Handle Set as Start button click."""
        idx = self._node_combo.currentIndex()
        if idx >= 0 and idx < len(self._state.nodes):
            self._state.set_start_node(idx)
            self.sync_from_state()

    def _on_delete_node(self) -> None:
        """Handle Delete Node button click."""
        idx = self._node_combo.currentIndex()
        if idx >= 0 and idx < len(self._state.nodes):
            self._state.delete_node(idx)
            self.sync_from_state()

    def _on_delete_edge(self) -> None:
        """Handle Delete Edge button click."""
        idx = self._edge_combo.currentIndex()
        if idx >= 0 and idx < len(self._state.edges):
            self._state.delete_edge(idx)
            self.sync_from_state()

    def _on_apply_label(self) -> None:
        """Handle Apply Label button click."""
        idx = self._node_combo.currentIndex()
        if idx >= 0 and idx < len(self._state.nodes):
            label = self._label_input.text()
            self._state._set_node_label(idx, label)
            self.sync_from_state()

    def _on_save(self) -> None:
        """Handle Save and Close button click."""
        if self.try_save():
            self._viewer.window._qt_window.close()

    def _on_move_up(self) -> None:
        """Handle Move Up button click."""
        idx = self._edge_order_list.currentRow()
        if idx > 0:
            self._move_edge_order_item(idx, idx - 1)

    def _on_move_down(self) -> None:
        """Handle Move Down button click."""
        idx = self._edge_order_list.currentRow()
        if idx >= 0 and idx < self._edge_order_list.count() - 1:
            self._move_edge_order_item(idx, idx + 1)

    def _move_edge_order_item(self, from_idx: int, to_idx: int) -> None:
        """Move edge order item from one position to another."""
        # Get current edge order (compute if needed)
        current_order = self._get_current_edge_order()
        if len(current_order) <= 1:
            return

        # Swap items
        item = current_order.pop(from_idx)
        current_order.insert(to_idx, item)

        # Update state with manual override
        self._state.set_edge_order(current_order)
        self.sync_from_state()
        self._edge_order_list.setCurrentRow(to_idx)

    def _get_current_edge_order(self) -> list[tuple[int, int]]:
        """Get current edge order (from override or computed)."""
        if self._state.edge_order_override is not None:
            return list(self._state.edge_order_override)
        return self._state.compute_edge_order()

    def _get_current_edge_spacing(self) -> list[float]:
        """Get the gaps between edges (from override or computed)."""
        if self._state.edge_spacing_override is not None:
            return list(self._state.edge_spacing_override)
        gaps: list[float] = self._state.compute_edge_spacing().tolist()
        return gaps

    def _selected_gap(self) -> int | None:
        """Index of the gap that the selected row of the order list sets.

        Row k sets the gap after edge k. The last edge has none after it, so its
        row sets the gap before it. None without a selected row or a gap.
        """
        row = self._edge_order_list.currentRow()
        n_gaps = self._edge_order_list.count() - 1
        return min(row, n_gaps - 1) if row >= 0 and n_gaps > 0 else None

    def _show_selected_gap(self, _row: int = -1) -> None:
        """Name the selected gap beside the spacing box and show its value."""
        gap = self._selected_gap()
        self._edge_spacing_spin.setEnabled(gap is not None)
        self._apply_spacing_btn.setEnabled(gap is not None)
        if gap is None:
            self._spacing_label.setText("Select an edge to set its gap:")
            return
        self._spacing_label.setText(f"Gap between {gap + 1} and {gap + 2}:")
        self._edge_spacing_spin.setValue(self._get_current_edge_spacing()[gap])

    def _on_reset_to_auto(self) -> None:
        """Handle Reset to Auto button click."""
        self._state.clear_edge_order()
        self._state.clear_edge_spacing()
        self.sync_from_state()

    def _on_apply_spacing(self) -> None:
        """Handle Apply edge spacing button click."""
        gap = self._selected_gap()
        if gap is None:
            return
        spacing = self._get_current_edge_spacing()
        spacing[gap] = self._edge_spacing_spin.value()
        self._state.set_edge_spacing(spacing)
        self.sync_from_state()

    def _on_preview(self) -> None:
        """Handle Preview Linearization button click."""
        import matplotlib.pyplot as plt

        try:
            ax = _show_1d_preview(
                self._state, show=False, calibration=self._calibration
            )
        except (ValueError, IndexError) as error:
            from napari.utils.notifications import show_error

            show_error(
                f"Cannot preview track graph: {error} "
                "Correct the nodes, edges, or layout settings and try Preview 1D again."
            )
            return
        if ax is not None:
            # Use non-blocking show to avoid freezing the napari viewer
            plt.show(block=False)

    # -------------------------------------------------------------------------
    # Public methods
    # -------------------------------------------------------------------------

    def sync_from_state(self) -> None:
        """Synchronize widget UI from current state."""
        if self._state.layout_notice is not None:
            from napari.utils.notifications import show_info

            show_info(self._state.layout_notice)
            self._state.layout_notice = None

        self._edge_spacing_spin.setSuffix(
            " cm" if self._calibration is not None else " pixels"
        )
        self._edge_spacing_spin.setToolTip(
            "Gap between edges in output coordinate units; also used by Preview 1D."
        )
        # Update mode selector
        self._mode_combo.blockSignals(True)
        self._mode_combo.setCurrentText(self._state.mode)
        self._mode_combo.blockSignals(False)

        # Update contextual help based on mode
        help_texts = {
            "add_node": "👆 Click on the image to place nodes. Press <b>E</b> when done to connect them.",
            "add_edge": "🔗 Click a node to start an edge, then click another node to connect them.",
            "delete": "🗑️ Click a node or edge to select it, then press <b>Delete</b> key to remove.",
        }
        self._contextual_help.setText(help_texts.get(self._state.mode, ""))

        # Update status
        self._update_status()

        # Update node list (block signals to prevent mode changes)
        selected_node = self._node_combo.currentIndex()
        self._node_combo.blockSignals(True)
        self._node_combo.clear()
        for i, _node in enumerate(self._state.nodes):
            label = ""
            if i < len(self._state.node_labels) and self._state.node_labels[i]:
                label = f" ({self._state.node_labels[i]})"
            start_marker = " [START]" if i == self._state.start_node else ""
            self._node_combo.addItem(f"Node {i}{label}{start_marker}")
        self._node_combo.setCurrentIndex(
            min(max(selected_node, 0), len(self._state.nodes) - 1)
        )
        self._node_combo.blockSignals(False)

        # Update edge list (block signals to prevent mode changes)
        self._edge_combo.blockSignals(True)
        self._edge_combo.clear()
        for i, edge in enumerate(self._state.edges):
            self._edge_combo.addItem(f"Edge {i}: {edge[0]} → {edge[1]}")
        self._edge_combo.blockSignals(False)

        # Update edge order list, keeping the selected row
        selected_row = self._edge_order_list.currentRow()
        self._edge_order_list.clear()
        edge_order = self._get_current_edge_order()
        gaps = self._get_current_edge_spacing()
        unit = self._edge_spacing_spin.suffix()
        for i, edge in enumerate(edge_order):
            gap = gaps[i] if i < len(gaps) else 0.0
            self._edge_order_list.addItem(
                f"{i + 1}. ({edge[0]}, {edge[1]})"
                + (f", then a gap of {gap:.1f}{unit}" if gap else "")
            )
        self._edge_order_list.setCurrentRow(min(selected_row, len(edge_order) - 1))
        self._show_selected_gap()

        # Update validation status
        _is_valid, errors, cautions = self.get_validation_status()
        if errors:
            self._validation_label.setText(f"❌ {errors[0]}")
            self._validation_label.setStyleSheet("color: red;")
        elif cautions:
            self._validation_label.setText(
                "\n".join(f"⚠️ {caution}" for caution in cautions)
            )
            self._validation_label.setStyleSheet("color: orange;")
        else:
            self._validation_label.setText("✓ Valid")
            self._validation_label.setStyleSheet("color: green;")

        # Sync napari layers
        _sync_layers_from_state(self._state, self._nodes_layer, self._edges_layer)
        self._show_node_selected_on_image()

    def _update_status(self) -> None:
        """Update status label with current mode."""
        mode_display = self._state.mode.replace("_", " ").title()
        self._status_label.setText(f"Mode: {mode_display}")

    def get_validation_status(self) -> tuple[bool, list[str], list[str]]:
        """Get current validation status.

        Returns
        -------
        is_valid : bool
            Whether the current state is valid for saving.
        errors : list[str]
            List of error messages (blocking).
        warnings : list[str]
            List of warning messages (non-blocking).

        """
        return self._state.is_valid_for_save()

    def try_save(self) -> bool:
        """Attempt to save the current state.

        Returns
        -------
        bool
            True if save succeeded, False if validation failed.

        """
        from qtpy.QtWidgets import QMessageBox

        is_valid, errors, cautions = self.get_validation_status()

        if not is_valid:
            QMessageBox.warning(
                self._widget,
                "Validation Failed",
                "Cannot save:\n• " + "\n• ".join(errors),
            )
            return False

        from neurospatial.annotation._track_helpers import (
            prepare_track_graph_result,
        )

        try:
            with warnings.catch_warnings(record=True) as shown_on_close:
                warnings.simplefilter("always")
                prepare_track_graph_result(self._state, self._calibration)
        except (ValueError, IndexError) as error:
            QMessageBox.warning(
                self._widget, "Validation Failed", f"Cannot save: {error}"
            )
            return False

        # Closing the window shows the result's own warnings, with the choice to
        # keep editing. Show only the others here.
        on_close = {str(warning.message) for warning in shown_on_close}
        cautions = [caution for caution in cautions if caution not in on_close]
        if cautions:
            QMessageBox.information(
                self._widget,
                "Warnings",
                "Saved with warnings:\n• " + "\n• ".join(cautions),
            )

        # Mark as saved
        self._saved = True
        return True


# =============================================================================
# Test accessor classes
# =============================================================================


class _ModeSelector:
    """Accessor for mode selector in tests."""

    def __init__(self, combo: Any) -> None:
        self._combo = combo

    @property
    def value(self) -> str:
        return str(self._combo.currentText())

    @value.setter
    def value(self, mode: str) -> None:
        self._combo.setCurrentText(mode)


class _NodeList:
    """Accessor for node list in tests."""

    def __init__(self, combo: Any, state: TrackBuilderState) -> None:
        self._combo = combo
        self._state = state

    @property
    def choices(self) -> list[str]:
        return [self._combo.itemText(i) for i in range(self._combo.count())]

    @property
    def value(self) -> int | None:
        idx = self._combo.currentIndex()
        return idx if idx >= 0 else None

    @value.setter
    def value(self, idx: int) -> None:
        self._combo.setCurrentIndex(idx)


class _EdgeList:
    """Accessor for edge list in tests."""

    def __init__(self, combo: Any, state: TrackBuilderState) -> None:
        self._combo = combo
        self._state = state

    @property
    def choices(self) -> list[str]:
        return [self._combo.itemText(i) for i in range(self._combo.count())]

    @property
    def value(self) -> int | None:
        idx = self._combo.currentIndex()
        return idx if idx >= 0 else None

    @value.setter
    def value(self, idx: int) -> None:
        self._combo.setCurrentIndex(idx)


class _StatusLabel:
    """Accessor for status label in tests."""

    def __init__(self, label: Any) -> None:
        self._label = label

    def text(self) -> str:
        return str(self._label.text())


class _Button:
    """Accessor for buttons in tests."""

    def __init__(self, btn: Any) -> None:
        self._btn = btn

    def click(self) -> None:
        # Emit clicked signal directly instead of calling .click()
        # This works even when the widget isn't shown (e.g., show=False in tests)
        self._btn.clicked.emit()


class _LineEdit:
    """Accessor for line edit in tests."""

    def __init__(self, edit: Any) -> None:
        self._edit = edit

    @property
    def value(self) -> str:
        return str(self._edit.text())

    @value.setter
    def value(self, text: str) -> None:
        self._edit.setText(text)


class _EdgeOrderList:
    """Accessor for edge order list in tests."""

    def __init__(
        self,
        list_widget: Any,
        state: TrackBuilderState,
        widget: TrackGraphWidget,
    ) -> None:
        self._list = list_widget
        self._state = state
        self._widget = widget

    @property
    def items(self) -> list[tuple[int, int]]:
        """Get current edge order as list of edge tuples."""
        result: list[tuple[int, int]] = self._widget._get_current_edge_order()
        return result

    def select(self, idx: int) -> None:
        """Select item at index."""
        self._list.setCurrentRow(idx)

    def move_item(self, from_idx: int, to_idx: int) -> None:
        """Move item from one position to another."""
        self._widget._move_edge_order_item(from_idx, to_idx)


class _EdgeSpacingInput:
    """Accessor for edge spacing input in tests."""

    def __init__(self, spin: Any, state: TrackBuilderState) -> None:
        self._spin = spin
        self._state = state

    def set_value(
        self,
        spacing_idx: int,  # noqa: ARG002  # mirrors the napari widget accessor
        value: float,  # mirrors the napari widget accessor
    ) -> None:  # mirrors the napari widget accessor
        """Set spacing value for a specific gap between edges."""
        # Set the spin box value
        self._spin.setValue(value)


class _PreviewButton:
    """Accessor for preview button in tests."""

    def __init__(self, btn: Any, state: TrackBuilderState) -> None:
        self._btn = btn
        self._state = state

    def click(self) -> None:
        """Click the preview button."""
        self._btn.click()

    def is_enabled(self) -> bool:
        """Check if the button is enabled.

        The preview button is enabled when the state has at least
        2 nodes and 1 edge (enough for a valid preview).
        """
        return _can_preview(self._state)

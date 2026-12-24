"""State management for track graph annotation.

This module provides TrackBuilderState, a pure state object for managing
track graph construction (nodes, edges, labels) with undo/redo support.
The state is napari-independent and fully testable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from neurospatial.annotation._track_types import TrackGraphMode


def _listed(nodes: list[int], limit: int = 8) -> str:
    """Join node numbers for a message, shortening a long list."""
    shown = ", ".join(map(str, nodes[:limit]))
    return shown if len(nodes) <= limit else f"{shown}, … ({len(nodes)} in all)"


@dataclass
class TrackBuilderState:
    """Track graph builder state.

    A pure state object managing nodes, edges, and labels for track graph
    construction. Includes undo/redo functionality with snapshot-based history.

    Attributes
    ----------
    mode : TrackGraphMode
        Current interaction mode: "add_node", "add_edge", or "delete".
    nodes : list[tuple[float, float]]
        List of node positions as (x, y) tuples.
    edges : list[tuple[int, int]]
        List of edges as (node1_idx, node2_idx) tuples.
    node_labels : list[str]
        Labels for each node (empty string if unlabeled).
    start_node : int or None
        Designated start node for linearization (used by the shared layout resolver).
    edge_start_node : int or None
        Transient state for two-click edge creation (first clicked node).
    layout_notice : str or None
        Transient message for the user: the last edit replaced an edge order or
        gaps set by hand. The editor shows it and sets it back to None.
    undo_stack : list[dict]
        Stack of state snapshots for undo operations.
    redo_stack : list[dict]
        Stack of state snapshots for redo operations.

    Examples
    --------
    >>> state = TrackBuilderState()
    >>> idx0 = state.add_node(0.0, 0.0, label="start")
    >>> idx1 = state.add_node(10.0, 10.0, label="end")
    >>> state.add_edge(idx0, idx1)
    True
    >>> state.set_start_node(0)
    >>> is_valid, errors, warnings = state.is_valid_for_save()
    >>> is_valid
    True

    See Also
    --------
    annotate_track_graph : Interactive track graph annotation entry point
    TrackGraphResult : Result container returned by annotation
    build_track_graph_result : Build result from TrackBuilderState

    """

    mode: TrackGraphMode = "add_node"
    nodes: list[tuple[float, float]] = field(default_factory=list)
    edges: list[tuple[int, int]] = field(default_factory=list)
    node_labels: list[str] = field(default_factory=list)

    # Linearization control
    start_node: int | None = None

    # Edge creation state (transient for two-click pattern)
    edge_start_node: int | None = None

    # Edge order and spacing overrides (None = use auto-inferred)
    edge_order_override: list[tuple[int, int]] | None = None
    edge_spacing_override: list[float] | None = None
    layout_notice: str | None = None

    # Undo/redo stacks
    undo_stack: list[dict[str, Any]] = field(default_factory=list)
    redo_stack: list[dict[str, Any]] = field(default_factory=list)
    _max_undo_depth: int = 50

    def _snapshot(self) -> dict[str, Any]:
        """Create serializable snapshot of mutable state.

        Returns
        -------
        dict
            Snapshot containing nodes, edges, node_labels, start_node,
            and edge order/spacing overrides.
            Uses explicit deep copies to ensure independence from live state.

        """
        return {
            "nodes": [tuple(n) for n in self.nodes],
            "edges": [tuple(e) for e in self.edges],
            "node_labels": list(self.node_labels),
            "start_node": self.start_node,
            "edge_order_override": (
                [tuple(e) for e in self.edge_order_override]
                if self.edge_order_override is not None
                else None
            ),
            "edge_spacing_override": (
                list(self.edge_spacing_override)
                if self.edge_spacing_override is not None
                else None
            ),
        }

    def _restore_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Restore state from snapshot.

        Parameters
        ----------
        snapshot : dict
            Snapshot created by _snapshot().

        """
        self.nodes = [tuple(n) for n in snapshot["nodes"]]
        self.edges = [tuple(e) for e in snapshot["edges"]]
        self.node_labels = list(snapshot["node_labels"])
        self.start_node = snapshot["start_node"]
        # Restore edge order/spacing overrides (handle missing keys for backwards compat)
        self.edge_order_override = (
            [tuple(e) for e in snapshot["edge_order_override"]]
            if snapshot.get("edge_order_override") is not None
            else None
        )
        self.edge_spacing_override = (
            list(snapshot["edge_spacing_override"])
            if snapshot.get("edge_spacing_override") is not None
            else None
        )

    def _save_for_undo(self) -> None:
        """Save current state before mutation.

        Clears redo stack since new action invalidates future history.
        Enforces max undo depth limit.
        """
        self.undo_stack.append(self._snapshot())
        self.redo_stack.clear()
        # Limit stack depth
        if len(self.undo_stack) > self._max_undo_depth:
            self.undo_stack.pop(0)

    def undo(self) -> bool:
        """Restore previous state.

        Returns
        -------
        bool
            True if undo was possible, False if undo stack was empty.

        """
        if not self.undo_stack:
            return False
        self.redo_stack.append(self._snapshot())
        self._restore_snapshot(self.undo_stack.pop())
        return True

    def redo(self) -> bool:
        """Restore next state (after undo).

        Returns
        -------
        bool
            True if redo was possible, False if redo stack was empty.

        """
        if not self.redo_stack:
            return False
        self.undo_stack.append(self._snapshot())
        self._restore_snapshot(self.redo_stack.pop())
        return True

    def add_node(self, x: float, y: float, label: str | None = None) -> int:
        """Add a node at the specified position.

        Parameters
        ----------
        x : float
            X coordinate of the node.
        y : float
            Y coordinate of the node.
        label : str, optional
            Label for the node (e.g., "start", "goal", "junction").

        Returns
        -------
        int
            Index of the newly added node.

        """
        self._save_for_undo()
        self.nodes.append((x, y))
        self.node_labels.append(label if label is not None else "")
        return len(self.nodes) - 1

    def _apply_node_edit(
        self,
        nodes: list[tuple[float, float]],
        *,
        removed_indices: tuple[int, ...] = (),
    ) -> None:
        """Apply one native layer edit as one undoable state command.

        Removal indices refer to the old node array. Surviving identities retain
        their labels, edges and start designation, even at duplicate positions.
        """
        if nodes == self.nodes:
            return
        self._save_for_undo()
        old_count = len(self.nodes)
        removed = set(removed_indices)
        if removed:
            surviving = [i for i in range(old_count) if i not in removed]
            reindex = {old: new for new, old in enumerate(surviving)}
            self.node_labels = [self.node_labels[i] for i in surviving]
            self.edges = [
                (reindex[a], reindex[b])
                for a, b in self.edges
                if a in reindex and b in reindex
            ]
            self.start_node = (
                reindex.get(self.start_node) if self.start_node is not None else None
            )
            self.edge_start_node = (
                reindex.get(self.edge_start_node)
                if self.edge_start_node is not None
                else None
            )
            self._invalidate_edge_layout_overrides()
        elif len(nodes) > old_count:
            # New nodes have no edges, so a manual edge layout stays valid.
            self.node_labels.extend([""] * (len(nodes) - old_count))
        self.nodes = list(nodes)

    def delete_node(self, idx: int) -> None:
        """Delete a node and all connected edges.

        Reindexes remaining nodes and updates edge references.
        Also updates start_node if affected by the deletion.

        Parameters
        ----------
        idx : int
            Index of the node to delete.

        Raises
        ------
        IndexError
            If idx is out of range.

        """
        if idx < 0 or idx >= len(self.nodes):
            msg = f"Node index {idx} out of range"
            raise IndexError(msg)

        self._apply_node_edit(
            [node for i, node in enumerate(self.nodes) if i != idx],
            removed_indices=(idx,),
        )

    def _invalidate_edge_layout_overrides(self) -> None:
        """Return to the automatic edge order and gaps after an edit.

        Both overrides were set for the nodes, edges and start node of the time,
        and gaps are stored by position in the edge order. After a change to any
        of these a retained override would silently mis-order the linearization.
        """
        dropped = []
        if self.edge_order_override is not None:
            dropped.append("edge order")
        if self.edge_spacing_override is not None:
            dropped.append("gaps")
        self.edge_order_override = None
        self.edge_spacing_override = None
        if dropped:
            self.layout_notice = (
                f"The {' and '.join(dropped)} set by hand no longer fit the edited "
                "track and were replaced by automatic ones. Undo restores them."
            )

    def set_start_node(self, idx: int) -> None:
        """Designate a node as the start node for linearization.

        The automatic edge order begins at the start node, so linear position
        is zero there. Choosing another start node discards an edge order and
        gaps set by hand; confirming the one already in force keeps them.

        Parameters
        ----------
        idx : int
            Index of the node to set as start.

        Raises
        ------
        IndexError
            If idx is out of range.

        """
        if idx < 0 or idx >= len(self.nodes):
            msg = f"Node index {idx} out of range"
            raise IndexError(msg)

        moves_start = idx != self.get_effective_start_node()
        self._save_for_undo()
        self.start_node = idx
        if moves_start:
            self._invalidate_edge_layout_overrides()

    def find_nearest_node(self, x: float, y: float, threshold: float) -> int | None:
        """Find the nearest node within threshold distance.

        Parameters
        ----------
        x : float
            X coordinate of query point.
        y : float
            Y coordinate of query point.
        threshold : float
            Maximum distance to consider a node "near".

        Returns
        -------
        int or None
            Index of nearest node within threshold, or None if no node found.

        """
        if not self.nodes:
            return None

        min_dist = float("inf")
        nearest_idx = None

        for i, (node_x, node_y) in enumerate(self.nodes):
            dist = math.sqrt((x - node_x) ** 2 + (y - node_y) ** 2)
            if dist <= threshold and dist < min_dist:
                min_dist = dist
                nearest_idx = i

        return nearest_idx

    def add_edge(self, node1: int, node2: int) -> bool:
        """Add an edge between two nodes.

        Validates that the edge is not a self-loop, not a duplicate,
        and both node indices are valid.

        Parameters
        ----------
        node1 : int
            Index of the first node.
        node2 : int
            Index of the second node.

        Returns
        -------
        bool
            True if edge was added successfully, False otherwise.

        """
        # Validate node indices
        if node1 < 0 or node1 >= len(self.nodes):
            return False
        if node2 < 0 or node2 >= len(self.nodes):
            return False

        # Reject self-loops
        if node1 == node2:
            return False

        # Check for duplicate (including reversed)
        edge = (node1, node2)
        edge_rev = (node2, node1)
        if edge in self.edges or edge_rev in self.edges:
            return False

        self._save_for_undo()
        self.edges.append(edge)
        self._invalidate_edge_layout_overrides()
        return True

    def delete_edge(self, edge_idx: int) -> None:
        """Delete an edge by index.

        Parameters
        ----------
        edge_idx : int
            Index of the edge to delete.

        Raises
        ------
        IndexError
            If edge_idx is out of range.

        """
        if edge_idx < 0 or edge_idx >= len(self.edges):
            msg = f"Edge index {edge_idx} out of range"
            raise IndexError(msg)

        self._delete_edges((edge_idx,))

    def _delete_edges(self, indices: tuple[int, ...]) -> None:
        """Delete one native selection as a single undoable command."""
        selected = set(indices)
        if not selected:
            return
        if any(index < 0 or index >= len(self.edges) for index in selected):
            msg = "Edge selection contains an invalid edge index"
            raise IndexError(msg)
        self._save_for_undo()
        self.edges = [
            edge for index, edge in enumerate(self.edges) if index not in selected
        ]
        self._invalidate_edge_layout_overrides()

    def _set_node_label(self, index: int, label: str) -> None:
        """Rename a node as one undoable command."""
        if index < 0 or index >= len(self.nodes):
            msg = "Node index out of range"
            raise IndexError(msg)
        if self.node_labels[index] == label:
            return
        self._save_for_undo()
        self.node_labels[index] = label

    def to_track_graph(self) -> nx.Graph:
        """Build NetworkX graph from current state.

        Creates a graph with node 'pos' attributes set to node coordinates.
        Edges have 'distance' and 'edge_id' attributes for compatibility with
        track_linearization validation.
        For internal validation only; final output uses transformed coordinates.

        Returns
        -------
        nx.Graph
            Graph with nodes having 'pos' attribute and edges having
            'distance' and 'edge_id' attributes.

        """
        import math

        graph = nx.Graph()

        # Add nodes with positions
        for i, (x, y) in enumerate(self.nodes):
            graph.add_node(i, pos=(x, y))

        # Add edges with distance and edge_id attributes
        for edge_id, (n1, n2) in enumerate(self.edges):
            x1, y1 = self.nodes[n1]
            x2, y2 = self.nodes[n2]
            distance = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            graph.add_edge(n1, n2, distance=distance, edge_id=edge_id)

        return graph

    def connection_warnings(self) -> list[str]:
        """Describe nodes and pieces of track that no edge joins to the rest.

        Separate pieces are allowed, for example two mazes in one image, but
        they are also what a missed connection looks like.

        Returns
        -------
        list of str
            One message per kind of break; empty for a track in one piece.

        """
        if not self.edges:
            return []
        messages = []
        components = [
            sorted(nodes) for nodes in nx.connected_components(self.to_track_graph())
        ]
        pieces = [nodes for nodes in components if len(nodes) > 1]
        unconnected = [
            node for nodes in components if len(nodes) == 1 for node in nodes
        ]
        if len(pieces) > 1:
            listed = "; ".join(f"nodes {_listed(nodes)}" for nodes in pieces)
            messages.append(
                f"The track is in {len(pieces)} separate pieces: {listed}. "
                "The environment will have no path between them. If the animal "
                "can move between them, connect them with an edge."
            )
        if unconnected:
            messages.append(
                f"No edge reaches node{'s' if len(unconnected) > 1 else ''} "
                f"{_listed(unconnected)}, so the environment will leave "
                f"{'them' if len(unconnected) > 1 else 'it'} out. "
                "Connect or delete."
            )
        return messages

    def is_valid_for_save(self) -> tuple[bool, list[str], list[str]]:
        """Check if state is valid for saving.

        A valid state gives a result that ``to_environment()`` accepts.

        Returns
        -------
        tuple[bool, list[str], list[str]]
            (is_valid, errors, warnings) where:
            - is_valid: True if state can be saved
            - errors: List of blocking error messages
            - warnings: List of non-blocking warning messages

        """
        errors: list[str] = []
        warnings: list[str] = []

        if len(self.nodes) < 2:
            errors.append("Need at least 2 nodes")
        if len(self.edges) < 1:
            errors.append("Need at least 1 edge")
        if not errors:
            from neurospatial.annotation._track_helpers import build_track_graph_result

            try:
                build_track_graph_result(self, calibration=None)
            except ValueError as error:
                errors.append(str(error))
        warnings.extend(self.connection_warnings())
        if self.start_node is None and len(self.nodes) > 0:
            warnings.append("No start node set. Defaulting to Node 0.")

        return len(errors) == 0, errors, warnings

    def get_effective_start_node(self) -> int | None:
        """Get start node, defaulting to 0 if not explicitly set.

        This method implements the fallback logic used during graph export:
        if no start node has been explicitly set via set_start_node(),
        defaults to node 0 (the first created node, assumed track origin).

        Returns
        -------
        int or None
            start_node if set, else 0 if nodes exist, else None.

        """
        if self.start_node is not None:
            return self.start_node
        if len(self.nodes) > 0:
            return 0
        return None

    # =========================================================================
    # Edge Order and Spacing Override Methods
    # =========================================================================

    def set_edge_order(self, edge_order: list[tuple[int, int]]) -> None:
        """Set manual edge order override.

        When set, the manual edge order will be used instead of
        automatically computed traversal order. Gaps set by hand are discarded:
        they belong to the pairs of edges that were neighbors before.

        Parameters
        ----------
        edge_order : list of tuple
            Ordered list of edges as (node1_idx, node2_idx) tuples.

        """
        self._save_for_undo()
        self.edge_order_override = None  # Replaced below, so not a loss to report.
        self._invalidate_edge_layout_overrides()
        self.edge_order_override = [(e[0], e[1]) for e in edge_order]

    def clear_edge_order(self) -> None:
        """Clear manual edge order override.

        After clearing, the edge order will be automatically inferred
        using the shared layout resolver when building the result.
        """
        self._save_for_undo()
        self.edge_order_override = None

    def set_edge_spacing(self, edge_spacing: list[float]) -> None:
        """Set manual edge spacing override.

        When set, the manual spacing will be used instead of
        automatically computed spacing for the effective edge order.

        Parameters
        ----------
        edge_spacing : list of float
            Spacing values between consecutive edges.
            Should have length = n_edges - 1.

        """
        self._save_for_undo()
        self.edge_spacing_override = list(edge_spacing)

    def clear_edge_spacing(self) -> None:
        """Clear manual edge spacing override.

        After clearing, the edge spacing will be automatically inferred
        using the shared layout resolver when building the result.
        """
        self._save_for_undo()
        self.edge_spacing_override = None

    def compute_edge_order(self) -> list[tuple[int, int]]:
        """Resolve the effective edge order, including a manual override.

        Uses the current nodes, edges, and start_node to compute
        the recommended edge traversal order.

        Returns
        -------
        list of tuple
            Ordered list of edges as (node1_idx, node2_idx) tuples.
            Returns an empty list if no edges exist. Invalid overrides raise ValueError.

        Notes
        -----
        This method does NOT modify edge_order_override. Use set_edge_order()
        to set a manual override based on this computed order.

        """
        if len(self.nodes) < 2 or len(self.edges) < 1:
            return []

        from neurospatial.annotation._track_layout import resolve_track_layout

        order, _ = resolve_track_layout(
            self.to_track_graph(),
            start_node=self.get_effective_start_node(),
            edge_order=self.edge_order_override,
        )
        return order

    def compute_edge_spacing(self) -> NDArray[np.float64]:
        """Resolve spacing for the effective edge order, including overrides.

        Uses the current nodes, edges, and start_node to compute
        the recommended spacing between consecutive edges.

        Returns
        -------
        np.ndarray
            Array of spacing values between consecutive edges.
            Returns an empty array if no edges exist. Invalid overrides raise ValueError.

        Notes
        -----
        This method does NOT modify edge_spacing_override. Use set_edge_spacing()
        to set a manual override based on this computed spacing.

        """
        if len(self.nodes) < 2 or len(self.edges) < 1:
            return np.array([], dtype=np.float64)

        from neurospatial.annotation._track_layout import resolve_track_layout

        _, spacing = resolve_track_layout(
            self.to_track_graph(),
            start_node=self.get_effective_start_node(),
            edge_order=self.edge_order_override,
            edge_spacing=self.edge_spacing_override,
        )
        return spacing

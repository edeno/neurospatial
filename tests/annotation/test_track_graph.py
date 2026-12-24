"""Tests for track_graph module entry point.

This module tests the public API entry point for track graph annotation,
including TrackGraphResult and annotate_track_graph().

Covered: importing TrackGraphResult and its to_environment method, the
annotate_track_graph entry point, and the annotation package exports.
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _adapt_mock_annotation_session(monkeypatch):
    """Keep legacy wiring doubles separate from actual Qt session tests."""
    from neurospatial.annotation import _session

    run_session = _session.run_annotation_session

    def run(viewer, prepare_result):
        if isinstance(viewer, _MockViewer):
            import napari

            napari.run()
            return prepare_result()
        return run_session(viewer, prepare_result)

    monkeypatch.setattr(_session, "run_annotation_session", run)


# -----------------------------------------------------------------------------
# Tests for module exports from neurospatial.annotation
# -----------------------------------------------------------------------------


class TestModuleExports:
    """Tests for public exports from neurospatial.annotation package."""

    def test_annotate_track_graph_import_from_annotation(self) -> None:
        """annotate_track_graph should be importable from neurospatial.annotation."""
        from neurospatial.annotation import annotate_track_graph

        assert annotate_track_graph is not None
        assert callable(annotate_track_graph)

    def test_track_graph_result_import_from_annotation(self) -> None:
        """TrackGraphResult should be importable from neurospatial.annotation."""
        from neurospatial.annotation import TrackGraphResult

        assert TrackGraphResult is not None

    def test_annotate_track_graph_is_same_as_track_graph_module(self) -> None:
        """annotate_track_graph from annotation should be same as track_graph module."""
        from neurospatial.annotation import annotate_track_graph as func1
        from neurospatial.annotation.track_graph import annotate_track_graph as func2

        # Should be the exact same function (re-export)
        assert func1 is func2

    def test_track_graph_result_is_same_as_track_graph_module(self) -> None:
        """TrackGraphResult from annotation should be same as track_graph module."""
        from neurospatial.annotation import TrackGraphResult as Result1
        from neurospatial.annotation.track_graph import TrackGraphResult as Result2

        # Should be the exact same class (re-export)
        assert Result1 is Result2

    def test_exports_in_all_list(self) -> None:
        """New exports should be included in __all__."""
        import neurospatial.annotation as annotation_module

        assert "annotate_track_graph" in annotation_module.__all__
        assert "TrackGraphResult" in annotation_module.__all__


# -----------------------------------------------------------------------------
# Tests for TrackGraphResult import from track_graph.py
# -----------------------------------------------------------------------------


class TestTrackGraphResultImport:
    """Tests for TrackGraphResult import from track_graph.py."""

    def test_import_from_track_graph_module(self) -> None:
        """TrackGraphResult should be importable from track_graph.py."""
        from neurospatial.annotation.track_graph import TrackGraphResult

        assert TrackGraphResult is not None

    def test_is_same_as_helpers_version(self) -> None:
        """TrackGraphResult should be the same class as in _track_helpers."""
        from neurospatial.annotation._track_helpers import (
            TrackGraphResult as HelpersResult,
        )
        from neurospatial.annotation.track_graph import TrackGraphResult

        # Should be the exact same class (re-export, not copy)
        assert TrackGraphResult is HelpersResult

    def test_has_expected_fields(self) -> None:
        """TrackGraphResult from track_graph.py should have all expected fields."""
        from neurospatial.annotation.track_graph import TrackGraphResult

        expected_fields = {
            "track_graph",
            "node_positions",
            "edges",
            "edge_order",
            "edge_spacing",
            "node_labels",
            "start_node",
            "pixel_positions",
            "units",
        }

        assert set(TrackGraphResult._fields) == expected_fields


class TestTrackGraphResultToEnvironment:
    """Tests for TrackGraphResult.to_environment() method via track_graph.py import."""

    def test_to_environment_method_exists(self) -> None:
        """TrackGraphResult should have to_environment method."""
        from neurospatial.annotation.track_graph import TrackGraphResult

        assert hasattr(TrackGraphResult, "to_environment")

    def test_to_environment_raises_without_graph(self) -> None:
        """to_environment should raise ValueError if track_graph is None."""
        from neurospatial.annotation.track_graph import TrackGraphResult

        result = TrackGraphResult(
            track_graph=None,
            node_positions=[],
            edges=[],
            edge_order=[],
            edge_spacing=np.array([]),
            node_labels=[],
            start_node=None,
            pixel_positions=[],
        )

        with pytest.raises(ValueError, match="no track graph"):
            result.to_environment(bin_size=2.0)

    def test_to_environment_creates_valid_environment(self) -> None:
        """to_environment should create valid Environment from track_graph import."""
        pytest.importorskip("track_linearization")

        from track_linearization import infer_edge_layout

        from neurospatial.annotation._track_helpers import (
            build_track_graph_from_positions,
        )
        from neurospatial.annotation.track_graph import TrackGraphResult

        # Create a simple track graph
        node_positions = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)]
        edges = [(0, 1), (1, 2)]
        graph = build_track_graph_from_positions(node_positions, edges)
        edge_order, edge_spacing = infer_edge_layout(graph, start_node=0)

        result = TrackGraphResult(
            track_graph=graph,
            node_positions=node_positions,
            edges=edges,
            edge_order=edge_order,
            edge_spacing=edge_spacing,
            node_labels=["start", "middle", "end"],
            start_node=0,
            pixel_positions=node_positions,
        )

        env = result.to_environment(bin_size=2.0)

        # Verify environment was created
        assert env is not None
        assert env.n_bins > 0

    def test_to_environment_edge_spacing_override(self) -> None:
        """to_environment should allow edge_spacing override."""
        pytest.importorskip("track_linearization")

        from track_linearization import infer_edge_layout

        from neurospatial.annotation._track_helpers import (
            build_track_graph_from_positions,
        )
        from neurospatial.annotation.track_graph import TrackGraphResult

        # Create a track graph with two edges
        node_positions = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)]
        edges = [(0, 1), (1, 2)]
        graph = build_track_graph_from_positions(node_positions, edges)
        edge_order, edge_spacing = infer_edge_layout(graph, start_node=0)

        result = TrackGraphResult(
            track_graph=graph,
            node_positions=node_positions,
            edges=edges,
            edge_order=edge_order,
            edge_spacing=edge_spacing,
            node_labels=["a", "b", "c"],
            start_node=0,
            pixel_positions=node_positions,
        )

        # Should work with float override
        env1 = result.to_environment(bin_size=2.0, edge_spacing=5.0)
        assert env1 is not None

        # Should work with list override
        env2 = result.to_environment(bin_size=2.0, edge_spacing=[3.0])
        assert env2 is not None

    def test_to_environment_with_name(self) -> None:
        """to_environment should pass name to Environment."""
        pytest.importorskip("track_linearization")

        from track_linearization import infer_edge_layout

        from neurospatial.annotation._track_helpers import (
            build_track_graph_from_positions,
        )
        from neurospatial.annotation.track_graph import TrackGraphResult

        # Create a simple track graph
        node_positions = [(0.0, 0.0), (10.0, 0.0)]
        edges = [(0, 1)]
        graph = build_track_graph_from_positions(node_positions, edges)
        edge_order, edge_spacing = infer_edge_layout(graph, start_node=0)

        result = TrackGraphResult(
            track_graph=graph,
            node_positions=node_positions,
            edges=edges,
            edge_order=edge_order,
            edge_spacing=edge_spacing,
            node_labels=[],
            start_node=0,
            pixel_positions=node_positions,
        )

        env = result.to_environment(bin_size=2.0, name="test_track")

        assert env.name == "test_track"


# -----------------------------------------------------------------------------
# Tests for annotate_track_graph entry point
# -----------------------------------------------------------------------------


class TestAnnotateTrackGraphInputValidation:
    """Tests for annotate_track_graph input validation."""

    def test_requires_video_or_image(self) -> None:
        """annotate_track_graph should raise ValueError if neither video_path nor image provided."""
        from neurospatial.annotation.track_graph import annotate_track_graph

        with pytest.raises(
            ValueError, match="Either video_path or image must be provided"
        ):
            annotate_track_graph()

    def test_frame_index_ignored_for_image(self, monkeypatch) -> None:
        """frame_index should be ignored when image is provided directly."""
        _setup_mocks(monkeypatch)

        from neurospatial.annotation.track_graph import annotate_track_graph

        image = np.zeros((100, 100, 3), dtype=np.uint8)

        # frame_index should be ignored when image is provided - should not raise
        result = annotate_track_graph(image=image, frame_index=999)
        assert result is not None

    def test_image_array_accepted(self, monkeypatch) -> None:
        """annotate_track_graph should accept image array directly."""
        _setup_mocks(monkeypatch)

        from neurospatial.annotation.track_graph import annotate_track_graph

        image = np.zeros((100, 100, 3), dtype=np.uint8)

        # Should not raise - accepts image array
        result = annotate_track_graph(image=image)

        # Should return a TrackGraphResult
        assert result is not None
        assert hasattr(result, "track_graph")


class TestAnnotateTrackGraphWithMockViewer:
    """Tests for annotate_track_graph with mocked napari viewer."""

    def test_viewer_title_set(self, monkeypatch) -> None:
        """annotate_track_graph should set viewer title."""
        mock_napari = _setup_mocks(monkeypatch)

        from neurospatial.annotation.track_graph import annotate_track_graph

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        annotate_track_graph(image=image)

        assert mock_napari._viewer.title == "Track Graph Builder"

    def test_image_added_to_viewer(self, monkeypatch) -> None:
        """annotate_track_graph should add image as bottom layer."""
        mock_napari = _setup_mocks(monkeypatch)

        from neurospatial.annotation.track_graph import annotate_track_graph

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        annotate_track_graph(image=image)

        # Check that add_image was called
        assert len(mock_napari._viewer.images) == 1
        assert mock_napari._viewer.images[0]["name"] == "video_frame"

    def test_layers_setup_called(self, monkeypatch) -> None:
        """annotate_track_graph should set up track layers."""
        mock_napari = _setup_mocks(monkeypatch)

        from neurospatial.annotation.track_graph import annotate_track_graph

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        annotate_track_graph(image=image)

        # Check that shapes and points layers were added
        assert len(mock_napari._viewer.shapes) >= 1  # Edges layer
        assert len(mock_napari._viewer.points) >= 1  # Nodes layer

    def test_widget_docked(self, monkeypatch) -> None:
        """annotate_track_graph should dock the control widget."""
        mock_napari = _setup_mocks(monkeypatch)

        from neurospatial.annotation.track_graph import annotate_track_graph

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        annotate_track_graph(image=image)

        # Check that widget was docked
        assert mock_napari._viewer.dock_widgets_added >= 1


class TestAnnotateTrackGraphInitialData:
    """Tests for annotate_track_graph with initial data."""

    def test_initial_nodes_populate_state(self, monkeypatch) -> None:
        """annotate_track_graph should populate state with initial_nodes."""
        captured_state = []
        _setup_mocks(monkeypatch, captured_state=captured_state)

        from neurospatial.annotation.track_graph import annotate_track_graph

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        initial_nodes = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])

        annotate_track_graph(
            image=image, initial_nodes=initial_nodes, initial_edges=[(0, 1), (1, 2)]
        )

        # Check state was populated
        assert len(captured_state) == 1
        state = captured_state[0]
        assert len(state.nodes) == 3
        assert state.nodes[0] == (10.0, 20.0)
        assert state.nodes[1] == (30.0, 40.0)
        assert state.nodes[2] == (50.0, 60.0)

    def test_initial_edges_populate_state(self, monkeypatch) -> None:
        """annotate_track_graph should populate state with initial_edges."""
        captured_state = []
        _setup_mocks(monkeypatch, captured_state=captured_state)

        from neurospatial.annotation.track_graph import annotate_track_graph

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        initial_nodes = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
        initial_edges = [(0, 1), (1, 2)]

        annotate_track_graph(
            image=image, initial_nodes=initial_nodes, initial_edges=initial_edges
        )

        assert len(captured_state) == 1
        state = captured_state[0]
        assert len(state.edges) == 2
        assert (0, 1) in state.edges
        assert (1, 2) in state.edges

    def test_initial_node_labels_populate_state(self, monkeypatch) -> None:
        """annotate_track_graph should populate state with initial_node_labels."""
        captured_state = []
        _setup_mocks(monkeypatch, captured_state=captured_state)

        from neurospatial.annotation.track_graph import annotate_track_graph

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        initial_nodes = np.array([[0.0, 0.0], [10.0, 0.0]])
        initial_labels = ["start", "end"]

        annotate_track_graph(
            image=image,
            initial_nodes=initial_nodes,
            initial_node_labels=initial_labels,
            initial_edges=[(0, 1)],
        )

        assert len(captured_state) == 1
        state = captured_state[0]
        assert len(state.node_labels) == 2
        assert state.node_labels[0] == "start"
        assert state.node_labels[1] == "end"


class TestAnnotateTrackGraphResult:
    """Tests for annotate_track_graph result construction."""

    def test_returns_track_graph_result(self, monkeypatch) -> None:
        """annotate_track_graph should return TrackGraphResult."""
        _setup_mocks(monkeypatch)

        from neurospatial.annotation.track_graph import (
            TrackGraphResult,
            annotate_track_graph,
        )

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = annotate_track_graph(image=image)

        assert isinstance(result, TrackGraphResult)

    def test_result_has_all_fields(self, monkeypatch) -> None:
        """annotate_track_graph result should have all expected fields."""
        _setup_mocks(monkeypatch)

        from neurospatial.annotation.track_graph import annotate_track_graph

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = annotate_track_graph(image=image)

        # Check all fields exist
        assert hasattr(result, "track_graph")
        assert hasattr(result, "node_positions")
        assert hasattr(result, "edges")
        assert hasattr(result, "edge_order")
        assert hasattr(result, "edge_spacing")
        assert hasattr(result, "node_labels")
        assert hasattr(result, "start_node")
        assert hasattr(result, "pixel_positions")


class TestAnnotateTrackGraphVideoPath:
    """Tests for annotate_track_graph with video_path."""

    def test_frame_index_out_of_range_raises(self, monkeypatch, tmp_path) -> None:
        """annotate_track_graph should raise IndexError for out-of-range frame_index."""

        # Create a mock video reader that reports 10 frames
        class MockVideoReader:
            def __init__(self, path):
                self.n_frames = 10

            def __getitem__(self, idx):
                if idx >= self.n_frames:
                    msg = "Frame index out of range"
                    raise IndexError(msg)
                return np.zeros((100, 100, 3), dtype=np.uint8)

        # Create a fake video file
        video_file = tmp_path / "test.mp4"
        video_file.touch()

        # Patch the shared reader used by annotation.
        monkeypatch.setattr("neurospatial._video_io._VideoReader", MockVideoReader)

        # Mock napari so the test runs in CI environments without the
        # optional `animation` extra installed; the IndexError we expect
        # is raised before any real napari interaction would happen.
        _setup_mocks(monkeypatch)

        from neurospatial.annotation.track_graph import annotate_track_graph

        with pytest.raises(IndexError, match="out of range"):
            annotate_track_graph(video_path=str(video_file), frame_index=999)

    def test_annotate_with_video_path(self, monkeypatch, tmp_path) -> None:
        """annotate_track_graph should work with video_path."""

        # Create a mock video reader
        class MockVideoReader:
            def __init__(self, path):
                self.n_frames = 100

            def __getitem__(self, idx):
                return np.zeros((100, 100, 3), dtype=np.uint8)

        # Create a fake video file
        video_file = tmp_path / "test.mp4"
        video_file.touch()

        # Patch the shared reader used by annotation.
        monkeypatch.setattr("neurospatial._video_io._VideoReader", MockVideoReader)

        # Setup mocks for napari
        _setup_mocks(monkeypatch)

        from neurospatial.annotation.track_graph import (
            TrackGraphResult,
            annotate_track_graph,
        )

        result = annotate_track_graph(video_path=str(video_file), frame_index=5)

        assert isinstance(result, TrackGraphResult)


class TestAnnotateTrackGraphCalibration:
    """Tests for annotate_track_graph with calibration."""

    def test_coordinates_in_pixels_without_calibration(self, monkeypatch) -> None:
        """Without calibration, coordinates should be in pixels."""
        # Custom setup to add nodes in the widget callback
        mock_napari = _make_mock_napari_module()

        import sys

        monkeypatch.setitem(sys.modules, "napari", mock_napari)
        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.napari", mock_napari, raising=False
        )

        def mock_setup_track_layers(viewer):
            edges_layer = _MockShapesLayer("Track Edges")
            nodes_layer = _MockPointsLayer("Track Nodes")
            mock_napari._viewer.shapes.append(edges_layer)
            mock_napari._viewer.points.append(nodes_layer)
            return edges_layer, nodes_layer

        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.setup_track_layers",
            mock_setup_track_layers,
        )

        def mock_create_widget(viewer, edges, nodes, state, **kwargs):
            # Add some nodes to state before capturing
            state.add_node(100.0, 200.0)
            state.add_node(300.0, 400.0)
            state.add_edge(0, 1)
            return _MockWidget()

        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.create_track_widget",
            mock_create_widget,
        )

        from neurospatial.annotation.track_graph import annotate_track_graph

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = annotate_track_graph(image=image)

        # Without calibration, node_positions should be same as pixel_positions
        assert result.node_positions == result.pixel_positions

    def test_pixel_positions_preserved_with_calibration(self, monkeypatch) -> None:
        """With calibration, pixel_positions should preserve original coords."""
        # Custom setup to add nodes in the widget callback
        mock_napari = _make_mock_napari_module()

        import sys

        monkeypatch.setitem(sys.modules, "napari", mock_napari)
        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.napari", mock_napari, raising=False
        )

        def mock_setup_track_layers(viewer):
            edges_layer = _MockShapesLayer("Track Edges")
            nodes_layer = _MockPointsLayer("Track Nodes")
            mock_napari._viewer.shapes.append(edges_layer)
            mock_napari._viewer.points.append(nodes_layer)
            return edges_layer, nodes_layer

        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.setup_track_layers",
            mock_setup_track_layers,
        )

        def mock_create_widget(viewer, edges, nodes, state, **kwargs):
            state.add_node(100.0, 200.0)
            state.add_node(300.0, 400.0)
            state.add_edge(0, 1)
            return _MockWidget()

        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.create_track_widget",
            mock_create_widget,
        )

        from neurospatial.annotation.track_graph import annotate_track_graph
        from neurospatial.ops.transforms import VideoCalibration, scale_2d

        image = np.zeros((480, 640, 3), dtype=np.uint8)

        # Create a simple calibration (scale by 0.5)
        transform = scale_2d(0.5, 0.5)
        calibration = VideoCalibration(transform, frame_size_px=(640, 480))

        result = annotate_track_graph(image=image, calibration=calibration)

        # pixel_positions should have original pixel values
        assert result.pixel_positions[0] == (100.0, 200.0)
        assert result.pixel_positions[1] == (300.0, 400.0)

    def test_coordinates_in_cm_with_calibration(self, monkeypatch) -> None:
        """With calibration, node_positions should be transformed to cm."""
        # Custom setup to add nodes in the widget callback
        mock_napari = _make_mock_napari_module()

        import sys

        monkeypatch.setitem(sys.modules, "napari", mock_napari)
        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.napari", mock_napari, raising=False
        )

        def mock_setup_track_layers(viewer):
            edges_layer = _MockShapesLayer("Track Edges")
            nodes_layer = _MockPointsLayer("Track Nodes")
            mock_napari._viewer.shapes.append(edges_layer)
            mock_napari._viewer.points.append(nodes_layer)
            return edges_layer, nodes_layer

        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.setup_track_layers",
            mock_setup_track_layers,
        )

        def mock_create_widget(viewer, edges, nodes, state, **kwargs):
            # Add nodes at pixel positions (100, 200) and (300, 200)
            state.add_node(100.0, 200.0)
            state.add_node(300.0, 200.0)
            state.add_edge(0, 1)
            return _MockWidget()

        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.create_track_widget",
            mock_create_widget,
        )

        from neurospatial.annotation.track_graph import annotate_track_graph
        from neurospatial.ops.transforms import VideoCalibration, scale_2d

        image = np.zeros((480, 640, 3), dtype=np.uint8)

        # Create calibration: scale by 0.5 (so 100px -> 50cm)
        transform = scale_2d(0.5, 0.5)
        calibration = VideoCalibration(transform, frame_size_px=(640, 480))

        result = annotate_track_graph(image=image, calibration=calibration)

        # node_positions should be transformed (scaled by 0.5)
        # Note: VideoCalibration.transform_px_to_cm also flips Y
        assert len(result.node_positions) == 2
        # X coordinates should be scaled: 100 * 0.5 = 50, 300 * 0.5 = 150
        assert abs(result.node_positions[0][0] - 50.0) < 0.1
        assert abs(result.node_positions[1][0] - 150.0) < 0.1


# -----------------------------------------------------------------------------
# End-to-End Integration Tests
# -----------------------------------------------------------------------------


class TestFullWorkflowIntegration:
    """End-to-end tests for track graph annotation workflow."""

    def test_full_workflow_creates_valid_environment(self, monkeypatch) -> None:
        """Full workflow from annotation to Environment should work."""
        pytest.importorskip("track_linearization")

        # Custom setup to add nodes and edges
        mock_napari = _make_mock_napari_module()

        import sys

        monkeypatch.setitem(sys.modules, "napari", mock_napari)
        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.napari", mock_napari, raising=False
        )

        def mock_setup_track_layers(viewer):
            edges_layer = _MockShapesLayer("Track Edges")
            nodes_layer = _MockPointsLayer("Track Nodes")
            mock_napari._viewer.shapes.append(edges_layer)
            mock_napari._viewer.points.append(nodes_layer)
            return edges_layer, nodes_layer

        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.setup_track_layers",
            mock_setup_track_layers,
        )

        def mock_create_widget(viewer, edges, nodes, state, **kwargs):
            # Create a simple linear track
            state.add_node(0.0, 0.0, label="start")
            state.add_node(10.0, 0.0)
            state.add_node(20.0, 0.0, label="end")
            state.add_edge(0, 1)
            state.add_edge(1, 2)
            state.set_start_node(0)
            return _MockWidget()

        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.create_track_widget",
            mock_create_widget,
        )

        from neurospatial.annotation.track_graph import annotate_track_graph

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = annotate_track_graph(image=image)

        # Should be able to create environment from result
        assert result.track_graph is not None
        env = result.to_environment(bin_size=2.0, name="test_track")

        # Environment should be valid
        assert env is not None
        assert env.name == "test_track"
        assert env.n_bins > 0
        assert env.is_linearized_track  # Track environments are 1D

    def test_environment_has_correct_bin_count(self, monkeypatch) -> None:
        """Environment from annotation should have expected bin count."""
        pytest.importorskip("track_linearization")

        # Custom setup to add nodes and edges
        mock_napari = _make_mock_napari_module()

        import sys

        monkeypatch.setitem(sys.modules, "napari", mock_napari)
        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.napari", mock_napari, raising=False
        )

        def mock_setup_track_layers(viewer):
            edges_layer = _MockShapesLayer("Track Edges")
            nodes_layer = _MockPointsLayer("Track Nodes")
            mock_napari._viewer.shapes.append(edges_layer)
            mock_napari._viewer.points.append(nodes_layer)
            return edges_layer, nodes_layer

        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.setup_track_layers",
            mock_setup_track_layers,
        )

        def mock_create_widget(viewer, edges, nodes, state, **kwargs):
            # Create a track with known length: 0 -> 20 (20 units)
            state.add_node(0.0, 0.0)
            state.add_node(20.0, 0.0)
            state.add_edge(0, 1)
            return _MockWidget()

        monkeypatch.setattr(
            "neurospatial.annotation.track_graph.create_track_widget",
            mock_create_widget,
        )

        from neurospatial.annotation.track_graph import annotate_track_graph

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = annotate_track_graph(image=image)

        # Create environment with bin_size=5
        # Track length is 20 units, so ~4-5 bins expected
        env = result.to_environment(bin_size=5.0)

        # Bin count should be approximately track_length / bin_size
        # Allow some tolerance for edge effects
        assert env.n_bins >= 3
        assert env.n_bins <= 6


# -----------------------------------------------------------------------------
# Mock classes for testing without napari
# -----------------------------------------------------------------------------


def _setup_mocks(monkeypatch, captured_state=None):
    """Set up all mocks needed for annotate_track_graph tests.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture.
    captured_state : list, optional
        If provided, the state passed to create_track_widget will be appended.
    """
    mock_napari = _make_mock_napari_module()

    # Patch napari import in sys.modules and the module reference
    import sys

    # Use monkeypatch.setitem to patch sys.modules (ensures cleanup after test)
    monkeypatch.setitem(sys.modules, "napari", mock_napari)

    # Also patch the module reference in the track_graph module
    monkeypatch.setattr(
        "neurospatial.annotation.track_graph.napari", mock_napari, raising=False
    )

    # Patch setup_track_layers to return mock layers
    def mock_setup_track_layers(viewer):
        edges_layer = _MockShapesLayer("Track Edges")
        nodes_layer = _MockPointsLayer("Track Nodes")
        mock_napari._viewer.shapes.append(edges_layer)
        mock_napari._viewer.points.append(nodes_layer)
        return edges_layer, nodes_layer

    monkeypatch.setattr(
        "neurospatial.annotation.track_graph.setup_track_layers",
        mock_setup_track_layers,
    )

    # Patch create_track_widget to return mock widget
    def mock_create_widget(viewer, edges, nodes, state, **kwargs):
        if captured_state is not None:
            captured_state.append(state)
        return _MockWidget()

    monkeypatch.setattr(
        "neurospatial.annotation.track_graph.create_track_widget",
        mock_create_widget,
    )

    return mock_napari


def _make_mock_napari_module():
    """Create a mock napari module with a fresh viewer."""
    viewer = _MockViewer()
    return _MockNapari(viewer)


class _MockViewer:
    """Mock napari viewer for testing."""

    def __init__(self):
        self.title = ""
        self.status = ""
        self.images = []
        self.shapes = []
        self.points = []
        self.dock_widgets_added = 0
        self._window = _MockWindow(self)
        self._key_bindings = {}

    def bind_key(self, key):
        """Mock key binding decorator."""

        def decorator(func):
            self._key_bindings[key] = func
            return func

        return decorator

    @property
    def window(self):
        return self._window

    def add_image(self, data, name="", rgb=False):
        self.images.append({"data": data, "name": name, "rgb": rgb})
        return _MockLayer(name)

    def add_shapes(self, data=None, name="", **kwargs):
        layer = _MockShapesLayer(name)
        self.shapes.append(layer)
        return layer

    def add_points(self, data=None, name="", **kwargs):
        layer = _MockPointsLayer(name)
        self.points.append(layer)
        return layer

    def close(self):
        pass


class _MockWindow:
    """Mock napari window."""

    def __init__(self, viewer):
        self._viewer = viewer

    def add_dock_widget(self, widget, name="", area="right"):
        self._viewer.dock_widgets_added += 1

    def resize(self, w, h):
        pass


class _MockEvent:
    """Mock napari event emitter."""

    def __init__(self):
        self._callbacks = []

    def connect(self, callback):
        """Register a callback for this event."""
        self._callbacks.append(callback)


class _MockEvents:
    """Mock napari events container."""

    def __init__(self):
        self.data = _MockEvent()
        self.mode = _MockEvent()


class _MockCallbackList:
    """Mock callback list that supports decorator pattern."""

    def __init__(self):
        self._callbacks = []

    def append(self, func):
        """Support both append(func) and @append decorator pattern."""
        self._callbacks.append(func)
        return func


class _MockLayer:
    """Mock napari layer."""

    def __init__(self, name):
        self.name = name
        self.data = []
        self.events = _MockEvents()
        self.mouse_drag_callbacks = _MockCallbackList()
        self._key_bindings = {}

    def bind_key(self, key, overwrite=False):
        """Mock key binding decorator."""

        def decorator(func):
            self._key_bindings[key] = func
            return func

        return decorator


class _MockShapesLayer(_MockLayer):
    """Mock napari Shapes layer."""

    def add_paths(self, paths, **kwargs):
        self.data.extend(paths)


class _MockPointsLayer(_MockLayer):
    """Mock napari Points layer."""

    @property
    def face_color(self):
        return np.array([[1, 0, 0, 1]])

    @face_color.setter
    def face_color(self, value):
        pass

    @property
    def size(self):
        return np.array([10])

    @size.setter
    def size(self, value):
        pass

    @property
    def mode(self):
        return "pan_zoom"

    @mode.setter
    def mode(self, value):
        pass

    @property
    def selected_data(self):
        """Return empty set of selected point indices."""
        return set()


class _MockNapari:
    """Mock napari module."""

    def __init__(self, viewer):
        self._viewer = viewer

    def Viewer(self, title="", **kwargs):
        """Mock napari Viewer, accepting show kwarg and other kwargs."""
        self._viewer.title = title
        return self._viewer

    def run(self):
        # Don't block - just return immediately
        pass


class _MockWidget:
    """Mock widget for testing."""

    def __init__(self):
        self._widget = None

    @property
    def native(self):
        return self

    def sync_from_state(self):
        """Mock sync_from_state method - no-op for testing."""

    def set_mode(self, mode):
        """Mock set_mode method - no-op for testing."""


# -----------------------------------------------------------------------------
# Tests: invalid initial_edges are rejected with a warning (not silently dropped)
# -----------------------------------------------------------------------------


class TestInitialEdgeValidation:
    """Invalid ``initial_edges`` entries raise rather than vanish silently.

    Driven through the headless ``_apply_initial_edges`` helper (the same path
    ``annotate_track_graph`` uses) so no napari viewer is launched.
    """

    @staticmethod
    def _two_node_state():
        from neurospatial.annotation._track_state import TrackBuilderState

        state = TrackBuilderState()
        state.add_node(0.0, 0.0)
        state.add_node(10.0, 0.0)
        return state

    def test_out_of_range_initial_edge_raises(self):
        """An initial edge to a missing node raises and names the edge."""
        from neurospatial.annotation.track_graph import _apply_initial_edges

        state = self._two_node_state()

        # Node index 5 does not exist (only nodes 0 and 1).
        with pytest.raises(ValueError, match=r"Invalid initial edge \(0, 5\)"):
            _apply_initial_edges(state, [(0, 5)])

        assert state.edges == []

    def test_self_loop_initial_edge_raises(self):
        """A self-loop initial edge raises and is not added."""
        from neurospatial.annotation.track_graph import _apply_initial_edges

        state = self._two_node_state()

        with pytest.raises(ValueError, match="self-loops"):
            _apply_initial_edges(state, [(0, 0)])

        assert state.edges == []

    def test_duplicate_initial_edge_raises(self):
        """A duplicate initial edge raises and is not added twice."""
        from neurospatial.annotation.track_graph import _apply_initial_edges

        state = self._two_node_state()

        with pytest.raises(ValueError, match="duplicate"):
            _apply_initial_edges(state, [(0, 1), (1, 0)])

        # The first (valid) edge was added; the reversed duplicate was refused.
        assert state.edges == [(0, 1)]

    def test_valid_initial_edges_added_without_warning(self):
        """Valid initial edges are added and emit no warning."""
        import warnings as _warnings

        from neurospatial.annotation.track_graph import _apply_initial_edges

        state = self._two_node_state()
        state.add_node(20.0, 0.0)

        with _warnings.catch_warnings():
            _warnings.simplefilter("error")
            _apply_initial_edges(state, [(0, 1), (1, 2)])

        assert state.edges == [(0, 1), (1, 2)]


def _return_despite_warnings(monkeypatch):
    """Answer the Check Annotations dialog: some edits leave the graph in pieces."""
    from neurospatial.annotation import _session

    monkeypatch.setattr(_session, "_accept_with_warnings", lambda *_: True)


# For tests whose edits leave the graph in pieces, which is not their subject.
in_pieces = pytest.mark.filterwarnings(
    "ignore:The track is in 2 separate pieces", "ignore:No edge reaches"
)


@pytest.mark.gui
@in_pieces
@pytest.mark.parametrize(
    "edit",
    [
        "native_delete",
        "assignment_delete",
        "widget_delete",
        "move",
        "assignment_move",
        "add",
    ],
)
def test_native_and_widget_edits_share_atomic_history(monkeypatch, edit):
    """Public wiring preserves node identity and topology across edits and undo."""
    napari = pytest.importorskip("napari")
    from neurospatial.annotation import track_graph as module

    captured = {}
    create = module.create_track_widget

    def capture(viewer, edges, nodes, state, **kwargs):
        widget = create(viewer, edges, nodes, state, **kwargs)
        captured.update(
            viewer=viewer, edges=edges, nodes=nodes, state=state, widget=widget
        )
        return widget

    def run():
        state = captured["state"]
        nodes = captured["nodes"]
        widget = captured["widget"]
        try:
            state.set_start_node(4)
            widget.sync_from_state()
            before = state._snapshot()
            depth = len(state.undo_stack)
            if edit in {"native_delete", "assignment_delete"}:
                if edit == "native_delete":
                    nodes.selected_data = {1, 3}
                    nodes.remove_selected()
                else:
                    nodes.data = nodes.data[[0, 2, 4]]
                assert state.node_labels == ["a", "c", "e"]
                assert state.edges == [(0, 1), (1, 2)]
                assert state.start_node == 2
            elif edit == "widget_delete":
                widget._node_combo.setCurrentIndex(1)
                widget._on_delete_node()
                assert state.node_labels == ["a", "c", "d", "e"]
                assert state.edges == [(0, 1), (1, 3)]
                assert state.start_node == 3
            elif edit == "assignment_move":
                data = nodes.data.copy()
                data[2] = [12, 22]
                nodes.data = data
                assert state.nodes[2] == (22, 12)
            elif edit == "move":
                # Actual napari drag protocol: before event, in-place movement,
                # and one completed event on mouse release.
                from napari.layers.base._base_constants import ActionType

                nodes.events.data(action=ActionType.CHANGING, data_indices=(2,))
                nodes.data[2] = [12, 22]
                nodes.events.data(action=ActionType.CHANGED, data_indices=(2,))
                assert state.nodes[2] == (22, 12)
                assert state.edges == before["edges"]
            else:
                nodes.add([[10, 40], [10, 45]])
                assert len(state.nodes) == 7
                assert state.node_labels[-2:] == ["", ""]
            after = state._snapshot()
            assert len(state.undo_stack) == depth + 1
            assert state.undo()
            widget.sync_from_state()
            assert state._snapshot() == before
            np.testing.assert_array_equal(nodes.data, np.asarray(state.nodes)[:, ::-1])
            assert state.redo()
            widget.sync_from_state()
            assert state._snapshot() == after
        finally:
            captured["viewer"].close()

    _return_despite_warnings(monkeypatch)
    monkeypatch.setattr(module, "create_track_widget", capture)
    monkeypatch.setattr(napari, "run", run)
    module.annotate_track_graph(
        image=np.zeros((50, 50, 3), dtype=np.uint8),
        initial_nodes=np.array([[5, 5], [10, 5], [20, 5], [25, 5], [35, 5]], float),
        initial_edges=[(0, 2), (2, 4), (1, 3)],
        initial_node_labels=["a", "b", "c", "d", "e"],
    )


@pytest.mark.gui
@pytest.mark.parametrize(
    "edit", ["duplicate_native", "duplicate_assignment", "mixed_assignment"]
)
def test_native_duplicate_identity_and_rejected_assignment(monkeypatch, edit):
    """Ambiguous coordinate assignments cannot corrupt node identities or history."""
    napari = pytest.importorskip("napari")
    from neurospatial.annotation import track_graph as module

    captured = {}
    create = module.create_track_widget

    def capture(viewer, edges, nodes, state, **kwargs):
        widget = create(viewer, edges, nodes, state, **kwargs)
        captured.update(viewer=viewer, nodes=nodes, state=state, widget=widget)
        return widget

    def run():
        state, nodes = captured["state"], captured["nodes"]
        try:
            before = state._snapshot()
            depth = len(state.undo_stack)
            if edit == "duplicate_native":
                nodes.selected_data = {1}
                nodes.remove_selected()
                assert state.node_labels == ["first", "last"]
                assert state.edges == [(0, 1)]
                assert len(state.undo_stack) == depth + 1
                state.undo()
                captured["widget"].sync_from_state()
                assert state._snapshot() == before
            else:
                data = nodes.data[[0, 2]].copy()
                if edit == "mixed_assignment":
                    data[1] = [0, 3]
                with pytest.raises(ValueError, match="remove_selected"):
                    nodes.data = data
                assert state._snapshot() == before
                assert len(state.undo_stack) == depth
                np.testing.assert_array_equal(
                    nodes.data, np.asarray(state.nodes)[:, ::-1]
                )
        finally:
            captured["viewer"].close()

    monkeypatch.setattr(module, "create_track_widget", capture)
    monkeypatch.setattr(napari, "run", run)
    module.annotate_track_graph(
        image=np.zeros((20, 20, 3), dtype=np.uint8),
        initial_nodes=np.array([[0, 0], [0, 0], [2, 0]], float),
        initial_edges=[(0, 2), (1, 2)],
        initial_node_labels=["first", "duplicate", "last"],
    )


@pytest.mark.gui
@in_pieces
@pytest.mark.parametrize("edit", ["delete", "label", "geometry", "preview"])
def test_native_edges_and_labels_follow_graph_history(monkeypatch, edit):
    """The public session exports the graph displayed after native edits."""
    napari = pytest.importorskip("napari")
    from neurospatial.annotation import track_graph as module
    from neurospatial.annotation._track_widget import (
        _clear_edge_preview,
        _show_edge_preview,
    )

    captured = {}
    create = module.create_track_widget

    def capture(viewer, edges, nodes, state, **kwargs):
        widget = create(viewer, edges, nodes, state, **kwargs)
        captured.update(viewer=viewer, edges=edges, state=state, widget=widget)
        return widget

    def run():
        state, edges, widget = (captured[key] for key in ("state", "edges", "widget"))
        before = state._snapshot()
        depth = len(state.undo_stack)
        if edit == "delete":
            edges.selected_data = {0, 2}
            edges.remove_selected()
            assert state.edges == [(1, 2)]
        elif edit == "label":
            widget._node_combo.setCurrentIndex(1)
            widget._label_input.setText("junction")
            widget._on_apply_label()
            assert state.node_labels[1] == "junction"
        elif edit == "geometry":
            paths = [path.copy() for path in edges.data]
            paths[0][0] += 3
            edges.data = paths
            assert "Move nodes" in captured["viewer"].status
            assert state._snapshot() == before
            np.testing.assert_array_equal(edges.data[0], [[5, 5], [5, 10]])
        else:
            state.edge_start_node = 0
            for _ in range(2):
                _show_edge_preview(state, edges, (20, 20))
                assert len(edges.data) == 4
                _clear_edge_preview(edges)
                assert len(edges.data) == 3
            state.edge_start_node = None
            assert state._snapshot() == before
        if edit in {"delete", "label"}:
            assert len(state.undo_stack) == depth + 1
            after = state._snapshot()
            assert state.undo()
            widget.sync_from_state()
            assert state._snapshot() == before
            assert state.redo()
            widget.sync_from_state()
            assert state._snapshot() == after
        else:
            assert len(state.undo_stack) == depth
        captured["viewer"].window._qt_window.close()

    _return_despite_warnings(monkeypatch)
    monkeypatch.setattr(module, "create_track_widget", capture)
    monkeypatch.setattr(napari, "run", run)
    result = module.annotate_track_graph(
        image=np.zeros((40, 40, 3), np.uint8),
        initial_nodes=np.array([[5, 5], [10, 5], [20, 5], [25, 5]], float),
        initial_edges=[(0, 1), (1, 2), (2, 3)],
    )
    assert result.edges == captured["state"].edges
    assert result.node_labels == captured["state"].node_labels


@pytest.mark.gui
@pytest.mark.parametrize("close_method", ["save", "window"])
def test_track_invalid_close_preserves_draft_for_retry(monkeypatch, close_method):
    """Zero-length edges stay editable after both supported close paths."""
    napari = pytest.importorskip("napari")
    from qtpy.QtWidgets import QMessageBox

    from neurospatial.annotation import track_graph as module

    captured = {}
    errors = []
    create = module.create_track_widget

    def capture(viewer, edges, nodes, state, **kwargs):
        widget = create(viewer, edges, nodes, state, **kwargs)
        captured.update(viewer=viewer, nodes=nodes, state=state, widget=widget)
        return widget

    def run():
        viewer, widget = captured["viewer"], captured["widget"]
        if close_method == "save":
            widget._on_save()
        else:
            assert not viewer.window._qt_window.close()
        assert len(viewer.layers) == 3
        assert captured["state"].nodes == [(5.0, 5.0), (5.0, 5.0)]
        # Correct the draft with a native node move, then retry.
        captured["nodes"].data = np.array([[5, 5], [5, 20]], float)
        widget._on_save()

    monkeypatch.setattr(module, "create_track_widget", capture)
    monkeypatch.setattr(napari, "run", run)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: errors.append(args[-1]))
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    from neurospatial.annotation import _session

    monkeypatch.setattr(
        _session, "_keep_editing", lambda parent, error: not errors.append(str(error))
    )
    result = module.annotate_track_graph(
        image=np.zeros((40, 40, 3), np.uint8),
        initial_nodes=np.array([[5, 5], [5, 5]], float),
        initial_edges=[(0, 1)],
    )
    assert errors
    assert result.track_graph.edges[0, 1]["distance"] == 15


@pytest.mark.gui
@pytest.mark.parametrize("invalid_draft", ["one_node", "delete_last_edge"])
def test_track_incomplete_window_close_retains_draft(monkeypatch, invalid_draft):
    """OS close retains nonempty incomplete drafts until corrected."""
    napari = pytest.importorskip("napari")
    from neurospatial.annotation import track_graph as module

    captured = {}
    errors = []
    create = module.create_track_widget

    def capture(viewer, edges, nodes, state, **kwargs):
        widget = create(viewer, edges, nodes, state, **kwargs)
        captured.update(
            viewer=viewer, edges=edges, nodes=nodes, state=state, widget=widget
        )
        return widget

    def run():
        viewer, state = captured["viewer"], captured["state"]
        if invalid_draft == "delete_last_edge":
            captured["edges"].selected_data = {0}
            captured["edges"].remove_selected()
        before = state._snapshot()
        assert not viewer.window._qt_window.close()
        assert state._snapshot() == before
        assert len(viewer.layers) == 3
        if invalid_draft == "one_node":
            captured["nodes"].add([[5, 20]])
        assert state.add_edge(0, 1)
        captured["widget"].sync_from_state()
        assert viewer.window._qt_window.close()

    monkeypatch.setattr(module, "create_track_widget", capture)
    monkeypatch.setattr(napari, "run", run)
    from neurospatial.annotation import _session

    monkeypatch.setattr(
        _session, "_keep_editing", lambda parent, error: not errors.append(str(error))
    )
    result = module.annotate_track_graph(
        image=np.zeros((40, 40, 3), np.uint8),
        initial_nodes=np.array(
            [[5, 5]] if invalid_draft == "one_node" else [[5, 5], [20, 5]], float
        ),
        initial_edges=[] if invalid_draft == "one_node" else [(0, 1)],
    )
    assert errors
    assert "Need at least" in errors[0]
    assert result.edges == [(0, 1)]


@pytest.mark.gui
@in_pieces
@pytest.mark.parametrize("edit", ["delete", "geometry"])
def test_native_fractional_edge_coordinates_preserve_exact_layer_contract(
    monkeypatch, edit
):
    """Float32 display conversion permits deletion but detects representable edits."""
    napari = pytest.importorskip("napari")
    from neurospatial.annotation import track_graph as module

    captured = {}
    create = module.create_track_widget

    def capture(viewer, edges, nodes, state, **kwargs):
        widget = create(viewer, edges, nodes, state, **kwargs)
        captured.update(viewer=viewer, edges=edges, state=state, widget=widget)
        return widget

    def run():
        state, edges = captured["state"], captured["edges"]
        before = state._snapshot()
        depth = len(state.undo_stack)
        if edit == "delete":
            edges.selected_data = {0}
            edges.remove_selected()
            assert state.edges == [(1, 2)]
            assert len(state.undo_stack) == depth + 1
            assert state.undo()
            captured["widget"].sync_from_state()
            assert state._snapshot() == before
            assert state.redo()
            captured["widget"].sync_from_state()
            assert state.edges == [(1, 2)]
        else:
            paths = [path.copy() for path in edges.data]
            original = paths[0].copy()
            paths[0][0, 0] = np.nextafter(paths[0][0, 0], np.float32(np.inf))
            assert paths[0][0, 0] != original[0, 0]
            edges.data = paths
            assert "Move nodes" in captured["viewer"].status
            np.testing.assert_array_equal(edges.data[0], original)
            assert state._snapshot() == before
            assert len(state.undo_stack) == depth
        assert captured["viewer"].window._qt_window.close()

    _return_despite_warnings(monkeypatch)
    monkeypatch.setattr(module, "create_track_widget", capture)
    monkeypatch.setattr(napari, "run", run)
    result = module.annotate_track_graph(
        image=np.zeros((40, 40, 3), np.uint8),
        initial_nodes=np.array([[0.1, 0.2], [10.3, 0.4], [20.7, 0.8]], float),
        initial_edges=[(0, 1), (1, 2)],
    )
    assert result.edges == captured["state"].edges

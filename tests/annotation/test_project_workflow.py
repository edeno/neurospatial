"""Native Qt checks for project saving and shared annotation history."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neurospatial.annotation._polygon_outline import polygon_outline
from neurospatial.annotation.project import AnnotationProject
from neurospatial.annotation.segmentation import SegmentationProposal
from neurospatial.ops.transforms import VideoCalibration, calibrate_from_scale_bar

pytestmark = pytest.mark.gui


@pytest.fixture
def session_factory():
    napari = pytest.importorskip("napari")
    from neurospatial.annotation._napari_widget import (
        create_annotation_widget,
        setup_shapes_layer_for_annotation,
    )
    from neurospatial.annotation._workflow import AnnotationProjectSession

    sessions = []

    def create(
        *,
        initial_mode="region",
        project_path=None,
        project_saved=False,
        autosave_interval=None,
        populate=None,
    ):
        viewer = napari.Viewer(show=False)
        shapes = setup_shapes_layer_for_annotation(viewer, initial_mode)
        if populate is not None:
            populate(shapes)
        controls = create_annotation_widget(viewer, initial_mode=initial_mode)
        viewer.window.add_dock_widget(controls, name="Annotations")
        session = AnnotationProjectSession(
            viewer,
            shapes,
            controls,
            AnnotationProject(
                np.zeros((16, 24, 3), dtype=np.uint8),
                video_path="original-movie.mp4",
                frame_index=12,
                mode="both",
                bin_size=2.0,
            ),
            project_path=project_path,
            project_saved=project_saved,
            autosave_interval=autosave_interval,
            segmentation_provider=None,
        )
        state = (session, viewer, shapes, controls)
        sessions.append(state)
        return state

    yield create
    for session, viewer, _shapes, _controls in reversed(sessions):
        session.dispose()
        viewer.close()


def _accept(session, proposal):
    return session.accept_outline(polygon_outline(proposal))


def _draw_region(shapes, controls, vertices):
    shapes.add(np.asarray(vertices, dtype=float), shape_type="polygon")
    controls.flush_pending()


def test_save_project_preserves_invalid_draft_without_export_or_close(
    session_factory, tmp_path
):
    session, viewer, shapes, controls = session_factory()
    bowtie = np.array([[1, 2], [10, 12], [1, 12], [10, 2]], dtype=float)
    _draw_region(shapes, controls, bowtie)
    session.checkpoint()
    path = tmp_path / "unfinished.npz"
    session.save_project(path)
    project = AnnotationProject.load(path)
    assert len(project.shapes) == 1
    assert_array_equal(project.shapes[0].vertices, bowtie[:, ::-1])
    assert project.shapes[0].role == "region"
    assert project.video_path == "original-movie.mp4"
    assert project.frame_index == 12
    assert project.frame.shape == (16, 24, 3)
    assert shapes in viewer.layers
    assert viewer.window._qt_window.isVisible() is False
    # Saving a draft must not pretend it has become scientifically valid.
    from neurospatial.annotation.core import _process_annotation_results

    with pytest.raises(ValueError, match="invalid"):
        _process_annotation_results(shapes, "regions", None, None, None, "last")


def test_autosave_flushes_edits_without_closing_or_exporting(session_factory, tmp_path):
    path = tmp_path / "autosave.npz"
    session, viewer, shapes, controls = session_factory(
        project_path=path, autosave_interval=1.0
    )
    _draw_region(shapes, controls, [[1, 1], [1, 10], [10, 10], [10, 1]])
    session._autosave_timer.timeout.emit()
    project = AnnotationProject.load(path)
    assert len(project.shapes) == 1
    assert shapes in viewer.layers
    assert len(shapes.data) == 1
    assert session._autosave_timer.isActive()
    # Another autosave captures edits after the first write to the same file.
    shapes.data = [shapes.data[0] + 1.0]
    session._autosave_timer.timeout.emit()
    updated = AnnotationProject.load(path)
    assert_array_equal(updated.shapes[0].vertices, project.shapes[0].vertices + 1)


def test_initial_region_with_missing_metadata_value_starts_saves_and_has_no_history(
    session_factory, tmp_path
):
    from shapely.geometry import box

    from neurospatial.annotation._draft import add_polygons

    def populate(shapes):
        add_polygons(
            shapes, [(box(1, 1, 8, 8), "zone", "region", {"depth": None})], None
        )

    session, _viewer, _shapes, _controls = session_factory(populate=populate)
    # Unchanged metadata must not look like an edit.
    session.checkpoint()
    session.checkpoint()
    assert not session._undo
    path = tmp_path / "draft.nsp"
    session.save_project(path)
    assert AnnotationProject.load(path).shapes[0].metadata["depth"] is None


def test_pasted_polygon_with_hole_gets_its_own_identities_and_saves(
    session_factory, tmp_path
):
    from shapely.geometry import Polygon

    from neurospatial.annotation._draft import add_polygons

    def populate(shapes):
        ring = Polygon(
            [(1, 1), (10, 1), (10, 10), (1, 10)], [[(4, 4), (6, 4), (6, 6), (4, 6)]]
        )
        add_polygons(shapes, [(ring, "zone", "region", {"source": "import"})], None)

    session, _viewer, shapes, _controls = session_factory(populate=populate)
    shapes.selected_data = {0, 1}
    shapes._copy_data()
    shapes._paste_data()
    assert len(shapes.data) == 4
    path = tmp_path / "draft.nsp"
    session.save_project(path)
    saved = AnnotationProject.load(path).shapes
    assert len({shape.identifier for shape in saved}) == 4
    original, hole, copy, copied_hole = saved
    assert hole.parent_id == original.identifier
    assert copied_hole.parent_id == copy.identifier
    assert (original.name, copy.name) == ("zone", "zone_2")
    assert dict(copy.metadata) == {"source": "import"}
    # Export sees distinct polygons, each with its own hole.
    from neurospatial.annotation.core import _process_annotation_results

    result = _process_annotation_results(shapes, "regions", None, None, None, "last")
    assert len(result.regions) == 2
    assert all(len(region.data.interiors) == 1 for region in result.regions.values())


def test_unnamed_outlines_continue_the_region_numbering(session_factory):
    session, _viewer, shapes, controls = session_factory()
    mask = np.zeros((16, 24), dtype=bool)
    mask[1:6, 1:6] = True
    mask[3:4, 3:4] = False
    mask[8:12, 1:6] = True
    _accept(session, SegmentationProposal(mask))
    mask = np.zeros((16, 24), dtype=bool)
    mask[1:6, 10:14] = True
    _accept(session, SegmentationProposal(mask))
    _draw_region(shapes, controls, [[13, 16], [13, 20], [15, 20], [15, 16]])
    top_level = [
        name
        for name, parent in zip(
            shapes.features["name"], shapes.features["_parent_id"], strict=True
        )
        if not parent
    ]
    assert top_level[:3] == ["region_1", "region_2", "region_3"]


def test_resumed_project_is_not_rewritten_until_edited(
    session_factory, tmp_path, monkeypatch
):
    path = tmp_path / "draft.nsp"
    path.write_bytes(b"resumed project")
    saves = []
    monkeypatch.setattr(
        AnnotationProject, "save", lambda self, target, **kwargs: saves.append(1)
    )
    session, _viewer, shapes, controls = session_factory(
        project_path=path, project_saved=True, autosave_interval=1.0
    )
    session._autosave_timer.timeout.emit()
    assert not saves
    _draw_region(shapes, controls, [[1, 1], [1, 10], [10, 10], [10, 1]])
    session._autosave_timer.timeout.emit()
    assert saves == [1]


def test_accepted_components_and_hole_are_one_undoable_annotation_edit(session_factory):
    session, viewer, shapes, _controls = session_factory()
    mask = np.zeros((16, 24), dtype=bool)
    mask[1:10, 1:10] = True
    mask[4:6, 4:6] = False
    mask[11:14, 16:20] = True
    _accept(session, SegmentationProposal(mask, metadata={"model": "test"}))
    # Two exteriors and one interior all survive as editable linked rings.
    assert len(shapes.data) == 3
    roles = list(shapes.features["role"])
    assert roles.count("region") == 3
    parents = list(shapes.features["_parent_id"])
    identifiers = list(shapes.features["_polygon_id"])
    assert sum(bool(parent) for parent in parents) == 1
    assert next(parent for parent in parents if parent) in identifiers
    from shapely.geometry import Point
    from shapely.ops import unary_union

    from neurospatial.annotation.core import _process_annotation_results

    result = _process_annotation_results(shapes, "regions", None, None, None, "last")
    region_union = unary_union([result.regions[name].data for name in result.regions])
    assert region_union.area == pytest.approx(float(mask.sum()))
    assert not region_union.covers(Point(4, 4))
    assert region_union.covers(Point(17, 12))
    saved_geometry = [ring.copy() for ring in shapes.data]
    saved_features = shapes.features.copy()
    assert viewer.layers.selection.active is shapes
    session.undo()
    assert len(shapes.data) == 0
    session.redo()
    assert len(shapes.data) == 3
    for actual, expected in zip(shapes.data, saved_geometry, strict=True):
        assert_array_equal(actual, expected)
    assert shapes.features.equals(saved_features)


def test_history_shares_unchanged_shapes_between_steps(session_factory):
    session, _viewer, shapes, controls = session_factory()
    _draw_region(shapes, controls, [[1, 1], [1, 10], [10, 10], [10, 1]])
    session.checkpoint()
    first = session._current.shapes[0]
    _draw_region(shapes, controls, [[12, 12], [12, 15], [15, 15], [15, 12]])
    session.checkpoint()
    # The untouched region is the same object in both history steps.
    assert session._current.shapes[0] is first
    assert session._undo[-1].shapes[0] is first
    shapes.data = [shapes.data[0] + 1.0, shapes.data[1]]
    session.checkpoint()
    assert session._current.shapes[0] is not first
    assert session._current.shapes[1] is session._undo[-1].shapes[1]


def test_redo_survives_the_delayed_checkpoint_after_undo(session_factory):
    from qtpy.QtTest import QTest

    session, _viewer, shapes, controls = session_factory()
    _draw_region(shapes, controls, [[1, 1], [1, 10], [10, 10], [10, 1]])
    session.checkpoint()
    session.undo()
    assert len(shapes.data) == 0
    # Any change the session made while restoring triggers only a checkpoint
    # that finds nothing new; it must not discard the redo step.
    QTest.qWait(300)
    assert session.redo_button.isEnabled()
    session.redo()
    assert len(shapes.data) == 1


def test_calibration_and_explicit_bin_size_share_history_without_moving_shapes(
    session_factory,
):
    session, _viewer, shapes, controls = session_factory()
    _draw_region(shapes, controls, [[1, 1], [1, 10], [10, 10], [10, 1]])
    session.checkpoint()
    original = shapes.data[0].copy()
    calibration = VideoCalibration(
        calibrate_from_scale_bar((0, 0), (10, 0), 5.0, (24, 16)), (24, 16)
    )
    # A 2 pixel bin at 0.5 cm per pixel stays the same grid: 1 cm.
    session.set_calibration(calibration)
    assert session.calibration.cm_per_px == pytest.approx(0.5)
    assert session.bin_size == pytest.approx(1.0)
    assert session.assist.bin_size.value() == pytest.approx(1.0)
    assert session.assist.bin_size.suffix() == " cm"
    session.set_bin_size(3.0)
    session.undo()
    assert session.bin_size == pytest.approx(1.0)
    assert session.assist.bin_size.value() == pytest.approx(1.0)
    session.undo()
    assert session.calibration is None
    assert session.bin_size == 2.0
    assert session.assist.bin_size.value() == 2.0
    assert session.assist.bin_size.suffix() == " px"
    assert_array_equal(shapes.data[0], original)
    session.redo()
    assert session.calibration.cm_per_px == pytest.approx(0.5)
    assert session.bin_size == pytest.approx(1.0)
    assert_array_equal(shapes.data[0], original)
    # Correcting the scale keeps the physical bin size the user chose.
    session.set_calibration(
        VideoCalibration(
            calibrate_from_scale_bar((0, 0), (10, 0), 20.0, (24, 16)), (24, 16)
        )
    )
    assert session.bin_size == pytest.approx(1.0)
    # Clearing returns to pixels: 1 cm at 2 cm/px is half a pixel.
    session.set_calibration(None)
    assert session.bin_size == pytest.approx(0.5)
    assert session.assist.bin_size.suffix() == " px"
    assert_array_equal(shapes.data[0], original)


def test_export_simplification_follows_the_bin_size_unit_rule(session_factory):
    session, _viewer, _shapes, _controls = session_factory()
    session.simplify_tolerance = 2.0  # pixels
    session.checkpoint()
    half_cm_per_px = VideoCalibration(
        calibrate_from_scale_bar((0, 0), (10, 0), 5.0, (24, 16)), (24, 16)
    )
    session.set_calibration(half_cm_per_px)
    assert session.simplify_tolerance == pytest.approx(1.0)  # cm, same in the image
    session.set_calibration(
        VideoCalibration(
            calibrate_from_scale_bar((0, 0), (10, 0), 20.0, (24, 16)), (24, 16)
        )
    )
    assert session.simplify_tolerance == pytest.approx(1.0)  # still 1 cm
    session.undo()
    assert session.simplify_tolerance == pytest.approx(1.0)
    session.undo()
    assert session.simplify_tolerance == pytest.approx(2.0)


def test_simplified_preview_is_accepted_exactly_and_survives_history_and_save(
    session_factory, tmp_path
):
    from shapely.geometry import MultiPolygon

    from neurospatial.annotation._polygon_outline import (
        polygon_outline,
        simplify_polygon_outline,
    )
    from neurospatial.annotation._project_layer import capture_shapes, restore_shapes
    from neurospatial.annotation.core import _process_annotation_results
    from neurospatial.regions.core import _thaw_metadata

    session, _viewer, shapes, controls = session_factory()
    mask = np.zeros((16, 24), dtype=bool)
    for row in range(1, 13):
        mask[row, 1 : 9 + row // 3] = True
    mask[5:7, 4:6] = False
    mask[10:14, 17:21] = True
    provider_metadata = {
        "provider": "test",
        "settings": {"thresholds": [0.2, 0.8]},
        "polygon_outline": {"source": ["provider-owned", 3]},
    }
    proposal = SegmentationProposal(mask, metadata=provider_metadata)
    exact = polygon_outline(proposal)
    preview = simplify_polygon_outline(exact, 1.0)
    assert preview.vertex_count < exact.vertex_count
    session.accept_outline(preview)
    accepted = capture_shapes(shapes)

    def assert_preview_preserved():
        result = _process_annotation_results(
            shapes, "regions", None, None, None, "last"
        )
        actual = MultiPolygon([result.regions[name].data for name in result.regions])
        assert actual.equals_exact(MultiPolygon(preview.polygons), 0.0)
        assert sum(len(p.interiors) for p in actual.geoms) == 1
        for name in result.regions:
            metadata = _thaw_metadata(result.regions[name].metadata)
            assert metadata["provider"] == "test"
            assert metadata["settings"] == {"thresholds": [0.2, 0.8]}
            assert metadata["polygon_outline"] == {
                "simplify_tolerance_px": 1.0,
                "proposal_metadata": {"source": ["provider-owned", 3]},
            }

    assert_preview_preserved()
    assert proposal.metadata == provider_metadata
    session.undo()
    assert len(shapes.data) == 0
    session.redo()
    assert_preview_preserved()
    path = tmp_path / "simplified.nsp"
    session.save_project(path)
    loaded = AnnotationProject.load(path)
    assert len(loaded.shapes) == len(accepted) == 3
    for actual, expected in zip(loaded.shapes, accepted, strict=True):
        assert_array_equal(actual.vertices, expected.vertices)
        assert actual.metadata == expected.metadata
    with shapes.events.blocker_all():
        restore_shapes(loaded.shapes, shapes)
    controls.sync_from_layer()
    assert_preview_preserved()


@pytest.mark.parametrize("role", ["wall", "landmark", "environment"])
def test_unsupported_assisted_outline_does_not_partially_mutate_history(
    session_factory, role
):
    session, _viewer, shapes, controls = session_factory(initial_mode=role)
    assert controls.next_annotation()[0] == role
    mask = np.zeros((16, 24), dtype=bool)
    mask[1:4, 1:4] = True
    mask[10:14, 16:20] = True
    # Walls and landmarks refuse an area; an environment refuses two components.
    with pytest.raises(
        ValueError, match=r"An outline is an area|needs one connected outline"
    ):
        _accept(session, SegmentationProposal(mask))
    assert len(shapes.data) == 0
    session.undo()
    assert len(shapes.data) == 0


@pytest.mark.parametrize("autosave_interval", [1.0, 1e308])
def test_dispose_stops_autosave_and_can_follow_viewer_close(
    session_factory, tmp_path, autosave_interval
):
    session, viewer, _shapes, _controls = session_factory(
        project_path=tmp_path / "draft.npz", autosave_interval=autosave_interval
    )
    timer = session._autosave_timer
    assert timer.isActive()
    assert 1 <= timer.interval() <= 2_147_483_647
    viewer.close()
    session.dispose()
    assert not timer.isActive()
    session.dispose()


def test_failed_save_preserves_previous_file_and_unsaved_editor(
    session_factory, tmp_path, monkeypatch
):
    from pathlib import Path

    session, viewer, shapes, controls = session_factory()
    _draw_region(shapes, controls, [[1, 1], [1, 10], [10, 10], [10, 1]])
    path = tmp_path / "draft.nsp"
    session.save_project(path)
    previous_file = path.read_bytes()
    previous_geometry = shapes.data[0].copy()
    shapes.data = [previous_geometry + 1.0]

    def fail_replace(_source, _target):
        msg = "Disk write interrupted"
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError, match="Disk write interrupted"):
            session.save_project()
    assert path.read_bytes() == previous_file
    assert list(tmp_path.iterdir()) == [path]
    assert shapes in viewer.layers
    assert_array_equal(shapes.data[0], previous_geometry + 1.0)
    assert session.project_path == path
    # A failed save leaves both editing and retry available.
    session.save_project()
    assert_array_equal(
        AnnotationProject.load(path).shapes[0].vertices,
        (previous_geometry + 1.0)[:, ::-1],
    )
    session.undo()
    assert_array_equal(shapes.data[0], previous_geometry)


def test_environment_replacement_cancel_then_confirm_preserves_holes_on_undo(
    session_factory, monkeypatch
):
    from qtpy.QtWidgets import QMessageBox
    from shapely.geometry import Polygon

    from neurospatial.annotation._draft import add_polygons
    from neurospatial.annotation.core import _process_annotation_results

    session, _viewer, shapes, controls = session_factory(initial_mode="environment")
    original_boundary = Polygon(
        [(1, 1), (12, 1), (12, 12), (1, 12)],
        [[(4, 4), (7, 4), (7, 7), (4, 7)]],
    )
    roi = Polygon([(8, 8), (10, 8), (10, 10), (8, 10)])
    with shapes.events.blocker_all():
        add_polygons(
            shapes,
            [
                (original_boundary, "original", "environment", None),
                (roi, "reward", "region", {"task": "reward"}),
            ],
            None,
        )
    controls.sync_from_layer()
    session.checkpoint()
    original_geometry = [ring.copy() for ring in shapes.data]
    original_features = shapes.features.copy()
    mask = np.zeros((16, 24), dtype=bool)
    mask[1:14, 1:15] = True
    proposal = SegmentationProposal(mask)
    answers = [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]
    monkeypatch.setattr(QMessageBox, "question", lambda *args: answers.pop(0))
    # Declining the replacement is a choice, not an error.
    assert _accept(session, proposal) is False
    assert shapes.features.equals(original_features)
    for actual, expected in zip(shapes.data, original_geometry, strict=True):
        assert_array_equal(actual, expected)
    assert _accept(session, proposal) is True
    assert len(shapes.data) == 2
    assert list(shapes.features["role"]).count("environment") == 1
    assert "reward" in list(shapes.features["name"])
    session.undo()
    assert shapes.features.equals(original_features)
    for actual, expected in zip(shapes.data, original_geometry, strict=True):
        assert_array_equal(actual, expected)
    result = _process_annotation_results(shapes, "both", 1.0, None, None, "last")
    assert not result.environment.contains(np.array([[5.0, 5.0]]))[0]
    assert result.environment.contains(np.array([[9.0, 9.0]]))[0]
    assert result.regions["reward"].data.equals(roi)
    assert result.regions["reward"].metadata["task"] == "reward"
    session.redo()
    assert len(shapes.data) == 2
    assert sum(bool(parent) for parent in shapes.features["_parent_id"]) == 0
    assert answers == []


def test_accept_as_mirrors_the_next_shape_role_and_name(session_factory):
    session, _viewer, _shapes, controls = session_factory(initial_mode="environment")
    role, name = session.assist.accept_as_role, session.assist.accept_as_name
    assert (role.currentText(), name.text()) == ("environment", "arena")
    role.setCurrentText("region")
    assert controls.role_selector.value == "region"
    name.setText("reward")
    name.textEdited.emit("reward")
    assert controls.next_annotation() == ("region", "reward")
    # Roles an outline cannot become leave the choice visibly open.
    controls.role_selector.value = "wall"
    assert role.currentIndex() == -1
    controls.role_selector.value = "hole"
    assert role.currentText() == "hole"


def test_units_summary_estimates_bins_and_follows_calibration(session_factory):
    session, _viewer, shapes, controls = session_factory()
    assert session.assist.units_toggle.text().endswith("2 px bins")
    _draw_region(shapes, controls, [[0, 0], [0, 20], [10, 20], [10, 0]])
    controls.role_selector.value = "environment"
    shapes.features.loc[0, "role"] = "environment"
    session.checkpoint()
    # A 20 x 10 pixel environment at 2 pixel bins.
    assert "≈ 50 bins" in session.assist.units_toggle.text()
    session.set_calibration(
        VideoCalibration(
            calibrate_from_scale_bar((0, 0), (10, 0), 5.0, (24, 16)), (24, 16)
        )
    )
    # The grid keeps its size in the image, so the count is unchanged.
    assert "1 cm bins, ≈ 50 bins" in session.assist.units_toggle.text()


def _drawn_vertices(viewer, shapes):
    """Count vertices in the canvas mesh after pending redraws run."""
    from qtpy.QtWidgets import QApplication

    for _ in range(20):
        QApplication.processEvents()
    visual = viewer.window._qt_viewer.canvas.layer_to_visual[shapes]
    vertices = visual.node._subvisuals[0]._meshdata.get_vertices()
    return 0 if vertices is None else len(vertices)


def test_undo_redo_and_accept_redraw_the_canvas(session_factory):
    session, viewer, shapes, controls = session_factory()
    # An empty layer draws a placeholder mesh.
    empty = _drawn_vertices(viewer, shapes)
    _draw_region(shapes, controls, [[10, 10], [10, 15], [15, 15], [15, 10]])
    session.checkpoint()
    one = _drawn_vertices(viewer, shapes)
    _draw_region(shapes, controls, [[1, 1], [1, 6], [6, 6], [6, 1]])
    session.checkpoint()
    two = _drawn_vertices(viewer, shapes)
    assert two > one > empty
    session.undo()
    assert _drawn_vertices(viewer, shapes) == one
    session.undo()
    assert _drawn_vertices(viewer, shapes) == empty
    session.redo()
    session.redo()
    assert _drawn_vertices(viewer, shapes) == two
    mask = np.zeros((16, 24), dtype=bool)
    mask[2:6, 18:22] = True
    _accept(session, SegmentationProposal(mask))
    assert _drawn_vertices(viewer, shapes) > two


def test_checkpoints_and_autosave_wait_for_a_shape_being_drawn(
    session_factory, tmp_path, monkeypatch
):
    from qtpy.QtTest import QTest

    warnings_shown = []
    monkeypatch.setattr(
        "napari.utils.notifications.show_warning", warnings_shown.append
    )
    path = tmp_path / "draft.annotation.npz"
    session, _viewer, shapes, _controls = session_factory(
        project_path=path, autosave_interval=1.0
    )
    # napari's first click of a drawing adds a row that the controls process
    # only when the drawing finishes; the last vertex follows the mouse.
    shapes.mode = "add_polygon"
    shapes._is_creating = True
    shapes.add(
        np.array([[1.0, 1.0], [1.0, 10.0], [10.0, 10.0], [10.0, 1.0]]),
        shape_type="polygon",
        gui=True,
    )
    # The selection state napari's mouse handler keeps while drawing.
    shapes.selected_data = {0}
    shapes._value = (0, 4)
    shapes._moving_value = (0, 4)
    session._changed()
    QTest.qWait(300)
    session._autosave_timer.timeout.emit()
    assert not warnings_shown
    assert "still being drawn" not in session.status.text()
    assert not path.exists()
    assert session._checkpoint_timer.isActive()
    shapes._finish_drawing()
    # The deferred checkpoint records the finished shape.
    for _ in range(30):
        if session._current.shapes:
            break
        QTest.qWait(100)
    assert len(session._current.shapes) == 1
    assert not warnings_shown


def test_undo_keys_follow_the_brush_while_painting_an_outline(session_factory):
    session, viewer, shapes, controls = session_factory()
    _draw_region(shapes, controls, [[10, 10], [10, 15], [15, 15], [15, 10]])
    session.checkpoint()
    preview = session.assist.outline_preview
    mask = np.zeros((16, 24), dtype=bool)
    mask[2:6, 18:22] = True
    preview.display(SegmentationProposal(mask))
    preview.edit()
    preview.mask_layer.brush_size = 1
    preview.mask_layer.paint((10, 3), 1)
    painted = np.asarray(preview.mask_layer.data).copy()
    assert painted[10, 3]
    undo_key, redo_key = session._shortcuts[1:]
    undo_key.activated.emit()
    # The stroke is undone and the committed region is kept.
    assert not np.asarray(preview.mask_layer.data)[10, 3]
    assert len(shapes.data) == 1
    assert len(session._current.shapes) == 1
    assert len(preview.snapshot().polygons) == 1
    redo_key.activated.emit()
    np.testing.assert_array_equal(preview.mask_layer.data, painted)
    assert len(preview.snapshot().polygons) == 2
    # With the annotation layer active, the keys undo committed edits again.
    viewer.layers.selection.active = shapes
    undo_key.activated.emit()
    assert len(shapes.data) == 0


def test_done_returns_the_calibration_applied_in_the_editor(monkeypatch):
    import functools

    napari = pytest.importorskip("napari")

    from neurospatial.annotation import _session, _workflow, core
    from neurospatial.annotation.project import AnnotationShape

    monkeypatch.setattr(napari, "Viewer", functools.partial(napari.Viewer, show=False))
    sessions = []
    original_init = _workflow.AnnotationProjectSession.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        sessions.append(self)

    monkeypatch.setattr(_workflow.AnnotationProjectSession, "__init__", init)
    calibration = VideoCalibration(
        calibrate_from_scale_bar((0, 0), (10, 0), 5.0, (24, 16)), (24, 16)
    )

    def run(viewer, prepare):
        # Calibrate in the dock, with no project file, then click Done.
        sessions[0].set_calibration(calibration)
        try:
            return prepare()
        finally:
            viewer.close()

    monkeypatch.setattr(_session, "run_annotation_session", run)
    draft = AnnotationProject(
        np.zeros((16, 24, 3), dtype=np.uint8),
        mode="both",
        bin_size=2.0,
        shapes=[
            AnnotationShape(
                np.array([[1.0, 1.0], [1.0, 20.0], [14.0, 20.0], [14.0, 1.0]]),
                name="arena",
                role="environment",
            )
        ],
    )
    result = core.annotate_project(draft, autosave_interval=None)
    assert result.calibration.to_dict() == calibration.to_dict()
    assert result.environment.units == "cm"
    # Pixel tracking maps into the environment with the returned calibration.
    center_cm = result.calibration.transform_px_to_cm(np.array([[10.5, 7.5]]))
    assert result.environment.contains(center_cm).all()


def test_resumed_ellipse_boundary_is_estimated_and_exported_as_drawn(tmp_path):
    """A round arena keeps its area through save, resume, estimate and export."""
    pytest.importorskip("napari")
    from neurospatial.annotation import core
    from neurospatial.annotation._workflow import AnnotationProjectSession
    from neurospatial.annotation.project import AnnotationShape

    corners = np.array([[10, 10], [90, 10], [90, 70], [10, 70]], dtype=float)
    path = tmp_path / "round.annotation.npz"
    AnnotationProject(
        np.zeros((80, 100, 3), dtype=np.uint8),
        shapes=[
            AnnotationShape(
                corners, shape_type="ellipse", role="environment", name="arena"
            )
        ],
        bin_size=1.0,
    ).save(path)
    project = AnnotationProject.load(path)
    viewer, shapes, controls = core._setup_annotation_viewer(
        path, project.frame, "both", None, None, None, None, draft=project
    )
    session = AnnotationProjectSession(
        viewer,
        shapes,
        controls,
        project,
        project_path=None,
        project_saved=False,
        autosave_interval=None,
        segmentation_provider=None,
    )
    try:
        area = np.pi * 40 * 30
        assert session.assist._grid_estimate == pytest.approx(area, rel=1e-3)
        result = core._process_annotation_results(
            shapes, "both", 1.0, None, None, "last"
        )
        assert result.environment.arena.polygon.area == pytest.approx(area, rel=1e-3)
        assert shapes.shape_type == ["ellipse"]
    finally:
        session.dispose()
        viewer.close()


@pytest.fixture
def annotate(monkeypatch):
    """Call the public entry points with a real viewer that is never shown.

    ``annotate.edit`` runs on the session just before Done.
    """
    import functools
    from types import SimpleNamespace

    napari = pytest.importorskip("napari")

    from neurospatial.annotation import _session, _workflow, core

    monkeypatch.setattr(napari, "Viewer", functools.partial(napari.Viewer, show=False))
    monkeypatch.setattr(
        core, "_load_video_frame", lambda *args: np.zeros((100, 200, 3), dtype=np.uint8)
    )
    calls = SimpleNamespace(
        edit=lambda session: None,
        video=functools.partial(core.annotate_video, "unused.mp4"),
        project=core.annotate_project,
    )
    sessions = []
    original_init = _workflow.AnnotationProjectSession.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        sessions.append(self)

    def run(viewer, prepare):
        try:
            calls.edit(sessions[-1])
            return prepare()
        finally:
            viewer.close()

    monkeypatch.setattr(_workflow.AnnotationProjectSession, "__init__", init)
    monkeypatch.setattr(_session, "run_annotation_session", run)
    return calls


def _cm_calibration(cm_per_px):
    return VideoCalibration(
        calibrate_from_scale_bar(
            (0, 0), (100, 0), 100 * cm_per_px, frame_size_px=(200, 100)
        ),
        (200, 100),
    )


def test_point_regions_are_returned_with_the_drawn_ones(annotate, tmp_path):
    from shapely.geometry import box

    from neurospatial.regions import Region, Regions

    regions = Regions(
        [
            Region("goal", "point", [20.0, 12.5], {"role": "reward"}),
            Region("zone", "polygon", box(30, 10, 40, 20), {"role": "reward"}),
        ]
    )
    path = tmp_path / "arena.annotation.npz"
    first = annotate.video(
        initial_regions=regions,
        initial_boundary=box(5, 5, 90, 45),
        calibration=_cm_calibration(0.5),
        bin_size=2.0,
        project_path=path,
    )
    resumed = annotate.project(path)
    for result in (first, resumed):
        for found in (result.regions, result.environment.regions):
            assert set(found) == {"goal", "zone"}
            assert found["goal"].kind == "point"
            assert_allclose(found["goal"].data, [20.0, 12.5])
            assert dict(found["goal"].metadata) == {"role": "reward"}
            assert found["zone"].metadata["role"] == "reward"

    # A corrected scale moves points and polygons together.
    annotate.edit = lambda session: session.set_calibration(_cm_calibration(1.0))
    recalibrated = annotate.project(path)
    assert_allclose(recalibrated.regions["goal"].data, [40.0, 25.0])
    assert_allclose(recalibrated.regions["zone"].data.bounds, [60, 20, 80, 40])


def test_a_drawn_region_cannot_take_a_point_regions_name(annotate):
    from shapely.geometry import box

    from neurospatial.regions import Region, Regions

    def draw(session):
        session.controls.role_selector.value = "region"
        session.controls.name_input.value = "goal"
        _draw_region(
            session.layer, session.controls, [[10, 10], [10, 20], [20, 20], [20, 10]]
        )

    annotate.edit = draw
    goal = Regions([Region("goal", "point", [20.0, 12.0])])
    with pytest.raises(ValueError, match=r"\['goal'\] are already used.*Rename"):
        annotate.video(
            initial_regions=goal, initial_boundary=box(5, 5, 90, 45), bin_size=2.0
        )


@pytest.mark.parametrize(
    ("n_points", "received"),
    [(2, "only the 2 point region(s) you started with"), (0, "empty result")],
)
def test_done_says_what_is_returned_when_nothing_is_drawn(
    annotate, monkeypatch, n_points, received
):
    from qtpy.QtWidgets import QMessageBox

    from neurospatial.regions import Region, Regions

    asked = []

    def answer(_parent, _title, text, *_buttons):
        asked.append(text)
        return QMessageBox.StandardButton.No

    def click_done(session):
        (done,) = [w for w in session.controls if getattr(w, "text", "") == "Done"]
        done.native.click()

    monkeypatch.setattr(QMessageBox, "question", answer)
    annotate.edit = click_done
    goals = [Region(f"goal {i}", "point", [20.0, 12.0 + i]) for i in range(n_points)]
    with pytest.warns(UserWarning, match="No annotations were drawn") as record:
        result = annotate.video(initial_regions=Regions(goals), mode="regions")
    assert len(result.regions) == n_points
    for goal in goals:
        assert_array_equal(result.regions[goal.name].data, goal.data)
    assert received in str(record[0].message)
    (text,) = asked
    assert received in text


def test_a_point_region_outside_the_image_plane_is_refused_before_opening(annotate):
    from neurospatial.regions import Region, Regions

    annotate.edit = lambda session: pytest.fail("Must reject before opening a viewer")
    with pytest.raises(ValueError, match=r"'perch' has 3 coordinate\(s\)"):
        annotate.video(
            initial_regions=Regions([Region("perch", "point", [1.0, 2.0, 3.0])]),
            mode="regions",
        )


def test_wall_fit_split_exports_a_wall_that_snap_refuses(annotate, tmp_path):
    """A pillar smaller than a bin blocks "snap"; the project keeps "split"."""
    from shapely.geometry import box

    def draw_pillar(session):
        session.controls.role_selector.value = "wall"
        session.controls.name_input.value = "pillar"
        _draw_region(
            session.layer, session.controls, [[41, 41], [41, 43], [43, 43], [43, 41]]
        )
        session.save_if_path()

    path = tmp_path / "arena.annotation.npz"
    annotate.edit = draw_pillar
    arena = {"initial_boundary": box(0, 0, 100, 100), "bin_size": 10.0}
    with pytest.raises(ValueError, match="cannot place wall 'pillar'"):
        annotate.video(**arena, project_path=path)
    split = annotate.video(**arena, wall_fit="split").environment
    assert split.arena.wall_names == ("pillar",)
    assert split.n_bins > 100

    annotate.edit = lambda session: None
    assert AnnotationProject.load(path).wall_fit == "snap"
    resumed = annotate.project(path, wall_fit="split").environment
    assert resumed.n_bins == split.n_bins
    assert AnnotationProject.load(path).wall_fit == "split"
    assert annotate.project(path).environment.n_bins == split.n_bins


def _click_polygon(shapes, corners, cursor):
    """Click ``(row, column)`` corners, then leave the canvas without Enter."""
    from types import SimpleNamespace

    from napari.utils._proxies import ReadOnlyWrapper
    from napari.utils.interactions import (
        mouse_move_callbacks,
        mouse_press_callbacks,
        mouse_release_callbacks,
    )

    def event(kind, position):
        event = SimpleNamespace(
            type=kind,
            position=position,
            pos=np.asarray(position, dtype=float),
            button=1,
            modifiers=(),
            handled=False,
            is_dragging=False,
            view_direction=None,
            dims_displayed=[0, 1],
            dims_point=[0, 0],
        )
        return ReadOnlyWrapper(event, exceptions=("handled",))

    for corner in corners:
        mouse_move_callbacks(shapes, event("mouse_move", corner))
        mouse_press_callbacks(shapes, event("mouse_press", corner))
        mouse_release_callbacks(shapes, event("mouse_release", corner))
    mouse_move_callbacks(shapes, event("mouse_move", cursor))


_CORNERS = [(20.0, 20.0), (20.0, 80.0), (80.0, 80.0), (80.0, 20.0)]


@pytest.mark.parametrize("start", range(4))
@pytest.mark.parametrize("step", [1, -1])
def test_done_leaves_out_the_vertex_that_follows_the_cursor(annotate, start, step):
    corners = np.roll(_CORNERS, -start, axis=0)[::step]

    def draw(session):
        _click_polygon(session.layer, map(tuple, corners), cursor=(50.0, 199.0))
        assert session.layer._is_creating

    annotate.edit = draw
    result = annotate.video(bin_size=10.0)
    assert result.environment.n_bins == 36
    assert result.environment.bin_sizes.sum() == pytest.approx(3600)


def _set_bin_size(session, _path):
    session.assist.bin_size.setValue(5.0)


def _calibrate(session, _path):
    session.set_calibration(
        VideoCalibration(
            calibrate_from_scale_bar((0, 0), (10, 0), 5, frame_size_px=(24, 16)),
            (24, 16),
        )
    )


@pytest.mark.parametrize(
    ("act", "bin_size"),
    [
        (_set_bin_size, 5.0),
        (_calibrate, 1.0),
        (lambda session, path: session.save_project(path), 2.0),
    ],
    ids=["bin size", "calibration", "save"],
)
def test_settings_and_save_finish_the_shape_being_drawn(
    session_factory, tmp_path, act, bin_size
):
    session, _viewer, shapes, _controls = session_factory()
    corners = [(2.0, 2.0), (2.0, 8.0), (8.0, 8.0), (8.0, 2.0)]
    _click_polygon(shapes, corners, cursor=(5.0, 23.0))
    path = tmp_path / "draft.annotation.npz"
    act(session, path)
    assert session.bin_size == session.assist.bin_size.value() == bin_size
    assert f"{bin_size:g} " in session.assist.units_toggle.text()
    (shape,) = session._current.shapes
    assert_allclose(shape.vertices, np.array(corners)[:, ::-1])
    if path.exists():
        (saved,) = AnnotationProject.load(path).shapes
        assert_allclose(saved.vertices, shape.vertices)


def _type_bin_size(session, text):
    from qtpy.QtTest import QTest

    session.assist.bin_size.selectAll()
    QTest.keyClicks(session.assist.bin_size, text)


@pytest.mark.parametrize("text", ["1.5", "12.5", "0.75", "25"])
def test_a_typed_bin_size_arrives_whole_as_one_edit(session_factory, text):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    session, *_ = session_factory()
    _type_bin_size(session, text)
    # Work that is not an answer to the typing leaves the text alone.
    session._autosave_timer.timeout.emit()
    assert session.assist.bin_size.cleanText() == text
    QTest.keyClick(session.assist.bin_size, Qt.Key.Key_Return)
    assert session.bin_size == session.assist.bin_size.value() == float(text)
    assert [state.bin_size for state in session._undo] == [2.0]


def test_a_typed_bin_size_is_saved_without_enter(session_factory, tmp_path):
    path = tmp_path / "draft.annotation.npz"
    session, *_ = session_factory(project_path=path)
    _type_bin_size(session, "1.5")
    session._autosave()
    assert session.assist.bin_size.cleanText() == "1.5"
    assert AnnotationProject.load(path).bin_size == 2.0
    session.save_project()
    assert AnnotationProject.load(path).bin_size == 1.5


def test_a_typed_bin_size_is_calibrated_without_enter(session_factory, tmp_path):
    session, *_ = session_factory()
    _type_bin_size(session, "1.5")
    _calibrate(session, tmp_path)
    assert session.bin_size == session.assist.bin_size.value() == 0.75


def test_a_typed_bin_size_is_used_by_done_without_enter(annotate):
    def draw(session):
        session.layer.add(np.array(_CORNERS), shape_type="polygon")
        _type_bin_size(session, "7.5")

    annotate.edit = draw
    result = annotate.video(bin_size=10.0)
    assert_allclose(result.environment.bin_sizes, 7.5**2)


def test_a_refused_bin_size_is_not_left_in_the_box(session_factory):
    session, _viewer, shapes, controls = session_factory()
    _draw_region(shapes, controls, [[1, 1], [1, 10], [10, 10], [10, 1]])
    # A shape without its identity, as after an edit from outside the editor.
    with shapes.events.blocker_all():
        shapes.features["_polygon_id"] = [""]
    session.assist.bin_size.setValue(5.0)
    assert session.bin_size == session.assist.bin_size.value() == 2.0
    assert "2 px bins" in session.assist.units_toggle.text()
    assert "Could not change output bin size" in session.assist.status.text()


def test_documented_keys_act_with_the_annotations_layer_active(
    session_factory, tmp_path
):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QApplication

    path = tmp_path / "draft.annotation.npz"
    _session, viewer, shapes, controls = session_factory(
        initial_mode="environment", project_path=path
    )
    canvas = viewer.window._qt_viewer.canvas.native
    role = controls.role_selector

    def press(key, modifier=Qt.KeyboardModifier.NoModifier):
        QTest.keyClick(canvas, key, modifier)
        QApplication.processEvents()
        controls.flush_pending()

    assert viewer.layers.selection.active is shapes
    press(Qt.Key.Key_R)
    assert (role.value, str(shapes.mode)) == ("region", "add_polygon")
    press(Qt.Key.Key_E)
    assert (role.value, str(shapes.mode)) == ("environment", "add_polygon")
    press(Qt.Key.Key_M)
    assert role.value == "hole"

    press(Qt.Key.Key_R)
    corners = [(2.0, 2.0), (2.0, 8.0), (8.0, 8.0), (8.0, 2.0)]
    for finish in (Qt.Key.Key_Return, Qt.Key.Key_Escape):
        _click_polygon(shapes, corners, cursor=(5.0, 23.0))
        press(finish)
        assert not shapes._is_creating
        assert_allclose(shapes.data[-1], corners)

    press(Qt.Key.Key_4)
    assert str(shapes.mode) == "direct"
    press(Qt.Key.Key_P)
    assert str(shapes.mode) == "add_polygon"
    press(Qt.Key.Key_5)
    assert str(shapes.mode) == "select"
    assert len(shapes.data) == 2
    for remove in (Qt.Key.Key_3, Qt.Key.Key_Delete):
        shapes.selected_data = {0}
        press(remove)
    assert len(shapes.data) == 0


def test_save_and_history_shortcuts_reach_the_session(session_factory, tmp_path):
    from qtpy.QtGui import QKeySequence
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QApplication

    path = tmp_path / "draft.annotation.npz"
    session, viewer, shapes, controls = session_factory(project_path=path)
    # Qt runs neither command when napari's File menu also has the save key.
    save_key = QKeySequence(QKeySequence.StandardKey.Save)
    menu = viewer.window.file_menu
    assert save_key not in [action.shortcut() for action in menu.actions()]
    window = viewer.window._qt_window
    window.show()
    window.activateWindow()
    if not QTest.qWaitForWindowActive(window):
        pytest.skip("this display cannot activate a window, which shortcuts need")
    canvas = viewer.window._qt_viewer.canvas.native

    def press(standard_key):
        combination = QKeySequence(standard_key)[0]
        QTest.keyClick(canvas, combination.key(), combination.keyboardModifiers())
        QApplication.processEvents()

    _draw_region(shapes, controls, [[1, 1], [1, 10], [10, 10], [10, 1]])
    press(QKeySequence.StandardKey.Save)
    assert len(AnnotationProject.load(path).shapes) == 1
    press(QKeySequence.StandardKey.Undo)
    assert len(shapes.data) == 0
    press(QKeySequence.StandardKey.Redo)
    assert len(shapes.data) == 1

    # The save key goes back to napari's menu for later viewers.
    session.dispose()
    assert save_key in [action.shortcut() for action in menu.actions()]


def _press_enter(session, _path):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    canvas = session.viewer.window._qt_viewer.canvas.native
    QTest.keyClick(canvas, Qt.Key.Key_Return)


@pytest.mark.parametrize(
    ("tool", "corners"),
    [
        ("add_polygon", [(10.0, 10.0)]),
        ("add_polygon", [(10.0, 10.0), (10.0, 14.0)]),
        ("add_polyline", [(10.0, 10.0)]),
    ],
)
@pytest.mark.parametrize(
    "act",
    [_press_enter, _set_bin_size, lambda session, path: session.save_project(path)],
    ids=["enter", "bin size", "save"],
)
def test_a_drawing_too_short_to_keep_leaves_nothing_behind(
    session_factory, tmp_path, act, tool, corners
):
    path = tmp_path / "draft.annotation.npz"
    session, _viewer, shapes, controls = session_factory(project_path=path)
    kept = [[1, 1], [1, 6], [6, 6]]
    _draw_region(shapes, controls, kept)
    shapes.mode = tool
    _click_polygon(shapes, corners, cursor=(5.0, 20.0))
    act(session, path)
    session.checkpoint()
    assert len(shapes.data) == len(shapes.features) == 1
    assert_allclose(shapes.data[0], kept)

    # The next drawing and its autosave are unaffected.
    shapes.mode = "add_polygon"
    _click_polygon(shapes, [(8, 8), (8, 14), (14, 14)], cursor=(5.0, 20.0))
    shapes._finish_drawing()
    controls.flush_pending()
    session._autosave()
    saved = AnnotationProject.load(path).shapes
    assert [(s.name, s.role, len(s.vertices)) for s in saved] == [
        ("region_1", "region", 3),
        ("region_1_2", "region", 3),
    ]


@pytest.mark.parametrize("n_corners", [1, 2])
def test_done_ignores_a_drawing_too_short_to_keep(annotate, n_corners):
    def draw(session):
        session.layer.add(np.array(_CORNERS), shape_type="polygon")
        session.controls.flush_pending()
        _click_polygon(session.layer, _CORNERS[:n_corners], cursor=(50.0, 199.0))

    annotate.edit = draw
    assert annotate.video(bin_size=10.0).environment.n_bins == 36

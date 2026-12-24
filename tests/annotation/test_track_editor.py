"""The track editor, used through its panel, keys and mouse."""

from __future__ import annotations

import numpy as np
import pytest

from tests.annotation.track_editor import run_track_editor

pytestmark = pytest.mark.gui

pytest.importorskip("napari")
pytest.importorskip("qtpy")

THREE_NODES = np.array([[100, 100], [200, 100], [300, 100]], float)


def _enter_from_dropdown(editor, mode):
    editor.choose_mode(mode)


def _enter_from_key(editor, mode):
    editor.press({"add_node": "2", "add_edge": "E", "delete": "3"}[mode])


def _finish(editor):
    """Leave a track that closes without a question: one edge and a start node."""
    editor.nodes.selected_data = set(range(2, len(editor.state.nodes)))
    editor.nodes.remove_selected()
    editor.state.add_edge(0, 1)
    editor.state.set_start_node(0)


@pytest.mark.parametrize("enter", [_enter_from_dropdown, _enter_from_key])
@pytest.mark.parametrize("before", ["add_node", "add_edge", "delete"])
@pytest.mark.parametrize("mode", ["add_node", "add_edge", "delete"])
def test_a_click_does_what_the_chosen_mode_says(monkeypatch, enter, before, mode):
    """Every mode, reached from every other, by dropdown or by key."""

    def use(editor):
        enter(editor, before)
        enter(editor, mode)
        assert editor.widget._mode_combo.currentText() == mode
        assert editor.viewer.layers.selection.active is editor.nodes
        editor.click(100, 100)
        editor.click(200, 100)
        if mode == "add_node":
            assert len(editor.state.nodes) == 5
            assert editor.state.edges == [(1, 2)]
        elif mode == "add_edge":
            assert len(editor.state.nodes) == 3
            assert editor.state.edges == [(1, 2), (0, 1)]
        else:
            assert len(editor.state.nodes) == 3
            assert editor.nodes.selected_data == {1}
            assert editor.state.edges == [(1, 2)]
        _finish(editor)

    run_track_editor(
        monkeypatch, use, initial_nodes=THREE_NODES, initial_edges=[(1, 2)]
    )


def test_track_connected_from_the_dropdown_is_one_piece(monkeypatch):
    """Clicks near the nodes join them; they do not add nodes beside them."""

    def use(editor):
        for x in (100, 200, 300):
            editor.click(x, 100)
        editor.choose_mode("add_edge")
        for x, y in [(102, 99), (198, 101), (201, 102), (299, 98)]:
            editor.click(x, y)
        editor.state.set_start_node(0)

    result = run_track_editor(monkeypatch, use)
    assert result.node_positions == [(100, 100), (200, 100), (300, 100)]
    assert result.edges == [(0, 1), (1, 2)]
    env = result.to_environment(bin_size=5.0)
    linear = env.to_linear(np.array([[105.0, 100.0], [295.0, 100.0]]))
    np.testing.assert_allclose(linear, [5.0, 195.0])


def test_choosing_the_shown_mode_again_ends_panning(monkeypatch):
    """After key 4 pans the image, the shown mode can still be chosen."""

    def use(editor):
        editor.press("4")
        editor.choose_mode("add_node")
        editor.click(400, 100)
        assert len(editor.state.nodes) == 4
        _finish(editor)

    run_track_editor(
        monkeypatch, use, initial_nodes=THREE_NODES, initial_edges=[(0, 1), (1, 2)]
    )


@pytest.mark.parametrize("leave", [_enter_from_dropdown, _enter_from_key])
def test_changing_mode_drops_a_half_made_edge(monkeypatch, leave):
    """An edge started before a mode change is not finished after it."""

    def use(editor):
        editor.choose_mode("add_edge")
        editor.click(100, 100)
        assert editor.state.edge_start_node == 0
        leave(editor, "add_node")
        leave(editor, "add_edge")
        editor.click(300, 100)
        assert editor.state.edges == [(0, 1), (1, 2)]
        editor.state.set_start_node(0)

    run_track_editor(
        monkeypatch, use, initial_nodes=THREE_NODES, initial_edges=[(0, 1), (1, 2)]
    )


def test_choosing_a_node_keeps_the_mode(monkeypatch):
    """The Node dropdown highlights a node without starting to delete."""

    def use(editor):
        editor.choose_mode("add_edge")
        editor.choose_node(2)
        assert editor.nodes.selected_data == {2}
        assert editor.state.mode == "add_edge"
        editor.click(100, 100)
        editor.click(300, 100)
        assert editor.state.edges == [(0, 1), (1, 2), (0, 2)]
        editor.state.set_start_node(0)

    run_track_editor(
        monkeypatch, use, initial_nodes=THREE_NODES, initial_edges=[(0, 1), (1, 2)]
    )


FOUR_NODES = np.array([[100, 100], [200, 100], [300, 100], [400, 100]], float)
FOUR_NODE_LINE = {
    "initial_nodes": FOUR_NODES,
    "initial_edges": [(0, 1), (1, 2), (2, 3)],
}


@pytest.mark.parametrize("node", [0, 2, 3])
def test_panel_buttons_act_on_the_node_selected_on_the_image(monkeypatch, node):
    """Set as Start, Apply Label and Delete Node all use the image selection."""

    def use(editor):
        widget, state = editor.widget, editor.state
        editor.press("3")
        editor.click(*FOUR_NODES[node])
        assert widget._node_combo.currentIndex() == node
        widget._set_start_btn.click()
        assert state.start_node == node
        widget._label_input.setText("goal")
        widget._apply_label_btn.click()
        assert [i for i, label in enumerate(state.node_labels) if label] == [node]
        # Redrawing the panel after each edit keeps panel and image in step.
        assert editor.nodes.selected_data == {node}
        assert widget._node_combo.currentIndex() == node
        assert state.mode == "delete"

        widget._delete_node_btn.click()
        assert state.nodes == [
            tuple(xy) for i, xy in enumerate(FOUR_NODES) if i != node
        ]
        # The node numbers changed: the old number must not pick another node.
        assert editor.nodes.selected_data == set()
        editor.press("Control-Z")
        assert len(state.nodes) == 4
        assert state.start_node == node
        assert editor.nodes.selected_data == set()

    run_track_editor(monkeypatch, use, **FOUR_NODE_LINE)


def test_panel_shows_one_of_several_selected_nodes(monkeypatch):
    """With several nodes selected, the panel never names an unselected one."""

    def use(editor):
        combo = editor.widget._node_combo
        editor.select_on_image(1, 3)
        assert combo.currentIndex() == 1
        editor.select_on_image(1, 2, 3)
        assert combo.currentIndex() == 1
        editor.select_on_image(2, 3)
        assert combo.currentIndex() == 2
        editor.select_on_image()
        assert combo.currentIndex() == 2
        editor.choose_node(0)
        assert editor.nodes.selected_data == {0}
        editor.state.set_start_node(0)

    run_track_editor(monkeypatch, use, **FOUR_NODE_LINE)


def test_panel_follows_a_node_just_placed(monkeypatch):
    """napari selects a node as it is placed, so the panel names that node."""

    def use(editor):
        editor.click(500, 100)
        assert editor.nodes.selected_data == {4}
        assert editor.widget._node_combo.currentText().startswith("Node 4")
        editor.nodes.remove_selected()
        assert len(editor.state.nodes) == 4
        assert editor.widget._node_combo.currentIndex() == 3
        editor.state.set_start_node(0)

    run_track_editor(monkeypatch, use, **FOUR_NODE_LINE)


TWO_PIECES = {"initial_nodes": FOUR_NODES, "initial_edges": [(0, 1), (2, 3)]}


@pytest.mark.parametrize("close", ["save button", "window"])
def test_separate_pieces_are_reported_while_they_can_be_joined(monkeypatch, close):
    """The panel and the closing dialog both name the pieces; editing goes on."""
    dialogs = []

    def keep_editing(messages):
        dialogs.append(messages)
        return True

    def use(editor):
        editor.state.set_start_node(0)
        editor.widget.sync_from_state()
        assert "2 separate pieces" in editor.panel_status
        if close == "save button":
            editor.widget._save_btn.click()
        else:
            editor.viewer.window._qt_window.close()
        assert len(dialogs) == 1
        assert len(dialogs[0]) == 1
        assert "nodes 0, 1; nodes 2, 3" in dialogs[0][0]
        # The editor is still open: join the pieces.
        editor.press("E")
        editor.click(200, 100)
        editor.click(300, 100)
        assert editor.panel_status == "✓ Valid"

    result = run_track_editor(
        monkeypatch, use, keep_editing_on_warnings=keep_editing, **TWO_PIECES
    )
    assert len(dialogs) == 1
    assert result.edges == [(0, 1), (2, 3), (1, 2)]


def test_separate_pieces_can_be_returned(monkeypatch):
    """Two tracks in one image are a valid result; the script is told."""
    with pytest.warns(UserWarning, match="2 separate pieces"):
        result = run_track_editor(
            monkeypatch, lambda editor: editor.state.set_start_node(0), **TWO_PIECES
        )
    assert result.edge_order == [(0, 1), (2, 3)]
    assert result.to_environment(bin_size=10.0).n_bins == 20


def test_panel_shows_every_warning(monkeypatch):
    """One warning does not hide the next."""

    def use(editor):
        editor.widget.sync_from_state()
        assert "2 separate pieces" in editor.panel_status
        assert "No start node set" in editor.panel_status
        assert editor.state.add_edge(1, 2)
        editor.state.set_start_node(0)

    run_track_editor(monkeypatch, use, **TWO_PIECES)


def _calibration(frame_size_px):
    from neurospatial.ops.transforms import VideoCalibration, calibrate_from_scale_bar

    return VideoCalibration(
        calibrate_from_scale_bar((0, 0), (100, 0), 50.0, frame_size_px=frame_size_px),
        frame_size_px=frame_size_px,
    )


def test_calibration_of_another_frame_size_is_refused(monkeypatch):
    """The y flip uses the calibrated frame height, so the sizes must agree."""
    opened = []

    def use(editor):
        opened.append(editor)
        editor.state.set_start_node(0)

    two_nodes = {
        "initial_nodes": np.array([[100, 240], [300, 240]], float),
        "initial_edges": [(0, 1)],
    }
    # The image is 640 pixels wide and 480 high.
    with pytest.raises(ValueError, match=r"frame_size_px must match .*\(640, 480\)"):
        run_track_editor(
            monkeypatch, use, calibration=_calibration((640, 960)), **two_nodes
        )
    with pytest.raises(TypeError, match=r"annotate_track_graph.*VideoCalibration"):
        run_track_editor(monkeypatch, use, calibration=0.5, **two_nodes)
    assert not opened

    result = run_track_editor(
        monkeypatch, use, calibration=_calibration((640, 480)), **two_nodes
    )
    np.testing.assert_allclose(result.node_positions, [(50, 120), (150, 120)])


T_MAZE = {
    "initial_nodes": np.array([[300, 300], [300, 100], [200, 100], [400, 100]], float),
    "initial_edges": [(0, 1), (1, 2), (1, 3)],
}


def test_user_is_told_when_a_layout_set_by_hand_is_dropped(monkeypatch):
    """Each edit that discards it says so once; choosing Auto or undo does not."""
    told = []
    monkeypatch.setattr("napari.utils.notifications.show_info", told.append)

    def use(editor):
        widget, state = editor.widget, editor.state
        editor.open_edge_order()

        def set_by_hand():
            widget._reset_to_auto_btn.click()
            editor.select_order_row(1)
            editor.set_gap(30.0)
            assert state.edge_spacing_override == [0.0, 30.0]
            assert told == []

        set_by_hand()
        editor.choose_node(0)
        widget._set_start_btn.click()  # Node 0 is already the origin.
        assert state.edge_spacing_override == [0.0, 30.0]
        assert told == []

        editor.select_on_image(2)
        editor.press("Shift-S")
        assert state.start_node == 2
        assert state.edge_spacing_override is None
        assert len(told) == 1
        assert "gaps" in told.pop()

        set_by_hand()
        editor.select_order_row(2)
        widget._move_up_btn.click()
        assert state.edge_spacing_override is None
        assert len(told) == 1
        assert "gaps" in told.pop()
        editor.press("Control-Z")
        assert state.edge_spacing_override == [0.0, 30.0]
        assert told == []

        editor.press("Control-Shift-Z")
        assert state.edge_order_override is not None
        editor.select_order_row(0)
        widget._move_down_btn.click()  # No gaps to lose this time.
        widget._reset_to_auto_btn.click()
        assert state.edge_order_override is None
        assert told == []

    run_track_editor(monkeypatch, use, **T_MAZE)


def test_zero_gap_between_arms_is_refused_before_the_window_closes(monkeypatch):
    """A gap that no environment can have is reported while it can be fixed."""
    from qtpy.QtWidgets import QMessageBox

    refused = []

    def use(editor):
        monkeypatch.setattr(QMessageBox, "warning", lambda *a: refused.append(a[-1]))
        editor.state.set_start_node(0)
        editor.widget.sync_from_state()
        editor.open_edge_order()
        assert editor.panel_status == "✓ Valid"
        editor.select_order_row(1)
        editor.set_gap(0.0)
        assert "(1, 2)" in editor.panel_status
        assert "Valid" not in editor.panel_status
        assert not editor.widget.try_save()
        assert len(refused) == 1
        # The gap being mended is still the selected one.
        editor.set_gap(20.0)
        assert editor.panel_status == "✓ Valid"

    result = run_track_editor(monkeypatch, use, **T_MAZE)
    np.testing.assert_array_equal(result.edge_spacing, [0.0, 20.0])
    assert result.to_environment(bin_size=5.0).n_bins == 80


def test_spacing_box_shows_the_gap_it_sets(monkeypatch):
    """Pressing Set without changing the number changes nothing."""

    def use(editor):
        widget, state = editor.widget, editor.state
        state.set_start_node(0)
        widget.sync_from_state()
        editor.open_edge_order()
        rows = [widget._edge_order_list.item(i).text() for i in range(3)]
        assert rows == [
            "1. (0, 1)",
            "2. (1, 2), then a gap of 15.0 pixels",
            "3. (1, 3)",
        ]
        # No row, no gap to set.
        assert not widget._apply_spacing_btn.isEnabled()
        # The last edge has no gap after it, so its row sets the one before it.
        for row, gap, between in [
            (0, 0.0, "1 and 2"),
            (1, 15.0, "2 and 3"),
            (2, 15.0, "2 and 3"),
        ]:
            editor.select_order_row(row)
            assert widget._edge_spacing_spin.value() == gap
            assert between in widget._spacing_label.text()
            widget._apply_spacing_btn.click()
            assert state.compute_edge_spacing().tolist() == [0.0, 15.0]
            assert widget._edge_order_list.currentRow() == row

    run_track_editor(monkeypatch, use, **T_MAZE)


def test_a_moved_edge_stays_selected(monkeypatch):
    """Pressing the arrow twice moves one edge two places."""

    def use(editor):
        editor.state.set_start_node(0)
        editor.widget.sync_from_state()
        editor.open_edge_order()
        editor.select_order_row(2)
        editor.widget._move_up_btn.click()
        editor.widget._move_up_btn.click()
        assert editor.state.edge_order_override == [(1, 3), (0, 1), (1, 2)]
        assert editor.widget._edge_order_list.currentRow() == 0

    run_track_editor(monkeypatch, use, **T_MAZE)

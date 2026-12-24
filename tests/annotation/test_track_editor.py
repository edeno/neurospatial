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
        editor.state.set_start_node(0)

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
        editor.state.set_start_node(0)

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

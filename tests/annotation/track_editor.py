"""Drive the track editor through the panel, keys and mouse a user has.

The editor opened here is the one ``annotate_track_graph`` builds. Clicks and
keys go through napari's own dispatch, as they do from its canvas. The viewer
has no canvas, so no OpenGL context and no visible window are needed.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class TrackEditor:
    """The layers and controls of an open track editor."""

    def __init__(self, viewer: Any, edges: Any, nodes: Any, state: Any, widget: Any):
        self.viewer = viewer
        self.edges = edges
        self.nodes = nodes
        self.state = state
        self.widget = widget

    def click(self, x: float, y: float) -> None:
        """Press and release the mouse at pixel (x, y), as the canvas reports it."""
        from types import SimpleNamespace

        from napari.utils._proxies import ReadOnlyWrapper
        from napari.utils.interactions import (
            mouse_press_callbacks,
            mouse_release_callbacks,
        )

        for kind, run in (
            ("mouse_press", mouse_press_callbacks),
            ("mouse_release", mouse_release_callbacks),
        ):
            event = ReadOnlyWrapper(
                SimpleNamespace(
                    type=kind,
                    position=(y, x),
                    pos=np.array([x, y], dtype=float),
                    button=1,
                    modifiers=(),
                    camera_zoom=1.0,
                    handled=False,
                    is_dragging=False,
                    view_direction=None,
                    up_direction=None,
                    dims_displayed=[0, 1],
                ),
                exceptions=("handled",),
            )
            run(self.viewer, event)
            active = self.viewer.layers.selection.active
            if active is not None:
                run(active, event)

    def press(self, key: str) -> None:
        """Press a key while the canvas has focus."""
        from napari.utils.key_bindings import KeymapHandler

        active = self.viewer.layers.selection.active
        handler = KeymapHandler()
        handler.keymap_providers = [active, self.viewer] if active else [self.viewer]
        handler.press_key(key)
        handler.release_key(key)

    def choose_mode(self, mode: str) -> None:
        """Pick an entry of the Mode dropdown."""
        self._choose(self.widget._mode_combo, self.widget._mode_combo.findText(mode))

    def choose_node(self, index: int) -> None:
        """Pick an entry of the Node dropdown."""
        self._choose(self.widget._node_combo, index)

    def select_on_image(self, *indices: int) -> None:
        """Select nodes on the image."""
        self.nodes.selected_data = set(indices)

    def open_edge_order(self) -> None:
        """Check the Edge Order group, which enables its controls."""
        from qtpy.QtWidgets import QGroupBox

        for group in self.widget.findChildren(QGroupBox):
            if group.isCheckable():
                group.setChecked(True)

    def select_order_row(self, row: int) -> None:
        """Click a row of the Edge Order list."""
        self.widget._edge_order_list.setCurrentRow(row)

    def set_gap(self, value: float) -> None:
        """Type a gap in the spacing box and click Set."""
        self.widget._edge_spacing_spin.setValue(value)
        self.widget._apply_spacing_btn.click()

    @property
    def panel_status(self) -> str:
        """The validation text the panel shows."""
        return str(self.widget._validation_label.text())

    @staticmethod
    def _choose(combo: Any, index: int) -> None:
        # What Qt does when a user picks an entry: the entry becomes current
        # and is activated, even if it already was the current one.
        combo.setCurrentIndex(index)
        combo.activated.emit(index)
        combo.textActivated.emit(combo.itemText(index))


def run_track_editor(
    monkeypatch: Any,
    use: Any,
    *,
    keep_editing_on_warnings: Any = lambda messages: False,
    **kwargs: Any,
) -> Any:
    """Open the editor, call ``use(editor)``, close it, and return the result.

    ``use`` stands for the time the napari window is open, and
    ``keep_editing_on_warnings(messages)`` for the user's answer to the Check
    Annotations dialog. A draft that cannot be saved is discarded, which raises.
    ``kwargs`` go to ``annotate_track_graph``.
    """
    import napari
    from napari.components import ViewerModel
    from napari.utils.action_manager import action_manager
    from napari.utils.shortcuts import default_shortcuts
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication, QMainWindow, QMessageBox

    from neurospatial.annotation import _session, track_graph

    app = QApplication.instance() or QApplication([])
    # napari binds its number keys when it creates a canvas.
    for action in ("add", "select", "pan_zoom"):
        name = f"napari:activate_points_{action}_mode"
        for shortcut in default_shortcuts[name]:
            action_manager.bind_shortcut(name, shortcut)

    class Window:
        def __init__(self) -> None:
            self._qt_window = QMainWindow()
            # Like napari's own window.
            self._qt_window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        def add_dock_widget(self, widget: Any, **_: Any) -> None:
            self._qt_window.setCentralWidget(widget)

    class Viewer(ViewerModel):
        def __init__(self, **options: Any) -> None:
            super().__init__(**options)
            object.__setattr__(self, "_test_window", Window())

        @property
        def window(self) -> Window:
            return self._test_window

        def close(self) -> None:
            self.window._qt_window.close()

    opened: list[TrackEditor] = []
    create = track_graph.create_track_widget

    def capture(viewer: Any, edges: Any, nodes: Any, state: Any, **options: Any) -> Any:
        widget = create(viewer, edges, nodes, state, **options)
        opened.append(TrackEditor(viewer, edges, nodes, state, widget))
        return widget

    def run() -> None:
        use(opened[0])
        opened[0].viewer.window._qt_window.close()
        app.processEvents()

    def unexpected_dialog(*args: Any) -> None:
        msg = f"unexpected dialog: {args[1:]}"
        raise AssertionError(msg)

    monkeypatch.setattr(napari, "Viewer", Viewer)
    monkeypatch.setattr(napari, "run", run)
    monkeypatch.setattr(track_graph, "create_track_widget", capture)
    monkeypatch.setattr(
        _session,
        "_accept_with_warnings",
        lambda _parent, messages: not keep_editing_on_warnings(messages),
    )
    monkeypatch.setattr(_session, "_keep_editing", lambda _parent, _error: False)
    for name in ("information", "warning"):
        monkeypatch.setattr(QMessageBox, name, unexpected_dialog)
    kwargs.setdefault("image", np.zeros((480, 640, 3), dtype=np.uint8))
    return track_graph.annotate_track_graph(**kwargs)

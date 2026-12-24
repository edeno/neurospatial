"""Closing an annotation window returns a validated result or keeps the draft.

These tests run napari's own ``run`` and close its real window from a timer.
Napari deletes the window as it closes, and a stand-in for ``run`` would not
show what that does to the code that runs next.
"""

import warnings
from contextlib import suppress

import numpy as np
import pytest

pytestmark = pytest.mark.gui


@pytest.fixture(autouse=True)
def watchdog():
    """End a call that never returns, and fail the test for it."""
    pytest.importorskip("napari")
    from qtpy.QtCore import QTimer
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])  # Timers need one.
    timed_out = []

    def give_up():
        timed_out.append(True)
        QApplication.exit()

    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(give_up)
    timer.start(20_000)
    yield
    timer.stop()
    del app
    assert not timed_out, "The annotation call did not return after its window closed."


@pytest.fixture
def viewer():
    import napari

    viewer = napari.Viewer()
    yield viewer
    with suppress(RuntimeError):  # Napari deletes the window as it closes.
        viewer.close()


@pytest.fixture(params=["script", "ipython", "running loop"])
def call(request, monkeypatch):
    """Call a function under each kind of Qt event loop a user may have.

    In a script, ``napari.run`` runs the loop until the last window closes.
    With ``%gui qt`` it returns at once; in Jupyter the cell itself is also
    called from the running loop.
    """
    from napari._qt import qt_event_loop
    from qtpy.QtCore import QEventLoop, QTimer

    if request.param != "script":
        monkeypatch.setattr(qt_event_loop, "_ipython_has_eventloop", lambda: True)
    if request.param != "running loop":
        return lambda function: function()

    def call_from_loop(function):
        outcome = []
        loop = QEventLoop()

        def run_cell():
            try:
                outcome.append((function(), None))
            except Exception as error:
                outcome.append((None, error))
            loop.quit()

        QTimer.singleShot(0, run_cell)
        loop.exec()
        ((result, error),) = outcome
        if error is not None:
            raise error
        return result

    return call_from_loop


@pytest.fixture
def when_running(monkeypatch):
    """Do things from the event loop, one after another, once napari runs."""
    import napari
    from qtpy.QtCore import QTimer

    run = napari.run

    def schedule(*actions):
        def scheduled_run():
            for i, action in enumerate(actions, start=1):
                QTimer.singleShot(150 * i, action)
            run()

        monkeypatch.setattr(napari, "run", scheduled_run)

    return schedule


def _window():
    import napari

    return napari.current_viewer().window._qt_window


def _click(text, *, dialog=False):
    """Click the real button with this text, in the open dialog or the window."""
    from qtpy.QtWidgets import QApplication, QPushButton

    parent = QApplication.activeModalWidget() if dialog else _window()
    next(b for b in parent.findChildren(QPushButton) if b.text() == text).click()


def _project(vertices=((10, 10), (90, 10), (90, 70), (10, 70))):
    from neurospatial.annotation import AnnotationProject, AnnotationShape

    return AnnotationProject(
        np.zeros((80, 100, 3), dtype=np.uint8),
        shapes=[
            AnnotationShape(
                np.array(vertices, dtype=float), role="environment", name="arena"
            )
        ],
        bin_size=10.0,
    )


def _annotate(viewer, prepare_result):
    """Stand in for a public annotation function calling the session."""
    from neurospatial.annotation._session import run_annotation_session

    return run_annotation_session(viewer, prepare_result)


def test_done_returns_the_result_every_time(call, when_running):
    from neurospatial.annotation import annotate_project

    for _ in range(2):
        when_running(lambda: _click("Done"))
        result = call(lambda: annotate_project(_project()))
        assert result.environment.n_bins == 48


def test_a_confirmed_title_bar_close_returns_the_result(
    call, when_running, monkeypatch
):
    """Napari asks to confirm such a close, in a dialog with its own event loop."""
    from napari._qt.qt_main_window import _QtMainWindow
    from napari.settings import get_settings
    from qtpy.QtWidgets import QApplication, QDialog

    from neurospatial.annotation import annotate_project

    if not get_settings().application.confirm_close_window:
        pytest.skip("This napari configuration does not confirm closing.")

    class FromTitleBar:
        """The close event, reported as the window system's own."""

        def __init__(self, event):
            self.accept, self.ignore = event.accept, event.ignore

        def spontaneous(self):
            return True

    close_event = _QtMainWindow.closeEvent
    monkeypatch.setattr(
        _QtMainWindow,
        "closeEvent",
        lambda self, event: close_event(self, FromTitleBar(event)),
    )
    dialogs, visible = [], []

    def answer(code):
        dialog = QApplication.activeModalWidget()
        dialogs.append(type(dialog).__name__)
        dialog.done(code)

    def hide_and_show():
        # Hiding a window whose close was cancelled must not end the session.
        window = _window()
        visible.append(window.isVisible())
        window.hide()
        window.show()

    when_running(
        lambda: _window().close(),
        lambda: answer(QDialog.DialogCode.Rejected),
        hide_and_show,
        lambda: _window().close(),
        lambda: answer(QDialog.DialogCode.Accepted),
    )
    result = call(lambda: annotate_project(_project()))
    assert result.environment.n_bins == 48
    assert dialogs == ["ConfirmCloseDialog"] * 2
    assert visible == [True]


def test_discarding_an_invalid_drawing_closes_and_raises(call, when_running):
    from neurospatial.annotation import annotate_project

    bowtie = ((10, 10), (90, 70), (90, 10), (10, 70))
    when_running(
        lambda: _click("Done"), lambda: _click("Discard and Close", dialog=True)
    )
    with pytest.raises(
        RuntimeError, match=r"Annotations were discarded without saving: .*invalid"
    ):
        call(lambda: annotate_project(_project(bowtie)))


def test_closing_the_track_graph_editor_returns_the_track(call, when_running):
    from neurospatial.annotation import annotate_track_graph

    when_running(lambda: _window().close())
    result = call(
        lambda: annotate_track_graph(
            image=np.zeros((80, 100, 3), dtype=np.uint8),
            initial_nodes=np.array([[10.0, 40.0], [90.0, 40.0]]),
            initial_edges=[(0, 1)],
        )
    )
    assert result.track_graph.number_of_edges() == 1


def test_result_warnings_reach_the_caller_after_close(
    viewer, when_running, monkeypatch
):
    from neurospatial.annotation import _session

    shown = []

    def prepare_result():
        warnings.warn("No annotations were drawn.", UserWarning, stacklevel=2)
        return "result"

    monkeypatch.setattr(
        _session,
        "_accept_with_warnings",
        lambda parent, messages: shown.append(messages) or True,
    )
    when_running(viewer.window._qt_window.close)
    with pytest.warns(UserWarning, match="No annotations were drawn") as record:
        assert _annotate(viewer, prepare_result) == "result"
    assert len(record) == 1
    assert record[0].filename == __file__
    # The warning was shown in the window while it could still be fixed.
    assert shown == [["No annotations were drawn."]]


def test_result_warnings_let_the_user_keep_editing(viewer, when_running):
    drawn = []
    window = viewer.window._qt_window

    def prepare_result():
        if not drawn:
            warnings.warn("No annotations were drawn.", UserWarning, stacklevel=2)
        return f"{len(drawn)} drawn"

    when_running(
        window.close,
        lambda: _click("Keep Editing", dialog=True),
        lambda: drawn.append("arena"),
        window.close,
    )
    assert _annotate(viewer, prepare_result) == "1 drawn"


@pytest.mark.parametrize(
    ("button", "keep"), [("Keep Editing", True), ("Discard and Close", False)]
)
def test_unsavable_draft_dialog_offers_keep_or_discard(viewer, button, keep):
    from qtpy.QtCore import QTimer
    from qtpy.QtWidgets import QApplication

    from neurospatial.annotation._session import _keep_editing

    shown = []

    def choose():
        shown.append(QApplication.activeModalWidget().text())
        _click(button, dialog=True)

    QTimer.singleShot(0, choose)
    assert _keep_editing(viewer.window._qt_window, ValueError("bad ring")) is keep
    assert shown == ["Cannot save annotations: bad ring"]


def test_view_is_fitted_once_the_window_has_its_final_size(
    viewer, when_running, monkeypatch
):
    fitted, before_close = [], []
    monkeypatch.setattr(
        type(viewer), "reset_view", lambda self, *args, **kwargs: fitted.append(True)
    )
    when_running(
        lambda: before_close.append(bool(fitted)), viewer.window._qt_window.close
    )
    assert _annotate(viewer, lambda: "result") == "result"
    assert before_close == [True]


def test_a_window_that_does_not_delete_itself_still_ends_the_session(
    call, when_running
):
    from types import SimpleNamespace

    from qtpy.QtWidgets import QMainWindow

    window = QMainWindow()
    viewer = SimpleNamespace(
        window=SimpleNamespace(_qt_window=window),
        reset_view=lambda: None,
        close=lambda: window.close(),
    )
    window.show()
    when_running(window.close)
    assert call(lambda: _annotate(viewer, lambda: "result")) == "result"


def test_deleting_the_window_after_an_interrupt_does_not_use_the_session_loop(
    viewer, monkeypatch
):
    """After Ctrl+C, Qt may delete the window only as Python exits.

    The loop is gone by then, and an error in a Qt slot aborts Python.
    """
    import napari
    from qtpy import QtCore
    from qtpy.QtWidgets import QApplication

    used, deleted = [], []

    class Loop(QtCore.QEventLoop):
        def quit(self):
            used.append(True)

    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(QtCore, "QEventLoop", Loop)
    monkeypatch.setattr(napari, "run", interrupted)
    viewer.window._qt_window.destroyed.connect(lambda: deleted.append(True))
    with pytest.raises(KeyboardInterrupt):
        _annotate(viewer, lambda: "result")
    QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete.value)
    assert deleted
    assert not used

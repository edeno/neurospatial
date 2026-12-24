"""Validate annotation results before Qt tears down the editable viewer."""

import warnings
from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING, Any, TypeVar

from typing_extensions import override

if TYPE_CHECKING:
    import napari

_Result = TypeVar("_Result")


def _keep_editing(parent: Any, error: Exception) -> bool:
    """Ask whether to return to an unsavable draft or discard it and close."""
    from qtpy.QtWidgets import QMessageBox

    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Cannot Save Annotations")
    box.setText(f"Cannot save annotations: {error}")
    box.setInformativeText(
        "Keep editing to fix the problem, or discard the annotations and close."
    )
    keep = box.addButton("Keep Editing", QMessageBox.ButtonRole.RejectRole)
    discard = box.addButton("Discard and Close", QMessageBox.ButtonRole.DestructiveRole)
    box.setDefaultButton(keep)
    box.setEscapeButton(keep)
    box.exec()
    return box.clickedButton() is not discard


def _accept_with_warnings(parent: Any, messages: list[str]) -> bool:
    """Show result warnings while they can still be fixed; True returns results."""
    from qtpy.QtWidgets import QMessageBox

    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Check Annotations")
    box.setText("The annotations can be saved, but check these first:")
    box.setInformativeText("\n\n".join(messages))
    keep = box.addButton("Keep Editing", QMessageBox.ButtonRole.RejectRole)
    box.addButton("Return Results", QMessageBox.ButtonRole.AcceptRole)
    box.setDefaultButton(keep)
    box.setEscapeButton(keep)
    box.exec()
    return box.clickedButton() is not keep


def run_annotation_session(
    viewer: "napari.Viewer", prepare_result: Callable[[], _Result]
) -> _Result:
    """Run the viewer, retaining its draft whenever preparing a result fails.

    A result is prepared when the window closes. If that fails, the user keeps
    editing or discards the draft, which raises here. Warnings raised while
    preparing the result are shown before the window closes, while they can
    still be fixed; if the user returns results anyway, they are re-issued to
    the caller, since napari shows warnings raised inside its event loop only in
    the window.
    """
    import napari
    from qtpy.QtCore import (  # type: ignore[attr-defined]
        QEvent,
        QEventLoop,
        QObject,
        Qt,
        QTimer,
    )

    results: list[_Result] = []
    caught: list[warnings.WarningMessage] = []
    discarded: list[Exception] = []
    window = viewer.window._qt_window
    loop = QEventLoop()
    # napari's own close handler runs after the guard below and can still cancel
    # the close, for example from its confirm-close dialog. Only an accepted
    # close deletes the window, so its deletion is what ends the session. napari
    # sets this attribute itself; without it, this would wait for ever.
    window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    window_deleted = [False]

    def on_window_deleted(*_args: object) -> None:
        window_deleted[0] = True
        loop.quit()

    window.destroyed.connect(on_window_deleted)

    class DraftCloseGuard(QObject):  # type: ignore[misc, unused-ignore]
        @override
        def eventFilter(self, watched: QObject | None, event: QEvent | None) -> bool:
            if event is None:
                return False
            if event.type() == QEvent.Type.Close:
                # Only the attempt that actually closes the window counts.
                results.clear()
                caught.clear()
                discarded.clear()
                try:
                    with warnings.catch_warnings(record=True) as recorded:
                        # Record every warning, whatever the caller's filters.
                        warnings.simplefilter("always")
                        result = prepare_result()
                except Exception as exc:
                    if _keep_editing(window, exc):
                        event.ignore()
                        return True
                    discarded[:] = [exc]
                else:
                    if recorded and not _accept_with_warnings(
                        window, [str(warning.message) for warning in recorded]
                    ):
                        event.ignore()
                        return True
                    results[:] = [result]
                    caught[:] = recorded
            return False

    guard = DraftCloseGuard(window)
    window.installEventFilter(guard)
    # The camera was fitted before the docks took their width, which hid part
    # of the frame. Fit it again once the shown window has its final size.
    QTimer.singleShot(0, viewer.reset_view)
    try:
        napari.run()
        if not window_deleted[0]:
            # An IPython or PyCharm event loop makes napari.run return at once.
            loop.exec()
    finally:
        if window_deleted[0]:
            # Closing still shuts down the viewer's slicing threads, then
            # fails on the window that is already gone.
            with suppress(RuntimeError):
                viewer.close()
        else:
            # Interrupted, for example by Ctrl+C. Qt may delete the window only as
            # Python exits, when the loop is gone, and an error there aborts.
            window.destroyed.disconnect(on_window_deleted)
            window.removeEventFilter(guard)
            viewer.close()
    if discarded:
        msg = f"Annotations were discarded without saving: {discarded[0]}"
        raise RuntimeError(msg) from discarded[0]
    if not results:
        msg = "Annotation window closed without a validated result."
        raise RuntimeError(msg)
    for warning in caught:
        warnings.warn(warning.message, stacklevel=3)
    return results[0]

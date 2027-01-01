"""The Downloads window: each library, tool and model, its size, and adding or removing it."""
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QMessageBox, QProgressBar, QVBoxLayout)

import components
import model_store
import studio_theme as theme
from studio_tasks import (Install, Move, Uninstall, all_items, is_component, missing,
                          size_text, still_to_fetch)
from studio_widgets import tool_button


class ModelsDialog(QDialog):
    changed = Signal()                  # a model came, went or moved
    releasing = Signal()                # let go of loaded models, files are about to go
    uninstall_library = Signal(str)     # needs Blur Studio closed first

    def __init__(self, parent=None, first_start=False):
        super().__init__(parent)
        self.first_start = first_start
        self.setWindowTitle("Set up Blur Studio" if first_start else "Downloads")
        self.setMinimumWidth(640)
        self.worker = None
        self.in_use = lambda: False     # whether a job needs the models right now
        self.rows, self.buttons = {}, {}
        whole = QVBoxLayout(self)
        whole.setContentsMargins(18, 16, 18, 14)
        whole.setSpacing(12)
        intro = self._dim("Blur Studio needs these before it can start. You can stop at any "
                          "time and carry on later." if first_start
                          else "What Blur Studio runs on.")
        intro.setWordWrap(True)
        whole.addWidget(intro)
        whole.addWidget(self._dim("Libraries and tools"))
        whole.addLayout(self._grid(components.COMPONENTS))

        self.folder_label = self._dim("")
        self.folder_button = tool_button("Change folder...", "open",
                                         "Choose where the models are kept", self.choose_folder)
        folder = QHBoxLayout()
        folder.addWidget(self.folder_label, 1)
        folder.addWidget(self.folder_button)
        whole.addLayout(folder)
        whole.addLayout(self._grid(model_store.MODELS))

        line = QFrame()
        line.setObjectName("divider")
        line.setFixedHeight(1)
        whole.addWidget(line)
        self.message = self._dim("")
        self.message.setWordWrap(True)
        self.download_button = tool_button("Download", slot=self.start, name="primary")
        self.stop_button = tool_button("Stop", "stop", slot=self.stop)
        self.open_button = tool_button("Start Blur Studio", "play", slot=self.accept)
        bottom = QHBoxLayout()
        bottom.addWidget(self.message, 1)
        for button in (self.stop_button, self.open_button, self.download_button):
            bottom.addWidget(button)
        whole.addLayout(bottom)
        self.refresh()

    @staticmethod
    def _dim(text):
        label = QLabel(text)
        label.setObjectName("dim")
        return label

    def _grid(self, items):
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        grid.setColumnMinimumWidth(0, 130)
        grid.setColumnStretch(1, 1)
        for row, item in enumerate(items):
            name = QLabel(item["name"])
            name.setObjectName("heading")
            state, bar = QLabel(), QProgressBar()
            bar.setFixedSize(150, 14)
            button = tool_button("", "delete", slot=lambda one=item["name"]: self.pressed(one),
                                 name="flat", icon_only=True)
            grid.addWidget(name, row, 0)
            grid.addWidget(self._dim(item["detail"]), row, 1)
            grid.addWidget(state, row, 2, Qt.AlignRight)
            grid.addWidget(bar, row, 2, Qt.AlignRight)
            grid.addWidget(button, row, 3)
            self.rows[item["name"]] = (state, bar)
            self.buttons[item["name"]] = button
        return grid

    # -- what is there --------------------------------------------------------
    def refresh(self):
        lacking = missing()
        absent = {item["name"] for item in lacking}
        busy = self.worker is not None
        for item in all_items():
            name = item["name"]
            if name not in self.rows:
                continue
            state, bar = self.rows[name]
            button = self.buttons[name]
            bar.setVisible(False)
            state.setVisible(True)
            button.setEnabled(not busy)
            if name in absent:
                state.setText(f"Missing, {size_text(still_to_fetch(item))}")
                state.setStyleSheet("color: #ffaa3c;")
                button.setIcon(theme.icon("download"))
                button.setToolTip(f"Download {name}")
                continue
            store = components if is_component(item) else model_store
            taken = store.installed_size(item)
            state.setText(f"Installed, {size_text(taken)}" if taken else "Installed")
            state.setStyleSheet("color: #6fd98a;")
            button.setIcon(theme.icon("delete"))
            button.setToolTip(f"Uninstall {name}")
            if is_component(item) and not components.is_ours(item):
                button.setEnabled(False)
                button.setToolTip("Installed on this computer, not by Blur Studio")
        self.folder_label.setText(f"Models, in {model_store.MODEL_DIR}")
        self.folder_label.setToolTip(str(model_store.MODEL_DIR))
        self.folder_button.setEnabled(not busy)
        self.stop_button.setVisible(busy and not isinstance(self.worker, Uninstall))
        self.download_button.setVisible(bool(lacking) and not busy)
        self.download_button.setText(
            f"Download missing ({size_text(sum(still_to_fetch(one) for one in lacking))})")
        self.open_button.setVisible(self.first_start and not busy
                                    and not any(is_component(one) for one in lacking))
        self.message.setText("" if lacking else "Everything is installed.")

    # -- buttons --------------------------------------------------------------
    def pressed(self, name):
        item = next(one for one in all_items() if one["name"] == name)
        if any(one["name"] == name for one in missing()):
            self.start([item])
        else:
            self.uninstall(item)

    def start(self, items=None):
        if not self.worker:
            self._run(Install(items or missing()))

    def _free(self):
        """Nothing running that needs the files about to change."""
        if self.worker:
            return False
        if self.in_use():
            self.message.setText("Something is running - wait for it, or stop it first")
            return False
        return True

    def uninstall(self, item, after=None, ask=True):
        if not self._free():
            return
        name = item["name"]
        closes = bool(is_component(item) and item.get("packages") and not self.first_start)
        if ask:
            store = components if is_component(item) else model_store
            text = (f"Uninstall {name} ({size_text(store.installed_size(item))})? "
                    "It can be downloaded again.")
            if closes:
                text += ("\n\nBlur Studio cannot run without it, so it will close and open "
                         "the set up window. Save your regions first.")
            elif not is_component(item) and model_store.is_shared(item):
                text += ("\n\nThis copy is in PyTorch's own folder, where other programs "
                         "on this computer may use it too.")
            if QMessageBox.question(self, "Uninstall", text) != QMessageBox.Yes:
                return
        if closes:
            self.uninstall_library.emit(name)
            return
        self.releasing.emit()
        self._run(Uninstall(item, after))

    def choose_folder(self):
        if not self._free():
            return
        chosen = QFileDialog.getExistingDirectory(self, "Where to keep the models",
                                                  str(model_store.MODEL_DIR))
        if not chosen:
            return
        folder, old = model_store.pick_folder(Path(chosen)), model_store.MODEL_DIR
        if folder == old:
            return
        if folder.is_relative_to(old) or old.is_relative_to(folder):
            self.message.setText("Choose a folder that is neither inside the current one "
                                 "nor around it")
            return
        here = sum(path.stat().st_size for item in model_store.MODELS
                   for _url, path, _size, _sha in item["files"]
                   if path.is_file() and path.is_relative_to(old))
        answer = QMessageBox.No
        if here:
            answer = QMessageBox.question(
                self, "Models folder",
                f"Move the models already installed ({size_text(here)}) to\n{folder}?\n\n"
                "With No they stay where they are, and the new folder is used from now on.",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
        if answer == QMessageBox.Cancel:
            return
        self.releasing.emit()
        if answer == QMessageBox.Yes:
            self._run(Move(folder))
            return
        try:
            folder.mkdir(parents=True, exist_ok=True)
            model_store.set_folder(folder)
        except OSError as error:
            self.message.setText(f"Cannot use that folder: {error}")
            return
        self.changed.emit()
        self.refresh()

    # -- work in the background -----------------------------------------------
    def _run(self, worker):
        self.worker = worker
        worker.progress.connect(self.show_progress)
        worker.stage.connect(self.show_stage)
        worker.one_done.connect(self._one_done)
        worker.ended.connect(self._ended)
        worker.start()
        self.refresh()

    def stop(self):
        if self.worker:
            self.message.setText("Stopping...")
            self.worker.requestInterruption()

    def show_progress(self, name, done, total):
        if name in self.rows:
            state, bar = self.rows[name]
            state.setVisible(False)
            bar.setVisible(True)
            bar.setRange(0, total)
            bar.setValue(done)
        self.message.setText(f"{self.worker.verb} {name}: {done} of {total} MB")

    def show_stage(self, name, text):
        state, bar = self.rows[name]
        state.setVisible(False)
        bar.setVisible(True)
        bar.setRange(0, 0)
        self.message.setText(f"{text} {name}. This can take a few minutes.")

    def _one_done(self, _name):
        self.refresh()
        self.changed.emit()

    def _ended(self, error):
        was, self.worker = self.worker, None
        was.wait()
        self.refresh()
        self.changed.emit()
        if error == "Stopped":
            error = ("Stopped - the models are where they were" if isinstance(was, Move)
                     else "Stopped - download again to carry on")
        if error:
            self.message.setText(error)

    def shut_down(self):
        """Stop before the app closes; a download carries on next time."""
        if self.worker:
            self.worker.requestInterruption()
            self.worker.wait()
"""Window for recording from the sound card.

The window only starts and watches the recorder, which is a process of its
own (record.py): closing or crashing this window does not stop the
recording, and opening it again shows the recording going on. The scrolling
spectrogram reads the file being written, a bounded slice at a time, so it
takes the same memory after ten minutes or ten hours. Before recording it
shows the input that would be recorded, from the level monitor.
"""

import os
import time

import numpy as np
from PySide6 import QtCore, QtWidgets
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from . import notes as notes_mod
from . import record

SPEC_SECONDS = 60        # shown on the scrolling spectrogram
SPEC_HOP = 0.05          # s per column
SPEC_TOP = 3000          # Hz shown (Robot36: 1100-2300 Hz)
SPEC_MIN_TOP_DB = -50    # the brightest colour is never below this


class ScrollingSpectrogram:
    """Spectrogram columns of the last minute of audio, in a fixed array."""

    def __init__(self, fs):
        self.fs = fs
        self.nfft = 1 << int(np.ceil(np.log2(fs * 0.04)))
        self.hop = int(fs * SPEC_HOP)
        self.win = np.hanning(self.nfft).astype(np.float32)
        self.bins = int(SPEC_TOP / (fs / self.nfft))
        self.cols = int(SPEC_SECONDS / SPEC_HOP)
        self.img = np.full((self.bins, self.cols), -100.0, np.float32)
        self.rest = np.zeros(0, np.float32)

    def add(self, x):
        """Add int16 samples (frames, channels); True if there are new columns."""
        x = x.mean(axis=1, dtype=np.float32) / 32768     # as the decoder reads it
        x = np.concatenate([self.rest, x])
        k = max(0, (len(x) - self.nfft) // self.hop + 1)
        if k == 0:
            self.rest = x
            return False
        idx = np.arange(self.nfft)[None, :] + self.hop * np.arange(k)[:, None]
        spec = np.abs(np.fft.rfft(x[idx] * self.win, axis=1))[:, :self.bins]
        db = 20 * np.log10(spec.T + 1e-9).astype(np.float32)
        self.rest = x[k * self.hop:]          # shorter than one window
        k = min(k, self.cols)
        self.img = np.roll(self.img, -k, axis=1)
        self.img[:, -k:] = db[:, -k:]
        return True


class TailSpectrogram(ScrollingSpectrogram):
    """The scrolling spectrogram of a growing WAV file."""

    def __init__(self, path, data_start, fs, channels):
        super().__init__(fs)
        self.path, self.channels = path, channels
        self.pos = data_start

    def update(self):
        """Read what was added to the file (at most the last screen's worth)."""
        frame = 2 * self.channels
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return False
        new = (size - self.pos) // frame
        if new <= 0:
            return False
        keep = SPEC_SECONDS * self.fs
        if new > keep:                       # far behind: only the last screen
            self.pos += (new - keep) * frame
            new = keep
            self.rest = np.zeros(0, np.float32)
        with open(self.path, "rb") as fh:
            fh.seek(self.pos)
            raw = fh.read(new * frame)
        n = len(raw) // frame
        self.pos += n * frame
        return self.add(np.frombuffer(raw[:n * frame], np.int16).reshape(-1, self.channels))


def hms(s):
    s = int(s or 0)
    return f"{s // 3600:d}:{s // 60 % 60:02d}:{s % 60:02d}"


class RecorderWindow(QtWidgets.QWidget):
    def __init__(self, main=None):
        super().__init__(None, QtCore.Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Spoletta: record from the sound card")
        self.settings = QtCore.QSettings("Spoletta", "Spoletta")
        self.tail = None             # spectrogram of the recording
        self.preview = None          # spectrogram of the input, before recording
        self.proc = None
        self.last_file = None
        self.monitor = None          # input levels before recording
        self.monitor_key = None
        self.monitor_factory = record.InputMonitor
        self.monitor_failed = 0.0
        self.meter_rows = []
        self.shown_db = []

        form = QtWidgets.QFormLayout()
        self.device = QtWidgets.QComboBox()
        self.rate = QtWidgets.QComboBox()
        self.rate.setEditable(True)
        self.input = QtWidgets.QComboBox()
        self.input.setToolTip("The input the radio is plugged into. On a stereo input, "
                              "1 is left and 2 is right; an input with nothing plugged in "
                              "records silence (Spoletta warns about it).")
        dev_row = QtWidgets.QHBoxLayout()
        dev_row.addWidget(self.device, 1)
        refresh = QtWidgets.QPushButton("Refresh")
        refresh.clicked.connect(self.fill_devices)
        dev_row.addWidget(refresh)
        form.addRow("Sound card input", dev_row)
        rate_row = QtWidgets.QHBoxLayout()
        rate_row.addWidget(self.rate)
        rate_row.addWidget(QtWidgets.QLabel("Hz    input"))
        rate_row.addWidget(self.input)
        rate_row.addStretch(1)
        form.addRow("Sample rate", rate_row)
        self.satellite = QtWidgets.QLineEdit(self.settings.value("rec_satellite", "", str))
        self.satellite.setPlaceholderText("e.g. UMKA-1 (also the start of the file name)")
        form.addRow("Satellite", self.satellite)
        self.frequency = QtWidgets.QLineEdit(self.settings.value("rec_frequency", "", str))
        form.addRow("Frequency (MHz)", self.frequency)
        self.station = QtWidgets.QComboBox()
        self.station.addItem("(none)", "")
        self.fill_stations(self.settings.value("rec_station", "", str))
        form.addRow("Station profile", self.station)
        folder_row = QtWidgets.QHBoxLayout()
        self.folder = QtWidgets.QLineEdit(self.settings.value(
            "rec_folder", os.path.join(os.path.expanduser("~"), "Spoletta recordings"), str))
        browse = QtWidgets.QPushButton("Choose...")
        browse.clicked.connect(self.choose_folder)
        folder_row.addWidget(self.folder, 1)
        folder_row.addWidget(browse)
        form.addRow("Folder", folder_row)
        self.duration = QtWidgets.QLineEdit(self.settings.value("rec_duration", "", str))
        self.duration.setPlaceholderText("empty: until Stop; or e.g. 15m, 1h")
        form.addRow("Stop after", self.duration)
        self.inputs = [self.device, self.rate, self.input, self.satellite, self.frequency,
                       self.station, self.folder, browse, refresh, self.duration]

        self.start_btn = QtWidgets.QPushButton("● Start recording")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn = QtWidgets.QPushButton("■ Stop")
        # Never by keyboard: Start and the fields are disabled while recording,
        # and Qt would move the focus here, where a space stops the recording.
        self.stop_btn.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.stop_btn.clicked.connect(self.stop)
        self.open_btn = QtWidgets.QPushButton("Open the recording")
        self.open_btn.clicked.connect(self.open_recording)
        buttons = QtWidgets.QHBoxLayout()
        for b in (self.start_btn, self.stop_btn, self.open_btn):
            buttons.addWidget(b)
        buttons.addStretch(1)

        self.level = QtWidgets.QProgressBar(minimum=-60, maximum=0)
        self.level.setFormat("peak %v dBFS")
        self.meters = QtWidgets.QGroupBox("Input levels (live, before recording)")
        self.meters.setToolTip(
            "Every input of the sound card, before recording: the radio's input should "
            "show its noise (around -30 to -15 dBFS) and never reach 0 dBFS. Set the "
            "radio's volume and the sound card's gain here.")
        self.meter_grid = QtWidgets.QGridLayout(self.meters)
        self.meter_info = QtWidgets.QLabel()
        self.meter_info.setWordWrap(True)
        self.meter_info.setStyleSheet("color: gray")
        self.state = QtWidgets.QLabel()
        self.state.setWordWrap(True)
        self.state.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.losses = QtWidgets.QLabel()
        self.losses.setWordWrap(True)

        self.fig = Figure(figsize=(8, 2.6), layout="constrained")
        self.ax = self.fig.add_subplot()
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(180)
        self.im = None

        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        lay.addLayout(buttons)
        lay.addWidget(self.state)
        lay.addWidget(self.meters)
        lay.addWidget(self.level)
        lay.addWidget(self.losses)
        lay.addWidget(self.canvas, 1)
        note = QtWidgets.QLabel(
            "The recording runs in a process of its own: it goes on if this window or "
            "Spoletta is closed, and every loss of samples is noted and filled with silence.")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray")
        lay.addWidget(note)
        self.resize(760, 640)

        self.fill_devices()
        self.input.currentIndexChanged.connect(self.input_changed)
        self.rate.currentTextChanged.connect(lambda _: self.restart_monitor())
        self.meter_timer = QtCore.QTimer(self, interval=100, timeout=self.meter_tick)
        self.meter_timer.start()
        self.timer = QtCore.QTimer(self, interval=250, timeout=self.poll)
        self.timer.start()
        self.poll()

    # -- set-up --
    def fill_stations(self, select=None):
        """Read the station profiles again, keeping the choice (or selecting
        one): the window stays alive while profiles are added elsewhere."""
        try:
            names = sorted(notes_mod.load_stations())
        except RuntimeError:
            return                          # keep what is shown
        shown = [self.station.itemData(i) for i in range(1, self.station.count())]
        if select is None:
            if names == shown:
                return
            select = self.station.currentData()
        self.station.clear()
        self.station.addItem("(none)", "")
        for name in names:
            self.station.addItem(name, name)
        self.station.setCurrentIndex(max(self.station.findData(select), 0))

    def fill_devices(self):
        self.device.clear()
        try:
            devs = record.input_devices()
        except (ImportError, OSError) as e:
            self.device.addItem(f"no sound card access ({e})", None)
            self.start_btn.setEnabled(False)
            return
        saved = self.settings.value("rec_device", "", str)
        for i, name, ch, fs in devs:
            self.device.addItem(f"{name}  ({ch} ch, {fs} Hz)", (name, fs, ch))
            if name == saved:
                self.device.setCurrentIndex(self.device.count() - 1)
        self.device.currentIndexChanged.connect(self.fill_rates)
        self.fill_rates()

    def fill_rates(self):
        d = self.device.currentData()
        self.rate.blockSignals(True)        # one monitor restart, at the end
        self.rate.clear()
        if not d:
            self.rate.blockSignals(False)
            return
        rates = [d[1]] + [r for r in (44100, 48000) if r != d[1]]
        for r in rates:
            self.rate.addItem(str(r))
        self.rate.blockSignals(False)
        self.input.clear()
        n = d[2]
        if n == 1:
            self.input.addItem("1", (0, 1))
        else:
            self.input.addItem("1 (left)", (0, 1))
            self.input.addItem("2 (right)", (1, 1))
            for k in range(2, min(n, 8)):
                self.input.addItem(str(k + 1), (k, 1))
            self.input.addItem("1 and 2 (both)", (0, 2))
        saved = self.settings.value("rec_input", "0,1", str)
        for i in range(self.input.count()):
            if ",".join(map(str, self.input.itemData(i))) == saved:
                self.input.setCurrentIndex(i)
        self.build_meters()

    # -- input levels before recording --
    def build_meters(self):
        while self.meter_grid.count():
            w = self.meter_grid.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
        self.meter_rows = []
        d = self.device.currentData()
        n = min(d[2], 8) if d else 0
        for k in range(n):
            name = {0: "1 (left)", 1: "2 (right)"}.get(k, str(k + 1)) if n > 1 else "1"
            label = QtWidgets.QLabel(f"Input {name}")
            bar = QtWidgets.QProgressBar(minimum=-60, maximum=0, textVisible=False)
            text = QtWidgets.QLabel("–")
            text.setMinimumWidth(230)
            self.meter_grid.addWidget(label, k, 0)
            self.meter_grid.addWidget(bar, k, 1)
            self.meter_grid.addWidget(text, k, 2)
            self.meter_rows.append((label, bar, text))
        self.meter_grid.addWidget(self.meter_info, n, 0, 1, 3)
        self.shown_db = [-60.0] * n
        self.mark_selected_input()
        self.restart_monitor()

    def mark_selected_input(self):
        first, nch = self.input.currentData() or (0, 1)
        for k, (label, _, _) in enumerate(self.meter_rows):
            sel = first <= k < first + nch
            label.setStyleSheet("font-weight: bold" if sel else "color: gray")
            label.setToolTip("this input will be recorded" if sel else "")

    def input_changed(self):
        self.mark_selected_input()
        self.reset_preview()                # another input: not the same picture

    def reset_preview(self):
        self.preview = ScrollingSpectrogram(self.monitor_key[1]) if self.monitor else None

    def update_preview(self):
        if self.monitor is None or self.preview is None:
            return
        x = self.monitor.take_audio()
        first, nch = self.input.currentData() or (0, 1)
        if len(x) and self.preview.add(x[:, first:first + nch]):
            self.draw(self.preview, "Preview of the selected input: not recording")

    def monitor_wanted(self):
        return self.isVisible() and self.proc is None and not record.is_running() \
            and self.device.currentData() is not None

    def restart_monitor(self):
        """(Re)open the level monitor for the chosen card and rate, or close
        it while recording or when the window is hidden."""
        d = self.device.currentData()
        try:
            rate = int(self.rate.currentText())
        except ValueError:
            rate = None
        key = (d[0], rate, min(d[2], 8)) if d and rate else None
        if not self.monitor_wanted() or key is None:
            self.stop_monitor()
            return
        if self.monitor is not None and key == self.monitor_key:
            return
        self.stop_monitor()
        try:
            m = self.monitor_factory(key[0], key[1], key[2])
            m.open()
        except Exception as e:
            self.meter_info.setText(f"Levels not available: {e}")
            self.monitor_key = key          # retried every few seconds, not every tick
            self.monitor_failed = time.time()
            return
        self.monitor, self.monitor_key = m, key
        self.reset_preview()
        self.meter_info.setText("Only measuring: nothing is recorded until Start.")

    def stop_monitor(self):
        m, self.monitor, self.monitor_key = self.monitor, None, None
        self.preview = None
        if m is not None:
            m.close()

    def meter_tick(self):
        if self.monitor is None:
            return
        got = self.monitor.take()
        if got is None:
            return
        peaks, rmss = got
        for k, (_, bar, text) in enumerate(self.meter_rows[:len(peaks)]):
            p, r = peaks[k], rmss[k]
            # fall slowly, rise at once: easier to read
            self.shown_db[k] = max(p, self.shown_db[k] - 3.0)
            bar.setValue(int(max(-60, min(0, self.shown_db[k]))))
            if p >= -0.5:
                text.setText(f"<b style='color:#c00'>CLIPPING</b> (rms {r:.0f} dBFS): "
                             "lower the volume or the gain")
                bar.setStyleSheet("QProgressBar::chunk { background: #c00; }")
            elif p < -60:
                text.setText("<span style='color:gray'>silent: nothing plugged in?</span>")
                bar.setStyleSheet("")
            else:
                warn = " (high)" if p > -3 else (" (low)" if r < -45 else "")
                text.setText(f"rms {r:.0f} dBFS, peak {p:.0f} dBFS{warn}")
                bar.setStyleSheet("QProgressBar::chunk { background: #c90; }" if warn
                                  else "")

    def choose_folder(self):
        p = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for the recordings",
                                                       self.folder.text())
        if p:
            self.folder.setText(p)

    # -- start and stop --
    def start(self):
        d = self.device.currentData()
        if not d:
            return
        folder = self.folder.text().strip()
        if not folder:
            QtWidgets.QMessageBox.warning(self, "Spoletta", "Choose a folder for the recordings.")
            return
        try:
            rate = int(self.rate.currentText())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Spoletta", "The sample rate is not a number.")
            return
        dur = self.duration.text().strip()
        if dur:
            try:
                record.parse_duration(dur)
            except SystemExit as e:
                QtWidgets.QMessageBox.warning(self, "Spoletta", str(e))
                return
        first, nch = self.input.currentData() or (0, 1)
        self.stop_monitor()                 # the recorder needs the sound card
        args = ["-o", folder, "--device", d[0], "--rate", str(rate),
                "--input", str(first + 1), "--channels", str(nch)]
        for flag, w in (("--satellite", self.satellite), ("--frequency", self.frequency)):
            if w.text().strip():
                args += [flag, w.text().strip()]
        if self.station.currentData():
            args += ["--station", self.station.currentData()]
        if dur:
            args += ["--duration", dur]
        for k, v in (("rec_device", d[0]), ("rec_input", f"{first},{nch}"),
                     ("rec_satellite", self.satellite.text()), ("rec_folder", folder),
                     ("rec_frequency", self.frequency.text()), ("rec_duration", dur),
                     ("rec_station", self.station.currentData())):
            self.settings.setValue(k, v)
        try:
            os.makedirs(folder, exist_ok=True)
            self.proc = record.spawn(args)
        except OSError as e:
            QtWidgets.QMessageBox.critical(self, "Spoletta", f"Cannot start the recorder: {e}")
            return
        self.started_at = time.time()
        self.tail = None
        self.start_btn.setEnabled(False)
        self.state.setText("Starting the recorder...")

    def confirm_stop(self):
        """Ask before stopping (the recording goes on meanwhile). Enter, space,
        Esc and closing the question all keep recording."""
        box = QtWidgets.QMessageBox(
            QtWidgets.QMessageBox.Icon.Question, "Spoletta",
            "Stop the recording? It is still going on.", parent=self)
        keep = box.addButton("Keep recording", QtWidgets.QMessageBox.ButtonRole.RejectRole)
        stop = box.addButton("Stop the recording",
                             QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
        stop.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        stop.setAutoDefault(False)
        box.setDefaultButton(keep)
        box.setEscapeButton(keep)
        box.exec()
        return box.clickedButton() is stop

    def stop(self):
        if not self.confirm_stop() or not record.is_running():
            return
        record.request_stop("stopped from the recording window")
        self.stop_btn.setEnabled(False)
        self.state.setText("Stopping: the last audio is being written...")

    def open_recording(self):
        if self.last_file and self.main is not None:
            self.main.decode(self.last_file)
            self.main.raise_()
            self.main.activateWindow()

    # -- watching --
    def poll(self):
        st = record.read_status()
        running = record.is_running(st)
        fresh = bool(st) and st.get("heartbeat", 0) >= getattr(self, "started_at", 0)
        starting = (self.proc is not None and self.proc.poll() is None and not running
                    and not fresh)          # launched, not reporting yet
        for w in self.inputs:
            w.setEnabled(not running and not starting)
        busy = running or starting or self.proc is not None
        self.meters.setVisible(not busy)
        self.level.setVisible(busy)
        if busy:
            self.stop_monitor()
        elif self.monitor is None and (self.monitor_key is None
                                       or time.time() - self.monitor_failed > 3):
            self.monitor_key = None
            self.restart_monitor()
        self.update_preview()
        self.start_btn.setEnabled(not running and not starting and
                                  self.device.currentData() is not None)
        self.stop_btn.setEnabled(running and not os.path.exists(record.stop_path()))
        if self.proc is not None and self.proc.poll() is not None and not running:
            code = self.proc.returncode
            self.proc = None
            if code and (not st or st.get("heartbeat", 0) < self.started_at):
                self.state.setText(f"<b style='color:#c00'>The recorder did not start</b> "
                                   f"(see {record.log_path()}).")
                return
        if not st or (not running and starting):
            return
        self.show_status(st, running)
        if running and st.get("file") and st.get("data_start"):
            if self.tail is None or self.tail.path != st["file"]:
                self.tail = TailSpectrogram(st["file"], st["data_start"], st["fs"],
                                            st["channels"])
            if self.tail.update():
                self.draw(self.tail, "Recording")

    def show_status(self, st, running):
        files = st.get("files") or []
        self.last_file = files[-1] if files else None
        self.open_btn.setEnabled(bool(self.last_file) and not running and
                                 self.main is not None and os.path.exists(self.last_file))
        lines = []
        state = st.get("state", "")
        if running:
            lines.append(f"<b>{state.capitalize()}</b> for {hms(st.get('seconds'))} from "
                         f"{st.get('device')} ({st.get('inputs', '')}, {st.get('fs')} Hz)")
        else:
            lines.append(f"<b>Last recording: {state}</b>, {hms(st.get('seconds'))}"
                         + (f" ({st['reason']})" if st.get("reason") else ""))
        if self.last_file:
            size = os.path.getsize(self.last_file) if os.path.exists(self.last_file) else 0
            lines.append(f"{self.last_file}  ({size / 2**20:.1f} MB)")
        if st.get("free") is not None:
            lines.append(f"Free space: {st['free'] / 2**30:.1f} GiB")
        if st.get("clock_synchronised") is False:
            lines.append("<span style='color:#c60'>The computer clock is not synchronised: "
                         "the start time may be off.</span>")
        for k, colour in (("warning", "#c60"), ("error", "#c00")):
            if st.get(k):
                lines.append(f"<span style='color:{colour}'>{st[k]}</span>")
        self.state.setText("<br>".join(lines))
        peak = st.get("peak") or 0
        db = 20 * np.log10(peak / 32768) if peak else -60
        self.level.setValue(int(max(-60, min(0, db))))
        clip = st.get("clipped", 0)
        loss = st.get("losses", 0)
        txt = [f"Ring buffer {100 * st.get('ring_used', 0):.0f}% full"]
        if clip:
            txt.append(f"<span style='color:#c60'>{clip} clipped samples: lower the "
                       "volume</span>")
        if loss:
            txt.append(f"<span style='color:#c00'><b>{loss} loss(es), "
                       f"{st.get('lost_seconds', 0):.3f} s</b>, filled with silence "
                       "(listed in the notes of the recording)</span>")
        else:
            txt.append("no samples lost")
        if st.get("unknown_losses"):
            txt.append(f"<span style='color:#c00'>{st['unknown_losses']} overflow(s) of "
                       "unknown length</span>")
        self.losses.setText(" · ".join(txt))

    def draw(self, t, title):
        if self.im is None or self.im.get_array().shape != t.img.shape:
            self.ax.clear()
            self.im = self.ax.imshow(t.img, origin="lower", aspect="auto", cmap="magma",
                                     extent=(-SPEC_SECONDS, 0, 0, t.bins * t.fs / t.nfft),
                                     vmin=-60, vmax=20, interpolation="nearest")
            self.ax.set_xlabel("seconds ago")
            self.ax.set_ylabel("Hz")
            for f in (1200, 1500, 2300):
                self.ax.axhline(f, color="w", lw=0.4, alpha=0.4)
        else:
            self.im.set_data(t.img)
        self.ax.set_title(title, fontsize="medium")
        # the floor keeps an input with nothing plugged in dark
        hi = max(float(np.percentile(t.img[:, -200:], 99.5)), SPEC_MIN_TOP_DB)
        self.im.set_clim(hi - 50, hi)
        self.canvas.draw_idle()

    def event(self, ev):
        if ev.type() == QtCore.QEvent.Type.WindowActivate:   # back from another window
            self.fill_stations()
        return super().event(ev)

    def closeEvent(self, ev):
        self.timer.stop()
        self.meter_timer.stop()
        self.stop_monitor()
        super().closeEvent(ev)

    def hideEvent(self, ev):
        self.stop_monitor()
        super().hideEvent(ev)

    def showEvent(self, ev):
        self.fill_stations()
        self.timer.start()
        self.meter_timer.start()
        super().showEvent(ev)
        QtCore.QTimer.singleShot(0, self.restart_monitor)

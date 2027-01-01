"""The recorder: nothing lost silently, a readable file whatever happens,
memory that does not grow."""

import json
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from spoletta import notes, orbit, record
from spoletta.record import FakeCard, Recorder


def zero_runs(x, fs, min_s=0.005):
    d = np.diff(np.r_[0, (x == 0).astype(np.int8), 0])
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(a / fs, (b - a) / fs) for a, b in zip(s, e) if b - a >= min_s * fs]


def run(tmp_path, spec, duration, ring_seconds=60, **kw):
    card = FakeCard(48000, 1, spec)
    rec = Recorder(str(tmp_path), "TEST", fs=48000, duration=duration, card=card,
                   ring_seconds=ring_seconds, notes={"satellite": "TEST"}, **kw)
    rec.run()
    return rec, card


def test_wav_header_and_repair(tmp_path):
    from datetime import datetime, timezone
    start = datetime(2026, 12, 15, 20, 26, 40, tzinfo=timezone.utc)
    p = str(tmp_path / "a.wav")
    w = record.WavWriter(p, 48000, 1, start)
    w.write(np.arange(48000, dtype=np.int16).reshape(-1, 1))
    w.sync()
    w.write(np.ones((24000, 1), np.int16))     # written, header not updated: a crash
    w.fh.flush()
    assert sf.info(p).frames == 48000          # readable, without the last part
    assert orbit.start_from_bext(p) == start
    assert record.repair_header(p) == 72000
    x, fs = sf.read(p, dtype="int16")
    assert fs == 48000 and len(x) == 72000 and x[-1] == 1
    with pytest.raises(FileExistsError):
        record.WavWriter(p, 48000, 1, start)   # never overwrites


def test_losses_filled_with_silence_and_noted(tmp_path):
    rec, card = run(tmp_path, {"speed": 40, "overflow": [[3.0, 0.25]], "jump": [[6.0, 1.5]],
                               "unknown": []}, duration=10)
    (f,) = rec.files
    x, fs = sf.read(f["path"], dtype="int16")
    assert len(x) == card.sent + int(0.25 * fs) + int(1.5 * fs)   # times stay right
    runs = zero_runs(x, fs, 0.05)
    assert [round(d, 2) for _, d in runs] == [0.25, 1.5]
    assert abs(runs[0][0] - 3.0) < 0.05 and abs(runs[1][0] - 6.25) < 0.05
    n = notes.load_notes(f["path"])
    assert "2 loss(es), 1.750 s" in n["recording"] and "sound card overflow" in n["recording"]
    assert n["start"].endswith("Z") and n["satellite"] == "TEST"
    assert os.path.basename(f["path"]).startswith("TEST_")
    st = rec.status()
    assert st["losses"] == 2 and abs(st["lost_seconds"] - 1.75) < 1e-6 and st["finished"]


def test_slow_writer_loses_nothing_silently(tmp_path):
    card = FakeCard(48000, 1, {"speed": 10})
    rec = Recorder(str(tmp_path), "T", fs=48000, duration=8, card=card, ring_seconds=2)
    # the disk "freezes" for 5 s of audio, counted on the card: how fast the
    # fake card really goes depends on the computer
    rec.hold_writer = float("inf")

    def release():
        wait_for(lambda: card.sent >= 5 * 48000)
        rec.hold_writer = 0.0
    th = threading.Thread(target=release, daemon=True)
    th.start()
    rec.run()
    th.join()
    (f,) = rec.files
    x, fs = sf.read(f["path"], dtype="int16")
    assert len(x) == card.sent                       # every frame accounted for
    n = notes.load_notes(f["path"])
    assert "writer too slow" in n["recording"]
    lost = sum(d for _, d, c in f["losses"])
    assert lost > 1.0
    assert abs(sum(d for _, d in zero_runs(x, fs, 0.05)) - lost) < 0.05


def test_sound_card_going_away_starts_a_new_file(tmp_path, monkeypatch):
    monkeypatch.setattr(record, "DEVICE_SILENT", 0.3)
    monkeypatch.setattr(record, "RETRY_EVERY", 0.1)
    rec, card = run(tmp_path, {"speed": 20, "lost": [[2.0, 0.6]]}, duration=5)
    assert len(rec.files) == 2
    a, b = rec.files
    assert "went away" in notes.load_notes(a["path"])["recording"]
    assert sf.info(a["path"]).frames == 2 * 48000 // 1024 * 1024 + 1024
    assert b["start"] > a["start"]
    assert sf.info(b["path"]).frames > 0


def test_full_disk_closes_the_file(tmp_path, monkeypatch):
    real = record.shutil.disk_usage
    calls = []

    def usage(p):
        calls.append(p)
        u = real(p)
        free = 10 << 30 if len(calls) < 3 else 100 << 20
        return type(u)(u.total, u.used, free)
    monkeypatch.setattr(record.shutil, "disk_usage", usage)
    rec, card = run(tmp_path, {"speed": 4}, duration=60)
    assert rec.reason == "the disk is almost full"
    (f,) = rec.files
    assert sf.info(f["path"]).frames > 0
    assert "almost full" in notes.load_notes(f["path"])["recording"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_memory_does_not_grow(tmp_path):
    def rss():
        with open("/proc/self/status") as fh:
            return next(int(l.split()[1]) for l in fh if l.startswith("VmRSS")) / 1024
    # 8 kHz keeps the hour of audio small: the test folder may be in memory
    card = FakeCard(8000, 1, {"speed": 400, "block": 1024})
    rec = Recorder(str(tmp_path), "T", fs=8000, duration=3600, card=card)
    samples = []
    th = threading.Thread(target=rec.run)
    th.start()
    while th.is_alive():
        samples.append((rec.total_seconds(), rss()))
        time.sleep(0.5)
    th.join()
    assert rec.total_seconds() >= 3600
    later = [m for s, m in samples if s > 900]
    assert max(later) - min(later) < 8, samples        # an hour of audio, flat memory
    os.remove(rec.files[0]["path"])


@pytest.fixture
def spawn_fake(tmp_path):
    """Start a recorder with a made-up sound card in its own process; it is
    killed at the end of the test whatever happens."""
    procs = []

    def start(spec, *args):
        env = dict(os.environ, SPOLETTA_FAKE_INPUT=json.dumps(spec))
        p = subprocess.Popen([sys.executable, "-m", "spoletta", "record", "-o",
                              str(tmp_path), "--satellite", "TEST", *args], env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(p)
        return p
    yield start
    for p in procs:
        if p.poll() is None:
            p.kill()
            p.wait(10)


def wait_for(cond, timeout=20):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(0.1)
    return False


def test_killed_recorder_leaves_a_readable_file(tmp_path, spawn_fake):
    p = spawn_fake({"speed": 2})
    assert wait_for(lambda: (record.read_status() or {}).get("seconds", 0) > 6)
    assert record.is_running()
    with pytest.raises(RuntimeError, match="already running"):
        record.record(str(tmp_path / "other"))
    p.send_signal(signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
    p.wait(10)
    st = record.read_status()
    (path,) = st["files"]
    seen = sf.info(path).frames / 48000
    assert seen > 2                                   # readable at once, up to the last sync
    time.sleep(5)                                     # the status goes stale
    assert not record.is_running()
    assert record.recover_interrupted(lambda s: None) == [path]
    after = sf.info(path).frames / 48000
    assert after >= seen and after >= st["seconds"] - 0.5
    assert "interrupted" in notes.load_notes(path)["recording"]
    assert record.read_status()["finished"]


def test_stop_from_another_process(tmp_path, spawn_fake):
    p = spawn_fake({"speed": 1})
    assert wait_for(lambda: record.is_running() and record.read_status()["seconds"] > 1)
    out = subprocess.run([sys.executable, "-m", "spoletta", "record", "--stop"],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert p.wait(15) == 0
    st = record.read_status()
    assert st["finished"] and st["reason"] == "stopped with spoletta record --stop"
    assert not record.is_running()
    assert "Ended: stopped with spoletta record --stop." in notes.load_notes(
        st["files"][0])["recording"]
    assert sf.info(st["files"][0]).frames / 48000 == pytest.approx(st["seconds"], abs=0.1)
    assert not os.path.exists(record.stop_path())


def test_status_file_busy_for_an_instant(monkeypatch):
    """Windows refuses to open the status while the recorder replaces it, and
    to replace it while the window reads it: neither may look like "no
    recording", nor lose the last status."""
    record.write_status(dict(finished=False, heartbeat=time.time(), seconds=1))
    busy = [0]

    def sometimes(real):
        def call(*a, **k):
            if "recorder.json" in str(a[-1 if real is os.replace else 0]) and busy[0]:
                busy[0] -= 1
                raise PermissionError(13, "Permission denied")
            return real(*a, **k)
        return call
    monkeypatch.setattr(record, "open", sometimes(open), raising=False)
    busy[0] = 3
    assert record.is_running() and busy[0] == 0
    monkeypatch.setattr(record.os, "replace", sometimes(os.replace))
    monkeypatch.setattr(record, "open", open, raising=False)
    busy[0] = 3
    record.write_status(dict(finished=True, heartbeat=time.time(), seconds=2))
    assert busy[0] == 0 and record.read_status()["seconds"] == 2


def test_input_choice_and_silent_input(tmp_path):
    """The radio on the second input of a stereo sound card: recording input 1
    warns that it is silent; recording input 2 gets the signal."""
    spec = {"speed": 40, "silent": [0]}
    rec, _ = run(tmp_path / "a", spec, duration=8)
    assert rec.silent == [0]
    st = rec.status()
    assert st["silent"] == [1] and "input 1 records silence" in st["warning"]
    assert "input 1 records silence" in notes.load_notes(rec.files[0]["path"])["recording"]
    card = FakeCard(48000, 1, spec, first=1)
    rec = Recorder(str(tmp_path / "b"), "T", fs=48000, duration=8, card=card, first=1)
    rec.run()
    assert rec.silent == [] and rec.status()["inputs"] == "input 2"
    x, _ = sf.read(rec.files[0]["path"], dtype="int16")
    assert x.ndim == 1 and np.abs(x).max() > 7000
    assert "from fake sound card (tests), input 2," in notes.load_notes(
        rec.files[0]["path"])["recording"]


def test_monitor_keeps_the_last_audio():
    """The preview gets every sample once, or the last seconds if it is late."""
    m = record.InputMonitor("card", 100, 2)
    size = len(m.ring)
    x = np.arange(3 * size, dtype=np.int16)[:, None].repeat(2, 1)
    for i in range(0, 350, 70):
        m._cb(x[i:i + 70], 70, None, None)
    assert np.array_equal(m.take_audio(), x[:350])
    assert len(m.take_audio()) == 0
    for i in range(350, 1400, 70):                      # late: wraps around
        m._cb(x[i:i + 70], 70, None, None)
    assert np.array_equal(m.take_audio(), x[1400 - size:1400])
    m._cb(x, len(x), None, None)                        # a block longer than the ring
    assert np.array_equal(m.take_audio(), x[-size:])

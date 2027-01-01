"""Decoding tests on synthetic Robot36 signals (no real recordings needed)."""

import os

import numpy as np
import pytest
from PIL import Image
from scipy.io import wavfile

from spoletta import bench, cli, core, smeter

FS = 44100


def make_signal(noise=0.0, seed=1):
    """Robot36 test pattern with 2 s of silence around it and white noise
    at the given RMS relative to the signal. Returns (samples, YCbCr planes)."""
    clean, ycc = bench.encode(bench.test_pattern(), FS)
    pad = np.zeros(2 * FS, np.float32)
    x = np.concatenate([pad, clean, pad])
    if noise:
        rng = np.random.default_rng(seed)
        x = x + noise * np.std(clean) * rng.standard_normal(len(x)).astype(np.float32)
    return (x / np.max(np.abs(x))).astype(np.float32), ycc


def write_wav(path, x):
    wavfile.write(path, FS, (x * 32000).astype(np.int16))
    return str(path)


def luma(im):
    return np.asarray(im.convert("YCbCr"), dtype=float)[:, :, 0]


@pytest.fixture(scope="module")
def clean_wav(tmp_path_factory):
    x, ycc = make_signal()
    return write_wav(tmp_path_factory.mktemp("sig") / "clean.wav", x), ycc


def decode_file(path, cleanup=frozenset()):
    r = core.load(path, cleanup, None)
    r.chain_unplaced()
    im, mask, st = core.build(r.segs, cleanup)
    return r, im, mask, st


def test_clean_signal_decodes_with_header(clean_wav):
    path, ycc = clean_wav
    r, im, mask, st = decode_file(path)
    assert r.hdr is not None and r.vis == core.VIS_ROBOT36
    assert st["lines"] == core.H
    assert st["reconstructed"] == 0 and st["replaced"] == 0 and mask is None
    # measures on a clean signal: high SNR, no tone offset, one long good stretch
    m = r.metrics
    assert m["snr"] > 40 and abs(m["offset"]) < 5 and m["edge"] < 3
    assert core.longest_good_run(r.segs) >= 230
    assert st["good"] >= 235 and st["from_header"] and st["snr"] > 35
    Y = luma(im)
    assert bench.psnr(Y[bench.FLAT_ROWS], ycc[bench.FLAT_ROWS, :, 0]) > 28
    assert bench.psnr(Y[bench.DETAIL_ROWS], ycc[bench.DETAIL_ROWS, :, 0]) > 12.5


def test_noisy_signal_regression(tmp_path):
    # thresholds a little below the values measured when the test was written
    x, ycc = make_signal(noise=0.5)
    path = write_wav(tmp_path / "noisy.wav", x)
    r, im, _, st = decode_file(path)
    assert st["lines"] == core.H
    Y = luma(im)
    assert bench.psnr(Y[bench.FLAT_ROWS], ycc[bench.FLAT_ROWS, :, 0]) > FLAT_NOISY_MIN
    assert r.metrics is not None and r.metrics["noise"] < NOISE_METRIC_MAX


def test_default_changes_nothing_cleanup_is_reported(clean_wav, tmp_path):
    path, _ = clean_wav
    out = tmp_path / "img.png"
    cli.main(["decode", path, "-o", str(out), "--cleanup", "image"])
    assert out.exists() and (tmp_path / "img_mask.png").exists()


def test_never_overwrites(clean_wav, tmp_path):
    path, _ = clean_wav
    out = tmp_path / "img.png"
    cli.main(["decode", path, "-o", str(out)])
    before = out.read_bytes()
    with pytest.raises(SystemExit):
        cli.main(["decode", path, "-o", str(out)])
    assert out.read_bytes() == before
    assert not (tmp_path / "img_mask.png").exists()


def test_analyze_saves_images_and_report(clean_wav, tmp_path):
    path, _ = clean_wav
    out = tmp_path / "results"
    cli.main(["analyze", path, "-o", str(out)])
    names = sorted(os.listdir(out))
    assert "report.txt" in names
    assert any(n.startswith("image1_") and n.endswith(".png") for n in names)
    im = Image.open(out / next(n for n in names if n.startswith("image1_")))
    assert im.size == (core.W, core.H)


def test_flac_reads_like_wav(clean_wav, tmp_path):
    sf = pytest.importorskip("soundfile")
    path, _ = clean_wav
    fs, x = core.read_audio(path)
    flac = tmp_path / "clean.flac"
    sf.write(flac, (x * 32000).astype(np.int16), fs)
    fs2, x2 = core.read_audio(str(flac))
    assert fs2 == fs and len(x2) == len(x)
    assert np.max(np.abs(x2 - x)) < 1e-3


def test_headerless_recording_is_placed(tmp_path):
    # cut the header and the first lines away: position must be estimated
    x, ycc = make_signal()
    start = 2 * FS + int((0.8 + 30 * core.LINE) * FS)
    path = write_wav(tmp_path / "cut.wav", x[start:])
    out = tmp_path / "res"
    cli.main(["analyze", path, "-o", str(out)])
    report = (out / "report.txt").read_text()
    assert "header missing" in report
    assert "estimated" in report
    # the estimate must put the lines where they belong
    name = next(n for n in os.listdir(out) if n.startswith("image1_"))
    Y = luma(Image.open(out / name))
    rows = np.r_[60:116, 174:196]
    assert bench.psnr(Y[rows], ycc[rows, :, 0]) > 25


# measured on 2026-12-17 with white noise at 0.5 x signal RMS: flat PSNR 24.5 dB,
# sync-pulse noise 17.5 levels
FLAT_NOISY_MIN = 22.0
NOISE_METRIC_MAX = 21.0


def test_fading_transmission_is_kept_to_the_end():
    """The sync pulses fade out before the picture does: the transmission must
    not stop at the last pulse found (here at a chunk boundary), or the bottom
    of the image is lost."""
    clean, _ = bench.encode(bench.test_pattern(), FS)
    start = 43 * FS          # the last strong line falls just before 60 s
    x = np.zeros(start + len(clean) + 30 * FS, np.float32)
    x[start:start + len(clean)] = clean
    rng = np.random.default_rng(3)
    fade = 59 * FS           # from here the pulses drown in the noise
    x[fade:] += 4 * np.std(clean) * rng.standard_normal(len(x) - fade).astype(np.float32)
    tx = core.find_transmissions(FS, x / np.max(np.abs(x)))
    assert len(tx) == 1
    p, q = tx[0]
    assert p <= start and q >= start + len(clean)


def test_weak_segment_without_header_is_kept():
    """A weak header-less transmission (too few good lines to compare with
    other images) still becomes an image, with its position estimated and
    said so; only a segment with almost no good line is left out."""
    def seg(good):
        n = 300
        noise = np.full(n, 500.0)
        noise[100:100 + good] = 50.0
        return dict(Y=np.zeros((n, core.W)), C=np.zeros((n, core.W)), noise=noise,
                    par0=None, t=np.arange(n) * core.LINE * FS, base=None)

    class Rec:
        def __init__(self, name, segs):
            self.name, self.segs = name, segs
    core.reset_report()
    weak, empty = seg(core.MIN_KEEP + 5), seg(core.MIN_KEEP - 5)
    groups = core.group([Rec("weak", [weak]), Rec("empty", [empty])])
    assert groups == [[weak]] and weak.get("weak") and weak["base"] is not None
    report = "\n".join(core.REPORT)
    assert "weak, only 15 good lines" in report and "vertical position estimated" in report
    assert "empty segment 0: only 5 good lines" in report and empty["base"] is None


def test_decode_without_robot36_says_so(tmp_path):
    # sync-like pulses at random times: they pass the first check, but no
    # line period runs through them, so there is no Robot36 line
    rng = np.random.default_rng(3)
    f = np.full(20 * FS, 1500.0)
    t = 0.5
    while t < 19.5:
        f[int(t * FS):int((t + 0.009) * FS)] = 1200
        t += rng.uniform(0.11, 0.37)
    x = np.sin(2 * np.pi * np.cumsum(f) / FS)
    path = write_wav(tmp_path / "pulses.wav", 0.8 * x)
    with pytest.raises(SystemExit, match="Robot36"):
        cli.main(["decode", path, "-o", str(tmp_path / "x.png"), "--start-line", "0"])


def noisy_lines(x, first, last, level, seed=7):
    """White noise at `level` times the signal RMS on image lines first..last-1
    (encode() rounds a line to 6614 samples)."""
    rng = np.random.default_rng(seed)
    start = 2 * FS + int(1.41 * FS)
    a, b = start + first * 6614, start + last * 6614
    x[a:b] += level * np.std(x) * rng.standard_normal(b - a).astype(np.float32)


def with_noise_floor(x, level, seed=8):
    rng = np.random.default_rng(seed)
    return x + level * np.std(x) * rng.standard_normal(len(x)).astype(np.float32)


def test_deep_fade_is_not_the_end_of_the_image():
    """The signal is lost for 80 lines and comes back: the fade looks like the
    sharp end of a transmission, but the lines received after it belong to the
    same image (they were left out, with the image 130 lines too low)."""
    x, _ = make_signal()
    x = with_noise_floor(x, 0.3)
    noisy_lines(x, 110, 190, 12)
    head = 2 * FS + int(1.41 * FS)
    rng = np.random.default_rng(9)       # no header at all: noise in its place
    x[:head] = 0.3 * rng.standard_normal(head)
    r = core.Recording("fade", FS, (x / np.max(np.abs(x))).astype(np.float32))
    assert r.hdr is None
    groups = core.group([r])
    s = max((s for g in groups for s in g), key=lambda s: len(s["t"]))
    line0 = (s["t"][0] - s["base"] * r.T) / FS
    assert abs(line0 - head / FS) < 2.5 * core.LINE


def test_weak_header_is_read_from_its_known_tones():
    x, _ = make_signal()
    head = 2 * FS + int(1.41 * FS)
    rng = np.random.default_rng(4)
    noise = rng.standard_normal(len(x)).astype(np.float32) * np.std(x)
    noise[head:] *= 0.3
    x = x + 3 * noise
    x = (x / np.max(np.abs(x))).astype(np.float32)
    # the plain search misses it, and finds only the tone after the image
    plain = core.header(FS, core.demodulate(FS, x, False, core.HEADER_BAND)[0])[0]
    assert plain is None or plain > head + 200 * 6614
    r = core.Recording("weak", FS, x)
    assert r.hdr_weak and r.vis == core.VIS_ROBOT36
    assert abs(r.hdr / FS - head / FS) < 0.01
    assert "weak: recognised from its known tones" in r.describe()


def test_no_weak_header_in_noise_or_silence():
    """Noise stronger at low frequencies, as from a receiver, and a muted
    stretch with chance tones must not pass for a header."""
    rng = np.random.default_rng(5)
    n = 30 * FS
    x = np.convolve(rng.standard_normal(n), np.ones(12) / 12, "same").astype(np.float32)
    x[n // 2:] *= 1e-4
    a = 20 * FS
    for k, hz in ((0, 1200), (1, 1300)):       # two chance tones, as heard once
        i = np.arange(int(0.03 * FS))
        x[a + k * len(i):a + (k + 1) * len(i)] = np.sin(2 * np.pi * hz * i / FS) * 0.01
    xb = core.level_noise(FS, x)
    lines = np.arange(a + int(0.3 * FS) - 60 * 6614, n - 6614, 6614)
    assert core.weak_header(FS, xb, [dict(t=lines)]) is None
    c = np.array([core.tone_share(FS, xb, t, core.SYNC, 1200)
                  for t in range(0, n // 2 - FS, 1500)])
    assert np.mean(1 / core.noise_law(c, core.SYNC) > 20) < 0.02


def test_signal_strength():
    """S units: IARU steps, monotonic, honest at the ends, best reception."""
    lv = smeter.level_dbm(np.array([500, 300, 100, 40, 20, 12, 7, 2]))
    assert (np.diff(lv) >= 0).all() and lv[0] == smeter.NOISE_DBM
    assert smeter.s_unit(-93) == 9 and smeter.s_unit(-99) == 8 and smeter.s_unit(-60) == 9

    def seg(noise, rec=0, base=0, **kw):
        n = np.full(core.H, float(noise))
        return dict(t=np.arange(core.H), noise=n, base=base, rec=rec, **kw)
    assert smeter.short(smeter.estimate([seg(400)])) == "S3 or less"
    assert smeter.short(smeter.estimate([seg(4)])) == "S8 or more"
    mid = smeter.estimate([seg(14)])
    assert smeter.text(mid) == "S6 (about -112 dBm)"
    assert smeter.estimate([seg(400, 0), seg(14, 1)]) == mid          # not the average
    assert smeter.estimate([seg(4, noise_rx=np.full(core.H, 14.0))]) == mid   # cleanups
    assert smeter.estimate([seg(14, base=None)]) is None
    fading = seg(14)
    fading["noise"][:60] = 400
    assert "from S3 to S6" in smeter.text(smeter.estimate([fading]))


def test_signal_strength_of_fm_reception(tmp_path):
    """Through an FM link of known level, the estimate is within one S unit."""
    from scipy.signal import butter, resample_poly, sosfiltfilt
    fs, up = 48000, 2
    x, _ = bench.encode(bench.test_pattern(), fs)
    x = resample_poly(x[:20 * fs] / 0.5, up, 1)
    rng, rf = np.random.default_rng(3), fs * up
    for dbm in (-119, -113, -107):
        cnr = dbm - smeter.NOISE_DBM
        z = np.exp(2j * np.pi * 3000 * np.cumsum(x) / rf)
        sd = np.sqrt(10 ** (-cnr / 10) / 15000 * rf / 2)
        z = z + sd * (rng.normal(size=len(z)) + 1j * rng.normal(size=len(z)))
        z = sosfiltfilt(butter(5, 7500, fs=rf, output="sos"), z)
        y = np.diff(np.unwrap(np.angle(z)), append=0)
        y[-1] = 0
        # de-emphasis, then the audio output of a receiver
        y = lfilter_deemphasis(y, rf)
        y = sosfiltfilt(butter(3, (300, 3000), "band", fs=rf, output="sos"), y)
        r = core.Recording("fm", fs, resample_poly(y, 1, up).astype(np.float32))
        r.chain_unplaced()
        e = smeter.estimate(r.segs)
        assert abs(e["dbm"] - dbm) < 4 and abs(e["s"] - smeter.s_unit(dbm)) <= 1


def lfilter_deemphasis(y, fs):
    from scipy.signal import lfilter
    b = np.exp(-2 * np.pi * 300 / fs)
    return lfilter([1 - b], [1, -b], y)

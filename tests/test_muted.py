"""Optional check of the vertical position with the muted sync pulses."""

import numpy as np
import pytest

from spoletta import cache, cli, core, muted
from test_decode import make_signal, write_wav

LINES = 400


class Rec:
    def __init__(self, name, *segs):
        self.name, self.segs = name, list(segs)


def seg(base, period=None, first=0, header=False, fades=0, seed=1):
    """A segment as the decoder leaves it (only what the placement reads): 240
    lines heard from -base on, noise around, and the muted pulses."""
    rng = np.random.default_rng(seed)
    dof = 1400 * core.SYNC
    c = 1 - rng.random(LINES) ** (1 / (dof - 1))        # share in noise only
    y = np.arange(LINES) + base
    inside = (y >= 0) & (y < core.H)
    heard = inside.copy()
    if period:
        heard &= y % period != first
    for a in rng.integers(20, core.H - 20, fades):      # short fades
        heard &= ~((y >= a) & (y < a + 6))
    c[heard] = rng.uniform(0.75, 0.99, heard.sum())
    noise = np.where(heard, 50.0, 400.0)
    flat = np.zeros((LINES, core.W))
    return dict(Y=flat, C=flat, R=flat, noise=noise,
                sync=c, par0=base % 2, t=np.arange(LINES) * core.LINE * 44100,
                base=base if header else None, **({"from_header": True} if header else {}))


def run(recs, spec):
    core.reset_report()
    core.group(recs, muted.parse(spec))
    return "\n".join(core.REPORT)


@pytest.mark.parametrize("period, first", [(16, 0), (12, 5), (25, 3), (40, 0)])
def test_rhythm_is_learned_from_an_image_with_header(period, first):
    known = seg(-57, period, first, header=True, fades=2)
    lost = seg(-81, period, first, fades=2, seed=2)
    a, b, _ = muted.find([Rec("a", known), Rec("b", lost)], (None, None), lambda *t: None)
    assert (a, b) == (period, first)
    # an estimate a few lines off is brought to the right line
    report = run([Rec("a", known), Rec("b", lost)], "auto")
    assert lost["base"] == -81 and known["base"] == -57
    assert f"one every {period} lines from image line {first}" in report


def test_estimate_is_corrected_within_the_allowed_range():
    s = seg(-81, 16)
    rhythm = muted.find([Rec("a", s)], (16, 0), lambda *t: None)
    assert muted.position(rhythm, s, -77, -83, -75) == -81
    assert muted.position(rhythm, s, -70, -73, -69) is None     # nothing fits: no move


def test_no_rhythm_no_change():
    """Pulses lost by chance or in fades are not a rhythm."""
    found = 0
    for seed in range(60):
        recs = [Rec("a", seg(-57, header=True, fades=8, seed=seed)),
                Rec("b", seg(-81, fades=8, seed=100 + seed))]
        for r in recs:                      # and single pulses missing at random
            rng = np.random.default_rng(200 + seed)
            r.segs[0]["sync"][rng.integers(0, LINES, 12)] = 0.05
        found += muted.find(recs, (None, None), lambda *t: None) is not None
    assert found == 0


def test_without_a_header_the_first_line_is_not_assumed():
    s = seg(-81, 16)
    report = run([Rec("a", s)], "auto")
    assert "no image with a header tells" in report and "16:LINE" in report
    base = s["base"]
    s2 = seg(-81, 16)
    run([Rec("a", s2)], "off")
    assert s2["base"] == base
    s3 = seg(-81, 16)
    assert "given by the user" in run([Rec("a", s3)], "16:0") and s3["base"] == -81


def test_header_wins_over_the_rhythm():
    s = seg(-57, 16, header=True)
    report = run([Rec("a", s)], "16:4")
    assert s["base"] == -57 and "the header is kept" in report


def test_option_text():
    for t in ("off", "auto", "16", "16:0", "12:5"):
        assert muted.text_of(muted.parse(t)) == t
    assert muted.parse(None) is None
    for t in ("3", "61", "16:16", "16:-1", "x", "16:x"):
        with pytest.raises(ValueError):
            muted.parse(t)


def test_real_audio_and_command_line(tmp_path):
    """Pulses really missing in the audio, read by the whole program."""
    x, _ = make_signal(noise=0.1)
    head = 2 * 44100 + int(1.41 * 44100)
    rng = np.random.default_rng(3)
    n = round(core.SYNC * 44100)
    for y in range(5, core.H, 12):
        x[head + y * 6614:head + y * 6614 + n] = 0.02 * rng.standard_normal(n)
    path = write_wav(tmp_path / "rec.wav", x)
    out = tmp_path / "res"
    cli.main(["analyze", path, "-o", str(out), "--muted-lines"])
    assert "one every 12 lines from image line 5" in (out / "report.txt").read_text()
    keys = {cache.fingerprint(path, frozenset(), muted.parse(t))
            for t in ("off", "auto", "16:0", "12:5")}
    assert len(keys) == 4 and cache.fingerprint(path, frozenset()) in keys
    with pytest.raises(SystemExit, match="period"):
        cli.main(["analyze", path, "-o", str(tmp_path / "no"), "--muted-lines", "2"])

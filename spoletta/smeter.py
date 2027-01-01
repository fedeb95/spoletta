"""Estimate of the signal strength (S1 to S9) of a received image.

A recording holds the audio of an FM receiver, not the strength of the radio
signal: the audio is as loud for a weak signal as for a strong one. But it
gets quieter: above the FM threshold, every dB of signal takes about one dB
of noise away ("quieting"). The noise inside the sync pulses therefore tells
how far the signal was above the receiver's own noise.

CURVE gives that relation. It was worked out by simulation: Robot36 tones on
an FM carrier (3 kHz deviation) with radio noise, a 15 kHz receiver filter,
an FM detector with de-emphasis and a 300-3000 Hz audio output, then the
demodulator of Spoletta. Deviations of 2.5-3.5 kHz and a 12.5 kHz filter
change it by 2-3 dB, half an S unit; an audio output without de-emphasis by
about 5 dB, one S unit less than the truth.

The S units are those of the IARU for VHF and UHF: S9 = -93 dBm at the
receiver's input, 6 dB each. The receiver's noise is assumed, as its noise
figure is not known.

The two ends are not measurable this way: below S3 FM is only noise, above
S8 the audio is as clean as it gets. They are said as "or less", "or more"."""

import numpy as np

from .core import H

# carrier-to-noise ratio (dB, in 15 kHz) and sync-pulse noise it gives (Hz)
CURVE = np.array([(0, 384), (2, 186), (4, 113), (5, 51), (6, 40), (7, 33), (8, 29), (9, 26),
                  (10, 24), (12, 19), (15, 14), (18, 10), (21, 8), (24, 7), (27, 6)], float)
NOISE_DBM = -127.0       # receiver noise in 15 kHz: -174 + 42 + 5 dB of noise figure
S9_DBM = -93.0
DB_PER_S = 6.0


def level_dbm(noise_hz):
    """Signal level for a sync-pulse noise, held at the ends of the curve."""
    cnr = np.interp(np.log(np.maximum(noise_hz, 1e-3)),
                    np.log(CURVE[::-1, 1]), CURVE[::-1, 0])
    return NOISE_DBM + cnr


def s_unit(dbm):
    return int(np.clip(round(9 + (dbm - S9_DBM) / DB_PER_S), 1, 9))


S_MIN = s_unit(NOISE_DBM + CURVE[0, 0])
S_MAX = s_unit(NOISE_DBM + CURVE[-1, 0])


def estimate(segs):
    """Signal strength over the lines of an image, lost ones included: dict
    with the S unit and dBm of the median line, and the S units exceeded by
    90% and by 10% of the lines. An image received more than once has the
    strength of its best reception: combining them does not make the signal
    stronger. None without lines."""
    by_rec = {}
    for s in segs:
        if s["base"] is None:
            continue
        y = s["base"] + np.arange(len(s["t"]))
        # with cleanups, the noise before them: it is the one of the signal
        n = np.asarray(s.get("noise_rx", s["noise"]))[(y >= 0) & (y < H)]
        by_rec.setdefault(id(s.get("rec")), []).append(n)
    best = None
    for parts in by_rec.values():
        n = np.concatenate(parts)
        if len(n):
            lo, mid, hi = level_dbm(np.percentile(n, [90, 50, 10]))
            if best is None or mid > best["dbm"]:
                best = dict(s=s_unit(mid), dbm=float(mid), low=s_unit(lo), high=s_unit(hi))
    return best


def short(e):
    """'S6', or 'S3 or less' and 'S8 or more' at the ends."""
    if e is None:
        return ""
    return f"S{e['s']}" + (" or less" if e["s"] <= S_MIN else
                           " or more" if e["s"] >= S_MAX else "")


def text(e):
    """'S6 (from S4 to S7 during the image, about -112 dBm)'."""
    if e is None:
        return ""
    parts = [f"from S{e['low']} to S{e['high']} during the image"] if e["low"] != e["high"] \
        else []
    if S_MIN < e["s"] < S_MAX:
        parts.append(f"about {e['dbm']:.0f} dBm")
    return short(e) + (f" ({', '.join(parts)})" if parts else "")


def report_line(e):
    """The sentence for a reception report (the comments of the ARISS form)."""
    return f"Signal strength: {text(e)}, estimated from the FM quieting of the audio"

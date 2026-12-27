"""Muted sync pulses as a check of the vertical position (optional).

Some transmitters leave the sync pulse out at a fixed rhythm (UMKA-1: every 16
lines, from image line 0). Where the rhythm falls says on which image line a
transmission starts, up to whole periods, also when its header is lost.

Nothing is taken for granted about the satellite: the rhythm is looked for in
the recording, and must stand out from pulses lost by chance; the image line it
starts from comes from the images of the same recording that have a header, or
from the user. It only chooses among the positions the sync pulses allow: a
header always wins, and no pixel changes."""

import numpy as np

PERIODS = range(4, 61)     # lines; at least four muted lines in a whole image
CLEAR = np.log(1000)       # evidence for a rhythm found by itself (1000 to 1)
CLEAR_ONE = np.log(20)     # and for where a known rhythm falls in one segment
MISS = 0.05                # a muted line taken for a heard one, or the reverse
NEAR = 3                   # lines outside the range allowed by the sync pulses


def parse(text):
    """'off', 'auto', 'PERIOD' or 'PERIOD:FIRST' -> None, or (period, first
    image line), each None when it is to be found."""
    text = (text or "off").strip().lower()
    if text == "off":
        return None
    if text == "auto":
        return None, None
    period, colon, first = text.partition(":")
    try:
        period, first = int(period), int(first) if colon else None
    except ValueError:
        raise ValueError(f"muted lines {text!r}: write auto, PERIOD or PERIOD:FIRST, "
                         "e.g. 16:0") from None
    if period not in PERIODS:
        raise ValueError(f"muted lines: the period must be {PERIODS[0]} to {PERIODS[-1]} lines")
    if first is not None and not 0 <= first < period:
        raise ValueError(f"muted lines: the first line must be 0 to {period - 1}")
    return period, first


def text_of(spec):
    """The reverse of parse()."""
    if spec is None:
        return "off"
    period, first = spec
    return "auto" if period is None else f"{period}" + ("" if first is None else f":{first}")


def observed(s):
    """Lines of a segment whose pulse is certainly missing, and certainly
    there. Only between two lines clearly heard: in a fade every pulse is lost."""
    from .core import SYNC, noise_law
    if s.get("sync") is None or len(s["sync"]) < 3:
        return np.zeros(0, int), np.zeros(0, int)
    ev = 1 / noise_law(s["sync"], SYNC)
    heard, silent = ev > 50, ev < 1
    between = heard[:-2] & heard[2:]
    return (np.flatnonzero(between & silent[1:-1]) + 1,
            np.flatnonzero(between & heard[1:-1]) + 1)


def phase(silent, heard, period):
    """(evidence, line): where a rhythm of this period falls in a segment, and
    the evidence (natural log) that it is there, against pulses missing at
    random at the rate seen. Having tried every line is already paid for."""
    def at_random(m, n):
        q = (m + 0.5) / (m + n + 1)
        return m * np.log(q) + n * np.log(1 - q)
    m = np.bincount(silent % period, minlength=period)
    n = np.bincount(heard % period, minlength=period)
    ev = (m * np.log(1 - MISS) + n * np.log(MISS)
          + at_random(m.sum() - m, n.sum() - n) - at_random(m.sum(), n.sum()))
    r = int(np.argmax(ev))
    return float(ev[r] - np.log(period)), r


def find(recs, spec, log):
    """Look for the rhythm in the recordings. Returns (period, first image line,
    {id(segment): line of the segment where it falls}), or None when it cannot
    be used; says why in the log."""
    period, first = spec
    segs = [(r, i, s, *observed(s)) for r in recs for i, s in enumerate(r.segs)]
    if period is None:
        total = {P: sum(max(0.0, phase(m, n, P)[0]) for *_, m, n in segs) for P in PERIODS}
        period = max(total, key=total.get)
        if total[period] - np.log(len(PERIODS)) < CLEAR:
            log("Muted sync pulses: no regular rhythm found, positions not checked")
            return None
    falls = {}
    for r, i, s, m, n in segs:
        ev, line = phase(m, n, period)
        if ev >= CLEAR_ONE:
            falls[id(s)] = line
    if not falls:
        log(f"Muted sync pulses: not enough of them heard every {period} lines, "
            "positions not checked")
        return None
    known = [(f"{r.name} segment {i}", (falls[id(s)] + s["base"]) % period)
             for r, i, s, *_ in segs if id(s) in falls and s.get("from_header")]
    where = "given by the user"
    if first is None:
        lines = {line for _, line in known}
        if len(lines) != 1:
            log(f"Muted sync pulses: one every {period} lines, but "
                + ("no image with a header tells which image line they start from "
                   f"(if you know it: {period}:LINE)" if not lines else
                   "on different lines in the images with a header")
                + ": positions not checked")
            return None
        first, where = lines.pop(), f"from {len(known)} image(s) with a header"
    log(f"Muted sync pulses: one every {period} lines from image line {first} ({where})")
    for name, line in known:
        if line != first:
            log(f"{name}: its header puts the muted lines on {line} instead of {first}: "
                "the header is kept")
    return period, first, falls


def position(rhythm, s, base, lo, hi):
    """The position nearest to the estimate `base` that puts the muted lines
    where they belong, within the range lo..hi the sync pulses allow. None if
    the rhythm does not say, or no position fits."""
    if rhythm is None or id(s) not in rhythm[2]:
        return None
    period, first, falls = rhythm
    fit = [b for b in range(lo - NEAR, hi + NEAR + 1)
           if (falls[id(s)] + b - first) % period == 0
           and (s["par0"] is None or b % 2 == s["par0"])]
    return min(fit, key=lambda b: abs(b - base)) if fit else None

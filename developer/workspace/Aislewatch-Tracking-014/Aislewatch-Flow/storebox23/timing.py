"""Timing and image evidence are distinct. This lab accepts no external recordings."""
from math import isfinite
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import numpy as np

from aisle18.replay import RUNS, digest
from aisle20 import cadence, imports
from aisle21 import fraction, lineage
from edge import vision
from storebox17 import doctor
from storebox21 import timing as prior

HERE = RUNS / "timing23"
CASES = (
    ("Recorder limit only", "absent", 30),
    ("Original at 25 fps", "integer", 25),
    ("Motion at 23.976 fps", "motion", 24),
    ("Motion at 29.970 fps", "motion", 30),
    ("Motion at 59.940 fps", "motion", 60),
    ("Held final picture", "hold", 30),
    ("Static scene", "static", 30),
    ("Missing image", "gap", 30),
    ("Extra final frame", "tail", 30),
    ("Slow recording", "integer", 10),
    ("Unsupported rate", "integer", 18),
    ("Invalid timestamps", "invalid", 30),
)


def pictures(images):
    """Retain at most the preceding image. Identical images do not identify a cause."""
    n = repeated = streak = longest = 0
    previous = None
    for image in images:
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
                image.shape != (320, 480, 3)):
            raise ValueError("Unexpected fixture pixels")
        same = previous is not None and np.array_equal(previous, image)
        repeated += int(same)
        streak = streak + 1 if same else 1
        longest = max(longest, streak)
        previous = image.copy()
        n += 1
    if n < 2:
        return dict(state="unknown", decoded=n)
    return dict(state="repeated" if repeated else "changing", decoded=n,
                equal_adjacent=repeated, longest_run=longest)


def summarize(samples, *, base=None, packets=None, decoded=None, grabs=None, seconds=10):
    """Retain 0.21 integer advice. Fractional credit requires matching native records."""
    invalid = dict(state="irregular")
    try:
        rows = list(samples)
        if not all(type(x) in (int, float) and isfinite(x) for t, dt in rows for x in (t, dt)):
            return invalid
        if base is None:
            return prior.summarize(rows)
        if type(base) is not int or base not in fraction.SOURCES or not rows:
            return invalid
        if type(seconds) is not int or not 10 <= seconds <= 60:
            return invalid
        if any(type(tick) is not int for ledger in (packets, decoded) for pair in ledger for tick in pair):
            return invalid
        # The generated case grid length is predeclared. Do not infer the
        # intended endpoint from a possibly truncated or padded recording.
        ticks = [lineage.ticks(t, base) for t, dt in rows]
        proof = lineage.audit(packets, decoded, grabs, ticks, base, seconds)
        if proof["unavailable"]:
            return dict(state="irregular", reason=proof["unavailable"], native=proof["native"],
                        sampled=proof["sampled"], missing=proof["missing"], skipped=proof["skipped"])
        fps, duration = fraction.recognize(rows)
        rate = Fraction(base*1000, 1001)
        if fps != float(rate) or duration != seconds:
            return invalid
        times = [t for t, _ in rows]
        counts = {}
        for hz in (10, 15):
            slots = fraction.targets(fps, duration, hz)
            if any(type(i) is not int or not 0 <= i < len(rows) or
                   not isfinite(t) or not isfinite(d) for _, i, t, d in slots):
                return invalid
            fraction.validate(slots, times, hz, duration)
            counts[str(hz)] = len(slots)
        return dict(state="observed", fps=fps, seconds=duration, counts=counts,
                    rational=str(rate), duration_s=proof["end_s"], native=proof["native"])
    except (ValueError, TypeError, IndexError, OverflowError, ZeroDivisionError):
        return invalid


def _pattern(root, scene, base):
    """Generate exactly known local clocks and moving vs static picture controls."""
    path = root / "fixture.mp4"
    source = "color=c=teal:s=480x320" if scene == "static" else "testsrc2=s=480x320"
    source += f":r={base}:d=10"
    filters = []
    if scene == "hold":
        filters.extend(["trim=end_frame=120", "tpad=stop=180:stop_mode=clone"])
    if scene == "tail":
        filters.append("tpad=stop=1:stop_mode=clone")
    filters.extend([f"settb=1/{base*1000}", "setpts=N*1001"])
    if scene == "gap":
        filters.append(r"select=not(eq(n\,74))")
    doctor.execute(vision, vision.ffmpeg(), [
        "-v", "error", "-n", "-protocol_whitelist", "file", "-f", "lavfi", "-i", source,
        "-filter_threads", "1", "-vf", ",".join(filters), "-an", "-threads", "1",
        "-enc_time_base", f"1:{base*1000}", "-fps_mode", "passthrough", "-c:v", "libx264",
        "-preset", "ultrafast", "-crf", "0", "-bf", "0", "-bsf:v", "setts=duration=1001",
        "-video_track_timescale", str(base*1000), str(path)], "Generated clock failed")
    return path


def examples():
    """Generate and delete private fixtures, returning measurements only."""
    records = []
    for label, scene, base in CASES:
        item = dict(label=label, encoder=prior.encoder(60 if base == 60 else 30),
                    pictures=pictures(()))
        records.append(item)
        if scene in ("absent", "invalid"):
            item["timing"] = summarize([] if scene == "absent" else [(0, 1/30), (1/30, float("nan"))])
            continue
        with TemporaryDirectory(dir=HERE) as tmp:
            folder = Path(tmp)
            fractional = scene != "integer"
            clip = _pattern(folder, scene, base) if fractional else imports.fixture(folder, "shelf", 10, base)
            item["generated_sha256"] = digest(clip)
            rows = []

            def read():
                for t, frame, dt in cadence.frames(clip, Event(), 60, 65):
                    rows.append((t, dt))
                    yield frame

            item["pictures"] = pictures(read())
            item["prior"] = prior.summarize(rows)
            args = {}
            if fractional:
                args = dict(base=base, packets=lineage.inspect(clip, base, True),
                            decoded=lineage.inspect(clip, base, False), grabs=lineage.all_grabs(clip, base))
            item["timing"] = summarize(rows, **args)
            if digest(clip) != item["generated_sha256"]:
                raise ValueError("Changed generated clip")
    return records

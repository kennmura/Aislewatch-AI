"""Local video analytics. Outputs observations for review, never identity or intent.

run() handles one input session. The host owns reconnects, authorizes the source,
and supplies a private work directory and durable event sink.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Event, Thread
from typing import Callable
from urllib.parse import urlsplit
import logging
import math
import os
import subprocess as sp
import time
import uuid

import numpy as np
from .codec import ffmpeg
from PIL import Image

W, H, FPS = 640, 360, 5
SIZE = W * H
NBYTES = SIZE * 3 // 2
PRE = 7 * FPS  # before decision, including the observed movement
POST = 7        # another 1.4 seconds
EVIDENCE_BEFORE = 10 * FPS
EVIDENCE_AFTER = 5 * FPS  # includes the peak frame
MAX_PEAK_LAG = 4 * FPS   # time allowed between peak and detector decision
HISTORY = EVIDENCE_BEFORE + max(EVIDENCE_AFTER, MAX_PEAK_LAG + POST + 1)
SHORT_WINDOW = PRE + POST + 1
log = logging.getLogger("aislewatch.evidence")
FILE_SECONDS = 1800
FILE_EVENTS = 120
FIELDS = ("peak_motion", "peak_change", "residual", "span_x", "span_y",
          "active_ratio", "length", "settled")


class VisionError(RuntimeError):
    """Contains only operator-safe text, no underlying URI or command."""


def _row(features):
    values = [float(features[k]) for k in FIELDS]
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in values):
        raise ValueError("Invalid normalized feature")
    return values


def train(examples: list[tuple[dict[str, float], int]]) -> dict | None:
    """Fit regularized logistic regression for ranking. The caller decides when
    to activate a model. Positive means 'worth review' per local human feedback.
    """
    xs, ys = [], []
    for features, label in examples:
        if label not in (0, 1):
            continue
        try:
            xs.append(_row(features))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        ys.append(label)
    if min(ys.count(0), ys.count(1)) < 5 or len(ys) < 20:
        return None
    x, y = np.asarray(xs), np.asarray(ys, dtype=float)
    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), 0.05)
    x = np.column_stack((np.ones(len(y)), (x - mu) / sd))
    # Equal total influence per class. Newton steps on eight scalar features.
    sw = np.where(y == 1, 0.5 / y.sum(), 0.5 / (len(y) - y.sum()))
    reg = np.diag([1e-5] + [0.10] * len(FIELDS))
    w = np.zeros(x.shape[1])
    for _ in range(16):
        prob = 1 / (1 + np.exp(-np.clip(x @ w, -25, 25)))
        grad = x.T @ (sw * (prob - y)) + reg @ w
        hess = (x.T * (sw * prob * (1 - prob))) @ x + reg
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return dict(version=1, n=len(ys), mean=mu.tolist(), scale=sd.tolist(),
                weights=w.tolist())


def priority(features: dict, model: dict | None) -> float | None:
    """Ranking score only. Do not interpret this as a probability of theft."""
    if not model or model.get("version") != 1:
        return None
    try:
        x = np.asarray(_row(features))
        sd = np.asarray(model["scale"], dtype=float)
        if sd.shape != x.shape or np.any(sd < 0.05):
            return None
        z = (x - model["mean"]) / sd
        score = float(np.r_[1.0, z] @ model["weights"])
        if math.isfinite(score):
            return round(1 / (1 + math.exp(-max(-25.0, min(25.0, score)))), 5)
    except (KeyError, ValueError, TypeError, OverflowError):
        pass
    return None


def _zone(zone):
    try:
        x, y, w, h = map(float, zone)
        if (min(x, y) >= 0 and min(w, h) >= .025 and x+w <= 1.000001
                and y+h <= 1.000001):
            return (slice(round(y * 90), round((y+h) * 90)),
                    slice(round(x * 160), round((x+w) * 160)))
    except (ValueError, TypeError):
        pass
    raise VisionError("Choose a watch area inside the preview, at least 2.5% per side.")


def _pixels(raw):
    """4x4 luma blocks with corresponding 2x2 chroma blocks."""
    data = np.frombuffer(raw, np.uint8)
    lum = data[:SIZE].reshape(90, 4, 160, 4).mean(axis=(1, 3), dtype=np.float32)
    chroma = data[SIZE:].reshape(2, 90, 2, 160, 2).mean(axis=(2, 4), dtype=np.float32)
    return np.dstack((lum, chroma[0], chroma[1]))


def _rgb(raw):
    # Expand studio-range YUV for the full-range JPEG preview.
    planes = []
    for start, size, dims, factor in (
        (0, SIZE, (W, H), 255/219),
        (SIZE, SIZE//4, (W//2, H//2), 255/224),
        (SIZE+SIZE//4, SIZE//4, (W//2, H//2), 255/224),
    ):
        plane = Image.frombytes("L", dims, raw[start:start+size])
        plane = plane.point([round((i-16)*factor) for i in range(256)])
        if dims != (W, H):
            plane = plane.resize((W, H), Image.Resampling.BILINEAR)
        planes.append(plane)
    return Image.merge("YCbCr", planes).convert("RGB")


def _jpeg(raw):
    picture = _rgb(raw)
    buffer = BytesIO()
    picture.save(buffer, "JPEG", quality=86)
    return buffer.getvalue()


class Detector:
    """Adapt to a static scene, collect bursts, then compare before and after."""

    def __init__(self, zone, sensitivity):
        self.zone = _zone(zone)
        if not 1 <= sensitivity <= 100:
            raise VisionError("Sensitivity must be between 1 and 100.")
        self.pixel = 32.0 - 0.17*sensitivity
        self.area = .027 - .00023*sensitivity
        self.prev = self.background = None
        self.burst = []
        self.ready_at = FPS
        self.noise = 0.0

    @staticmethod
    def _change(a, b):
        # Compensate a common exposure or color shift across the scene.
        diff = a - b
        diff -= np.median(diff[::3, ::3], axis=(0, 1))
        return np.maximum(np.abs(diff[:, :, 0]),
                          1.25*np.maximum(np.abs(diff[:, :, 1]), np.abs(diff[:, :, 2])))

    def step(self, frame, index):
        if self.prev is None:
            self.prev, self.background = frame, frame.copy()
            return None
        diff = self._change(frame, self.prev)
        self.prev = frame
        threshold = self.pixel + min(15., self.noise*2.)
        moved = diff > threshold
        if index < self.ready_at or moved.mean() > .50:
            # Suppress abrupt scene cuts, camera moves and duplicate events.
            if moved.mean() > .50:
                self.ready_at = max(self.ready_at, index + FPS)
            self.burst.clear()
            self.background = frame.copy()
            return None
        region = moved[self.zone]
        activity = float(region.mean())
        active = activity >= self.area and region.sum() >= 6
        if not self.burst and not active:
            self.noise = .95*self.noise + .05*float(np.median(diff[self.zone]))
            self.background += .10*(frame - self.background)
            return None

        changed = self._change(frame, self.background)[self.zone] > threshold
        residual = float(changed.mean())
        center = None
        if active:
            rows, cols = np.nonzero(region)
            center = (float(cols.mean()/region.shape[1]), float(rows.mean()/region.shape[0]))
        self.burst.append((index, activity, residual, center))
        settled = len(self.burst) >= 5 and all(b[3] is None for b in self.burst[-4:])
        if not settled and len(self.burst) < 4*FPS:
            return None
        event = self._summarize(settled)
        self.background = frame.copy()
        self.burst.clear()
        if event:
            self.ready_at = index + 7*FPS
        return event

    def _summarize(self, settled):
        active = [item for item in self.burst if item[3] is not None]
        if not active:
            return None
        peak_index, peak_motion, _, _ = max(active, key=lambda b: b[1])
        peak_change = max(b[2] for b in self.burst)
        residual = self.burst[-1][2]
        persistent = (settled and residual >= max(.012, 1.25*self.area)
                      and min(b[2] for b in self.burst[-3:]) >= .75*residual)
        if not persistent and (len(active) < 3 or peak_change < 1.25*self.area):
            return None
        sx, sy = map(float, np.ptp([b[3] for b in active], axis=0))
        if persistent:
            kind = "shelf_change"
            reason = (f"After motion settled, {residual:.1%} of the watch area "
                      "still differed from its earlier appearance.")
        elif sx >= .34 and len(active) >= 3 and active[-1][0]-active[0][0] <= 3*FPS:
            kind = "rapid_activity"
            reason = (f"The center of motion crossed {sx:.0%} of the watch area "
                      "width in three seconds or less.")
        else:
            kind = "zone_activity"
            reason = f"Movement affected up to {peak_motion:.1%} of the watch area between samples."
        values = [peak_motion, peak_change, residual, sx, sy,
                  len(active)/len(self.burst), len(self.burst)/(4*FPS), float(settled)]
        return dict(kind=kind, reason=reason, offset=peak_index/FPS,
                    features={k: round(v, 6) for k, v in zip(FIELDS, values)})

    def finish(self):
        """At file EOF retain a sustained burst even if motion never settled."""
        return self._summarize(False) if self.burst else None


def _cmd(source, live):
    # Only call this with a source authorized by the API. Do not log argv.
    cmd = [ffmpeg(), "-hide_banner", "-nostdin", "-v", "error",
           "-filter_threads", "1", "-max_alloc", "134217728",
           "-threads", "2", "-max_pixels", "8847360"]
    if live:
        try:
            url = urlsplit(source)
            valid = (url.scheme == "rtsp" and url.hostname and len(source) <= 2048
                     and all(32 < ord(c) < 127 and c not in ("'", chr(92))
                             for c in source))
        except ValueError:
            valid = False
        if not valid:
            raise VisionError("Expected an authorized RTSP camera.")
        # Only this process constructs the one-line source manifest. Feed
        # over stdin to keep camera credentials out of the process listing.
        # Network URLs require safe=0. No user-supplied playlists are accepted.
        cmd += ["-protocol_whitelist", "pipe,tcp,rtp,rtsp", "-f", "concat",
                "-safe", "0", "-analyzeduration", "1500000",
                "-probesize", "1048576", "-i", "pipe:0"]
    else:
        try:
            path = Path(source).resolve(strict=True)
            if not path.is_file():
                raise ValueError()
        except (ValueError, OSError, RuntimeError):
            raise VisionError("Video file is unavailable.") from None
        cmd += ["-protocol_whitelist", "file", "-format_whitelist",
                "mov,mp4,m4a,3gp,3g2,mj2,avi,matroska,webm,mpegts", "-i", str(path)]
    filters = (f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=decrease:"
               f"force_divisible_by=2:out_range=tv,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,"
               "setsar=1,format=yuv420p")
    return cmd + ["-map", "0:V:0", "-an", "-sn", "-dn", "-vf", filters,
                  "-threads", "1", "-f", "rawvideo", "pipe:1"]


# Exclude FFREPORT, proxy configuration, secrets and inherited app settings.
def _env():
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR",
               "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"}
    return {k: v for k, v in os.environ.items() if k.upper() in allowed}


def _frames(source, live, stop):
    cmd = _cmd(source, live)
    try:
        process = sp.Popen(cmd, stdin=sp.PIPE if live else sp.DEVNULL,
                           stdout=sp.PIPE, stderr=sp.DEVNULL,
                           env=_env())
    except (OSError, ValueError):
        raise VisionError("Check the FFmpeg installation and input settings.") from None

    done = Event()
    seen = time.monotonic()

    def watchdog():
        # Also interrupts a pipe read stalled during startup or a network outage.
        while not done.wait(.20):
            if stop.is_set() or time.monotonic() - seen > 20:
                process.kill()
                break

    guard = Thread(target=watchdog, daemon=True)
    guard.start()
    count = 0
    try:
        if live:
            manifest = (f"ffconcat version 1.0\nfile '{source}'\n"
                        "option allowed_media_types video\noption rtsp_transport tcp\n"
                        "option timeout 8000000\noption analyzeduration 1500000\n"
                        "option probesize 1048576\n")
            try:
                with process.stdin:
                    process.stdin.write(manifest.encode("ascii"))
            except OSError:
                if stop.is_set():
                    return
                raise VisionError("Unable to start camera reader.") from None
        while not stop.is_set():
            data = process.stdout.read(NBYTES)
            if len(data) != NBYTES:
                break
            seen = time.monotonic()
            count += 1
            if not live and count > FILE_SECONDS*FPS:
                raise VisionError("Choose a recording under 30 minutes.")
            yield data
        if stop.is_set():
            return
        try:
            result = process.wait(timeout=2)
        except sp.TimeoutExpired:
            raise VisionError("Video input stopped responding.") from None
        if live:
            raise VisionError("Camera stream interrupted.")
        if result != 0 or count < FPS:
            raise VisionError("Check video length, format and decoder support.")
    finally:
        done.set()
        guard.join(timeout=1)
        if process.poll() is None:
            process.kill()
        process.stdout.close()
        process.wait()


def _encode(frames, clip):
    cmd = [ffmpeg(), "-nostdin", "-v", "error", "-n",
           "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
           "-threads", "1", "-preset", "veryfast", "-crf", "21",
           "-movflags", "+faststart", "-map_metadata", "-1", str(clip)]
    try:
        sp.run(cmd, input=b"".join(frames), stdout=sp.DEVNULL, stderr=sp.DEVNULL,
               check=True, timeout=8, env=_env())
    except (sp.SubprocessError, OSError):
        raise VisionError("Unable to save the clip. Check FFmpeg, libx264 and storage.") from None


def _publish(ring, index, event, workdir, publish, stop):
    stem = workdir / uuid.uuid4().hex
    clip, poster = stem.with_suffix(".mp4"), stem.with_suffix(".jpg")
    initial = index - len(ring) + 1
    key = max(0, min(len(ring)-1, round(event["offset"]*FPS)-initial))
    try:
        _encode(ring, clip)
        try:
            poster.write_bytes(_jpeg(ring[key]))
        except OSError:
            raise VisionError("Unable to save the poster. Check storage.") from None
        if not stop.is_set():
            return publish(dict(event, clip=clip, poster=poster, duration=len(ring)/FPS,
                                clip_start=initial/FPS))
    except BaseException:
        clip.unlink(missing_ok=True)
        poster.unlink(missing_ok=True)
        raise
    clip.unlink(missing_ok=True)
    poster.unlink(missing_ok=True)


def _extend(frames, first, workdir, replace, stop):
    """A failed extension must not remove a saved clip or stop its camera."""
    clip = workdir / (uuid.uuid4().hex + ".mp4")
    try:
        _encode(frames, clip)
        if not stop.is_set():
            replace(dict(clip=clip, duration=len(frames)/FPS, clip_start=first/FPS))
    except Exception:
        log.warning("Could not extend event footage. Check media storage and permissions.")
    finally:
        try:
            clip.unlink(missing_ok=True)
        except OSError:
            log.warning("Could not remove temporary event footage. Check the work directory.")


@dataclass(eq=False)
class _Observation:
    event: dict
    peak: int
    due: int
    replace: Callable | None = None

    @property
    def start(self):
        return max(0, self.peak - EVIDENCE_BEFORE)

    @property
    def last(self):
        return self.peak + EVIDENCE_AFTER - 1


def run(source: str, live: bool, zone: list[float], sensitivity: int,
        workdir: Path, stop: Event, on_frame: Callable[[bytes], None],
        on_event: Callable[[dict], Callable | None], on_status: Callable[[str], None],
        cue_detector=None) -> None:
    """Analyze one stream or recording, returning normally on EOF or cancellation.

    A live on_event may return an upgrade callback that moves a longer MP4
    onto the same event. The original event sink takes ownership of both
    temporary files. The upgrade callback must move its file before returning.
    Offset is the peak time in seconds from session start, not clip start.
    A custom detector implements step(raw_yuv, index) and finish().
    """
    if stop.is_set():
        return
    custom = cue_detector is not None
    detector = cue_detector if custom else Detector(zone, sensitivity)
    workdir = Path(workdir)
    workdir.mkdir(exist_ok=True, parents=True, mode=0o700)
    # A bounded whole-clip detector can request the full imported recording.
    history = HISTORY if live or custom else SHORT_WINDOW
    whole = 0 if live else getattr(detector, "history_frames", 0)
    if not 0 <= whole <= 24*FPS:
        raise VisionError("Invalid evidence history.")
    ring = deque(maxlen=max(history, whole))
    pending = []
    count = 0
    index = -1
    pose = None
    if not custom and (model_path := os.environ.get("AISLEWATCH_POSE_MODEL")):
        from .vision_pose import LocalPose
        pose = LocalPose(model_path, zone, FPS, W/H)
    last_gesture = -100

    def enqueue(event):
        nonlocal count
        if not live and count >= FILE_EVENTS:
            raise VisionError("Review a shorter segment with fewer events.")
        peak = round(event["offset"]*FPS)
        if not 0 <= index - peak <= MAX_PEAK_LAG:
            raise VisionError("Detector returned a peak outside the active observation.")
        due = index + (1 if live and pose is None else POST)
        if custom and not live:
            due = peak + EVIDENCE_AFTER - 1
        pending.append(_Observation(dict(event), peak, due))
        count += 1

    def flush(eof=False):
        nonlocal last_gesture
        # At most one new observation per sample. Every item completes or
        # drops within five seconds, even if a detector emits adjacent cues.
        for item in pending.copy():
            if stop.is_set():
                return
            if item.replace is None and abs(item.peak - last_gesture) <= 3*FPS:
                item.event.update(
                    kind="hand_to_body",
                    reason=("Near this motion, a visible wrist moved from the watch "
                            "area toward the torso. Ordinary shopping can look similar."))
                last_gesture = -100
            if not eof and index < item.due:
                continue
            # Keep the old, short encoding cost on the alert path. Long
            # windows are centered at the peak even for a delayed decision.
            end = min(index, item.last) if live or custom else index
            first = item.start if (custom and not live) or item.replace is not None else max(0, end-SHORT_WINDOW+1)
            if whole:
                first = max(0, item.peak - whole + 1)
            base = index - len(ring) + 1
            frameset = list(ring)[first-base:end-base+1]
            if item.replace is None:
                extending = live and not eof and (end < item.last or first > item.start)
                if live:
                    item.event["extending"] = extending
                callback = _publish(frameset, end, item.event, workdir, on_event, stop)
                if not extending or not callable(callback):
                    pending.remove(item)
                    continue
                item.replace = callback
                item.due = item.last
                if index < item.last:
                    continue
                # The optional pose observation can end after the target window.
                first = item.start
                frameset = list(ring)[first-base:end-base+1]
            if not stop.is_set() and index >= item.last:
                _extend(frameset, first, workdir, item.replace, stop)
            pending.remove(item)

    frames = _frames(source, live, stop)
    try:
        for index, raw in enumerate(frames):
            if stop.is_set():
                return
            if index == 0:
                on_status("online" if live else "processing")
            if index % FPS == 0:
                on_frame(_jpeg(raw))
            ring.append(raw)
            if pose is not None and pose.observe(_rgb(raw), index):
                last_gesture = index
            event = detector.step(raw if custom else _pixels(raw), index)
            if event is not None:
                enqueue(event)
            flush()
    finally:
        frames.close()
        if pose is not None:
            pose.close()
    if not stop.is_set():
        event = detector.finish()
        if isinstance(event, list):
            if live or not whole or len(event)>12:
                raise VisionError("Too many product tracks for one recording.")
            for candidate in event:
                if stop.is_set():
                    return
                enqueue(candidate)
        elif event is not None:
            enqueue(event)
        flush(eof=True)

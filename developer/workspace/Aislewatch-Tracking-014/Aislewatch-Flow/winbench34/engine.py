"""Bounded synthetic MP4 -> production motion features -> frozen classifier, no event sink."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
import math
import os
import tempfile
import time
from threading import Event

import cv2
import numpy as np
from edge import interaction_ml as ml, vision

from .config import (APP, HERE, SAMPLE, RULE, PINS, PROBE_BYTES, SOURCE_FPS, FRAMES,
                     HZ, PER_CLIP, path_length, require, validate, verify)
from .hardware import Monitor

clock = time.perf_counter


def stats(values):
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    a = sorted(values)
    def q(f):
        return round(a[math.ceil(f*len(a))-1], 4)
    return {"n": len(a), "mean": round(sum(a)/len(a), 4), "p50": q(.5),
            "p95": q(.95), "p99": q(.99), "max": q(1)}


def disk_probe(enabled):
    if not enabled:
        return {"requested": False, "payload_bytes": 0}
    path_length(HERE / "w34-xxxxxxxx.tmp")
    data = os.urandom(PROBE_BYTES)
    start = clock()
    with tempfile.TemporaryFile(mode="w+b", dir=HERE, prefix="w34-", suffix=".tmp") as file:
        require(file.write(data) == PROBE_BYTES)
        file.flush()
        os.fsync(file.fileno())
        actual = os.fstat(file.fileno()).st_size
        require(actual == PROBE_BYTES)
        file.seek(0)
        require(file.read() == data)
    return {"requested": True, "payload_bytes": actual, "verified": True,
            "create_fsync_read_close_ms": round(1000*(clock()-start), 4)}


def one_clip(paced, start, model):
    # Time is elapsed since a synthetic source frame became due. In saturation
    # mode each frame becomes due just before read, with no rate or drop policy.
    source = str(APP / SAMPLE)
    cap = None
    timings = {k: [] for k in ("decode", "step", "frame_latency", "score", "clip_latency",
                                "last_frame_to_score")}
    c = Counter()
    stage = "open"
    score = None
    try:
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        require(cap.isOpened())
        require((cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS),
                 cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                == (FRAMES, SOURCE_FPS, vision.W, vision.H))
        review = ml.Review(model=model)
        for i in range(FRAMES):
            stage = "decode"
            due = start + i / SOURCE_FPS if paced else clock()
            if paced:
                time.sleep(max(0, due-clock()))
            t0 = clock()
            ok, frame = cap.read()
            decoded = clock()
            require(ok and frame.dtype == np.uint8 and frame.shape == (vision.H, vision.W, 3))
            c["decoded"] += 1
            timings["decode"].append((decoded-t0)*1000)
            if i % (SOURCE_FPS//HZ) != 1:
                c["intentionally_unsampled"] += 1
                continue
            if paced and decoded >= due + 1/HZ:
                c["deadline_skips"] += 1
                continue
            stage = "step"
            t1 = clock()
            raw = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).tobytes()
            review.step(raw, c["processed"])
            t2 = clock()
            c["processed"] += 1
            timings["step"].append((t2-t1)*1000)
            timings["frame_latency"].append((t2-due)*1000)
            if paced and t2 > due + 1/HZ:
                c["late_finishes"] += 1
        stage = "decode"
        require(not cap.grab())
        if c["processed"] == PER_CLIP:
            stage = "classify"
            t0 = clock()
            review.finish()  # Deliberately discard any observation. No app or alert sink.
            end = clock()
            require(math.isfinite(review.score))
            score = review.score
            c["scored"] = 1
            timings["score"].append((end-t0)*1000)
            timings["clip_latency"].append((end-start)*1000)
            timings["last_frame_to_score"].append((end-due)*1000)
    except Exception:
        c[stage+"_errors"] += 1
    finally:
        if cap is not None:
            cap.release()
    c["missing_source_frames"] = FRAMES - c["decoded"]
    c["dropped_analysis_frames"] = PER_CLIP - c["processed"]
    return c, timings, score


def summarize(results, streams, repeats, elapsed):
    require(len(results) == streams * repeats and elapsed > 0)
    totals = Counter()
    timings = {}
    scores = []
    for counters, buckets, score in results:
        totals.update(counters)
        for label, numbers in buckets.items():
            timings.setdefault(label, []).extend(numbers)
        if score is not None:
            scores.append(score)
    require(totals["processed"] + totals["dropped_analysis_frames"] == PER_CLIP*len(results))
    require(totals["decoded"] + totals["missing_source_frames"] == FRAMES*len(results))
    require(len(scores) == totals["scored"])
    errors = {k: totals[k] for k in ("open_errors", "decode_errors", "step_errors", "classify_errors")}
    spread = max(scores)-min(scores) if scores else None
    ok = (len(scores) == len(results) and not any(errors.values())
          and not totals["dropped_analysis_frames"] and spread <= 1e-6)
    return dict(elapsed_s=round(elapsed, 6),
                frames=dict(expected_source=FRAMES*len(results), decoded=totals["decoded"],
                            missing_source=totals["missing_source_frames"],
                            intentionally_unsampled=totals["intentionally_unsampled"],
                            expected_analysis=PER_CLIP*len(results), processed=totals["processed"],
                            dropped_analysis=totals["dropped_analysis_frames"],
                            deadline_skips=totals["deadline_skips"], late_finishes=totals["late_finishes"]),
                throughput=dict(decoded_fps=round(totals["decoded"]/elapsed, 3),
                                processed_fps=round(totals["processed"]/elapsed, 3),
                                processed_fps_per_stream=round(totals["processed"]/elapsed/streams, 3),
                                model_windows_per_s=round(len(scores)/elapsed, 4)),
                latency_ms={k: stats(v) for k, v in timings.items()},
                reliability=dict(expected_clips=len(results), completed_clips=len(scores),
                                 incomplete_clips=len(results)-len(scores), errors=errors,
                                 repeated_score_range=spread if len(scores) >= 2 else None,
                                 run_complete=ok))


def run(streams, repeats, mode, probe=False):
    validate(streams, repeats, mode)
    require(type(probe) is bool)
    sizes = verify()
    require(vision.FPS == HZ)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    t0 = clock()
    model = ml.load()
    ml.cutoff()
    load_ms = round((clock()-t0)*1000, 4)
    disk = disk_probe(probe)
    start_gate = Event()
    paced = mode == "paced"

    def worker():
        require(start_gate.wait(10))
        records = []
        for j in range(repeats):
            start = origin + j*FRAMES/SOURCE_FPS if paced else clock()
            records.append(one_clip(paced, start, model))
        return records, clock()

    monitor = Monitor(HERE)
    try:
        with ThreadPoolExecutor(max_workers=streams) as pool:
            jobs = [pool.submit(worker) for _ in range(streams)]
            origin = clock()
            start_gate.set()
            while wait(jobs, timeout=.25).not_done:
                monitor.sample()
            finished = [f.result() for f in jobs]
            elapsed = max(end for _, end in finished) - origin
            hw = monitor.finish()
    finally:
        monitor.gpu.close()
    flat = [r for group, _ in finished for r in group]
    data = summarize(flat, streams, repeats, elapsed)
    per_stream = [sum(c["dropped_analysis_frames"] for c, _, _ in group) for group, _ in finished]
    verify()
    hw["storage"].update(fixture_bytes=sizes[SAMPLE],
                         model_policy_bytes=sizes["edge/interaction-ml.json"]+sizes["edge/lab-policy.json"],
                         temp_probe=disk, persisted_media_bytes=0)
    return dict(rule=RULE, mode=mode, streams=streams, repeats=repeats, hardware=hw,
                scope="staged_synthetic_fixture_only", assisted=False, qualification_eligible=False,
                alerts_sent=0, real_store_hours=0, cameras_connected=0,
                workload=dict(source_sha256=PINS[SAMPLE], source_hz=SOURCE_FPS, analysis_hz=HZ,
                              frame_size=[vision.W, vision.H], backend="OpenCV FFmpeg CPU",
                              model=ml.VERSION, model_sha256=PINS["edge/interaction-ml.json"],
                              policy_sha256=PINS["edge/lab-policy.json"], load_ms=load_ms,
                              opencv=cv2.__version__, numpy=np.__version__),
                drops_by_stream=per_stream, **data)

"""Measure replay capacity without cameras, credentials, or persistent media."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import threading
import time
from . import vision

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "shelf-test.mp4"


def run_benchmark(streams, repeat):
    barrier = threading.Barrier(streams)
    cancel = threading.Event()

    def worker(_):
        latencies, lengths = [], []
        previews = 0
        def preview(_jpeg):
            nonlocal previews
            previews += 1
        def clip(data):
            latencies.append(time.monotonic()-start)
            lengths.append(data["clip"].stat().st_size)
            for name in ("clip", "poster"):
                data[name].unlink()
        with tempfile.TemporaryDirectory() as workspace:
            barrier.wait(timeout=20)
            for _ in range(repeat):
                start = time.monotonic()
                vision.run(str(SAMPLE), False, [0, 0, 1, 1], 50, Path(workspace),
                           cancel, preview, clip, lambda _: None)
                if cancel.is_set():
                    break
        return latencies, lengths, previews

    before = time.monotonic()
    with ThreadPoolExecutor(max_workers=streams) as pool:
        try:
            results = list(pool.map(worker, range(streams)))
        except BaseException:
            cancel.set()
            raise
    elapsed = time.monotonic()-before
    clips = [n for _, sizes, _ in results for n in sizes]
    samples = [t for times, _, _ in results for t in times]
    expected = streams*repeat
    if len(clips) != expected or sum(p for _,_,p in results) != 8*expected:
        raise RuntimeError("Unexpected number of fixture clips or previews")
    return {"workers": streams, "fixture_runs": expected, "elapsed_s": round(elapsed, 3),
            "source_seconds": 8*expected, "wall_speed_per_worker": round(8*repeat/elapsed, 2),
            "slowest_decision_clip_written_s": round(max(samples), 3),
            "events": len(clips), "mean_clip_bytes": round(sum(clips)/len(clips))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1,17), nargs="+", default=[1,4])
    parser.add_argument("--repeat", type=int, choices=range(1,21), default=2)
    args = parser.parse_args()
    print(json.dumps(dict(fixture=SAMPLE.name, pose=bool(os.environ.get("AISLEWATCH_POSE_MODEL")),
                          cpu_count=os.cpu_count(), python=platform.python_version(),
                          numpy=vision.np.__version__, ffmpeg=subprocess.check_output(
                              [vision.ffmpeg(), "-version"], text=True).splitlines()[0])), flush=True)
    for size in args.workers:
        print(json.dumps(run_benchmark(size,args.repeat)), flush=True)


if __name__ == "__main__":
    main()

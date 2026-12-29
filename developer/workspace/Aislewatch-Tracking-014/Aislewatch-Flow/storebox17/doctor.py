"""Offline CPU and media smoke check with temporary generated inputs only."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

MIB = 1024**2
MIN_TEMP = 64*MIB


class DiagnosticError(RuntimeError):
    """Messages are suitable for sharing and must not contain paths or raw stderr."""


def require(ok, message):
    if not ok:
        raise DiagnosticError(message)


def architecture(system, machine, bits):
    aliases = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}
    arch = aliases.get(machine.lower())
    require(bits == 64 and ((system == "Windows" and arch == "x64") or
                            (system == "Linux" and arch in ("x64", "arm64"))),
            "Use a 64-bit Python environment on Windows x64, Linux x64 or Linux arm64.")
    return arch


def execute(vision, exe, args, error, data=None):
    try:
        result = subprocess.run([exe, "-nostdin", "-hide_banner", *args],
                                stdin=subprocess.DEVNULL if data is None else None,
                                input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                check=True, timeout=20, env=vision._env(),
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError, ValueError):
        raise DiagnosticError(error) from None
    return result.stdout


def capabilities(vision, exe, system):
    def query(kind):
        return execute(vision, exe, ["-"+kind],
                       "Unable to inspect FFmpeg. Check its installation and permissions.").decode("utf8", "replace")
    def codecs(kind):
        return set(re.findall(r"(?m)^\s*V\S{5}\s+([a-z0-9_]+)\s+", query(kind)))
    demuxers = set()
    for group in re.findall(r"(?m)^\s*D\s+(?:d\s+)?([a-zA-Z0-9_,]+)\s+", query("demuxers")):
        demuxers.update(group.split(","))
    protocols = set(query("protocols").split("Output:")[0].split())
    decoders, encoders = codecs("decoders"), codecs("encoders")
    ver = re.search(r"ffmpeg version ([0-9]+(?:\.[0-9]+){0,3})", query("version"))
    backend = "dshow" if system == "Windows" else "v4l2"
    return dict(version=ver.group(1) if ver else "unversioned", h264="h264" in decoders,
                hevc="hevc" in decoders, libx264="libx264" in encoders,
                mp4={"mov", "rawvideo"} <= demuxers and {"file", "pipe"} <= protocols,
                rtsp={"rtsp", "concat"} <= demuxers and {"rtp", "tcp"} <= protocols,
                capture_backend=backend, capture_compiled=backend in demuxers)


def generate(vision, exe, target, duration, channel):
    # Build just two distinct YUV frames and repeat at 5 Hz. No asset files or fonts.
    import numpy as np
    bg = np.full((90, 160), 40, dtype=np.uint8)
    for y in (22, 50, 78):
        bg[y:y+2, 10:150] = 185
    for x in range(12, 140, 18):
        for y in (22, 78):
            bg[y-14:y, x:x+12] = 95+x//2
    before = bg.copy()
    left = 16+26*channel
    before[30:50, left:left+24] = 220
    uv = bytes([128])*(160*90//2)
    frame_count, change = duration*vision.FPS, 3*vision.FPS+channel
    data = (before.tobytes()+uv)*change + (bg.tobytes()+uv)*(frame_count-change)
    execute(vision, exe, ["-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                         "-s", "160x90", "-r", str(vision.FPS), "-i", "pipe:0", "-an",
                         "-filter_threads", "1", "-vf", f"scale={vision.W}:{vision.H}",
                         "-c:v", "libx264", "-threads", "1", "-preset", "ultrafast",
                         "-map_metadata", "-1", str(target)],
            "Could not generate the shelf scene. Check libx264, filters and temporary storage.", data)
    return change/vision.FPS


def decoded_count(vision, exe, path):
    raw = execute(vision, exe, ["-xerror", "-v", "error", "-threads", "1",
                                "-protocol_whitelist", "file", "-f", "mov", "-i", str(path),
                                "-map", "0:v:0", "-an", "-sn", "-dn", "-filter_threads", "1",
                                "-vf", "scale=2:2,format=gray", "-threads", "1", "-f", "rawvideo", "pipe:1"],
                  "A local H.264 file could not be decoded. Check FFmpeg and available storage.")
    require(len(raw) > 0 and len(raw)%4 == 0, "No complete frames were decoded.")
    return len(raw)//4


def process(vision, exe, sample, expected, duration):
    from PIL import Image
    events, status = [], []
    previews = 0
    stop = threading.Event()
    deadline = threading.Timer(max(30, 2*duration), stop.set)
    deadline.daemon = True
    def on_preview(data):
        nonlocal previews
        require(data[:2] == b"\xff\xd8", "Preview generation failed.")
        previews += 1
    start = time.monotonic()
    deadline.start()
    try:
        vision.run(str(sample), False, [0, 0, 1, 1], 50, sample.parent, stop, on_preview,
                   events.append, status.append)
    finally:
        deadline.cancel()
    elapsed = time.monotonic()-start
    require(not stop.is_set(), "Timed out. Retry one generated input with more CPU available.")
    require(status == ["processing"] and previews == duration, "Generated input was not fully processed.")
    require(len(events) == 1 and events[0]["kind"] == "shelf_change" and
            abs(events[0]["offset"]-expected) <= .001, "Expected a single shelf change at the known time.")
    event = events[0]
    with Image.open(event["poster"]) as poster:
        require(poster.format == "JPEG" and poster.size == (vision.W, vision.H),
                "Saved review poster is invalid.")
        poster.load()
    frames = decoded_count(vision, exe, event["clip"])
    require(frames == round(event["duration"]*vision.FPS), "Review clip is incomplete.")
    return dict(previews=previews, events=len(events), shelf_change_s=expected, clip_frames=frames,
                clip_decode=True, poster_decode=True, analysis_s=round(elapsed, 4))


def self_check(*, concurrency=1, duration=10):
    """Return a JSON-native result. Opens no devices, stream, socket, application DB or customer file."""
    out = dict(ok=False, generated=True, errors=[], warnings=[], system={}, benchmark={})
    try:
        require(type(concurrency) is int and 1 <= concurrency <= 4, "Choose 1 to 4 generated inputs.")
        require(type(duration) is int and 10 <= duration <= 60, "Use 10 to 60 whole seconds.")
        system = platform.system()
        arch = architecture(system, platform.machine(), struct.calcsize("P")*8)
        cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        info = out["system"]
        info.update(os=system, architecture=arch, cpu_threads=cpus, hardware_probed=False,
                    python=".".join(str(v) for v in sys.version_info[:3]))
        require(not os.environ.get("AISLEWATCH_POSE_MODEL"),
                "Clear optional pose settings for the generated startup test.")
        from edge import vision
        try:
            exe = vision.ffmpeg()
        except (OSError, RuntimeError):
            raise DiagnosticError("Install FFmpeg on PATH with H.264 decoding, libx264 and RTSP.") from None
        ff = info["ffmpeg"] = capabilities(vision, exe, system)
        require(ff["h264"] and ff["libx264"] and ff["mp4"],
                "Install FFmpeg with MP4, rawvideo, H.264 decoding, file, pipe and libx264.")
        require(ff["rtsp"], "FFmpeg lacks RTSP, concat, TCP or RTP support.")
        if not ff["hevc"]:
            out["warnings"].append("HEVC support is absent. Use an H.264 stream.")
        if not ff["capture_compiled"]:
            out["warnings"].append("USB capture backend missing. Check the FFmpeg build before local capture.")
        if cpus < concurrency:
            out["warnings"].append("More generated inputs than available CPU threads.")
        require((Path(__file__).resolve().parent.parent/"web"/"index.html").is_file(),
                "The local review page is missing. Restore the full installation.")
        with tempfile.TemporaryDirectory(prefix="aw-doctor-") as tmp:
            folder = Path(tmp)
            free = shutil.disk_usage(folder).free
            info["temporary_free_mib"] = free//MIB
            require(free >= MIN_TEMP, "Free at least 64 MiB on the temporary volume to run this test.")
            jobs = []
            for i in range(concurrency):
                work = folder/str(i)
                work.mkdir(mode=0o700)
                sample = work/"generated.mp4"
                expected = generate(vision, exe, sample, duration, i)
                require(decoded_count(vision, exe, sample) == duration*vision.FPS,
                        "Generated video has missing frames.")
                jobs.append((sample, expected))
            begin = time.monotonic()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(process, vision, exe, path, at, duration) for path, at in jobs]
                inputs = [f.result() for f in futures]
            wall = max(time.monotonic()-begin, .000001)
            out["benchmark"] = dict(concurrency=concurrency, duration_s=duration, width=vision.W,
                                    height=vision.H, fps=vision.FPS, inputs=inputs, elapsed_s=round(wall, 4),
                                    media_seconds_per_wall_second=round(concurrency*duration/wall, 2))
            if wall > duration:
                out["warnings"].append("Processing lagged this generated scene. Reduce load and investigate.")
        out["ok"] = True
    except DiagnosticError as exc:
        out["errors"].append(str(exc))
    except ImportError:
        out["errors"].append("Check the local Python dependencies, including NumPy and Pillow.")
    except OSError:
        out["errors"].append("Check temporary storage, permissions and the installed media tools.")
    except Exception:
        out["errors"].append("Generated pipeline failed. Check FFmpeg, memory and local installation.")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--duration", type=int, default=10)
    result = self_check(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())

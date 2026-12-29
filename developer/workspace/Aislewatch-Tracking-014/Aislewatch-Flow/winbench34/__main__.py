"""Windows StoreBox lab benchmark. Offline only. Accepts no filenames, devices or network inputs."""
import argparse
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
import time

from .config import (APP, HERE, MAX_OUTPUT, RULE, FRAMES, PER_CLIP, require, validate,
                     verify, path_length, report_path)


def isolated(streams, repeats, mode, probe):
    seconds = validate(streams, repeats, mode)
    base = dict(mode=mode, streams=streams, repeats=repeats, timeout_s=seconds,
                qualification_eligible=False, scope="staged_synthetic_fixture_only")
    env = {k: v for k, v in os.environ.items() if k.upper() in
           ("PATH", "SYSTEMROOT", "WINDIR", "TMPDIR", "TEMP", "TMP", "PYTHONPATH",
            "SYSTEMDRIVE", "PROGRAMFILES", "PROGRAMFILES(X86)", "USERPROFILE", "LOCALAPPDATA", "APPDATA",
            "PROCESSOR_ARCHITECTURE", "PROCESSOR_ARCHITEW6432")}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENCV_LOG_LEVEL="SILENT", PYTHONDONTWRITEBYTECODE="1")
    start = time.monotonic()
    try:
        p = subprocess.run([sys.executable, "-B", "-m", "winbench34.worker",
                            str(streams), str(repeats), mode, str(int(probe))],
                           cwd=APP, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, timeout=seconds,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        require(p.returncode == 0 and len(p.stdout) <= MAX_OUTPUT//2)
        row = json.loads(p.stdout)
        require(row["rule"] == RULE and all(row[k] == v for k, v in base.items() if k != "timeout_s"))
        frames, reliability = row["frames"], row["reliability"]
        require(frames["decoded"] + frames["missing_source"] == streams * repeats * FRAMES
                and frames["processed"] + frames["dropped_analysis"] == streams * repeats * PER_CLIP
                and reliability["completed_clips"] + reliability["incomplete_clips"] == streams*repeats
                and type(reliability["run_complete"]) is bool and row["assisted"] is False)
        return base | row | {"wall_with_startup_s": round(time.monotonic()-start, 4)}
    except subprocess.TimeoutExpired:
        reason = "worker_timeout"
    except Exception:
        reason = "worker_or_runtime_error"
    return base | {"error": reason, "reliability": {"run_complete": False},
                   "wall_with_startup_s": round(time.monotonic()-start, 4)}


def serialize(report):
    report["report_bytes"] = 0
    for _ in range(5):
        data = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        require(len(data) <= MAX_OUTPUT)
        if len(data) == report["report_bytes"]:
            return data
        report["report_bytes"] = len(data)
    raise ValueError("report_size")


class CLI(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid benchmark arguments. Use --help for the bounded options.\n")


def main(args=None):
    parser = CLI(description=__doc__, allow_abbrev=False)
    parser.add_argument("--streams", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--repeats", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--mode", choices=["paced", "saturation", "both"], default="both")
    parser.add_argument("--disk-probe", action="store_true", help="verify a temporary 64 KiB write per mode")
    parser.add_argument("--save", metavar="TAG", help="write r-TAG.json in winbench34, never overwrite")
    opts = parser.parse_args(args)
    try:
        verify()
        path = report_path(opts.save) if opts.save is not None else None
        path_length(HERE / "w34-xxxxxxxx.tmp")
        modes = ("paced", "saturation") if opts.mode == "both" else (opts.mode,)
        start = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = [isolated(opts.streams, opts.repeats, mode, opts.disk_probe) for mode in modes]
        complete = all(r["reliability"]["run_complete"] for r in rows)
        data = serialize(dict(rule=RULE, started_utc=start, runs=rows, qualification_eligible=False,
                              scope="staged_synthetic_fixture_only", assisted=False,
                              release_authorized=False, complete=complete))
        if path:
            with path.open("xb") as output:
                require(output.write(data) == len(data))
        sys.stdout.write(data.decode())
        return 0 if complete else 1
    except Exception:
        print('{"complete":false,"qualification_eligible":false,"error":"check_fixture_runtime_or_output_tag"}')
        return 2


if __name__ == "__main__":
    sys.exit(main())

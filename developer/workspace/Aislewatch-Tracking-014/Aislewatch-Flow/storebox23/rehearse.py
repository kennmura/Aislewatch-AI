"""Headless rehearsal of static generated advice. No recording or browser URL input."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from .timing import CASES, HERE, digest, examples
from aisle18.replay import memory
import cv2


def check(records):
    def require(test, label):
        if not test:
            raise ValueError("Unexpected generated result for " + label)
    require(len(records) == len(CASES), "inventory")
    for (label, scene, base), r in zip(CASES, records, strict=True):
        t, p = r["timing"], r["pictures"]
        target = dict(absent="unknown", invalid="irregular", gap="irregular", tail="irregular",
                      integer={10:"low", 18:"outside", 25:"observed"}.get(base)).get(scene,"observed")
        require(r["label"] == label and t["state"] == target, label)
        if scene == "integer":
            require(r["prior"] == t, label)
        if target == "observed":
            require(t["counts"] == {"15":143, "10":100}, label)
        else:
            require("counts" not in t, label)
        if scene in ("motion", "hold", "static"):
            require(t["rational"] == str(base*1000)+"/1001" and t["native"] == p["decoded"] == base*10
                    and t["duration_s"] == "1001/100" and r["prior"]["state"] == "outside", label)
            require(p["equal_adjacent"] == dict(motion=0, hold=180, static=299)[scene] and
                    p["longest_run"] == dict(motion=1, hold=181, static=300)[scene], label)
        if scene == "gap":
            require(t["reason"] == "MISSING_NATIVE" and t["missing"] == [74] and
                    t["native"] == 299 and t["sampled"] == p["decoded"], label)
        if scene == "tail":
            require(t["reason"] == "UNMODELED_TAIL", label)
        if scene in ("absent", "invalid"):
            require(p["state"] == "unknown", label)


def fingerprints():
    app = Path(__file__).resolve().parents[1]
    files = [*sorted((app/"storebox23").glob("*.py")), app/"storebox23/browser.cjs",
             app/"storebox23/advisory.js", app/"storebox21/timing.py", app/"storebox21/panel.html",
             app/"storebox18/detail.js", app/"storebox18/overlay.py", app/"aisle21/lineage.py",
             app/"aisle21/fraction.py", app/"aisle20/cadence.py", app/"aisle20/imports.py",
             app/"edge/pilot.py", app/"storebox17/doctor.py"]
    return {**{p.relative_to(app).as_posix(): digest(p) for p in files}, "plan":digest(HERE/"PLAN.md")}


def main():
    if len(sys.argv) != 1:
        raise SystemExit("Generated session only. No arguments accepted.")
    start = time.perf_counter()
    frozen = fingerprints()
    data = examples()
    check(data)
    evidence = dict(kind="generated-timing23", sha256=frozen, examples=data,
                    python=platform.python_version(), opencv=cv2.__version__)
    print(json.dumps(evidence, sort_keys=True, allow_nan=False), flush=True)
    print("Verified generated pictures and times", flush=True)
    env = {k:v for k,v in os.environ.items() if k.upper() in (
        "SYSTEMROOT","SYSTEMDRIVE","PATH","TEMP","TMP","NODE_PATH","TEST_CHROMIUM",
        "USERPROFILE","APPDATA","LOCALAPPDATA","WINDIR","COMSPEC","PATHEXT","PROGRAMFILES")}
    if not env.get("TEST_CHROMIUM"):
        raise RuntimeError("Existing offline Chromium is required")
    subprocess.run(["node",str(Path(__file__).with_name("browser.cjs"))], text=True,
                   input=json.dumps(data,allow_nan=False), check=True, timeout=90, env=env)
    if frozen != fingerprints():
        raise ValueError("Study changed")
    print("elapsed_s", time.perf_counter()-start, "peak_python_bytes", memory())
    print("Generated examples only. No device, recognition or placement result.")


if __name__ == "__main__":
    main()

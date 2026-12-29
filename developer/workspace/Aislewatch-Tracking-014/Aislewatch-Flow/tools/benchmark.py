"""Run the staged comparison on an original MNNIT folder or mirror ZIP."""
import argparse
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from zipfile import ZipFile, BadZipFile

from edge import behavior, shelf_ml, vision
from tools import train_paths as lab

MIRROR = "a0bdd10c823642fbb3d217ddaf1e16071e251722914cfe08760ed031302af3df"


def unpack(archive, dest):
    # Never use source paths as output paths. No non-video files or programs.
    total = 0
    seen = set()
    with ZipFile(archive) as z:
        for info in z.infolist():
            p = PurePosixPath(info.filename.replace(chr(92), "/"))
            if p.suffix.lower() != ".mp4" or "__MACOSX" in p.parts:
                continue
            match = re.fullmatch(r"(normal|shoplifting)-(\d{1,2})[.]mp4",p.name.lower())
            if not match or p.parent.name.lower() != match[1] or ".." in p.parts or p.is_absolute():
                raise ValueError("Unknown video layout. Use --manifest with labeled local files.")
            target = dest/match[1]/p.name.lower()
            total += info.file_size
            if (target in seen or info.file_size > 100*1024*1024 or total > 2*1024**3 or
                    len(seen) >= 182 or info.flag_bits & 1):
                raise ValueError("Unexpected archive size, duplicate path or encrypted entry.")
            target.parent.mkdir(exist_ok=True)
            with z.open(info) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out, length=256*1024)
            seen.add(target)
    if len(seen) != 182:
        raise ValueError("Expected 182 MP4 files before deduplication.")


@contextmanager
def recordings(source):
    if source.is_dir():
        if not (source/"normal").is_dir():
            roots = [p.parent for p in source.glob("*/normal") if (p.parent/"shoplifting").is_dir()]
            if len(roots) != 1:
                raise ValueError("Choose the folder containing normal and shoplifting.")
            source = roots[0]
        yield lab.mnnit(source), False
    elif source.is_file() and source.suffix.lower() == ".zip":
        actual = lab.digest(source)
        print("ZIP SHA-256",actual,flush=True)
        same = actual == MIRROR
        if not same:
            print("Different container from the recorded Kaggle mirror. Verify provenance before comparing.")
        with tempfile.TemporaryDirectory(prefix="aislewatch-eval-") as tmp:
            unpack(source, Path(tmp))
            yield lab.mnnit(Path(tmp)), same
    else:
        raise ValueError("Choose a folder of original recordings or the dataset ZIP.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", nargs="?", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--pose", action="store_true", help="Use optional MediaPipe instead of the shelf-only learner.")
    a = p.parse_args()
    if not a.source:
        a.source = Path(input("Path to the benchmark ZIP or extracted folder: ").strip().strip('"'))
    out = a.out or Path.cwd().parent/("ML-run-"+datetime.now().strftime("%Y%m%d-%H%M%S"))
    try:
        with recordings(a.source) as (data, verified):
            print("179 distinct recordings. Training 70, validation 20, test 89.",flush=True)
            credit = lab.CREDIT if verified else lab.CREDIT.replace(" via kipshidze V2"," (user-supplied files, mirror not verified)")
            if a.pose:
                engine = behavior.Models()
                try:
                    lab.run(data, engine, out, credit)
                finally:
                    engine.close()
            else:
                lab.run(data,None,out,credit.replace("wrist windows","shelf-motion features"),shelf_ml)
            print("Review the results in",out.resolve())
            print("No model was activated. Check the test results and camera conditions before using one.")
    except (BadZipFile, ValueError, OSError, vision.VisionError, ImportError) as ex:
        p.error(str(ex))


if __name__ == "__main__":
    main()

"""Fixed staged workload. No caller-provided input or output paths."""
from hashlib import sha256
from pathlib import Path
import re
import stat

HERE = Path(__file__).absolute().parent
APP = HERE.parent
SAMPLE = "samples/shelf-test.mp4"
PINS = {
    SAMPLE: "edd9cb384469821fb37d2746e98d2c37249b46d1f07cbc314b6154eb7de2fb45",
    "edge/interaction-ml.json": "276efb59dc5c077e9f1b069b9fc31375ae34bc9561d74b772a30ed2b21ade5f2",
    "edge/lab-policy.json": "390314f521a87e9d3b0ac6ac7c7b65349fec2d9d6555f6508f02af6e7a51e124",
    "edge/interaction_ml.py": "fcf89b14a4ba3098a12057360df851e3b127715cbf3a9a0bedadbd84acb38f01",
    "edge/vision.py": "d4ebc2dfd7a5b17d33f44184467255e45816175d46104cecb37126f38c65ff68",
}
RULE = "winbench34-v1"
MAX_OUTPUT = 65536
PROBE_BYTES = 65536
SOURCE_FPS, FRAMES, HZ = 15, 120, 5
PER_CLIP = FRAMES * HZ // SOURCE_FPS


def require(test):
    if not test:
        raise ValueError("invalid_benchmark")


def path_length(path):
    units = len(str(path).encode("utf-16-le")) // 2
    require(units < 248)
    return units


def report_path(name):
    require(type(name) is str and re.fullmatch("[a-z0-9][a-z0-9_-]{0,19}", name))
    path = HERE / ("r-" + name + ".json")
    path_length(path)
    require(not path.exists() and not path.is_symlink())
    return path


def verify():
    require(HERE.resolve(strict=True) == HERE and not str(HERE).startswith(("\\\\", "//")))
    sizes = {}
    for name, pin in PINS.items():
        path = APP / name
        path_length(path)
        info = path.lstat()
        require(path.resolve(strict=True) == path and stat.S_ISREG(info.st_mode)
                and not getattr(info, "st_file_attributes", 0) & 1024
                and 0 < info.st_size < 1024**2)
        require(sha256(path.read_bytes()).hexdigest() == pin)
        sizes[name] = info.st_size
    return sizes


def validate(streams, repeats, mode):
    require(type(streams) is int and 1 <= streams <= 8)
    require(type(repeats) is int and 1 <= repeats <= 4)
    require(mode in ("paced", "saturation"))
    return 40 + 12 * repeats

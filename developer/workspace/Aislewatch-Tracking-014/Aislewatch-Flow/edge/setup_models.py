"""Install the pinned optional local models, or check them without networking."""
import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
import tempfile

import httpx

from .behavior import folder


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    size: int
    digest: str


MODELS = (
    Model("pose.task",
          "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
          "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
          5777746, "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"),
    Model("objects.tflite",
          "https://storage.googleapis.com/mediapipe-models/object_detector/"
          "efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
          4602795, "0720bf247bd76e6594ea28fa9c6f7c5242be774818997dbbeffc4da460c723bb"),
)


class InstallError(RuntimeError):
    """Provide a safe diagnosis without printing request or environment data."""


def _target(root):
    destination = Path(root) if root is not None else folder()
    if not destination.is_absolute() or destination.is_symlink():
        raise InstallError("Use an absolute private model directory without a symbolic link.")
    destination = destination.resolve()
    if destination.is_relative_to(Path(__file__).resolve().parents[1]):
        raise InstallError("Keep models outside the extracted application.")
    return destination


def _check(path, model):
    if (path.is_symlink() or not path.is_file() or path.stat().st_size != model.size):
        raise InstallError(f"{model.name} is missing, linked or has an unexpected size.")
    with path.open("rb") as src:
        actual = hashlib.file_digest(src, "sha256").hexdigest()
    if actual != model.digest:
        raise InstallError(f"{model.name} failed its SHA-256 check. Preserve the file and investigate.")


def verify(root=None):
    """Revalidate both existing assets without network access or file writes."""
    base = _target(root)
    for model in MODELS:
        _check(base / model.name, model)


def _download(client, model, path):
    response_bytes = 0
    try:
        with client.stream("GET", model.url, headers={"Accept-Encoding":"identity"}) as response:
            if response.status_code != 200 or response.headers.get("content-encoding","identity") != "identity":
                raise InstallError(f"Unexpected provider response for {model.name}.")
            with path.open("xb") as file:
                for block in response.iter_bytes(64*1024):
                    response_bytes += len(block)
                    if response_bytes > model.size:
                        raise InstallError(f"{model.name} exceeds its expected size.")
                    file.write(block)
                file.flush()
                os.fsync(file.fileno())
    except httpx.HTTPError:
        raise InstallError("Model download failed. Check direct HTTPS access to storage.googleapis.com.") from None
    _check(path, model)


def install(root=None, *, transport=None):
    """Stage all missing files and verify the pair before publishing new names."""
    base = _target(root)
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    missing = []
    for model in MODELS:
        path = base / model.name
        if path.exists() or path.is_symlink():
            _check(path, model)
        else:
            missing.append(model)
    if not missing:
        return 0
    with tempfile.TemporaryDirectory(prefix=".checking-",dir=base) as work:
        stage = Path(work)
        with httpx.Client(transport=transport, trust_env=False, follow_redirects=False,
                          timeout=httpx.Timeout(45, connect=10)) as client:
            for model in missing:
                _download(client,model,stage/model.name)
        for model in missing:
            # On Windows rename refuses an existing destination, even on
            # volumes where hard links are unavailable. POSIX rename replaces
            # files, so use exclusive, same-volume hard links there.
            publish = os.rename if os.name == "nt" else os.link
            publish(stage/model.name, base/model.name)
    verify(base)
    return len(missing)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check both local files without network access")
    parser.add_argument("--check-runtime", action="store_true", help="Also load the two models and ArUco reader locally")
    args = parser.parse_args(argv)
    try:
        if args.verify_only:
            verify()
        else:
            count = install()
            print(f"Installed {count} missing model file(s).")
        print("Both model sizes and SHA-256 digests matched.")
    except InstallError as exc:
        print(str(exc),file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError):
        print("Could not access model storage. Check permissions, disk space and hard-link support.",file=sys.stderr)
        return 1
    if args.check_runtime:
        try:
            from .behavior import Models
            from .markers import available
            if not available():
                raise ImportError("ArUco unavailable")
            models = Models()
            models.close()
        except Exception:
            print("Local model runtime check failed. See docs/MODELS.md before using optional modes.",file=sys.stderr)
            return 1
        print("Pose, object detection and product marker libraries loaded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

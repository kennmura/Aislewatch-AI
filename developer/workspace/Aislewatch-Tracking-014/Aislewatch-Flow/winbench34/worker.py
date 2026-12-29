"""Child entry point. Always launch with python -B -m winbench34."""
import json
import sys

from .config import MAX_OUTPUT, require, verify


def main():
    try:
        verify()
        from .engine import run
        streams, repeats, mode, probe = sys.argv[1:]
        require(probe in ("0", "1"))
        report = run(int(streams), int(repeats), mode, probe == "1")
        encoded = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
        require(len(encoded) < MAX_OUTPUT//2)
        print(encoded)
    except Exception:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

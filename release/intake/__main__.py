"""Run with python -B -m release.intake --declare|--screen <absolute-directory>."""
from contextlib import contextmanager
import json
import os
import sys
from .gate import Blocked, screen


@contextmanager
def quiet_decoder():
    # Native codec diagnostics can include local paths. This is a standalone CLI.
    saved = os.dup(2)
    try:
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 2)
            yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)


def main(args):
    report = {"status": "QUARANTINE", "fit_authorized": False, "release": "NO-GO"}
    try:
        if len(args) != 2 or args[0] not in ("--declare", "--screen"):
            raise Blocked("expected_mode_and_private_directory")
        with quiet_decoder():
            report = screen(args[1], signed=args[0] == "--screen")
    except Blocked as error:
        report["reason"] = str(error)
    except Exception:
        report["reason"] = "unreadable_input_or_missing_dependency"
    print(json.dumps(report, sort_keys=True))
    return 2 if report["status"] == "QUARANTINE" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Private development screen. No training, enrollment, release, or persistent outputs."""
import json
import sys

from release.intake.__main__ import quiet_decoder
from release.intake.gate import Blocked
from .guard import RULE, screen


def main(args):
    report = {"status": "QUARANTINE", "fit_authorized": False, "release": "NO-GO",
              "supplement": RULE}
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

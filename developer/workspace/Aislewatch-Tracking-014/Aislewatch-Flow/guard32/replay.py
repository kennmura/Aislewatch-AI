"""Local test runner. Redirect only the disposable fixture roots."""
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

from storebox29 import probe


def main():
    here = Path(__file__).resolve().parent
    cases = ("guard32.test_check", "retain29.test_check", "budget29.test_budget",
             "budget29.test_stream")
    print("Python", sys.version.split()[0], "SQLite", sqlite3.sqlite_version, flush=True)
    with patch.object(probe, "HERE", here), patch.object(tempfile, "tempdir", str(here)):
        suite = unittest.defaultTestLoader.loadTestsFromNames(cases)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun != 29:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

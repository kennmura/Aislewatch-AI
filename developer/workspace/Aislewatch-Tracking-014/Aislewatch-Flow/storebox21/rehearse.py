"""Offline Chrome preflight rehearsal on fresh generated timing samples."""
import json
import os
from pathlib import Path
import subprocess

from .timing import examples


def main():
    data=examples()
    for row in data["examples"]:
        print(row["label"],row["timing"],flush=True)
    script=Path(__file__).with_name("browser.cjs")
    env={k:v for k,v in os.environ.items() if k.upper() in (
        "SYSTEMROOT","SYSTEMDRIVE","PATH","TEMP","TMP","NODE_PATH","TEST_CHROMIUM",
        "USERPROFILE","APPDATA","LOCALAPPDATA","WINDIR","COMSPEC","PATHEXT","PROGRAMFILES")}
    if not env.get("TEST_CHROMIUM"):
        raise RuntimeError("Existing local Chrome required")
    subprocess.run(["node",str(script)],input=json.dumps(data,allow_nan=False),text=True,
                   env=env,timeout=60,check=True)
    print("NO-GO. Generated timing demonstration only. No connection or camera qualification.")


if __name__=="__main__":
    main()

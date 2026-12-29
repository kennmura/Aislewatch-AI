"""Exercise the original app with one held-open, generated clip. No HTTP listener."""
from contextlib import contextmanager
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from storeguard19.before import add, locked
from . import _scratch_home

URL = "http://127.0.0.1:8765"


def client(api, errors=True):
    return TestClient(api, base_url=URL, raise_server_exceptions=errors,
                      headers={"X-Aislewatch":"1", "Origin":URL})


@contextmanager
def scratch():
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        clean = {k:v for k,v in os.environ.items() if not k.startswith("AISLEWATCH_")}
        clean["AISLEWATCH_HOME"] = str(root/"never_started")
        with patch.dict(os.environ, clean, clear=True):
            token = _scratch_home.set(root/"fixture")
            try:
                yield root/"fixture"
            finally:
                _scratch_home.reset(token)


def credentials(user):
    return dict(username=user, name="Test", password=secrets.token_urlsafe(24))


def hold(path):
    return path.open("rb") if os.name == "nt" else locked(path)


def original():
    with scratch() as home:
        from edge.app import create_app
        api = create_app(home)
        with client(api, errors=False) as c:
            assert not api.state.workers.phone.configured
            assert c.post("/api/setup", json=dict(credentials("owner"), store="Fixture")).status_code == 200
            setup_token = c.cookies["aislewatch_sid"]
            file = add(api.state.storage, 41, False)
            target = "/api/events/"+file.stem
        # Keep an actual reader open on Windows across deletion and restart.
        with hold(file):
            with client(create_app(home), errors=False) as c:
                # Use the same disposable account through its original setup cookie.
                c.cookies.set("aislewatch_sid", setup_token)
                code = c.delete(target).status_code
                visible = c.get(target+"/clip").status_code
                exists = file.exists()
            try:
                with client(create_app(home)):
                    stopped = False
            except PermissionError:
                stopped = True
        with client(create_app(home)):
            restarted = not file.exists()
        return dict(delete_response=code, clip_response=visible, leftover=exists,
                    restart_blocked=stopped, recovered_on_later_restart=restarted)


if __name__ == "__main__":
    print("Unmodified local app, generated input only", original())
    print("NO-GO")

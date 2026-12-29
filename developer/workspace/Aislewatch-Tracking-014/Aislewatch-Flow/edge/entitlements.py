"""Standalone mode is explicit by absence of both managed settings.

Managed mode verifies the server certificate through httpx. Only a device
bearer credential is transmitted. Never send camera information or video.
"""
import hashlib
import os
import threading
import time
from urllib.parse import urlsplit

import httpx

_lock = threading.Lock()
_cache = {}


def _denied(status):
    return dict(managed=True, allowed=False, camera_limit=0, status=status,
                plan="none", expires_at=None)


def _fetch(url, token):
    parts = urlsplit(url)
    local = parts.hostname in {"localhost", "127.0.0.1", "::1"}
    if (not parts.hostname or parts.username is not None or parts.query or parts.fragment
            or not (parts.scheme == "https" or (local and parts.scheme == "http"))):
        return _denied("misconfigured")
    with httpx.Client(timeout=4, follow_redirects=False, trust_env=False) as client:
        res = client.get(url.rstrip("/") + "/v1/entitlement",
                         headers={"Authorization": "Bearer " + token})
    if res.status_code in (401, 403):
        return _denied("revoked")
    res.raise_for_status()
    body = res.json()
    status = body["status"]
    if body["allowed"] is not True:
        return _denied(status if status in {
            "pending", "revoked", "expired", "canceled", "review", "paused",
            "past_due", "unpaid", "incomplete", "stale", "inactive", "unavailable"
        } else "inactive")
    limit, plan, until = body["camera_limit"], body["plan"], body["expires_at"]
    if (type(limit) is not int or {"starter": 3, "growth": 8, "pro": 16}.get(plan) != limit
            or status not in ("active", "trialing", "grace") or type(until) is not int
            or until <= int(time.time())):
        return _denied("invalid_lease")
    return dict(managed=True, allowed=True, camera_limit=limit, plan=plan,
                status=status, expires_at=until)


def entitlement(force=False):
    url, token = os.getenv("AISLEWATCH_CONTROL_URL"), os.getenv("AISLEWATCH_DEVICE_TOKEN")
    if url is None and token is None:
        return dict(managed=False, allowed=True, camera_limit=16, plan="standalone",
                    status="standalone", expires_at=None)
    if not url or not token:
        return _denied("misconfigured")
    key = hashlib.sha256((url + "\0" + token).encode()).digest()
    with _lock:
        now, mono = int(time.time()), time.monotonic()
        prev = _cache.get("lease") if _cache.get("key") == key else None
        if prev and prev["allowed"] and (prev["expires_at"] <= now or mono >= _cache["end"]):
            prev = None
        if prev and not force and mono < _cache["next"]:
            return prev.copy()
        try:
            rights = _fetch(url, token)
        except Exception:
            # A failed refresh must never extend a previous lease.
            if (prev and prev["allowed"] and prev["expires_at"] > time.time()
                    and _cache["end"] > time.monotonic()):
                _cache["next"] = mono + 30
                return prev.copy()
            rights = _denied("unavailable")
        _cache.update(key=key, lease=rights, next=mono + 60,
                      end=mono + min(86400, max(0, (rights["expires_at"] or now) - now)))
        return rights.copy()

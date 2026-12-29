"""Single-channel continuity guard. No transport, storage, model or notification calls.

All times are integer milliseconds. A trusted adapter must map capture time to
the receiving host's monotonic clock. Decoded packet arrival is insufficient.
"""
from collections import Counter
from dataclasses import dataclass
from threading import RLock


class SessionLost(RuntimeError):
    """Caller must destroy detector, pending observations and old reader."""


@dataclass(frozen=True)
class Tick:
    sequence: int
    pts_ms: int
    capture_ms: int


@dataclass(frozen=True)
class Receipt:
    generation: int
    sequence: int
    capture_ms: int


def integer(n):
    return type(n) is int and 0<=n<=2**63-1


class Timeline:
    """Only housekeeping is thread-safe. Each decoder has one serial producer."""
    PERIOD = 200       # Preview worker samples at five frames per second
    MAX_AGE = 1000     # Engineering freshness budget, not a release threshold
    RECOVERY = 3
    MAX_PREVIEW = 1024*1024

    def __init__(self):
        self._lock = RLock()
        self._counts = Counter()
        self._generation = 0
        self._now = None
        self._current = None
        self._active = False
        self._image = None
        self._state = "idle"

    def _lost(self, reason):
        self._counts["lost_"+reason] += 1
        self._state = "offline"
        self._active = False
        self._image = self._current = self._last = self._origin = None
        raise SessionLost(reason) from None

    def _time(self, now):
        if not integer(now) or (self._now is not None and now < self._now):
            self._lost("host_clock")
        self._now = now

    def begin(self, now):
        """Revokes the old reader. Must be paired with a new detector instance."""
        with self._lock:
            self._time(now)
            self._generation += 1
            self._active = True
            self._image = self._current = self._last = self._origin = None
            self._streak = 0
            self._start = now
            self._state = "warming"
            self._counts["sessions"] += 1
            return self._generation

    def _check(self, generation):
        if not integer(generation) or generation!=self._generation or not self._active:
            self._counts["revoked"] += 1
            raise SessionLost("revoked")

    def end(self, generation):
        with self._lock:
            if integer(generation) and generation==self._generation and self._active:
                self._active = False
                self._image = self._current = self._last = self._origin = None
                self._state = "offline"

    def ingest(self,generation,tick,now):
        with self._lock:
            self._check(generation)
            self._counts["received"] += 1
            self._time(now)
            if not isinstance(tick,Tick) or not all(integer(n) for n in (
                    tick.sequence,tick.pts_ms,tick.capture_ms)):
                self._lost("metadata")
            if tick.capture_ms<self._start or tick.capture_ms>now:
                self._lost("clock_origin")
            if now-tick.capture_ms>self.MAX_AGE:
                self._lost("backlog")
            prev = self._last
            anchor = prev.capture_ms if prev is not None else self._start
            if now-anchor>self.MAX_AGE:
                self._lost("silence")
            if prev is not None:
                if tick.sequence != prev.sequence+1:
                    self._lost("sequence")
                for field,reason in (("pts_ms","presentation"),("capture_ms","capture_gap")):
                    diff = getattr(tick,field)-getattr(prev,field)
                    if not self.PERIOD//2 <= diff <= self.PERIOD*3//2:
                        self._lost(reason)
                drift = (tick.pts_ms-self._origin.pts_ms)-(tick.capture_ms-self._origin.capture_ms)
                if abs(drift)>self.PERIOD:
                    self._lost("drift")
            else:
                self._origin = tick
            self._last = tick
            self._streak += 1
            if self._streak<self.RECOVERY:
                self._counts["warmup"] += 1
                return None
            self._state = "ready"
            self._counts["admitted"] += 1
            self._current = Receipt(generation,tick.sequence,tick.capture_ms)
            return self._current

    def _validate(self,receipt,now):
        if receipt is None or receipt is not self._current:
            self._counts["revoked"] += 1
            raise SessionLost("revoked")
        self._check(receipt.generation)
        self._time(now)
        if now-receipt.capture_ms>self.MAX_AGE:
            self._lost("completion_lag")

    def apply(self,receipt,now,commit):
        """Check at the final local handoff. commit must be bounded and synchronous."""
        with self._lock:
            self._validate(receipt,now)
            try:
                result = commit()
            except Exception:
                self._lost("local_sink")
            self._counts["committed"] += 1
            return result

    def cache(self,receipt,now,jpeg):
        with self._lock:
            self._validate(receipt,now)
            if not isinstance(jpeg,bytes) or len(jpeg)>self.MAX_PREVIEW or not jpeg.startswith(b"\xff\xd8"):
                self._lost("preview")
            self._image = (receipt.capture_ms,jpeg)

    def preview(self,now):
        """An operator read may expire an image even as fresh frames arrive."""
        with self._lock:
            if not self._active:
                return None
            try:
                self._time(now)
                anchor = self._last.capture_ms if self._last is not None else self._start
                if now-anchor>self.MAX_AGE:
                    self._lost("silence")
            except SessionLost:
                return None
            if self._image is not None and now-self._image[0]>self.MAX_AGE:
                self._counts["expired_preview"] += 1
                self._image = None
            return self._image[1] if self._image else None

    def stats(self):
        with self._lock:
            return dict(state=self._state,counts=dict(self._counts))

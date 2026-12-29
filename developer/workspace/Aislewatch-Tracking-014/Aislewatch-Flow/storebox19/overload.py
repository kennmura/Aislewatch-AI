"""Prototype recovery for a healthy producer and overloaded local consumer.

Each call consumes one queued timestamp with its associated pixels. No pixels
are held here. Caller must recreate the detector whenever the generation changes.
A transport failure or bad timestamp is fatal. Never splice the old context.
"""
from .timeline import Timeline,Tick,SessionLost,integer


class LocalDrain:
    DRAIN_MS = 30000
    MAX_DISCARDS = 300

    def __init__(self,start):
        self.gate = Timeline()
        self.generation = self.gate.begin(start)
        self.state = "sampling"
        self._last = start

    def close(self):
        self.gate.end(self.generation)
        self.state = "closed"

    def _stop(self,reason):
        self.close()
        raise SessionLost(reason)

    def step(self,tick,now):
        if self.state=="closed":
            raise SessionLost("closed")
        if not integer(now) or now<self._last:
            self._stop("host_clock")
        if not isinstance(tick,Tick) or not all(integer(n) for n in
                (tick.sequence,tick.capture_ms,tick.pts_ms)):
            self._stop("metadata")
        if tick.capture_ms>now:
            self._stop("clock_origin")
        if self.state=="draining":
            if now-self._fence > self.DRAIN_MS or self._discarded>=self.MAX_DISCARDS:
                self._stop("drain_timeout")
            if now-self._last > self.gate.MAX_AGE:
                self._stop("silence")
            self._last=now
            self._discarded+=1
            if tick.capture_ms<=self._fence or now-tick.capture_ms>self.gate.PERIOD:
                return "dropped",None
            # Do not forward the packet that ended the drain. Wait for the next
            # capture after this reset. No image or pending observation survives.
            self.generation=self.gate.begin(now)
            self.state="sampling"
            return "reset",None
        self._last=now
        try:
            r=self.gate.ingest(self.generation,tick,now)
        except SessionLost as exc:
            if str(exc)!="backlog":
                self.close()
                raise
            self.state="draining"
            self._discarded=0
            self._fence=now
            return "overload",None
        return ("ready" if r is not None else "warming"),r


def trial():
    channels = [LocalDrain(0),LocalDrain(0)]
    reports = [dict(slots=300,ready=0,dropped=0,reset=0,overload=0,warming=0,
                    first_recovery=None) for _ in channels]
    for n in range(300):
        now=n*200
        for i,(channel,stats) in enumerate(zip(channels,reports)):
            delay=1400 if i==0 and 60<=n<175 else 0
            status,r=channel.step(Tick(n,now-delay,now-delay),now)
            stats[status]+=1
            if r is not None:
                if delay or r.capture_ms!=now:
                    raise ValueError("Stale handoff")
                channel.gate.apply(r,now,lambda:None)
                if stats["overload"] and stats["first_recovery"] is None:
                    stats["first_recovery"]=n
            elif channel.gate.preview(now) is not None:
                raise ValueError("Preview survived reset")
    for channel,stats in zip(channels,reports):
        channel.close()
        if stats["slots"]!=sum(stats[k] for k in ("ready","dropped","reset","overload","warming")):
            raise ValueError("Lost scheduled samples")
        stats["guard"] = channel.gate.stats()
    return reports

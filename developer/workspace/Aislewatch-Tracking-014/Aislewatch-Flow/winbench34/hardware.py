"""Read-only, process-local sampling. No host names, serials or device identifiers."""
import ctypes as c
import math
import os
import platform
import re
import time
import psutil


class Value(c.Structure):
    _fields_ = [("status", c.c_uint32), ("number", c.c_double)]


class Item(c.Structure):
    _fields_ = [("name", c.c_wchar_p), ("value", Value)]


def busiest(entries, pid):
    # Sum process shares only within a single hardware engine.
    totals, own = {}, {}
    for name, value in entries:
        m = re.fullmatch(r"pid_(\d+)_(luid_\w+_phys_\d+_eng_\d+)_engtype_.+", name, re.I)
        if not m or not math.isfinite(value) or value < 0:
            continue
        key = m[2].lower()
        totals[key] = min(100.0, totals.get(key, 0) + value)
        if int(m[1]) == pid:
            own[key] = min(100.0, own.get(key, 0) + value)
    return max(totals.values(), default=None), max(own.values(), default=None)


class GPU:
    """English Windows PDH names work independently of the local display language."""
    def __init__(self):
        self.query = c.c_void_p()
        self.counter = c.c_void_p()
        if os.name != "nt":
            return
        try:
            self.dll = c.WinDLL("pdh.dll", winmode=0x800)  # System32
            for name in ("PdhOpenQueryW", "PdhAddEnglishCounterW", "PdhAddCounterW", "PdhCollectQueryData",
                         "PdhGetFormattedCounterArrayW", "PdhCloseQuery"):
                getattr(self.dll, name).restype = c.c_uint32
            if self.dll.PdhOpenQueryW(None, 0, c.byref(self.query)):
                return
            args = self.query, r"\GPU Engine(*)\Utilization Percentage", 0, c.byref(self.counter)
            if self.dll.PdhAddEnglishCounterW(*args) and self.dll.PdhAddCounterW(*args):
                self.close()
            elif self.query.value:
                self.dll.PdhCollectQueryData(self.query)
        except (AttributeError, OSError, ValueError):
            self.close()

    def close(self):
        if self.query.value:
            self.dll.PdhCloseQuery(self.query)
            self.query = c.c_void_p()

    def read(self):
        missing = (None, None)
        if not self.query.value:
            return missing
        try:
            if self.dll.PdhCollectQueryData(self.query):
                return missing
            size, count = c.c_uint32(), c.c_uint32()
            fn = self.dll.PdhGetFormattedCounterArrayW
            args = self.counter, 0x200, c.byref(size), c.byref(count)
            if fn(*args, None) != 0x800007D2 or not 0 < size.value <= 4*1024**2:
                return missing
            buf = c.create_string_buffer(size.value)
            if fn(*args, buf) or c.sizeof(Item)*count.value > len(buf):
                return missing
            items = (Item * count.value).from_buffer(buf)
            return busiest(((i.name or "", i.value.number) for i in items
                            if i.value.status in (0, 1)), os.getpid())
        except (OSError, ValueError, OverflowError):
            return missing


def average(values):
    return round(sum(values)/len(values), 3) if values else None


def peak(values):
    return round(max(values), 3) if values else None


def cpu_seconds(p):
    t = p.cpu_times()
    return t.user + t.system


class Monitor:
    """Call start, sample and finish in the same thread for consistent CPU intervals."""
    def __init__(self, folder):
        self.folder = folder
        self.proc = psutil.Process()
        self.cpus = psutil.cpu_count() or 1
        self.gpu = GPU()
        self.samples = []
        self.start_io = self.proc.io_counters()
        self.start_cpu = cpu_seconds(self.proc)
        self.start_free = psutil.disk_usage(str(folder)).free
        self.t0 = time.perf_counter()
        psutil.cpu_percent(None)

    def sample(self):
        gpu, mine = self.gpu.read()
        mem = psutil.virtual_memory()
        self.samples.append((psutil.cpu_percent(None), self.proc.memory_info().rss,
                             mem.available, mem.percent, psutil.disk_usage(str(self.folder)).free,
                             gpu, mine))

    def finish(self):
        self.sample()
        io = self.proc.io_counters()
        elapsed = time.perf_counter() - self.t0
        cpu = cpu_seconds(self.proc) - self.start_cpu
        system, rss, available, usage, free, gpu, mine = zip(*self.samples)
        readings = [x for x in gpu if x is not None]
        own = [x for x in mine if x is not None]
        return dict(os=platform.system(), os_version=platform.version(),
                    architecture=platform.machine() or None, python=platform.python_version(),
                    psutil=psutil.__version__,
                    logical_cpus=self.cpus, physical_cores=psutil.cpu_count(logical=False),
                    samples=len(system), monitoring_s=round(elapsed, 5),
                    cpu=dict(system_mean_sample_pct=average(system), system_peak_pct=peak(system),
                             process_cpu_s=round(cpu, 5),
                             process_host_pct=round(100 * cpu/(elapsed*self.cpus), 3)),
                    memory=dict(system_total_bytes=psutil.virtual_memory().total,
                                system_min_available_bytes=min(available),
                                system_peak_used_pct=max(usage),
                                process_peak_sample_rss_bytes=max(rss)),
                    gpu=dict(provider="Windows PDH GPU Engine", valid_samples=len(readings),
                             status="measured" if readings else "unavailable",
                             system_peak_engine_pct=peak(readings),
                             system_mean_busiest_engine_pct=average(readings),
                             process_peak_engine_pct=peak(own)),
                    storage=dict(volume_free_before_bytes=self.start_free,
                                 volume_min_sample_free_bytes=min(free),
                                 volume_free_after_bytes=free[-1],
                                 process_read_bytes=io.read_bytes-self.start_io.read_bytes,
                                 process_write_bytes=io.write_bytes-self.start_io.write_bytes))

"""GPU energy / power / clock / temperature monitoring through NVML.

Energy uses the NVML total-energy counter (mJ) when available; otherwise it falls back to
integrating sampled power. A background thread samples power, SM clock, temperature and
utilization so per-epoch averages (and throttling) can be reported.
"""

from __future__ import annotations

import threading
import time

try:
    import pynvml
except ImportError:  # pragma: no cover
    pynvml = None


# NVML clocks-event-reason bits
THROTTLE_BITS = {
    "sw_power_cap": 0x4,
    "hw_slowdown": 0x8,
    "sw_thermal": 0x20,
    "hw_thermal": 0x40,
    "hw_power_brake": 0x80,
}


class GPUMonitor:
    def __init__(self, interval_s: float = 0.1, index: int = 0):
        self.ok = False
        self.samples: list[tuple] = []  # (t, power_W, sm_MHz, temp_C, util_pct, reasons_bitmask)
        self.interval = interval_s
        self._stop = threading.Event()
        self._thread = None
        self.has_energy_counter = False
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
            self.ok = True
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.has_energy_counter = True
        except Exception:
            pass

    def start(self):
        if not self.ok:
            return self
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()

    def _run(self):
        h = self.h
        while not self._stop.is_set():
            try:
                self.samples.append((
                    time.perf_counter(),
                    pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0,
                    pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
                    pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
                    pynvml.nvmlDeviceGetUtilizationRates(h).gpu,
                    self._reasons(),
                ))
            except Exception:
                pass
            time.sleep(self.interval)

    def _reasons(self) -> int:
        try:
            return int(pynvml.nvmlDeviceGetCurrentClocksEventReasons(self.h))
        except Exception:
            try:
                return int(pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(self.h))
            except Exception:
                return 0

    def energy_j(self) -> float | None:
        if self.has_energy_counter:
            return pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000.0
        return None

    def window(self, t0: float, t1: float) -> dict:
        """Averages over samples in [t0, t1]; energy by power integration as a fallback."""
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if not s:
            return {}
        n = len(s)
        out = {
            "power_w_mean": sum(x[1] for x in s) / n,
            "sm_clock_mhz_mean": sum(x[2] for x in s) / n,
            "temp_c_max": max(x[3] for x in s),
            "gpu_util_mean": sum(x[4] for x in s) / n,
            "temp_c_mean": sum(x[3] for x in s) / n,
            "power_w_max": max(x[1] for x in s),
        }
        for label, bit in THROTTLE_BITS.items():
            out[f"frac_{label}"] = sum(1 for x in s if x[5] & bit) / n
        e = 0.0
        for a, b in zip(s, s[1:]):
            e += 0.5 * (a[1] + b[1]) * (b[0] - a[0])
        out["energy_j_integrated"] = e
        return out

    def device_info(self) -> dict:
        if not self.ok:
            return {}
        info = {"gpu_name": pynvml.nvmlDeviceGetName(self.h)}
        try:
            info["driver"] = pynvml.nvmlSystemGetDriverVersion()
        except Exception:
            pass
        return info

"""Lightweight NVML GPU telemetry collector with graceful CPU-only fallback."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GpuSnapshot:
    available: bool
    name: str
    vram_used_bytes: int
    vram_total_bytes: int
    sm_util_pct: float
    power_watts: float
    temp_c: float


class GpuTelemetryCollector:
    """Reads GPU VRAM, SM utilization, power, and temperature via pynvml when present."""

    def __init__(self, enabled: bool = True, device_index: int = 0) -> None:
        self._enabled = enabled
        self._device_index = device_index
        self._handle: object | None = None
        self._pynvml: object | None = None

        if not enabled:
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self._pynvml = pynvml
        except Exception:
            # CPU-only environments (local dev/CI) gracefully return unavailable snapshots.
            self._handle = None
            self._pynvml = None

    @property
    def available(self) -> bool:
        return self._handle is not None and self._pynvml is not None

    def snapshot(self) -> GpuSnapshot:
        if not self.available or self._handle is None or self._pynvml is None:
            return GpuSnapshot(
                available=False,
                name="cpu-none",
                vram_used_bytes=0,
                vram_total_bytes=0,
                sm_util_pct=0.0,
                power_watts=0.0,
                temp_c=0.0,
            )

        nvml = self._pynvml
        handle = self._handle
        mem = nvml.nvmlDeviceGetMemoryInfo(handle)  # type: ignore[attr-defined]
        util = nvml.nvmlDeviceGetUtilizationRates(handle)  # type: ignore[attr-defined]
        power_mw = nvml.nvmlDeviceGetPowerUsage(handle)  # type: ignore[attr-defined]
        temp_c = nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU)  # type: ignore[attr-defined]
        raw_name = nvml.nvmlDeviceGetName(handle)  # type: ignore[attr-defined]
        name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)

        return GpuSnapshot(
            available=True,
            name=name,
            vram_used_bytes=int(mem.used),
            vram_total_bytes=int(mem.total),
            sm_util_pct=float(util.gpu),
            power_watts=round(float(power_mw) / 1000.0, 2),
            temp_c=float(temp_c),
        )

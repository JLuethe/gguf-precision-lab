"""Read-only host detection. Never initialize an accelerator or benchmark a device."""

import os
import platform
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

GIB = 1 << 30
CPU = ("cpu", "x86_64", "arm64", "snapdragon")
SHARED = ("metal", "adreno-opencl")
DISCRETE = ("cuda", "vulkan")
PROFILES = ("auto",) + CPU + SHARED + DISCRETE


@dataclass(frozen=True)
class Hardware:
    profile: str
    pool: str
    available: int
    source: str


def _read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def host_cpu():
    machine = platform.machine().lower()
    if machine in {"aarch64", "arm64"}:
        if "snapdragon" in _read(Path("/sys/devices/soc0/family")).lower():
            return "snapdragon"
        return "arm64"
    return "x86_64" if machine in {"x86_64", "amd64"} else "cpu"


def linux_available(proc=Path("/proc"), cgroups=Path("/sys/fs/cgroup")):
    """Use MemAvailable and any tighter visible cgroup v2 limits, excluding swap."""
    match = re.search(r"^MemAvailable:\s+(\d+)\s+kB", _read(proc / "meminfo"), re.M)
    if not match:
        return None
    available, source = int(match[1]) * 1024, "Linux MemAvailable"
    entry = re.search(r"^0::/(.*)$", _read(proc / "self/cgroup"), re.M)
    if entry:
        relative = Path(entry[1])
        # A cgroup namespace may expose only the current group as the mount root.
        if relative.is_absolute() or ".." in relative.parts:
            relative = Path(".")
        for subdir in (relative, *relative.parents):
            group = cgroups / subdir
            limit, used = _read(group / "memory.max"), _read(group / "memory.current")
            if limit.isdecimal() and used.isdecimal():
                left = max(0, int(limit) - int(used))
                if left < available:
                    available, source = left, "cgroup v2 remaining memory"
    return available, source


def available_memory():
    system = platform.system()
    if system == "Linux":
        found = linux_available()
        if found is not None:
            return found
    if system == "Windows":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint32),
                ("load", ctypes.c_uint32),
                ("total", ctypes.c_uint64),
                ("available", ctypes.c_uint64),
                ("unused", ctypes.c_uint64 * 5),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available, "Windows available physical memory"
    if system == "Darwin":
        try:
            stats = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=3)
            page = re.search(r"page size of (\d+) bytes", stats)
            free = re.search(r"Pages free:\s+(\d+)", stats)
            if page and free:
                return int(page[1]) * int(free[1]), "macOS free pages only (conservative)"
        except (subprocess.SubprocessError, OSError):
            pass
    try:
        pages, page_size = os.sysconf("SC_AVPHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        if pages >= 0 and page_size > 0:
            return pages * page_size, "OS available physical pages"
    except (AttributeError, ValueError, OSError):
        pass
    raise ValueError("Could not detect available memory. Specify --memory-gib.")


def resolve(hardware="auto", memory=None, vram=None):
    if hardware not in PROFILES:
        raise ValueError("Unknown hardware profile")
    profile = host_cpu() if hardware == "auto" else hardware
    if memory is not None and vram is not None:
        raise ValueError("Choose one pool. RAM and VRAM cannot be added.")
    if profile in DISCRETE:
        if vram is None:
            raise ValueError(f"{profile} requires --vram-gib for one GPU's available VRAM")
        return Hardware(profile, "VRAM", vram, "manual")
    if vram is not None:
        raise ValueError("--vram-gib requires --hardware cuda or vulkan")
    if memory is None:
        memory, source = available_memory()
    else:
        source = "manual"
    return Hardware(profile, "shared memory" if profile in SHARED else "RAM", memory, source)

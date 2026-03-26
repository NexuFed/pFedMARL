import os
import platform
import shutil

import psutil
from pydantic import BaseModel

# Optional for GPU info:
try:
    import GPUtil
except ImportError:
    GPUtil = None
try:
    import torch
except ImportError:
    torch = None

try:
    import distro
except ImportError:
    distro = None

# Optional for detailed CPU info
try:
    import cpuinfo  # pip install py-cpuinfo
except ImportError:
    cpuinfo = None


class DeviceCapabilities(BaseModel):
    cpu_cores: int
    cpu_name: str | None = None  # CPU name, if available
    ram: float  # in GB
    storage: float  # in GB
    os: str
    distro: str | None = None  # Linux distro, if applicable
    gpu: bool
    cuda: bool = False  # Whether CUDA is available
    gpu_name: str | None = None
    gpu_memory: float | None = None  # in GB
    cuda_version: str | None = None


class DeviceStatus(BaseModel):
    cpu_load: float  # in %
    ram_usage: float  # in GB
    ram_free: float  # in GB
    gpu_load: float | None = None  # in %
    gpu_memory_usage: float | None = None  # in GB
    gpu_memory_free: float | None = None  # in GB


def get_linux_distro() -> str:
    # Try python-distro
    if distro:
        dist = distro.name(pretty=True)
        if dist:
            return dist
    # Fallback: parse /etc/os-release
    try:
        with open("/etc/os-release", "r") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    # e.g. PRETTY_NAME="Ubuntu 22.04.2 LTS"
                    return line.split("=", 1)[1].strip().strip('"')
    except FileNotFoundError:
        pass
    return platform.system() + " " + platform.release()


def get_cpu_name() -> str:
    # Try cpuinfo library
    if cpuinfo:
        info = cpuinfo.get_cpu_info()
        name = info.get("brand_raw") or info.get("model_name")
        if name:
            return name
    # Fallback: parse /proc/cpuinfo (Linux only)
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    # Fallback: generic
    return platform.processor() or "Unknown CPU"


def get_device_capabilities() -> DeviceCapabilities:
    # CPU
    cpu_cores = psutil.cpu_count(logical=True)
    cpu_name = get_cpu_name()

    # RAM
    ram = psutil.virtual_memory().total / (1024**3)  # Convert to GB

    # Storage (e.g. root filesystem)
    storage = shutil.disk_usage("/").total / (1024**3)  # Convert to GB

    # OS
    os_str = f"{platform.system()} {platform.release()}"
    distro_str = get_linux_distro()

    # GPU (via GPUtil)
    gpu = False
    gpu_name = None
    gpu_memory = None
    cuda_version = None

    if GPUtil is not None:
        gpus = GPUtil.getGPUs()
        if gpus:
            gpu = True
            # take first GPU
            gpu_name = gpus[0].name
            gpu_memory = int(gpus[0].memoryTotal) / (1024**1)  # Convert to GB
            # if you also have PyTorch, you can get CUDA version
            if torch is not None and torch.cuda.is_available():
                cuda_version = torch.version.cuda

    return DeviceCapabilities(
        cpu_cores=cpu_cores,
        cpu_name=cpu_name,
        ram=ram,
        storage=storage,
        os=os_str,
        distro=distro_str,
        gpu=gpu,
        gpu_name=gpu_name,
        gpu_memory=gpu_memory,
        cuda=bool(cuda_version),  # True if CUDA is available
        cuda_version=cuda_version,
    )


def get_device_status(interval: float = 1.0) -> DeviceStatus:
    # CPU load over the given interval
    cpu_load = psutil.cpu_percent(interval=interval)

    # RAM usage in GB
    ram = psutil.virtual_memory()
    ram_usage = ram.used / (1024**3)
    ram_free = ram.free / (1024**3)  # Convert to GB

    # GPU load & memory usage (if GPUtil is available)
    gpu_load = None
    gpu_memory_usage = None
    gpu_memory_free = None
    if GPUtil:
        gpus = GPUtil.getGPUs()
        if gpus:
            # take first GPU
            gpu = gpus[0]
            gpu_load = gpu.load * 100  # fraction → percent
            gpu_memory_usage = gpu.memoryUsed / 1024  # MiB → GiB
            gpu_memory_free = gpu.memoryFree / 1024  # MiB → GiB

    return DeviceStatus(
        cpu_load=cpu_load,
        ram_usage=ram_usage,
        ram_free=ram_free,
        gpu_load=gpu_load,
        gpu_memory_usage=gpu_memory_usage,
        gpu_memory_free=gpu_memory_free,
    )

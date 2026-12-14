from pathlib import Path


def peak_rss_mib() -> float:
    """Пик RSS текущего процесса Linux после загрузки программы."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("В /proc/self/status отсутствует VmHWM")

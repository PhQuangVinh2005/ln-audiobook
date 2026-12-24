"""Read-only admission: desktop contexts are allowed regardless of their VRAM."""
from pathlib import Path
import re
import shutil

from lnab.probe import command, gpu_memory


def admit_desktop(snapshot, ignore_pids=()):
    allowed = []
    desktop = {"/usr/libexec/gnome-remote-desktop-daemon", "/usr/bin/gnome-shell",
               "/usr/bin/Xwayland", "/usr/bin/ptyxis", "/usr/bin/gnome-terminal-server",
               "/usr/bin/konsole", "/usr/bin/alacritty", "/usr/bin/kitty",
               "/usr/bin/kwin_wayland", "/usr/bin/kwin_x11", "/usr/bin/nautilus"}
    for line in snapshot["compute_processes"].splitlines():
        fields = line.split(",")
        if len(fields) != 2 or not fields[0].strip().isdigit():
            raise RuntimeError("Cannot identify GPU compute process; refusing launch")
        pid = int(fields[0])
        if pid in set(ignore_pids):
            continue
        try:
            executable = str(Path(f"/proc/{pid}/exe").resolve(strict=True))
            args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            raise RuntimeError(f"Cannot inspect GPU PID {pid}; retry admission") from None
        browser = executable in {"/opt/google/chrome/chrome", "/usr/lib/chromium/chromium",
                                 "/usr/lib/firefox/firefox", "/snap/firefox/current/usr/lib/firefox/firefox"}
        desktop_app = executable in {"/opt/discord/Discord", "/usr/share/discord/Discord"} or bool(
            re.fullmatch(re.escape(str(Path.home()/".config/discord")) + r"/app-\d+\.\d+\.\d+/Discord", executable))
        if executable not in desktop and not browser and not desktop_app:
            raise RuntimeError(f"Non-desktop compute PID {pid} ({Path(executable).name}); stop its owner first")
        allowed.append({"pid": pid, "executable": executable,
                        "gpu_subprocess": b"--type=gpu-process" in args})
    if not snapshot["gpus"]:
        raise RuntimeError("GPU memory unavailable; refusing launch")
    return allowed


def preflight(root, required_bytes=0, ignore_pids=()):
    snapshot = gpu_memory()
    inspection = command(["nvidia-smi"])
    if inspection["returncode"] != 0:
        raise RuntimeError("nvidia-smi failed; refusing launch")
    allowed = admit_desktop(snapshot, ignore_pids=ignore_pids)
    free = shutil.disk_usage(root).free
    if free < required_bytes + 1024**3:
        raise RuntimeError("Insufficient disk for approved asset plus 1 GiB reserve")
    return {"gpu": snapshot, "desktop": allowed, "disk_free_bytes": free,
            "required_file_bytes": required_bytes, "nvidia_smi": inspection}

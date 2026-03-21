"""IMU reader — une instance par IMU LPMS-B2, lancé via PTY.

Usage :
    from _imu_reader import ImuReader

    imu_right = ImuReader(mac="00:04:3E:5A:2B:61", label="R")
    imu_left  = ImuReader(mac="00:04:3E:6C:52:90", label="L")

    imu_right.start()
    imu_left.start()

    data_r = imu_right.get_latest()   # {'euler':[r,p,y]°, 'acc':[x,y,z], ...}
    data_l = imu_left.get_latest()

    imu_right.stop()
    imu_left.stop()
"""
import os
import pty
import re
import subprocess
import threading
import time
from typing import Optional

# ── Chemins ───────────────────────────────────────────────────────────────────
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", "..", ".."))
_IMU_SCRIPT  = os.path.join(_PROJECT_DIR, "scripts", "imu_dual.sh")
_LOGGER_BIN  = os.path.join(
    _PROJECT_DIR, "source", "imu", "build", "examples", "OpenZenImuLogger"
)

# ── ANSI stripper ─────────────────────────────────────────────────────────────
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _parse_line(line: str) -> dict:
    line = _ANSI.sub("", line)
    out  = {}
    m = re.search(r"Acc\(m/s2\):\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", line)
    if m: out["acc"] = [float(m.group(i)) for i in (1, 2, 3)]
    m = re.search(r"Gyr\(d/s\):\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", line)
    if m: out["gyr"] = [float(m.group(i)) for i in (1, 2, 3)]
    m = re.search(r"Euler\(d\):\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", line)
    if m: out["euler"] = [float(m.group(i)) for i in (1, 2, 3)]
    m = re.search(r"Quat:\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", line)
    if m: out["quat"] = [float(m.group(i)) for i in (1, 2, 3, 4)]
    return out


class ImuReader:
    """Lecteur IMU indépendant — une instance par capteur physique."""

    def __init__(self, mac: str, label: str = ""):
        self.mac    = mac
        self.label  = label or mac[-5:]  # ex: "2B:61"
        self._lock  = threading.Lock()
        self._latest: dict = {"euler": None, "quat": None, "acc": None, "gyr": None}
        self._proc:   Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._ready  = threading.Event()
        self._stop   = threading.Event()

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> bool:
        if not (os.path.isfile(_IMU_SCRIPT) or os.path.isfile(_LOGGER_BIN)):
            print(f"[IMU-{self.label}] ⚠  Script/binaire introuvable — IMU désactivé")
            return False
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name=f"imu-{self.label}"
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def get_latest(self) -> dict:
        with self._lock:
            return {k: (list(v) if v is not None else None)
                    for k, v in self._latest.items()}

    def wait_ready(self, timeout: float = 10.0) -> bool:
        return self._ready.wait(timeout)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _loop(self) -> None:
        # Tuer toute instance stale pour ce MAC
        subprocess.run(["pkill", "-f", "OpenZenImuLogger"],
                       capture_output=True, check=False)
        time.sleep(1.5)

        if os.path.isfile(_IMU_SCRIPT):
            # imu_dual.sh gère l'appairage BT — on lui passe le MAC cible en mac1
            # mac2 est le même pour éviter une erreur "argument manquant"
            cmd = ["bash", _IMU_SCRIPT,
                   "--mac1", self.mac, "--mac2", self.mac, "--all"]
            print(f"[IMU-{self.label}] Lancement via imu_dual.sh (PTY, mac={self.mac})")
        else:
            cmd = [_LOGGER_BIN, "--sensor", "Bluetooth", self.mac, "--all"]
            print(f"[IMU-{self.label}] Lancement direct binaire (PTY, mac={self.mac})")

        master_fd, slave_fd = pty.openpty()
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=slave_fd,
                stderr=slave_fd,
                stdin=subprocess.DEVNULL,
                close_fds=True,
            )
            os.close(slave_fd)

            with os.fdopen(master_fd, "r", encoding="utf-8", errors="replace") as master:
                for raw_line in master:
                    if self._stop.is_set():
                        break
                    parsed = _parse_line(raw_line.rstrip())
                    if parsed:
                        with self._lock:
                            self._latest.update(parsed)
                        if not self._ready.is_set():
                            print(f"[IMU-{self.label}] ✓ 1er paquet reçu")
                            self._ready.set()
        except OSError:
            pass
        except Exception as exc:
            print(f"[IMU-{self.label}] Erreur : {exc}")
        finally:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            print(f"[IMU-{self.label}] Subprocess terminé.")


# ── Instances globales (rétrocompatibilité) ───────────────────────────────────
# Utilisées directement par teleop_edgard_new_setup.py
imu_right = ImuReader(mac="00:04:3E:5A:2B:61", label="R")   # main droite
imu_left  = ImuReader(mac="00:04:3E:6C:52:90", label="L")   # main gauche

# Alias pour le code existant qui importe _imu_reader.start() / get_latest()
def start()       -> bool: return imu_right.start()
def stop()        -> None: imu_right.stop()
def get_latest()  -> dict: return imu_right.get_latest()
def wait_ready(timeout: float = 10.0) -> bool: return imu_right.wait_ready(timeout)

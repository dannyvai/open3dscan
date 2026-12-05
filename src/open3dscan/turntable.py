"""Adapter around the HP / DAVID TT-1 driver in ../rotation_platform_hp."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path


class TurntableError(RuntimeError):
    pass


def list_serial_ports() -> list[tuple[str, str]]:
    """[(device, description)], HP/DAVID turntable (VID 2AD1) first."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    ports = []
    for p in list_ports.comports():
        is_tt = p.vid == 0x2AD1
        desc = ("HP 3D Turntable - " if is_tt else "") + (p.description or "")
        ports.append((0 if is_tt else 1, p.device, desc))
    ports.sort()
    return [(d, desc) for _, d, desc in ports]


def load_driver(driver_dir: str):
    d = Path(driver_dir)
    if not (d / "hp_turntable.py").exists():
        raise TurntableError(f"hp_turntable.py not found in {d}")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    mod = importlib.import_module("hp_turntable")
    return mod


class HPTurntableAdapter:
    """Blocking relative rotations in true degrees."""

    def __init__(self, port: str, driver_dir: str):
        self.port = port
        self.mod = load_driver(driver_dir)
        self.tt = None
        self.name = "HP turntable"

    def connect(self):
        try:
            self.tt = self.mod.HPTurntable(self.port).connect()
            self.name = f"{self.tt.get_name()} fw {self.tt.get_version()} on {self.port}"
        except Exception as exc:
            raise TurntableError(f"Turntable on {self.port}: {exc}") from exc
        return self

    def rotate(self, degrees: float):
        if self.tt is None:
            raise TurntableError("turntable not connected")
        self.tt.move(degrees)

    def close(self):
        if self.tt is not None:
            self.tt.close()
            self.tt = None

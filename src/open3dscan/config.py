"""Persistent settings for the scanner (JSON in ~/.open3dscan)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

CONFIG_DIR = Path.home() / ".open3dscan"
SETTINGS_FILE = CONFIG_DIR / "settings.json"
CALIBRATION_FILE = CONFIG_DIR / "table_calibration.json"

# src/open3dscan/config.py -> parents[3] is the workspace folder that holds
# both open3dscan and rotation_platform_hp (e.g. C:\workspace).
_WORKSPACE = Path(__file__).resolve().parents[3]
DEFAULT_DRIVER_DIR = str(_WORKSPACE / "rotation_platform_hp")
DEFAULT_OUTPUT_DIR = str(Path(__file__).resolve().parents[2] / "scans")


@dataclass
class ScanConfig:
    # --- hardware ---
    turntable_port: str = "COM3"
    driver_dir: str = DEFAULT_DRIVER_DIR
    cam_serial: str = ""                 # "" = first RealSense found
    cam_width: int = 1280                # depth stream (D415: 1280x720, D435: 848x480)
    cam_height: int = 720
    color_width: int = 1280              # RGB stream (feeds the texture)
    color_height: int = 720
    cam_fps: int = 6                     # 6 fps: no USB drops, exposure settles
    cam_preset: str = "High Accuracy"    # Default / High Accuracy / High Density / Medium Density
    preset_json: str = ""                # optional RealSense Viewer JSON (needs advanced mode)
    laser_power: float = -1.0            # -1 = max

    # --- depth filtering (applied per turntable stop with a fresh chain) ---
    temporal_filter: bool = True
    temporal_alpha: float = 0.4
    temporal_delta: float = 20.0
    temporal_persistence: int = 3        # 0 = off
    spatial_filter: bool = False         # edge-preserving spatial filter (mild if enabled)
    spatial_alpha: float = 0.5
    spatial_delta: float = 20.0
    spatial_magnitude: int = 2

    # --- acquisition ---
    views_per_pass: int = 24             # 15 deg steps
    passes: int = 2                      # 1 = no flip, 2 = one flip, 3 = two flips
    flat_bottom: bool = True             # single pass: close the base flat at table height
    settle_s: float = 0.4                # wait after the table stops
    avg_frames: int = 20                 # depth frames median-averaged per view (15-30)

    # --- segmentation (table frame, mm) ---
    z_min_mm: float = 3.0                # ignore everything this close to the table top
    z_max_mm: float = 350.0
    radius_margin_mm: float = 6.0        # keep points inside (table radius - margin)
    radius_override_mm: float = 0.0      # >0: use this working radius instead

    # --- registration ---
    voxel_mm: float = 1.0                # registration voxel
    icp_max_dev_deg: float = 8.0         # reject ICP if it moves further than this from the turntable prediction
    icp_max_dev_mm: float = 15.0
    auto_refine_axis: bool = True        # learn axis position / tilt / step scale from each scan
    use_texture: bool = True             # SIFT texture features: follow object motion, flip alignment
    global_refine: bool = True           # joint pose graph over all views of all passes
    multiview_rounds: int = 3            # multi-view ICP rounds over all views (0 = off)
    edge_erode_px: int = 3               # drop depth pixels this close to depth edges (stereo fringe)
    mesh_method: str = "tsdf"            # tsdf (fused depth, smooth) or points (Poisson on points)
    tsdf_voxel_mm: float = 0.4
    smooth_iters: int = 10               # Taubin smoothing of the final mesh (0 = off)

    # --- texture map ---
    texture: bool = True                 # build a UV texture atlas (OBJ/GLB)
    texture_size: int = 4096
    texture_blending: str = "multiband"  # multiband or mosaic
    texture_faces: int = 200000          # mesh is decimated to this before texturing
    texture_refine_poses: bool = True    # photometric camera pose refinement

    # --- reconstruction ---
    fuse_voxel_mm: float = 0.5
    poisson_depth: int = 9
    density_trim: float = 0.02           # 0 = watertight
    export_units: str = "mm"             # mm or m

    output_dir: str = DEFAULT_OUTPUT_DIR
    settings_version: int = 2

    # -------------------------------------------------------------------
    @classmethod
    def load(cls) -> "ScanConfig":
        cfg = cls()
        try:
            data = json.loads(SETTINGS_FILE.read_text())
            known = {f.name for f in fields(cls)}
            if data.get("settings_version", 1) < 2:
                # v2 changed the capture defaults - don't let old values override them
                for k in ("cam_fps", "cam_preset", "avg_frames", "settings_version"):
                    data.pop(k, None)
            for k, v in data.items():
                if k in known:
                    setattr(cfg, k, v)
        except FileNotFoundError:
            pass
        except Exception as exc:  # corrupt file -> defaults
            print(f"[config] ignoring bad settings file: {exc}")
        return cfg

    def save(self) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(asdict(self), indent=2))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ScanConfig":
        cfg = cls()
        known = {f.name for f in fields(cls)}
        for k, v in d.items():
            if k in known:
                setattr(cfg, k, v)
        return cfg

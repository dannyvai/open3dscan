"""Depth -> points, flying-pixel filtering, turntable calibration and axis fitting.

Coordinate frames
-----------------
camera frame : RealSense convention, x right, y down, z forward (metres)
table frame  : origin = centre of the turntable top surface, +z = turntable
               axis pointing up (towards the camera side), +y = horizontal
               direction towards the camera.  The table rotates about +z.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# basics
# ---------------------------------------------------------------------------
@dataclass
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def to_dict(self):
        return dict(width=self.width, height=self.height, fx=self.fx,
                    fy=self.fy, cx=self.cx, cy=self.cy)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: d[k] for k in ("width", "height", "fx", "fy", "cx", "cy")})


def rz(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def transform_points(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P @ T[:3, :3].T + T[:3, 3]


def pose_delta(Ta: np.ndarray, Tb: np.ndarray) -> tuple[float, float]:
    """(rotation deg, translation m) between two poses."""
    D = np.linalg.inv(Ta) @ Tb
    cosang = np.clip((np.trace(D[:3, :3]) - 1) / 2, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang))), float(np.linalg.norm(D[:3, 3]))


def z_angle_deg(T: np.ndarray) -> float:
    """Rotation of T about the table z axis, degrees."""
    return float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))


def depth_to_image_points(depth: np.ndarray, intr: Intrinsics) -> np.ndarray:
    """HxWx3 camera-frame points (zeros where depth is invalid)."""
    h, w = depth.shape
    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    z = depth.astype(np.float32)
    x = (u - intr.cx) * z / intr.fx
    y = (v - intr.cy) * z / intr.fy
    return np.dstack([x, y, z])


def valid_depth_mask(depth: np.ndarray, rel_jump: float = 0.015,
                     abs_jump: float = 0.003, min_neighbors: int = 2) -> np.ndarray:
    """Valid pixels minus 'flying pixels' and isolated specks.

    * A pixel next to a large depth jump (silhouette edge) is dropped, and so
      is its jump partner.
    * A pixel with fewer than ``min_neighbors`` valid 8-neighbours is dropped.
    Holes themselves do NOT erode their surroundings, so sparse (High
    Accuracy) depth keeps its valid pixels."""
    valid = depth > 0
    d = depth.astype(np.float32)
    bad = np.zeros_like(valid)
    for axis in (0, 1):
        b = np.roll(d, -1, axis=axis)
        jump = np.abs(d - b) > (abs_jump + rel_jump * np.minimum(d, b))
        jump &= valid & (b > 0)
        bad |= jump
        bad |= np.roll(jump, 1, axis=axis)
    nb = ndimage.uniform_filter(valid.astype(np.float32), size=3, mode="constant") * 9 - valid
    return valid & ~bad & (nb >= min_neighbors - 0.01)


# ---------------------------------------------------------------------------
# turntable calibration
# ---------------------------------------------------------------------------
@dataclass
class TableCalibration:
    T_table_cam: list = field(default_factory=lambda: np.eye(4).tolist())
    radius: float = 0.1                  # metres, top-surface radius
    rotation_sign: int = 0               # +1/-1 once learned, 0 = unknown
    angle_scale: float = 1.0             # real degrees per commanded degree
    created: str = ""
    notes: str = ""
    camera_frame: str = ""               # "depth" = native depth-sensor frame (v2)
    camera_serial: str = ""              # RealSense this calibration belongs to

    @property
    def T(self) -> np.ndarray:
        return np.asarray(self.T_table_cam, dtype=float)

    def camera_position(self) -> np.ndarray:
        return self.T[:3, 3].copy()     # camera origin in table frame

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, indent=2))

    @classmethod
    def load(cls, path: Path) -> "TableCalibration | None":
        try:
            d = json.loads(Path(path).read_text())
        except FileNotFoundError:
            return None
        c = cls()
        for k, v in d.items():
            if hasattr(c, k):
                setattr(c, k, v)
        return c

    def copy(self) -> "TableCalibration":
        c = TableCalibration()
        c.__dict__.update(json.loads(json.dumps(self.__dict__)))
        return c


class CalibrationError(RuntimeError):
    pass


def _fit_plane_lsq(P):
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    return vt[2], c


def _ransac_plane(P, thresh, iters=400, rng=None):
    rng = rng or np.random.default_rng(0)
    best_n, best_c, best_cnt = None, None, -1
    n_pts = len(P)
    for _ in range(iters):
        idx = rng.choice(n_pts, 3, replace=False)
        a, b, c = P[idx]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        cnt = int(np.count_nonzero(np.abs((P - a) @ n) < thresh))
        if cnt > best_cnt:
            best_n, best_c, best_cnt = n, a, cnt
    inl = np.abs((P - best_c) @ best_n) < thresh
    return _fit_plane_lsq(P[inl])


def _fit_circle_kasa(xy):
    x, y = xy[:, 0], xy[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, k = sol
    r = np.sqrt(max(k + cx * cx + cy * cy, 1e-12))
    return np.array([cx, cy]), r


def _ransac_circle(xy, thresh, iters=1500, rng=None, r_range=(0.03, 0.4)):
    rng = rng or np.random.default_rng(1)
    best, best_cnt = None, -1
    n = len(xy)
    for _ in range(iters):
        p = xy[rng.choice(n, 3, replace=False)]
        try:
            c, r = _fit_circle_kasa(p)
        except np.linalg.LinAlgError:
            continue
        if not (r_range[0] <= r <= r_range[1]):
            continue
        cnt = int(np.count_nonzero(np.abs(np.linalg.norm(xy - c, axis=1) - r) < thresh))
        if cnt > best_cnt:
            best, best_cnt = (c, r), cnt
    if best is None:
        raise CalibrationError("could not fit the turntable edge circle")
    c, r = best
    inl = np.abs(np.linalg.norm(xy - c, axis=1) - r) < thresh
    for _ in range(3):
        c, r = _fit_circle_kasa(xy[inl])
        inl = np.abs(np.linalg.norm(xy - c, axis=1) - r) < thresh
    return c, r, inl


def calibrate_table(depth: np.ndarray, intr: Intrinsics, click_uv: tuple[int, int],
                    log=print) -> TableCalibration:
    """Find the turntable top plane + centre from one depth frame and a click
    on the (preferably empty) turntable surface."""
    u0, v0 = int(click_uv[0]), int(click_uv[1])
    h, w = depth.shape
    if not (0 <= u0 < w and 0 <= v0 < h):
        raise CalibrationError("click is outside the image")
    valid = valid_depth_mask(depth)
    P = depth_to_image_points(depth, intr)

    log(f"Calibration frame: {valid.mean()*100:.0f}% of pixels have depth")
    # find depth near the click (holes are common on dark tables)
    p0 = None
    for r in (6, 15, 30, 50):
        sl = (slice(max(v0 - r, 0), v0 + r + 1), slice(max(u0 - r, 0), u0 + r + 1))
        win = valid[sl]
        if win.sum() >= 5:
            if r > 6:
                log(f"  no depth exactly at the click - using the nearest depth within {r}px")
            v_in, u_in = np.nonzero(win)
            k = np.argmin((v_in + sl[0].start - v0) ** 2 + (u_in + sl[1].start - u0) ** 2)
            v0, u0 = v_in[k] + sl[0].start, u_in[k] + sl[1].start
            # median of the few valid pixels right around the nearest one
            sl2 = (slice(max(v0 - 4, 0), v0 + 5), slice(max(u0 - 4, 0), u0 + 5))
            p0 = np.median(P[sl2][valid[sl2]], axis=0)
            break
    if p0 is None:
        frac = valid[max(v0 - 50, 0):v0 + 51, max(u0 - 50, 0):u0 + 51].mean()
        raise CalibrationError(
            f"no depth near the click ({frac*100:.0f}% valid within 50 px). The turntable top "
            "is too dark / too shallow for the camera: tilt the camera down more, add light, "
            "or lay a sheet of matte paper on the turntable for calibration")

    # 1) local plane around the click (grow the neighbourhood if sparse)
    Pv = P[valid]
    dist0 = np.linalg.norm(Pv - p0, axis=1)
    near = None
    for rad in (0.03, 0.045, 0.06):
        near = dist0 < rad
        if near.sum() >= 150:
            break
    if near.sum() < 30:
        raise CalibrationError(f"only {int(near.sum())} depth points on the surface around the "
                               "click - the turntable top is mostly holes in the depth image")
    n, c = _ransac_plane(Pv[near], 0.0015)

    # 2) everything on that plane, connected to the click pixel. A closing
    #    bridges the speckle holes typical of dark surfaces; only real (valid,
    #    on-plane) pixels are used for fitting.
    comp = None
    on_raw = None
    for thresh in (0.003, 0.002):
        dist = np.abs((P - c) @ n)
        on_raw = valid & (dist < thresh)
        on = ndimage.binary_closing(on_raw, iterations=3)
        on = ndimage.binary_opening(on, iterations=1)
        lab, _ = ndimage.label(on)
        target = lab[v0, u0]
        if target == 0:
            ys, xs = np.nonzero(lab)
            if len(ys) == 0:
                raise CalibrationError("plane segmentation failed")
            k = np.argmin((ys - v0) ** 2 + (xs - u0) ** 2)
            target = lab[ys[k], xs[k]]
        comp = lab == target
        n, c = _fit_plane_lsq(P[comp & on_raw])
    if c @ n > 0:          # normal must point towards the camera (origin)
        n = -n
    real = comp & on_raw
    rms = float(np.sqrt(np.mean(((P[real] - c) @ n) ** 2)))
    log(f"  table surface: {int(real.sum()):,} depth points")

    # 3) edge circle of the disk: boundary band of the (hole-filled) region,
    #    real depth points only, robust circle fit
    filled = ndimage.binary_fill_holes(comp)
    band = filled & ~ndimage.binary_erosion(filled, iterations=3)
    band[:4, :] = band[-4:, :] = False
    band[:, :4] = band[:, -4:] = False
    B = P[band & on_raw]
    if len(B) < 30:
        raise CalibrationError("turntable edge not visible in the depth image")
    ex = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    xy = np.c_[(B - c) @ ex, (B - c) @ ey]
    cen2, radius, inl = _ransac_circle(xy, 0.002)
    centre = c + cen2[0] * ex + cen2[1] * ey
    frac = inl.mean()

    # 4) table frame
    z = n
    to_cam = -centre
    y = to_cam - (to_cam @ z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    R = np.c_[x, y, z]                  # table axes in camera coords
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ centre
    cam_h = float((-centre) @ z)
    cam_dist = float(np.linalg.norm(centre))
    log(f"Calibration: plane rms {rms*1000:.2f} mm, table radius {radius*1000:.1f} mm, "
        f"edge inliers {frac*100:.0f}%, camera {cam_dist*1000:.0f} mm from centre, "
        f"{cam_h*1000:.0f} mm above the table top")
    if not (0.03 < radius < 0.4):
        raise CalibrationError(f"implausible table radius {radius*1000:.0f} mm")
    return TableCalibration(T_table_cam=T.tolist(), radius=float(radius),
                            created=time.strftime("%Y-%m-%d %H:%M:%S"), camera_frame="depth")


# ---------------------------------------------------------------------------
# learning the true axis / step scale from registered poses
# ---------------------------------------------------------------------------
def estimate_axis(poses: list[np.ndarray]):
    """Fit one rotation axis to poses that should be pure rotations about it.

    Returns (direction (3,), point on axis (3,), residual mm) or None."""
    dirs, rows, rhs = [], [], []
    for T in poses:
        R, t = T[:3, :3], T[:3, 3]
        rv = Rotation.from_matrix(R).as_rotvec()
        ang = np.linalg.norm(rv)
        if ang < np.deg2rad(10):
            continue
        a = rv / ang
        if a[2] < 0:
            a = -a
        dirs.append(a)
        rows.append(np.eye(3) - R)
        rhs.append(t)
    if len(dirs) < 3:
        return None
    a = np.mean(dirs, axis=0)
    a /= np.linalg.norm(a)
    A = np.vstack(rows + [a[None, :] * 10])
    b = np.concatenate(rhs + [np.zeros(1)])
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = A[:-1] @ c - b[:-1]
    return a, c, float(np.sqrt(np.mean(res ** 2)) * 1000)


def refine_calibration(calib: TableCalibration, poses: list[np.ndarray],
                       angles_cmd: list[float], log=print,
                       max_shift_mm=12.0, max_tilt_deg=4.0) -> TableCalibration:
    """Return a calibration updated with the axis / step scale implied by the
    registered poses of one 360 pass (poses map view i -> view 0, table frame)."""
    new = calib.copy()
    # --- step scale ---
    sign = calib.rotation_sign or 1
    meas = np.unwrap(np.deg2rad([-sign * z_angle_deg(T) for T in poses]))
    meas = np.rad2deg(meas - meas[0])
    cmd = np.asarray(angles_cmd, float) - angles_cmd[0]
    if np.sum(cmd * cmd) > 0:
        slope = float(np.sum(cmd * meas) / np.sum(cmd * cmd))
        if 0.8 < slope < 1.25:
            new.angle_scale = slope
            log(f"Turntable step scale: real/commanded = {slope:.4f} "
                f"(driver UNITS_PER_DEGREE would be ~{30.0 / slope:.2f})")
    # --- axis ---
    est = estimate_axis(poses)
    if est is None:
        return new
    a, c, res_mm = est
    tilt = float(np.degrees(np.arccos(np.clip(a[2], -1, 1))))
    shift = float(np.linalg.norm(c[:2]) * 1000)
    log(f"Axis check: tilt {tilt:.2f} deg, centre offset {shift:.2f} mm (fit residual {res_mm:.2f} mm)")
    if tilt > max_tilt_deg or shift > max_shift_mm or res_mm > 5:
        log("Axis correction looks implausible - keeping the current calibration")
        return new
    z = a
    y_old = np.array([0.0, 1.0, 0.0])
    y = y_old - (y_old @ z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    R = np.c_[x, y, z]
    T_new_old = np.eye(4)
    T_new_old[:3, :3] = R.T
    T_new_old[:3, 3] = -R.T @ c
    new.T_table_cam = (T_new_old @ calib.T).tolist()
    new.notes = f"axis refined {time.strftime('%Y-%m-%d %H:%M')}: tilt {tilt:.2f} deg, shift {shift:.2f} mm"
    return new

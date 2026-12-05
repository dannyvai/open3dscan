"""Intel RealSense D415 capture.

Design (tuned for maximum geometric fidelity on a static turntable):

* Depth is kept on its NATIVE depth-sensor grid (no rs.align resampling of
  depth). Colour is looked up per depth pixel by projecting into the RGB
  camera with the factory extrinsics, so geometry is never interpolated.
* Live preview: raw depth (+ optional spatial filter).
* Still capture at each turntable stop: a FRESH post-processing chain
  (depth->disparity, [spatial], temporal, disparity->depth) is created, the
  first frames after the stop are discarded, then N frames are collected and
  combined with a per-pixel median that ignores zeros. Pixels with too few
  valid samples or a large inter-quartile spread (flicker at edges) are
  dropped. Decimation and hole filling are never used.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .geometry import Intrinsics


@dataclass
class Frame:
    depth: np.ndarray        # HxW float32, metres, 0 = invalid (depth-sensor grid)
    color: np.ndarray        # HxWx3 uint8 RGB registered to the depth grid
    intr: Intrinsics         # intrinsics of the depth grid
    timestamp: float         # time.time() when received
    stats: dict = field(default_factory=dict)
    color_raw: np.ndarray | None = None    # RGB camera image (own grid) for texturing
    cintr: Intrinsics | None = None        # its intrinsics
    T_cd: np.ndarray | None = None         # depth-camera -> colour-camera transform (4x4)


class CameraError(RuntimeError):
    pass


@dataclass
class FilterOptions:
    temporal: bool = True
    temporal_alpha: float = 0.4
    temporal_delta: float = 20.0
    temporal_persistence: int = 3     # rs "holes fill" index of the temporal filter, 0 = off
    spatial: bool = False
    spatial_alpha: float = 0.5
    spatial_delta: float = 20.0
    spatial_magnitude: int = 2

    @classmethod
    def from_config(cls, cfg):
        return cls(temporal=cfg.temporal_filter, temporal_alpha=cfg.temporal_alpha,
                   temporal_delta=cfg.temporal_delta, temporal_persistence=cfg.temporal_persistence,
                   spatial=cfg.spatial_filter, spatial_alpha=cfg.spatial_alpha,
                   spatial_delta=cfg.spatial_delta, spatial_magnitude=cfg.spatial_magnitude)


class _Capture:
    def __init__(self, n, skip):
        self.n, self.skip = n, skip
        self.depths: list[np.ndarray] = []
        self.chain = None
        self.last_color = None


def robust_median(stack: np.ndarray, min_valid: int, max_iqr_abs=0.002, max_iqr_rel=0.004):
    """Per-pixel median over axis 0 ignoring zeros.

    Returns (median, n_valid, iqr). Pixels with < min_valid samples or an
    inter-quartile range above max_iqr_abs + max_iqr_rel*z are set to 0."""
    n = stack.shape[0]
    S = np.where(stack > 0, stack, np.inf).astype(np.float32)
    S.sort(axis=0)
    k = np.sum(np.isfinite(S), axis=0)
    kk = np.maximum(k, 1)

    def at(q):
        idx = np.clip(np.floor(q * (kk - 1)).astype(np.int64), 0, n - 1)
        lo = np.take_along_axis(S, idx[None], 0)[0]
        idx2 = np.clip(np.ceil(q * (kk - 1)).astype(np.int64), 0, n - 1)
        hi = np.take_along_axis(S, idx2[None], 0)[0]
        return 0.5 * (lo + hi)

    with np.errstate(invalid="ignore"):
        med = at(0.5)
        iqr = at(0.75) - at(0.25)
    bad = (k < min_valid) | ~np.isfinite(med) | (iqr > max_iqr_abs + max_iqr_rel * np.nan_to_num(med))
    med = np.where(bad, 0.0, med).astype(np.float32)
    return med, k, np.where(bad, 0.0, iqr)


class CameraBase:
    intr: Intrinsics
    name = "camera"
    fps = 30.0

    def __init__(self):
        self._latest: Frame | None = None
        self._cond = threading.Condition()
        self._capture: _Capture | None = None
        self._running = False
        self._thread: threading.Thread | None = None
        self.error: str | None = None
        self.filters = FilterOptions()

    def set_filters(self, opts: FilterOptions):
        self.filters = opts
        self._live_dirty = True

    # subclasses implement _open(), _grab() -> (Frame | None, capture_depth | None), _close()
    def start(self):
        self._open()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"{self.name}-grab")
        self._thread.start()
        return self

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        self._close()

    def _loop(self):
        fails = 0
        while self._running:
            try:
                frame, cap_depth = self._grab()
                fails = 0
            except Exception as exc:  # keep the thread alive on hiccups
                fails += 1
                self.error = str(exc)
                if fails > 20:
                    self._running = False
                time.sleep(0.05)
                continue
            if frame is None:
                continue
            with self._cond:
                self._latest = frame
                cap = self._capture
                if cap is not None and cap_depth is not None:
                    cap.depths.append(cap_depth)
                    cap.last_color = frame
                self._cond.notify_all()

    def latest(self) -> Frame | None:
        return self._latest

    def _capture_state(self):
        """Called by _grab: returns the active capture after consuming skips."""
        cap = self._capture
        if cap is None or len(cap.depths) >= cap.n:
            return None
        if cap.skip > 0:
            cap.skip -= 1
            return None
        return cap

    def capture_averaged(self, n: int = 20, timeout: float | None = None, skip: int = 3,
                         min_valid: int | None = None, loose: bool = False) -> Frame:
        """Still capture: discard ``skip`` frames, filter ``n`` frames with a
        fresh chain and return their zero-ignoring per-pixel median."""
        if timeout is None:
            timeout = (n + skip) / max(self.fps, 1) * 2.0 + 5.0
        cap = _Capture(n, skip)
        deadline = time.time() + timeout
        with self._cond:
            self._capture = cap
            try:
                while len(cap.depths) < n:
                    remaining = deadline - time.time()
                    if remaining <= 0 or not self._running:
                        raise CameraError(f"camera delivered only {len(cap.depths)}/{n} frames"
                                          + (f" ({self.error})" if self.error else ""))
                    self._cond.wait(timeout=min(remaining, 0.5))
            finally:
                self._capture = None
        stack = np.stack(cap.depths[:n])
        if min_valid is None:
            min_valid = max(2, (n + 1) // 2)
        if loose:
            med, k, iqr = robust_median(stack, min_valid=min_valid, max_iqr_abs=0.008, max_iqr_rel=0.01)
        else:
            med, k, iqr = robust_median(stack, min_valid=min_valid)
        ref = cap.last_color
        color = self.register_color(med, ref)
        valid = med > 0
        stats = {"n": n, "iqr": iqr.astype(np.float32), "k": k}
        return Frame(depth=med, color=color, intr=ref.intr, timestamp=ref.timestamp, stats=stats,
                     color_raw=ref.color_raw, cintr=ref.cintr, T_cd=ref.T_cd)

    def register_color(self, depth: np.ndarray, ref: Frame) -> np.ndarray:
        """Colour image on the depth grid for ``depth`` (default: as captured)."""
        return ref.color

    def capture_for_calibration(self, n: int = 20) -> Frame:
        """Dense capture for the table plane fit (no majority rule, loose spread)."""
        return self.capture_averaged(n, skip=3, min_valid=3, loose=True)


# recommended depth stream per model (Intel: D415 is best at 1280x720, the
# wider-FOV D435/D455 at 848x480)
RECOMMENDED_DEPTH = {"D415": (1280, 720), "D435": (848, 480), "D455": (848, 480), "D405": (848, 480)}


def model_key(name: str) -> str:
    n = name.upper()
    for k in ("D415", "D435", "D455", "D405"):
        if k in n:
            return k
    return ""


def list_realsense_devices() -> list[dict]:
    """[{name, serial, model, usb}] of connected RealSense cameras."""
    try:
        import pyrealsense2 as rs
    except ImportError:
        return []
    out = []
    try:
        for dev in rs.context().query_devices():
            name = dev.get_info(rs.camera_info.name)
            serial = dev.get_info(rs.camera_info.serial_number)
            try:
                usb = dev.get_info(rs.camera_info.usb_type_descriptor)
            except Exception:
                usb = "?"
            out.append(dict(name=name, serial=serial, model=model_key(name), usb=usb))
    except Exception as exc:
        print(f"[camera] could not list RealSense devices: {exc}")
    return out


class RealSenseCamera(CameraBase):
    name = "RealSense"

    PRESETS = {"Custom": 0, "Default": 1, "Hand": 2, "High Accuracy": 3,
               "High Density": 4, "Medium Density": 5}

    def __init__(self, width=1280, height=720, fps=6, preset="High Accuracy",
                 laser_power=-1.0, preset_json="", serial: str = "", color_size=(1280, 720)):
        super().__init__()
        self.width, self.height, self.fps = width, height, fps
        self.serial = serial
        self.color_size = tuple(color_size)
        self.model = ""
        self.preset, self.laser_power, self.preset_json = preset, laser_power, preset_json
        self.device_name = ""
        self._live_dirty = True
        self._live_chain = []
        self._pending_preset: str | None = None
        self._preset_event = threading.Event()

    # ------------------------------------------------------------------
    def _open(self):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise CameraError("pyrealsense2 is not installed") from exc
        self.rs = rs
        ctx = rs.context()
        devs = list(ctx.query_devices())
        if not devs:
            raise CameraError("No RealSense camera found - check the USB 3 cable")
        dev = devs[0]
        if self.serial:
            match = [d for d in devs if d.get_info(rs.camera_info.serial_number) == self.serial]
            if not match:
                raise CameraError(f"RealSense S/N {self.serial} is not connected")
            dev = match[0]
        serial = dev.get_info(rs.camera_info.serial_number)
        self.serial = serial
        cam_name = dev.get_info(rs.camera_info.name)
        self.model = model_key(cam_name)
        self.device_name = f"{cam_name} S/N {serial}"
        try:
            usb = dev.get_info(rs.camera_info.usb_type_descriptor)
            self.device_name += f" (USB {usb})"
            if usb.startswith("2"):
                print("[camera] WARNING: camera is on USB 2 - use a USB 3 port/cable")
        except Exception:
            pass
        self.pipe = rs.pipeline(ctx)
        # colour is independent of depth (no rs.align), so the RGB stream can run
        # at a higher resolution for the texture; fall back if a combo isn't offered
        attempts = []
        for cw, ch in (self.color_size, (1280, 720)):
            for fps in (self.fps, 15, 30):
                if (cw, ch, fps) not in attempts:
                    attempts.append((cw, ch, fps))
        profile, last_exc = None, None
        for cw, ch, fps in attempts:
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, fps)
            cfg.enable_stream(rs.stream.color, cw, ch, rs.format.rgb8, fps)
            try:
                profile = self.pipe.start(cfg)
                if (cw, ch, fps) != (*self.color_size, self.fps):
                    print(f"[camera] using colour {cw}x{ch} @ {fps} fps (requested combination not offered)")
                self.fps, self.color_size = fps, (cw, ch)
                break
            except RuntimeError as exc:
                last_exc = exc
        if profile is None:
            raise CameraError(f"Could not start {cam_name} depth {self.width}x{self.height} "
                              f"@ {self.fps} fps: {last_exc}")
        device = profile.get_device()
        depth_sensor = device.first_depth_sensor()
        self.depth_sensor = depth_sensor
        # 1) preset (visual preset, optionally a full JSON from the RealSense Viewer)
        self._set(depth_sensor, rs.option.visual_preset, self.PRESETS.get(self.preset, 3))
        if self.preset_json:
            try:
                adv = rs.rs400_advanced_mode(device)
                if not adv.is_enabled():
                    print("[camera] advanced mode is off - JSON preset not loaded "
                          "(enable it once in the RealSense Viewer)")
                else:
                    with open(self.preset_json, encoding="utf-8") as fh:
                        adv.load_json(fh.read())
                    self.device_name += " · JSON preset"
            except Exception as exc:
                print(f"[camera] could not load JSON preset {self.preset_json}: {exc}")
        # 2) 0.1 mm depth units (finer quantisation at close range) - after the preset
        self._set(depth_sensor, rs.option.depth_units, 0.0001)
        self._set(depth_sensor, rs.option.emitter_enabled, 1)
        if depth_sensor.supports(rs.option.laser_power):
            rng = depth_sensor.get_option_range(rs.option.laser_power)
            lp = rng.max if self.laser_power < 0 else min(max(self.laser_power, rng.min), rng.max)
            self._set(depth_sensor, rs.option.laser_power, lp)
        self.depth_scale = depth_sensor.get_depth_scale()

        dprof = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        cprof = profile.get_stream(rs.stream.color).as_video_stream_profile()
        di, ci = dprof.get_intrinsics(), cprof.get_intrinsics()
        self.intr = Intrinsics(di.width, di.height, di.fx, di.fy, di.ppx, di.ppy)
        self.cintr = ci
        self.cintr_obj = Intrinsics(ci.width, ci.height, ci.fx, ci.fy, ci.ppx, ci.ppy)
        ex = dprof.get_extrinsics_to(cprof)
        self.R_dc = np.array(ex.rotation, dtype=np.float32).reshape(3, 3).T   # column-major
        self.t_dc = np.array(ex.translation, dtype=np.float32)
        self.T_cd = np.eye(4)
        self.T_cd[:3, :3] = self.R_dc
        self.T_cd[:3, 3] = self.t_dc
        self.c_model = ci.model
        self.c_coeffs = np.array(ci.coeffs, dtype=np.float32)
        self._use_dist = (ci.model in (rs.distortion.brown_conrady, rs.distortion.modified_brown_conrady)
                          and np.any(np.abs(self.c_coeffs) > 1e-9))
        u = (np.arange(di.width, dtype=np.float32) - di.ppx) / di.fx
        v = (np.arange(di.height, dtype=np.float32) - di.ppy) / di.fy
        self._rx, self._ry = np.meshgrid(u, v)
        # let auto-exposure settle
        for _ in range(int(max(self.fps, 6))):
            try:
                self.pipe.wait_for_frames(3000)
            except RuntimeError:
                break

    def _apply_preset_now(self, name):
        """Runs in the grab thread: switch visual preset, then restore our options."""
        rs, ds = self.rs, self.depth_sensor
        self._set(ds, rs.option.visual_preset, self.PRESETS.get(name, 3))
        self._set(ds, rs.option.depth_units, 0.0001)       # presets may reset this
        if ds.supports(rs.option.laser_power):
            rng = ds.get_option_range(rs.option.laser_power)
            lp = rng.max if self.laser_power < 0 else min(max(self.laser_power, rng.min), rng.max)
            self._set(ds, rs.option.laser_power, lp)
        self.depth_scale = ds.get_depth_scale()

    def switch_preset(self, name, timeout=5.0):
        """Switch the visual preset while streaming (applied between frames)."""
        self._preset_event.clear()
        self._pending_preset = name
        if not self._preset_event.wait(timeout):
            raise CameraError("camera did not apply the preset change")

    def capture_for_calibration(self, n: int = 20) -> Frame:
        """The table top is usually dark and seen at a shallow angle: High
        Accuracy leaves it full of holes. Use the dense preset for the plane
        fit, then go back to the scanning preset."""
        dense = self.preset not in ("High Density", "Default")
        if dense:
            self.switch_preset("High Density")
        try:
            return self.capture_averaged(n, skip=int(max(self.fps, 6)), min_valid=3, loose=True)
        finally:
            if dense:
                self.switch_preset(self.preset)

    @staticmethod
    def _set(sensor, opt, value):
        try:
            if sensor.supports(opt):
                sensor.set_option(opt, value)
        except Exception as exc:
            print(f"[camera] could not set {opt}: {exc}")

    # ------------------------------------------------------------------ filters
    def _spatial(self):
        rs, f = self.rs, self.filters
        sp = rs.spatial_filter()
        sp.set_option(rs.option.filter_smooth_alpha, float(f.spatial_alpha))
        sp.set_option(rs.option.filter_smooth_delta, float(f.spatial_delta))
        sp.set_option(rs.option.filter_magnitude, float(f.spatial_magnitude))
        sp.set_option(rs.option.holes_fill, 0)           # never fill holes
        return sp

    def _make_chain(self, temporal: bool):
        rs, f = self.rs, self.filters
        blocks = []
        if f.spatial:
            blocks.append(self._spatial())
        if temporal and f.temporal:
            tf = rs.temporal_filter()
            tf.set_option(rs.option.filter_smooth_alpha, float(f.temporal_alpha))
            tf.set_option(rs.option.filter_smooth_delta, float(f.temporal_delta))
            tf.set_option(rs.option.holes_fill, float(f.temporal_persistence))
            blocks.append(tf)
        if not blocks:
            return []
        # spatial/temporal work best in the disparity domain
        return [rs.disparity_transform(True)] + blocks + [rs.disparity_transform(False)]

    @staticmethod
    def _apply(chain, frame):
        for b in chain:
            frame = b.process(frame)
        return frame

    # ------------------------------------------------------------------ colour
    def register_color(self, depth, ref):
        color = ref.color_raw if ref.color_raw is not None else ref.color
        return self._register(depth, color)

    def _register(self, depth, color):
        z = depth
        valid = z > 0
        if valid.any():
            # holes take the depth of the nearest valid pixel (much less
            # tearing in the colour image than a constant fill)
            small = z[::4, ::4]
            sv = small > 0
            _, (iy, ix) = ndimage.distance_transform_edt(~sv, return_indices=True)
            fill = small[iy, ix]
            fill = np.repeat(np.repeat(fill, 4, 0), 4, 1)[:z.shape[0], :z.shape[1]]
            zf = np.where(valid, z, fill)
        else:
            zf = np.full_like(z, 0.5)
        X, Y = self._rx * zf, self._ry * zf
        R, t = self.R_dc, self.t_dc
        xc = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * zf + t[0]
        yc = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * zf + t[1]
        zc = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * zf + t[2]
        x, y = xc / zc, yc / zc
        if self._use_dist:
            k1, k2, p1, p2, k3 = self.c_coeffs[:5]
            r2 = x * x + y * y
            f = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            xd = x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            yd = y * f + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
            x, y = xd, yd
        ci = self.cintr
        u = np.rint(x * ci.fx + ci.ppx).astype(np.int32)
        v = np.rint(y * ci.fy + ci.ppy).astype(np.int32)
        inside = (u >= 0) & (u < ci.width) & (v >= 0) & (v < ci.height)
        out = color[np.clip(v, 0, ci.height - 1), np.clip(u, 0, ci.width - 1)]
        out[~inside] = 0
        return out

    # ------------------------------------------------------------------ grab
    def _grab(self):
        if self._pending_preset is not None:
            name, self._pending_preset = self._pending_preset, None
            try:
                self._apply_preset_now(name)
            finally:
                self._preset_event.set()
        fs = self.pipe.wait_for_frames(3000)
        d = fs.get_depth_frame()
        c = fs.get_color_frame()
        if not d or not c:
            return None, None
        if self._live_dirty:
            self._live_chain = self._make_chain(temporal=False)
            self._live_dirty = False
        cap = self._capture_state()
        cap_depth = None
        if cap is not None:
            if cap.chain is None:
                cap.chain = self._make_chain(temporal=True)    # fresh temporal history per stop
            cd = self._apply(cap.chain, d) if cap.chain else d
            cap_depth = np.asanyarray(cd.get_data()).astype(np.float32) * self.depth_scale
        live = self._apply(self._live_chain, d) if self._live_chain else d
        depth = np.asanyarray(live.get_data()).astype(np.float32) * self.depth_scale
        color_raw = np.asanyarray(c.get_data()).copy()
        f = Frame(depth=depth, color=self._register(depth, color_raw), intr=self.intr,
                  timestamp=time.time(), color_raw=color_raw, cintr=self.cintr_obj, T_cd=self.T_cd)
        return f, cap_depth

    def _close(self):
        try:
            self.pipe.stop()
        except Exception:
            pass

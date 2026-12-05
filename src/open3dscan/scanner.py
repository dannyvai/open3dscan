"""Scan orchestration (hardware-agnostic, no Qt): capture passes, flip
prompts, registration, merging, meshing, session save / reprocess."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import open3d as o3d

from . import features as F
from .camera import Frame
from .config import CALIBRATION_FILE, ScanConfig
from .geometry import Intrinsics, TableCalibration, refine_calibration
from .pipeline import (PassRegistrar, align_clouds, build_mesh, clean_merged,
                       frame_to_view, fuse_views, global_refine, multiview_refine, object_mask,
                       smooth_mesh, tsdf_fuse, view_mask, add_flat_bottom)


class ScanAborted(Exception):
    pass


@dataclass
class Callbacks:
    log: callable = print
    status: callable = lambda msg: None
    progress: callable = lambda done, total: None
    preview: callable = lambda pcd: None              # o3d point cloud (table frame)
    wait_for_flip: callable = lambda pass_idx, total: True   # blocking; False = abort
    eta: callable = lambda seconds, text: None        # time-remaining estimate
    should_abort: callable = lambda: False


@dataclass
class ScanResult:
    session_dir: Path
    pass_clouds: list = field(default_factory=list)
    pass_feats: list = field(default_factory=list)
    view_poses: list = field(default_factory=list)     # (pass, view, T model<-depth camera)
    textured: object = None                            # texture.TexturedMesh
    pass_seconds: float = 0.0                          # per-pass processing (loop closure)
    texture_seconds: float = 0.0
    merged: o3d.geometry.PointCloud | None = None
    mesh: o3d.geometry.TriangleMesh | None = None


# ---------------------------------------------------------------------------
# session storage
# ---------------------------------------------------------------------------
class Session:
    def __init__(self, path: Path, meta: dict | None = None):
        self.path = Path(path)
        self.meta = meta or {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "passes": []}

    @classmethod
    def create(cls, root: str) -> "Session":
        p = Path(root) / time.strftime("scan_%Y%m%d_%H%M%S")
        p.mkdir(parents=True, exist_ok=True)
        return cls(p)

    @classmethod
    def open(cls, path) -> "Session":
        path = Path(path)
        return cls(path, json.loads((path / "session.json").read_text()))

    def begin_pass(self, calib: TableCalibration, cfg: ScanConfig):
        self.meta["config"] = cfg.to_dict()
        self.meta["passes"].append({"calibration": calib.__dict__.copy(), "views": []})
        self.save_meta()

    def save_frame(self, pass_idx: int, view_idx: int, frame: Frame, angle: float):
        name = f"p{pass_idx}_v{view_idx:02d}.npz"
        arrays = dict(depth=np.round(frame.depth * 1e4).astype(np.uint16),  # 0.1 mm
                      color=frame.color)
        vm = {"file": name, "angle": angle, "intr": frame.intr.to_dict()}
        if frame.color_raw is not None:          # raw RGB image for texturing
            arrays["color_raw"] = frame.color_raw
            vm["cintr"] = frame.cintr.to_dict()
            vm["T_cd"] = np.asarray(frame.T_cd).tolist()
        np.savez_compressed(self.path / name, **arrays)
        self.meta["passes"][pass_idx]["views"].append(vm)
        self.save_meta()

    def load_frame(self, view: dict) -> Frame:
        d = np.load(self.path / view["file"])
        f = Frame(depth=d["depth"].astype(np.float32) * 1e-4, color=d["color"],
                  intr=Intrinsics.from_dict(view["intr"]), timestamp=0.0)
        if "color_raw" in d.files and "cintr" in view:
            f.color_raw = d["color_raw"]
            f.cintr = Intrinsics.from_dict(view["cintr"])
            f.T_cd = np.asarray(view["T_cd"], float)
        return f

    def save_meta(self):
        (self.path / "session.json").write_text(json.dumps(self.meta, indent=1))

    def save_results(self, res: ScanResult):
        for k, c in enumerate(res.pass_clouds):
            o3d.io.write_point_cloud(str(self.path / f"pass{k}_cloud.ply"), c)
        if res.merged is not None:
            o3d.io.write_point_cloud(str(self.path / "merged_cloud.ply"), res.merged)
        if res.mesh is not None and len(res.mesh.triangles):
            o3d.io.write_triangle_mesh(str(self.path / "mesh.ply"), res.mesh)


def export_mesh(mesh: o3d.geometry.TriangleMesh, path: str, units: str = "mm"):
    m = copy.deepcopy(mesh)
    if units == "mm":
        m.scale(1000.0, center=(0, 0, 0))
    m.compute_triangle_normals()
    m.compute_vertex_normals()
    ok = o3d.io.write_triangle_mesh(str(path), m, write_vertex_colors=True)
    if not ok:
        raise IOError(f"could not write {path}")


def export_cloud(pcd, path: str, units: str = "mm"):
    p = copy.deepcopy(pcd)
    if units == "mm":
        p.scale(1000.0, center=(0, 0, 0))
    if not o3d.io.write_point_cloud(str(path), p):
        raise IOError(f"could not write {path}")


def view_features(frame, calib, cfg):
    if not getattr(cfg, "use_texture", True) or not F.available():
        return None
    return F.extract(frame, calib, object_mask(frame.depth, frame.intr, calib, cfg))


def capture_noise_report(frame, calib, cfg):
    """Noise of a median-averaged capture, measured inside the scan volume."""
    st = frame.stats
    if "iqr" not in st:
        return ""
    vol = object_mask(frame.depth, frame.intr, calib, cfg)
    m = vol & (frame.depth > 0)
    if m.sum() < 50:
        return "no object pixels"
    sig = float(np.median(st["iqr"][m]) / 1.349)
    n = st["n"]
    return (f"{int(m.sum()):,} object px, frame-to-frame σ≈{sig*1000:.2f} mm → "
            f"median of {n} ≈ {1.2533 * sig / np.sqrt(n) * 1000:.2f} mm")


# ---------------------------------------------------------------------------
# merging passes + meshing
# ---------------------------------------------------------------------------
def reconstruct(regs, calibs, cfg: ScanConfig, cb: Callbacks, session: Session | None,
                res: "ScanResult"):
    """Flip alignment -> global refinement of all views -> fusion -> mesh -> texture."""
    pass_clouds = [r.fused() for r in regs]
    pass_feats = [r.pooled_features() for r in regs]
    res.pass_clouds, res.pass_feats = pass_clouds, pass_feats
    voxel = cfg.voxel_mm / 1000
    merged = copy.deepcopy(pass_clouds[0])
    merged_feats = pass_feats[0]
    transforms = [np.eye(4)]
    for k, c in enumerate(pass_clouds[1:], start=1):
        cb.status(f"Aligning flipped pass {k + 1} to the model...")
        fk = pass_feats[k]
        T, fit, rmse = align_clouds(c, merged, voxel, log=cb.log,
                                    feat_src=fk if len(fk) else None,
                                    feat_tgt=merged_feats if len(merged_feats) else None)
        if len(fk):
            ft = fk.transformed(T)
            merged_feats = F.ViewFeatures(np.vstack([merged_feats.pts, ft.pts]),
                                          np.vstack([merged_feats.des, ft.des]))
        if fit < 0.3:
            cb.log(f"WARNING: pass {k + 1} aligned poorly (overlap {fit*100:.0f}%). "
                   "Symmetric or featureless objects are hard to align after a flip.")
        transforms.append(T)
        merged += copy.deepcopy(c).transform(T)
        merged = clean_merged(merged, cfg)
    # every view with its pose in the model frame
    views, views_d, feats, poses, cam_pos, groups, ids = [], [], [], [], [], [], []
    for p, (r, Tp) in enumerate(zip(regs, transforms)):
        for v, vd, f, T, vid in zip(r.r.views, r.r.views_d, r.r.feats, r.r.poses, r.r.ids):
            views.append(v); views_d.append(vd); feats.append(f)
            poses.append(Tp @ T); cam_pos.append(calibs[p].camera_position())
            groups.append(p); ids.append(vid)
    keep = np.ones(len(views), bool)
    if getattr(cfg, "global_refine", True) and len(views) >= 6:
        cb.status("Global refinement of all views (both passes)...")
        poses, keep = global_refine(views_d, feats, poses, cam_pos, groups, voxel, log=cb.log,
                                    use_tex=bool(getattr(cfg, "use_texture", True)) and F.available())
    if getattr(cfg, "multiview_rounds", 3) > 0 and len(views) >= 6:
        cb.status("Multi-view ICP refinement...")
        idx = np.nonzero(keep)[0]
        refined = multiview_refine([views[i] for i in idx], [poses[i] for i in idx],
                                   [cam_pos[i] for i in idx], voxel=max(0.6 * voxel, 0.0005),
                                   rounds=int(cfg.multiview_rounds), log=cb.log)
        for i, T in zip(idx, refined):
            poses[i] = T
    if len(views) >= 6:
        merged = fuse_views(views, poses, keep, cfg.fuse_voxel_mm / 1000)
        merged = clean_merged(merged, cfg)
    if session is not None:
        session.meta["pass_transforms"] = [T.tolist() for T in transforms]
        session.meta["view_poses"] = [dict(pass_idx=int(g), view=int(i), keep=bool(k), T=T.tolist())
                                      for g, i, k, T in zip(groups, ids, keep, poses)]
        session.save_meta()
    res.view_poses = [(int(g), int(i), T @ calibs[g].T) for g, i, k, T in zip(groups, ids, keep, poses) if k]
    mesh = None
    # one pass: the base was never seen - it stands on the table, so close it flat
    flat_bottom = len(regs) == 1 and bool(getattr(cfg, "flat_bottom", True))
    if getattr(cfg, "mesh_method", "tsdf") == "tsdf" and session is not None:
        cb.status("Fusing depth frames (TSDF)...")
        try:
            def gen():
                for (g, vid, T) in res.view_poses:
                    vm = session.meta["passes"][g]["views"][vid]
                    fr = session.load_frame(vm)
                    yield fr, view_mask(fr, calibs[g], cfg), T
            pc = tsdf_fuse(gen(), (merged.get_min_bound(), merged.get_max_bound()), cfg, log=cb.log)
            if pc is not None:
                if flat_bottom:
                    pc = add_flat_bottom(pc, cfg, log=cb.log)
                cb.status("Building mesh (Poisson on the fused surface)...")
                mesh = build_mesh(pc, cfg, log=cb.log)
        except Exception as exc:
            cb.log(f"TSDF fusion failed ({exc}) - meshing the point cloud instead")
            mesh = None
    if mesh is None or len(mesh.triangles) == 0:
        cb.status("Building mesh (Poisson)...")
        mesh = build_mesh(add_flat_bottom(merged, cfg, log=cb.log) if flat_bottom else merged,
                          cfg, log=cb.log)
    mesh = smooth_mesh(mesh, int(getattr(cfg, "smooth_iters", 10)), log=cb.log)
    res.merged, res.mesh = merged, mesh
    if getattr(cfg, "texture", True) and session is not None and len(mesh.triangles):
        from . import texture as TX
        cb.status("Building texture map...")
        try:
            tt0 = time.time()
            res.textured = TX.build_texture(session, mesh, res.view_poses, cfg, log=cb.log,
                                            progress=cb.status)
            res.texture_seconds = time.time() - tt0
        except Exception as exc:
            import traceback
            traceback.print_exc()
            cb.log(f"Texture failed: {exc}")
    return res


def finish_pass(reg: PassRegistrar, calib: TableCalibration, cfg: ScanConfig, cb: Callbacks,
                learn=True):
    cb.status("Optimising poses (loop closure)...")
    reg.optimize()
    new_calib = calib
    if reg.r.sign:
        new_calib = calib.copy()
        new_calib.rotation_sign = reg.r.sign
    if learn and cfg.auto_refine_axis and len(reg.r.poses) >= 6:
        new_calib = refine_calibration(new_calib, reg.r.poses, reg.r.angles, log=cb.log)
    return new_calib


# ---------------------------------------------------------------------------
# live scan
# ---------------------------------------------------------------------------
class Scanner:
    def __init__(self, camera, turntable, calib: TableCalibration, cfg: ScanConfig,
                 cb: Callbacks, calib_file: Path = CALIBRATION_FILE):
        self.camera, self.tt, self.calib, self.cfg, self.cb = camera, turntable, calib, cfg, cb
        self.calib_file = calib_file

    def _check(self):
        if self.cb.should_abort():
            raise ScanAborted()

    def run(self) -> ScanResult:
        cfg, cb = self.cfg, self.cb
        session = Session.create(cfg.output_dir)
        cb.log(f"Session folder: {session.path}")
        res = ScanResult(session_dir=session.path)
        n = int(cfg.views_per_pass)
        step = 360.0 / n
        total = n * cfg.passes
        calib = self.calib
        regs, calibs = [], []
        view_times: list[float] = []
        for p in range(cfg.passes):
            if p > 0:
                cb.status(f"Flip the object, then press Continue (pass {p + 1}/{cfg.passes})")
                if not cb.wait_for_flip(p, cfg.passes):
                    raise ScanAborted()
                if hasattr(self.tt, "simulate_flip"):
                    self.tt.simulate_flip()
            session.begin_pass(calib, cfg)
            reg = PassRegistrar(calib, cfg, log=cb.log)
            t0 = time.time()
            for k in range(n):
                self._check()
                # time remaining: measured seconds per view so far (or a first
                # guess from the settings), plus the processing after each pass
                done = p * n + k
                if view_times:
                    per_view = float(np.median(view_times[-8:]))
                else:
                    per_view = (cfg.settle_s + (cfg.avg_frames + 3) / max(getattr(self.camera, "fps", 15), 1)
                                + 360.0 / n / 12.0 + 0.5)
                remaining_capture = per_view * (total - done)
                processing = _processing_estimate(total, cfg)
                flips_left = cfg.passes - 1 - p
                cb.eta(remaining_capture + processing,
                       f"~{_fmt(remaining_capture)} scanning + ~{_fmt(processing)} processing"
                       + (f", {flips_left} flip(s) to do" if flips_left else ""))
                tv0 = time.time()
                if k > 0:
                    cb.status(f"Pass {p + 1}/{cfg.passes}: rotating to {k * step:.0f} deg")
                    self.tt.rotate(step)
                time.sleep(cfg.settle_s)
                self._check()
                cb.status(f"Pass {p + 1}/{cfg.passes}: capturing view {k + 1}/{n}")
                frame = self.camera.capture_averaged(int(cfg.avg_frames))
                msg = capture_noise_report(frame, calib, cfg)
                if msg:
                    cb.log(f"  view {k + 1}: {msg}")
                session.save_frame(p, k, frame, k * step)
                pcd = frame_to_view(frame, calib, cfg)
                if pcd is None:
                    cb.log(f"  view {k + 1}: nothing inside the scan volume - skipped")
                else:
                    reg.add_view(pcd, k * step, view_features(frame, calib, cfg), view_id=k)
                    cb.preview(reg.r.model)
                cb.progress(p * n + k + 1, total)
                view_times.append(time.time() - tv0)
            self.tt.rotate(step)           # back to the start position
            cb.log(f"Pass {p + 1} captured in {time.time() - t0:.0f} s")
            if len(reg.r.views) < 3:
                raise RuntimeError("Too few views contained the object - check the calibration "
                                   "and that the object is on the turntable")
            capture_calib = calib
            tp = time.time()
            calib = finish_pass(reg, calib, cfg, cb)
            res.pass_seconds += time.time() - tp
            regs.append(reg)
            calibs.append(capture_calib)
            session.meta["passes"][p]["poses"] = [T.tolist() for T in reg.r.poses]
            session.meta["passes"][p]["learned_calibration"] = calib.__dict__.copy()
            session.save_meta()
            if calib is not self.calib:
                calib.save(self.calib_file)
                self.calib = calib
            cb.preview(reg.fused())
        cb.eta(_processing_estimate(total, cfg), "processing")
        t_proc = time.time()
        reconstruct(regs, calibs, cfg, cb, session, res)
        _learn_processing_time(total, time.time() - t_proc + res.pass_seconds,
                               res.texture_seconds)
        session.save_results(res)
        cb.eta(0, "")
        cb.status("Done")
        return res


TIMING_FILE = CALIBRATION_FILE.with_name("timing.json")


def _processing_estimate(n_views, cfg):
    """Seconds for the processing after capture, learned from the last scans
    on this PC (falls back to a conservative guess)."""
    try:
        t = json.loads(TIMING_FILE.read_text())
        per_view = float(t["per_view"])
        tex = float(t.get("texture", 40))
    except Exception:
        per_view, tex = 4.0, 60.0
    return per_view * n_views + 20 + (tex if getattr(cfg, "texture", True) else 0)


def _learn_processing_time(n_views, seconds, tex_seconds):
    try:
        old = json.loads(TIMING_FILE.read_text()) if TIMING_FILE.exists() else {}
        pv = max(seconds - tex_seconds - 20, 1) / max(n_views, 1)
        new = {"per_view": 0.5 * pv + 0.5 * old.get("per_view", pv),
               "texture": tex_seconds if tex_seconds > 0 else old.get("texture", 40)}
        TIMING_FILE.parent.mkdir(parents=True, exist_ok=True)
        TIMING_FILE.write_text(json.dumps(new))
    except Exception:
        pass


def _fmt(sec):
    sec = int(round(max(sec, 0)))
    return f"{sec // 60}:{sec % 60:02d}"


def reprocess(session_path, cfg: ScanConfig, cb: Callbacks) -> ScanResult:
    """Re-run segmentation/registration/meshing on a saved session."""
    session = Session.open(session_path)
    res = ScanResult(session_dir=session.path)
    total = sum(len(p["views"]) for p in session.meta["passes"])
    done = 0
    regs, calibs = [], []
    for p, pm in enumerate(session.meta["passes"]):
        calib = TableCalibration()
        calib.__dict__.update(pm["calibration"])
        learned = pm.get("learned_calibration")
        if learned and not calib.rotation_sign:
            calib.rotation_sign = learned.get("rotation_sign", 0)
        reg = PassRegistrar(calib, cfg, log=cb.log)
        for k, v in enumerate(pm["views"]):
            if cb.should_abort():
                raise ScanAborted()
            cb.status(f"Reprocessing pass {p + 1}, view {k + 1}/{len(pm['views'])}")
            frame = session.load_frame(v)
            pcd = frame_to_view(frame, calib, cfg)
            if pcd is not None:
                reg.add_view(pcd, v["angle"], view_features(frame, calib, cfg), view_id=k)
                cb.preview(reg.r.model)
            done += 1
            cb.progress(done, total)
        finish_pass(reg, calib, cfg, cb, learn=False)
        regs.append(reg)
        calibs.append(calib)
    reconstruct(regs, calibs, cfg, cb, session, res)
    session.save_results(res)
    cb.status("Done")
    return res

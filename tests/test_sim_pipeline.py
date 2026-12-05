"""End-to-end scan on the simulated D415 + turntable, checked against ground truth.

Run:  uv run pytest -s tests/test_sim_pipeline.py      (~1-2 min)
"""
import tempfile
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from open3dscan.config import ScanConfig
from open3dscan.geometry import calibrate_table
from open3dscan.scanner import Callbacks, Scanner, reprocess
from open3dscan.sim import SimCamera, SimTurntable, SimWorld


def project(world, p):
    pc = world.R_wc.T @ (np.asarray(p) - world.cam_pos)
    i = world.intr
    return int(i.fx * pc[0] / pc[2] + i.cx), int(i.fy * pc[1] / pc[2] + i.cy)


def surface_error(mesh, world, T_obj_true0, calib):
    """mesh (estimated table frame) vs GT object at view 0 -> (acc mm, completeness)."""
    gt = o3d.geometry.TriangleMesh(world.obj_mesh)
    # GT object, true table frame -> camera -> estimated table frame
    T_cam_true = np.eye(4)
    T_cam_true[:3, :3] = world.R_wc.T
    T_cam_true[:3, 3] = -world.R_wc.T @ world.cam_pos
    gt.transform(calib.T @ T_cam_true @ T_obj_true0)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(gt))
    v = np.asarray(mesh.vertices, dtype=np.float32)
    d = scene.compute_distance(o3d.core.Tensor(v)).numpy()
    s2 = o3d.t.geometry.RaycastingScene()
    s2.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    g = np.asarray(gt.sample_points_uniformly(20000).points, dtype=np.float32)
    # keep only GT points visible from outside (drops faces hidden inside the
    # overlapping primitives the test object is built from)
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(150, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    vis = np.zeros(len(g), bool)
    for dvec in dirs.astype(np.float32):
        rays = np.c_[g + dvec * 0.5, np.repeat(-dvec[None], len(g), 0)]
        t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        vis |= np.abs(t - 0.5) < 1e-4
    g = g[vis]
    d2 = s2.compute_distance(o3d.core.Tensor(g)).numpy()
    return float(np.median(d) * 1000), float(np.percentile(d, 95) * 1000), float(np.mean(d2 < 0.002))


def test_full_scan():
    world = SimWorld(seed=3)
    cam = SimCamera(world).start()
    tt = SimTurntable(world, speed_dps=3000)
    T_obj0 = world.object_to_table().copy()
    try:
        f = cam.capture_averaged(8)
        calib = calibrate_table(f.depth, f.intr, project(world, (0.0, 0.075, 0.0)))
        assert abs(calib.radius - world.TABLE_R) < 0.003
        cfg = ScanConfig(views_per_pass=24, passes=2, settle_s=0.05, avg_frames=4,
                         output_dir=tempfile.mkdtemp(), texture_size=2048)
        logs = []
        cb = Callbacks(log=lambda m: (logs.append(m), print(m)))
        t0 = time.time()
        res = Scanner(cam, tt, calib, cfg, cb, calib_file=Path(cfg.output_dir) / "calib.json").run()
        print(f"scan+reconstruction took {time.time() - t0:.0f} s")
    finally:
        cam.stop()
    med, p95, comp = surface_error(res.mesh, world, T_obj0, calib)
    print(f"accuracy: median {med:.2f} mm, 95% {p95:.2f} mm; completeness(<2mm) {comp*100:.1f}%")
    assert med < 0.6 and p95 < 2.0
    assert comp > 0.93
    assert res.textured is not None and Path(res.textured.files["glb"]).exists()
    # reprocess the saved session
    res2 = reprocess(res.session_dir, cfg, Callbacks(log=print))
    med2, _, comp2 = surface_error(res2.mesh, world, T_obj0, calib)
    print(f"reprocess: median {med2:.2f} mm, completeness {comp2*100:.1f}%")
    assert med2 < 0.6 and comp2 > 0.93


class SlippingTurntable(SimTurntable):
    """Turntable on which the object slips once, after the 8th step."""

    def __init__(self, world, **kw):
        super().__init__(world, **kw)
        self.steps = 0

    def rotate(self, degrees):
        super().rotate(degrees)
        self.steps += 1
        if self.steps == 8:
            self.world.nudge(0.004, -0.002, 5.0)


def test_object_slip():
    world = SimWorld(seed=5)
    cam = SimCamera(world).start()
    tt = SlippingTurntable(world, speed_dps=3000)
    T_obj0 = world.object_to_table().copy()
    try:
        f = cam.capture_averaged(6)
        calib = calibrate_table(f.depth, f.intr, project(world, (0.0, 0.075, 0.0)))
        cfg = ScanConfig(views_per_pass=24, passes=1, settle_s=0.05, avg_frames=4,
                         output_dir=tempfile.mkdtemp(), texture=False)
        logs = []
        cb = Callbacks(log=lambda m: (logs.append(m), print(m)))
        res = Scanner(cam, tt, calib, cfg, cb, calib_file=Path(cfg.output_dir) / "calib.json").run()
    finally:
        cam.stop()
    assert any("object moved" in m and "view 8" in m for m in logs), "slip not detected"
    assert sum("object moved on the table" in m for m in logs) <= 2, "false motion detections"
    med, p95, comp = surface_error(res.mesh, world, T_obj0, calib)
    print(f"slip test: median {med:.2f} mm, 95% {p95:.2f} mm, completeness {comp*100:.1f}%")
    assert med < 0.6 and p95 < 2.0


def test_single_pass_flat_bottom():
    world = SimWorld(seed=4)
    cam = SimCamera(world).start()
    tt = SimTurntable(world, speed_dps=3000)
    T_obj0 = world.object_to_table().copy()
    try:
        f = cam.capture_averaged(6)
        calib = calibrate_table(f.depth, f.intr, project(world, (0.0, 0.075, 0.0)))
        cfg = ScanConfig(views_per_pass=24, passes=1, settle_s=0.05, avg_frames=4,
                         output_dir=tempfile.mkdtemp(), texture_size=2048)
        logs = []
        cb = Callbacks(log=lambda m: (logs.append(m), print(m)))
        res = Scanner(cam, tt, calib, cfg, cb, calib_file=Path(cfg.output_dir) / "calib.json").run()
    finally:
        cam.stop()
    assert any("Flat bottom" in m for m in logs)
    assert not any("FLIP" in m for m in logs)
    V = np.asarray(res.mesh.vertices)
    # base must sit flat on the table (z ~ 0), not bulge below it
    assert V[:, 2].min() > -0.0015, V[:, 2].min()
    med, p95, comp = surface_error(res.mesh, world, T_obj0, calib)
    print(f"single pass: median {med:.2f} mm, 95% {p95:.2f} mm, completeness {comp*100:.1f}%, "
          f"watertight={res.mesh.is_watertight()}")
    assert med < 0.6 and comp > 0.9
    assert res.textured is not None


if __name__ == "__main__":
    test_object_slip()
    test_full_scan()

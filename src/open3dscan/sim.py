"""Simulated D415 + turntable (ray-cast synthetic scene) for testing without hardware."""
from __future__ import annotations

import threading
import time

import numpy as np
import open3d as o3d

from .camera import CameraBase, Frame
from .geometry import Intrinsics, rz


def _look_at(pos, target, up=(0, 0, 1)):
    z = np.asarray(target, float) - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.c_[x, y, z]          # camera axes in world coords


def make_test_object() -> o3d.geometry.TriangleMesh:
    """Asymmetric object resting on z = 0 (local frame, metres)."""
    box = o3d.geometry.TriangleMesh.create_box(0.06, 0.04, 0.07)
    box.translate((-0.03, -0.02, 0.0))
    sph = o3d.geometry.TriangleMesh.create_sphere(0.022, resolution=40)
    sph.translate((0.012, 0.008, 0.085))
    cyl = o3d.geometry.TriangleMesh.create_cylinder(0.011, 0.05, resolution=40)
    cyl.rotate(o3d.geometry.get_rotation_matrix_from_xyz((0, np.pi / 2, 0)), center=(0, 0, 0))
    cyl.translate((-0.045, 0.0, 0.025))
    wedge = o3d.geometry.TriangleMesh.create_box(0.02, 0.025, 0.02)
    wedge.translate((0.03, -0.01, 0.0))
    m = box + sph + cyl + wedge
    m.compute_vertex_normals()
    return m


class SimWorld:
    TABLE_R = 0.11
    TABLE_H = 0.035

    def __init__(self, width=640, height=480, seed=0, scale_err=1.02, direction=-1):
        self.rng = np.random.default_rng(seed)
        self.intr = Intrinsics(width, height, 0.96 * width, 0.96 * width, width / 2 - 0.5, height / 2 - 0.5)
        self.cam_pos = np.array([0.0, 0.42, 0.26])
        self.R_wc = _look_at(self.cam_pos, (0.0, 0.0, 0.04))
        self.scale_err = scale_err
        self.direction = direction
        self.angle = 0.0                       # true table angle, deg
        self.obj_mesh = make_test_object()
        self.obj_pose = np.eye(4)
        self.obj_pose[:3, 3] = (0.004, -0.006, 0.0)
        self.lock = threading.Lock()
        table = o3d.geometry.TriangleMesh.create_cylinder(self.TABLE_R, self.TABLE_H, resolution=120)
        table.translate((0, 0, -self.TABLE_H / 2))
        desk = o3d.geometry.TriangleMesh.create_box(1.2, 1.2, 0.02)
        desk.translate((-0.6, -0.6, -self.TABLE_H - 0.02))
        wall = o3d.geometry.TriangleMesh.create_box(1.2, 0.02, 0.8)
        wall.translate((-0.6, -0.35, -self.TABLE_H))
        self.static = [(table, (70, 70, 72)), (desk, (150, 112, 74)), (wall, (200, 200, 195))]
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        d_cam = np.stack([(u - self.intr.cx) / self.intr.fx, (v - self.intr.cy) / self.intr.fy,
                          np.ones_like(u, float)], -1).reshape(-1, 3)
        self.dirs = (d_cam @ self.R_wc.T).astype(np.float32)

    # ground truth: object (local) -> table frame at the current angle
    def object_to_table(self) -> np.ndarray:
        return rz(self.angle) @ self.obj_pose

    def rotate_cmd(self, deg):
        with self.lock:
            self.angle += self.direction * self.scale_err * deg

    def flip(self):
        """Lay the object on another side, slightly off-centre."""
        with self.lock:
            Tcur = self.object_to_table()
            Rf = o3d.geometry.get_rotation_matrix_from_xyz(
                (np.pi / 2, 0, self.rng.uniform(0, 2 * np.pi)))
            Rn = Rf @ Tcur[:3, :3]
            P = np.asarray(self.obj_mesh.vertices) @ Rn.T
            Tnew = np.eye(4)
            Tnew[:3, :3] = Rn
            Tnew[:3, 3] = (-P[:, 0].mean() + 0.006, -P[:, 1].mean() - 0.004, -P[:, 2].min())
            self.obj_pose = rz(-self.angle) @ Tnew

    def nudge(self, dx=0.004, dy=-0.002, dyaw_deg=5.0):
        """Simulate the object slipping on the turntable."""
        with self.lock:
            Tcur = self.object_to_table()
            M = rz(dyaw_deg)
            M[:3, 3] = (dx, dy, 0)
            # rotate about the object's own centre, then shift
            c = np.asarray(self.obj_mesh.vertices) @ Tcur[:3, :3].T + Tcur[:3, 3]
            ctr = c.mean(axis=0)
            C1, C2 = np.eye(4), np.eye(4)
            C1[:3, 3], C2[:3, 3] = -ctr, ctr
            Tnew = C2 @ M @ C1 @ Tcur
            self.obj_pose = rz(-self.angle) @ Tnew

    def render(self, noise=True):
        with self.lock:
            Tobj = self.object_to_table()
        scene = o3d.t.geometry.RaycastingScene()
        colors = []
        for mesh, col in self.static:
            scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
            colors.append(col)
        om = o3d.geometry.TriangleMesh(self.obj_mesh)
        om.transform(Tobj)
        obj_id = scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(om))
        rays = np.c_[np.repeat(self.cam_pos[None].astype(np.float32), len(self.dirs), 0), self.dirs]
        ans = scene.cast_rays(o3d.core.Tensor(rays))
        t = ans["t_hit"].numpy()
        gid = ans["geometry_ids"].numpy()
        nrm = ans["primitive_normals"].numpy()
        hit = np.isfinite(t) & (t < 3.0)
        depth = np.where(hit, t, 0).astype(np.float32)
        # colours: lambert shading x base colour, object gets a stripe texture
        dn = self.dirs / np.linalg.norm(self.dirs, axis=1, keepdims=True)
        shade = 0.35 + 0.65 * np.abs(np.sum(nrm * dn, axis=1))
        base = np.zeros((len(t), 3))
        for i, col in enumerate(colors):
            base[gid == i] = col
        isobj = hit & (gid == obj_id)
        if isobj.any():
            pw = self.cam_pos + self.dirs[isobj] * t[isobj, None]
            pl = (pw - Tobj[:3, 3]) @ Tobj[:3, :3]
            stripe = (np.floor(pl[:, 2] * 60) + np.floor(pl[:, 0] * 40)) % 2
            base[isobj] = np.where(stripe[:, None] > 0, (220, 60, 40), (240, 210, 80))
        rgb = np.clip(base * shade[:, None], 0, 255).astype(np.uint8)
        rgb[~hit] = 20
        h, w = self.intr.height, self.intr.width
        depth = depth.reshape(h, w)
        if noise:
            sigma = 0.0007 * (depth / 0.4) ** 2
            depth = depth + self.rng.normal(0, 1, depth.shape).astype(np.float32) * sigma
            depth = np.round(depth / 1e-4) * 1e-4
            depth[self.rng.random(depth.shape) < 0.01] = 0
            depth[~hit.reshape(h, w)] = 0
        return depth.astype(np.float32), rgb.reshape(h, w, 3)


class SimCamera(CameraBase):
    name = "Simulated D415"

    def __init__(self, world: SimWorld):
        super().__init__()
        self.world = world
        self.intr = world.intr
        self.device_name = "Simulated D415 (ray-cast scene)"

    def _open(self):
        pass

    fps = 20.0

    def _grab(self):
        time.sleep(0.03)
        d, c = self.world.render()
        cap = self._capture_state()
        return Frame(depth=d, color=c, intr=self.intr, timestamp=time.time()), \
            (d.copy() if cap is not None else None)

    def _close(self):
        pass


class SimTurntable:
    def __init__(self, world: SimWorld, speed_dps=60.0):
        self.world = world
        self.speed = speed_dps
        self.name = "Simulated turntable"

    def connect(self):
        return self

    def rotate(self, degrees):
        time.sleep(abs(degrees) / self.speed)
        self.world.rotate_cmd(degrees)

    def simulate_flip(self):
        self.world.flip()

    def close(self):
        pass

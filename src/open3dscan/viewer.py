"""3D viewer (pyqtgraph OpenGL) for point clouds and meshes. Units shown: mm."""
from __future__ import annotations

import numpy as np
from PySide6.QtGui import QVector3D
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

try:
    import pyqtgraph.opengl as gl
    _GL_OK = True
except Exception as _exc:  # pragma: no cover
    gl = None
    _GL_OK = False


class Viewer3D(QWidget):
    MAX_POINTS = 300_000
    MAX_TRIS = 400_000

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.view = None
        self._items = []
        self._table_items = []
        self._fitted = False
        if _GL_OK:
            try:
                self.view = gl.GLViewWidget()
                self.view.setBackgroundColor((28, 29, 33))
                lay.addWidget(self.view)
                grid = gl.GLGridItem()
                grid.setSize(300, 300)
                grid.setSpacing(10, 10)
                grid.setColor((80, 80, 90, 120))
                self.view.addItem(grid)
                self.view.setCameraPosition(distance=450, elevation=28, azimuth=-90)
            except Exception as exc:
                self.view = None
                lay.addWidget(QLabel(f"3D view unavailable: {exc}"))
        else:
            lay.addWidget(QLabel("3D view unavailable (pyqtgraph.opengl / PyOpenGL missing)"))

    # ------------------------------------------------------------------
    def set_table(self, radius_m: float | None, working_radius_m: float | None = None):
        if self.view is None:
            return
        for it in self._table_items:
            self.view.removeItem(it)
        self._table_items = []
        if not radius_m:
            return
        t = np.linspace(0, 2 * np.pi, 181)
        for r, col in ((radius_m, (0.3, 0.8, 1.0, 0.9)), (working_radius_m, (0.3, 1.0, 0.4, 0.5))):
            if not r:
                continue
            pts = np.c_[np.cos(t) * r, np.sin(t) * r, np.zeros_like(t)] * 1000
            it = gl.GLLinePlotItem(pos=pts, color=col, width=1.5, antialias=True)
            self.view.addItem(it)
            self._table_items.append(it)
        ax = gl.GLLinePlotItem(pos=np.array([[0, 0, 0], [0, 0, 60.0]]), color=(1, 0.6, 0.2, 0.8), width=2)
        self.view.addItem(ax)
        self._table_items.append(ax)

    def clear(self):
        if self.view is None:
            return
        for it in self._items:
            self.view.removeItem(it)
        self._items = []

    def show_points(self, points: np.ndarray, colors: np.ndarray | None = None, fit=False):
        if self.view is None or points is None or len(points) == 0:
            return
        if len(points) > self.MAX_POINTS:
            idx = np.random.default_rng(0).choice(len(points), self.MAX_POINTS, replace=False)
            points = points[idx]
            colors = colors[idx] if colors is not None and len(colors) else colors
        pos = (points * 1000).astype(np.float32)
        if colors is None or len(colors) != len(points):
            rgba = np.tile([0.85, 0.85, 0.9, 1.0], (len(points), 1))
        else:
            rgba = np.c_[colors, np.ones(len(colors))]
        self.clear()
        it = gl.GLScatterPlotItem(pos=pos, color=rgba.astype(np.float32), size=2.0, pxMode=True)
        it.setGLOptions("opaque")
        self.view.addItem(it)
        self._items.append(it)
        if fit or not self._fitted:
            self._fit(pos)

    def show_mesh(self, mesh, fit=True):
        if self.view is None or mesh is None or len(mesh.triangles) == 0:
            return
        m = mesh
        if len(m.triangles) > self.MAX_TRIS:
            m = m.simplify_quadric_decimation(self.MAX_TRIS)
        m.compute_vertex_normals()
        V = (np.asarray(m.vertices) * 1000).astype(np.float32)
        F = np.asarray(m.triangles).astype(np.int32)
        N = np.nan_to_num(np.asarray(m.vertex_normals))
        if m.has_vertex_colors():
            base = np.asarray(m.vertex_colors)
        else:
            base = np.tile([0.78, 0.78, 0.82], (len(V), 1))
        # baked two-light shading (works on every GPU / driver)
        L1 = np.array([0.3, 0.6, 0.75]); L1 /= np.linalg.norm(L1)
        L2 = np.array([-0.5, -0.4, 0.3]); L2 /= np.linalg.norm(L2)
        shade = 0.28 + 0.62 * np.clip(N @ L1, 0, 1) + 0.25 * np.clip(N @ L2, 0, 1)
        C = np.c_[np.clip(base * shade[:, None], 0, 1), np.ones(len(V))].astype(np.float32)
        md = gl.MeshData(vertexes=V, faces=F, vertexColors=C)
        self.clear()
        it = gl.GLMeshItem(meshdata=md, smooth=True, shader=None, computeNormals=False,
                           glOptions="opaque")
        self.view.addItem(it)
        self._items.append(it)
        if fit:
            self._fit(V)

    def _fit(self, pos):
        lo, hi = pos.min(axis=0), pos.max(axis=0)
        c = (lo + hi) / 2
        ext = float(np.linalg.norm(hi - lo))
        self.view.opts["center"] = QVector3D(float(c[0]), float(c[1]), float(c[2]))
        self.view.setCameraPosition(distance=max(ext * 1.8, 80))
        self._fitted = True

    def reset_view(self):
        if self.view is not None:
            self.view.opts["center"] = QVector3D(0, 0, 40)
            self.view.setCameraPosition(distance=450, elevation=28, azimuth=-90)

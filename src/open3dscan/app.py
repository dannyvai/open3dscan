"""open3dscan - PySide6 GUI for a RealSense D415 + HP turntable 3D scanner."""
from __future__ import annotations

import argparse
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import (QAction, QColor, QFont, QImage, QKeySequence, QPainter, QPalette,
                           QPen, QShortcut)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
                               QVBoxLayout, QWidget)

from .camera import FilterOptions
from .config import CALIBRATION_FILE, ScanConfig
from .geometry import CalibrationError, TableCalibration, calibrate_table, transform_points
from .pipeline import object_mask, working_radius
from .scanner import Callbacks, ScanAborted, Scanner, export_cloud, export_mesh, reprocess
from .viewer import Viewer3D

RESOLUTIONS = ["1280x720", "848x480", "640x480"]
FPS_CHOICES = ["6", "15", "30"]
PRESETS = ["Default", "High Accuracy", "High Density", "Medium Density"]


# ---------------------------------------------------------------------------
# camera image widget
# ---------------------------------------------------------------------------
class ImageView(QWidget):
    clicked = Signal(int, int)        # image pixel coords

    def __init__(self, parent=None):
        super().__init__(parent)
        self._img: QImage | None = None
        self._rect = QRectF()
        self.overlay_circle: np.ndarray | None = None   # Nx2 image coords
        self.click_mode = False
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

    def set_image(self, img: QImage):
        self._img = img
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(18, 18, 20))
        if self._img is None:
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignCenter, "No camera - press Connect")
            return
        iw, ih = self._img.width(), self._img.height()
        s = min(self.width() / iw, self.height() / ih)
        w, h = iw * s, ih * s
        self._rect = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(self._rect, self._img)
        if self.overlay_circle is not None and len(self.overlay_circle):
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor(80, 200, 255), 2))
            pts = [QPointF(self._rect.x() + x * s, self._rect.y() + y * s) for x, y in self.overlay_circle]
            for a, b in zip(pts, pts[1:]):
                p.drawLine(a, b)
        if self.click_mode:
            p.setPen(QPen(QColor(255, 170, 40), 4))
            p.drawRect(self._rect.adjusted(2, 2, -2, -2))

    def mousePressEvent(self, ev):
        if self._img is None or not self._rect.contains(ev.position()):
            return
        s = self._rect.width() / self._img.width()
        u = int((ev.position().x() - self._rect.x()) / s)
        v = int((ev.position().y() - self._rect.y()) / s)
        self.clicked.emit(u, v)

    def setCursorForMode(self):
        self.setCursor(Qt.CrossCursor if self.click_mode else Qt.ArrowCursor)


# ---------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------
class Worker(QObject):
    log = Signal(str)
    status = Signal(str)
    progress = Signal(int, int)
    preview = Signal(object)          # (points, colors)
    need_flip = Signal(int, int)
    eta = Signal(float, str)
    done = Signal(object)
    failed = Signal(str)
    aborted = Signal()

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.abort_flag = threading.Event()
        self.flip_event = threading.Event()

    def callbacks(self) -> Callbacks:
        def preview(pcd):
            self.preview.emit((np.asarray(pcd.points).copy(), np.asarray(pcd.colors).copy()))

        def wait_for_flip(pass_idx, total):
            self.flip_event.clear()
            self.need_flip.emit(pass_idx, total)
            while not self.flip_event.wait(0.1):
                if self.abort_flag.is_set():
                    return False
            return not self.abort_flag.is_set()

        return Callbacks(log=self.log.emit, status=self.status.emit,
                         progress=self.progress.emit, preview=preview,
                         wait_for_flip=wait_for_flip, should_abort=self.abort_flag.is_set,
                         eta=lambda sec, text: self.eta.emit(float(sec), text))

    @Slot()
    def run(self):
        try:
            self.done.emit(self.fn(self.callbacks()))
        except ScanAborted:
            self.aborted.emit()
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# main window
# ---------------------------------------------------------------------------
BANNER_STYLES = {
    "idle": "background:#2b2d33; color:#e6e6e6;",
    "busy": "background:#1d4f91; color:white;",
    "action": "background:#e08a00; color:black;",
    "ok": "background:#2e7d32; color:white;",
    "error": "background:#b3261e; color:white;",
}


class MainWindow(QMainWindow):
    def __init__(self, sim=False):
        super().__init__()
        self.setWindowTitle("open3dscan - RealSense D415 + HP turntable")
        self.resize(1500, 900)
        self.cfg = ScanConfig.load()
        self.calib: TableCalibration | None = (TableCalibration.load(self._calib_path_for(sim=True))
                                               if sim else None)
        self.camera = None
        self.turntable = None
        self.world = None
        self.result = None
        self.thread: QThread | None = None
        self.worker: Worker | None = None
        self._last_ts = 0.0
        self._build_ui(sim)
        self._load_cfg_into_ui()
        self._update_calib_label()
        self._set_banner("Connect the camera and turntable to start.", "idle")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_preview)
        self.timer.start(66)
        self.eta_timer = QTimer(self)
        self.eta_timer.timeout.connect(self._tick_eta)
        self.eta_timer.start(1000)
        self._update_buttons()

    # ------------------------------------------------------------------ UI
    def _build_ui(self, sim):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        self.banner = QLabel()
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.setWordWrap(True)
        f = QFont()
        f.setPointSize(15)
        f.setBold(True)
        self.banner.setFont(f)
        self.banner.setMinimumHeight(56)
        root.addWidget(self.banner)

        main_split = QSplitter(Qt.Horizontal)
        root.addWidget(main_split, 1)

        # ---- left control panel
        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(0, 0, 0, 0)

        g = QGroupBox("Hardware")
        fl = QFormLayout(g)
        self.cb_source = QComboBox()
        self.cb_source.addItems(["RealSense (D415 / D435)", "Simulator"])
        if sim:
            self.cb_source.setCurrentIndex(1)
        fl.addRow("Camera", self.cb_source)
        row = QHBoxLayout()
        self.cb_device = QComboBox()
        self.cb_device.setToolTip("Which RealSense to use when several are connected")
        self.cb_device.currentIndexChanged.connect(self._device_changed)
        b = QPushButton("↻")
        b.setFixedWidth(32)
        b.clicked.connect(self._refresh_devices)
        row.addWidget(self.cb_device, 1)
        row.addWidget(b)
        fl.addRow("Device", row)
        row = QHBoxLayout()
        self.cb_res = QComboBox()
        self.cb_res.addItems(RESOLUTIONS)
        self.cb_fps = QComboBox()
        self.cb_fps.addItems(FPS_CHOICES)
        self.cb_fps.setToolTip("6 fps: fewer USB drops, longer exposure settles")
        row.addWidget(self.cb_res, 1)
        row.addWidget(QLabel("@"))
        row.addWidget(self.cb_fps)
        row.addWidget(QLabel("fps"))
        fl.addRow("Depth", row)
        self.cb_cres = QComboBox()
        self.cb_cres.addItems(["1280x720", "1920x1080"])
        self.cb_cres.setToolTip("RGB stream resolution - feeds the texture map")
        fl.addRow("Colour", self.cb_cres)
        self.cb_preset = QComboBox()
        self.cb_preset.addItems(PRESETS)
        fl.addRow("Depth preset", self.cb_preset)
        row = QHBoxLayout()
        self.le_json = QLineEdit()
        self.le_json.setPlaceholderText("optional RealSense Viewer .json")
        b = QPushButton("…")
        b.setFixedWidth(32)
        b.clicked.connect(self._browse_json)
        row.addWidget(self.le_json, 1)
        row.addWidget(b)
        fl.addRow("Preset JSON", row)
        row = QHBoxLayout()
        self.cb_port = QComboBox()
        self.cb_port.setEditable(True)
        btn_ref = QPushButton("↻")
        btn_ref.setFixedWidth(32)
        btn_ref.clicked.connect(self._refresh_ports)
        row.addWidget(self.cb_port, 1)
        row.addWidget(btn_ref)
        fl.addRow("Turntable port", row)
        row = QHBoxLayout()
        self.le_driver = QLineEdit()
        b = QPushButton("…")
        b.setFixedWidth(32)
        b.clicked.connect(lambda: self._browse_dir(self.le_driver))
        row.addWidget(self.le_driver, 1)
        row.addWidget(b)
        fl.addRow("Driver folder", row)
        self.btn_connect = QPushButton("Connect")
        self.btn_connect.clicked.connect(self._toggle_connect)
        fl.addRow(self.btn_connect)
        self.lbl_hw = QLabel("not connected")
        self.lbl_hw.setWordWrap(True)
        fl.addRow(self.lbl_hw)
        pl.addWidget(g)

        g = QGroupBox("Turntable calibration")
        vl = QVBoxLayout(g)
        self.btn_calib = QPushButton("Calibrate turntable (click on its top)")
        self.btn_calib.clicked.connect(self._start_calibration)
        vl.addWidget(self.btn_calib)
        self.btn_test_rot = QPushButton("Test: rotate 30°")
        self.btn_test_rot.clicked.connect(lambda: self._test_rotate(30))
        vl.addWidget(self.btn_test_rot)
        self.lbl_calib = QLabel()
        self.lbl_calib.setWordWrap(True)
        vl.addWidget(self.lbl_calib)
        pl.addWidget(g)

        g = QGroupBox("Scan")
        fl = QFormLayout(g)
        self.sp_views = self._spin(4, 120, 1)
        fl.addRow("Views per turn", self.sp_views)
        self.cb_passes = QComboBox()
        self.cb_passes.addItems(["1 pass - single turn, no flip", "2 passes - flip once",
                                 "3 passes - flip twice"])
        self.cb_passes.setToolTip("A flip lets the camera see the underside. Without it the base "
                                  "can be closed flat at table height.")
        fl.addRow("Passes", self.cb_passes)
        self.chk_flat = QCheckBox("Single pass: close the base flat at table height")
        self.chk_flat.setToolTip("The object stands on the turntable, so its unseen base is the "
                                 "table plane - gives a watertight model with a flat bottom")
        fl.addRow(self.chk_flat)
        self.cb_passes.currentIndexChanged.connect(lambda i: self.chk_flat.setEnabled(i == 0))
        self.sp_settle = self._dspin(0, 5, 0.1, 2, " s")
        fl.addRow("Settle time", self.sp_settle)
        pl.addWidget(g)

        g = QGroupBox("Depth filtering (per turntable stop)")
        fl = QFormLayout(g)
        self.sp_avg = self._spin(1, 60, 1)
        self.sp_avg.setToolTip("Frames combined with a per-pixel median (zeros ignored). 15-30 recommended.")
        fl.addRow("Frames (median)", self.sp_avg)
        self.chk_temporal = QCheckBox("Temporal filter (reset at every stop)")
        fl.addRow(self.chk_temporal)
        row = QHBoxLayout()
        self.sp_talpha = self._dspin(0.05, 1.0, 0.05, 2, "")
        self.sp_tdelta = self._dspin(1, 100, 1, 0, "")
        row.addWidget(QLabel("α"))
        row.addWidget(self.sp_talpha)
        row.addWidget(QLabel("δ"))
        row.addWidget(self.sp_tdelta)
        fl.addRow("   smoothing", row)
        self.cb_tpersist = QComboBox()
        self.cb_tpersist.addItems(["0 off", "1 valid 8/8", "2 valid 2/3", "3 valid 2/4",
                                   "4 valid 2/8", "5 valid 1/2", "6 valid 1/5", "7 valid 1/8",
                                   "8 always"])
        self.cb_tpersist.setToolTip("Temporal hole persistence (history is reset at every stop)")
        fl.addRow("   persistence", self.cb_tpersist)
        self.chk_spatial = QCheckBox("Spatial edge-preserving filter (mild)")
        fl.addRow(self.chk_spatial)
        row = QHBoxLayout()
        self.sp_salpha = self._dspin(0.25, 1.0, 0.05, 2, "")
        self.sp_sdelta = self._dspin(1, 50, 1, 0, "")
        self.sp_smag = self._spin(1, 5, 1)
        for lab, wdg in (("α", self.sp_salpha), ("δ", self.sp_sdelta), ("×", self.sp_smag)):
            row.addWidget(QLabel(lab))
            row.addWidget(wdg)
        fl.addRow("   params", row)
        note = QLabel("<small>Decimation and hole filling are always off (full resolution, "
                      "sharp edges). Depth stays on the native sensor grid; colour is "
                      "projected onto it.</small>")
        note.setWordWrap(True)
        fl.addRow(note)
        for wdg in (self.sp_avg, self.sp_talpha, self.sp_tdelta, self.sp_salpha, self.sp_sdelta,
                    self.sp_smag):
            wdg.valueChanged.connect(self._filters_changed)
        for wdg in (self.chk_temporal, self.chk_spatial):
            wdg.toggled.connect(self._filters_changed)
        self.cb_tpersist.currentIndexChanged.connect(self._filters_changed)
        for chk, ws in ((self.chk_temporal, (self.sp_talpha, self.sp_tdelta, self.cb_tpersist)),
                        (self.chk_spatial, (self.sp_salpha, self.sp_sdelta, self.sp_smag))):
            for wdg in ws:
                chk.toggled.connect(wdg.setEnabled)
                wdg.setEnabled(False)
        pl.addWidget(g)

        g = QGroupBox("Scan volume / quality")
        fl = QFormLayout(g)
        self.sp_zmin = self._dspin(0, 50, 0.5, 1, " mm")
        self.sp_zmin.setToolTip("Points closer than this to the table top are ignored (that's what the flip fills in)")
        fl.addRow("Ignore below", self.sp_zmin)
        self.sp_zmax = self._dspin(10, 1000, 10, 0, " mm")
        fl.addRow("Max height", self.sp_zmax)
        self.sp_margin = self._dspin(-100, 100, 1, 0, " mm")
        fl.addRow("Edge margin", self.sp_margin)
        self.sp_rover = self._dspin(0, 400, 5, 0, " mm")
        self.sp_rover.setToolTip("0 = use the calibrated table radius")
        fl.addRow("Radius override", self.sp_rover)
        self.sp_voxel = self._dspin(0.3, 5, 0.1, 2, " mm")
        fl.addRow("Registration voxel", self.sp_voxel)
        self.sp_fvoxel = self._dspin(0.2, 5, 0.1, 2, " mm")
        fl.addRow("Point spacing", self.sp_fvoxel)
        self.cb_mesh = QComboBox()
        self.cb_mesh.addItems(["TSDF fusion (smooth)", "Poisson on points"])
        self.cb_mesh.setToolTip("TSDF: all depth frames averaged in a voxel volume, then meshed - "
                                "much less noise")
        fl.addRow("Mesh from", self.cb_mesh)
        self.sp_smooth = self._spin(0, 50, 1)
        self.sp_smooth.setToolTip("Taubin smoothing iterations of the final mesh (0 = off)")
        fl.addRow("Mesh smoothing", self.sp_smooth)
        self.sp_mv = self._spin(0, 10, 1)
        self.sp_mv.setToolTip("Multi-view ICP rounds: every view refined against all its neighbours")
        fl.addRow("Multi-view ICP rounds", self.sp_mv)
        self.sp_erode = self._spin(0, 10, 1)
        self.sp_erode.setToolTip("Drop depth pixels this close to depth edges (stereo 'edge fattening')")
        fl.addRow("Edge cleanup (px)", self.sp_erode)
        self.sp_pdepth = self._spin(6, 12, 1)
        fl.addRow("Mesh detail (Poisson depth)", self.sp_pdepth)
        self.sp_trim = self._dspin(0, 0.3, 0.01, 2, "")
        self.sp_trim.setToolTip("0 = watertight; higher trims poorly supported surface")
        fl.addRow("Mesh trim", self.sp_trim)
        self.chk_refine = QCheckBox("Learn axis && step scale from each scan")
        fl.addRow(self.chk_refine)
        self.chk_texture = QCheckBox("Use texture (SIFT) to follow object motion && align flips")
        fl.addRow(self.chk_texture)
        self.chk_global = QCheckBox("Global refinement of all views (both passes)")
        fl.addRow(self.chk_global)
        row = QHBoxLayout()
        self.le_out = QLineEdit()
        b = QPushButton("…")
        b.setFixedWidth(32)
        b.clicked.connect(lambda: self._browse_dir(self.le_out))
        row.addWidget(self.le_out, 1)
        row.addWidget(b)
        fl.addRow("Scans folder", row)
        self.cb_units = QComboBox()
        self.cb_units.addItems(["mm", "m"])
        fl.addRow("Export units", self.cb_units)
        pl.addWidget(g)

        g = QGroupBox("Texture map")
        fl = QFormLayout(g)
        self.chk_tex_on = QCheckBox("Build a high-quality texture atlas (OBJ / GLB)")
        fl.addRow(self.chk_tex_on)
        self.cb_tex_size = QComboBox()
        self.cb_tex_size.addItems(["2048", "4096", "8192"])
        fl.addRow("Atlas size", self.cb_tex_size)
        self.cb_tex_blend = QComboBox()
        self.cb_tex_blend.addItems(["multiband", "mosaic"])
        self.cb_tex_blend.setToolTip("multiband: detail from the best view, seams/exposure levelled "
                                     "across all views. mosaic: best view only.")
        fl.addRow("Blending", self.cb_tex_blend)
        self.sp_tex_faces = self._spin(10_000, 2_000_000, 10_000)
        fl.addRow("Mesh faces", self.sp_tex_faces)
        self.chk_tex_refine = QCheckBox("Refine camera poses photometrically")
        self.chk_tex_refine.setToolTip("Moves every camera slightly so all photos agree on the "
                                       "colours (turntable + ICP poses are never perfect)")
        fl.addRow(self.chk_tex_refine)
        pl.addWidget(g)
        pl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(330)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(scroll, 1)
        self.btn_start = QPushButton("▶  Start scan")
        self.btn_start.setMinimumHeight(44)
        self.btn_start.setStyleSheet("font-size:15px; font-weight:bold; background:#1d6fd1; color:white;")
        self.btn_start.clicked.connect(self._start_scan)
        ll.addWidget(self.btn_start)
        self.btn_continue = QPushButton("Continue (Space)")
        self.btn_continue.setMinimumHeight(44)
        self.btn_continue.setStyleSheet("font-size:15px; font-weight:bold; background:#e08a00; color:black;")
        self.btn_continue.clicked.connect(self._continue)
        ll.addWidget(self.btn_continue)
        self.btn_abort = QPushButton("Abort")
        self.btn_abort.clicked.connect(self._abort)
        ll.addWidget(self.btn_abort)
        row = QHBoxLayout()
        self.btn_reproc = QPushButton("Reprocess session…")
        self.btn_reproc.clicked.connect(self._reprocess)
        row.addWidget(self.btn_reproc)
        self.btn_export = QPushButton("Export mesh…")
        self.btn_export.clicked.connect(self._export_mesh)
        row.addWidget(self.btn_export)
        self.btn_export_pc = QPushButton("Export cloud…")
        self.btn_export_pc.clicked.connect(self._export_cloud)
        row.addWidget(self.btn_export_pc)
        ll.addLayout(row)
        main_split.addWidget(left)

        # ---- views
        right_split = QSplitter(Qt.Vertical)
        views = QSplitter(Qt.Horizontal)

        camw = QWidget()
        cl = QVBoxLayout(camw)
        cl.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Camera"))
        self.cb_view = QComboBox()
        self.cb_view.addItems(["Colour", "Depth"])
        row.addWidget(self.cb_view)
        self.chk_volume = QCheckBox("Show scan volume")
        self.chk_volume.setChecked(True)
        row.addWidget(self.chk_volume)
        row.addStretch(1)
        cl.addLayout(row)
        self.image = ImageView()
        self.image.clicked.connect(self._image_clicked)
        cl.addWidget(self.image, 1)
        views.addWidget(camw)

        v3w = QWidget()
        vl = QVBoxLayout(v3w)
        vl.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Model"))
        self.cb_model = QComboBox()
        self.cb_model.addItems(["Point cloud", "Mesh", "Textured"])
        self.cb_model.currentIndexChanged.connect(self._show_result)
        row.addWidget(self.cb_model)
        b = QPushButton("Reset view")
        b.clicked.connect(lambda: self.viewer.reset_view())
        row.addWidget(b)
        row.addStretch(1)
        vl.addLayout(row)
        self.viewer = Viewer3D()
        vl.addWidget(self.viewer, 1)
        views.addWidget(v3w)
        views.setSizes([600, 600])
        right_split.addWidget(views)

        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        row.addWidget(self.progress, 1)
        self.lbl_eta = QLabel("")
        self.lbl_eta.setMinimumWidth(260)
        row.addWidget(self.lbl_eta)
        bl.addLayout(row)
        self.logw = QPlainTextEdit()
        self.logw.setReadOnly(True)
        self.logw.setMaximumBlockCount(3000)
        self.logw.setFont(QFont("Consolas", 9))
        bl.addWidget(self.logw)
        right_split.addWidget(bottom)
        right_split.setSizes([680, 180])
        main_split.addWidget(right_split)
        main_split.setSizes([360, 1140])
        self.setCentralWidget(central)

        for key in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(self._continue)
        sc = QShortcut(QKeySequence(Qt.Key_Escape), self)
        sc.activated.connect(self._escape)
        self._refresh_ports()

    def _spin(self, lo, hi, step):
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        return s

    def _dspin(self, lo, hi, step, dec, suffix):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(dec)
        s.setSuffix(suffix)
        return s

    def _browse_dir(self, le: QLineEdit):
        d = QFileDialog.getExistingDirectory(self, "Choose folder", le.text())
        if d:
            le.setText(d)

    def _browse_json(self):
        f, _ = QFileDialog.getOpenFileName(self, "RealSense preset JSON", self.le_json.text(),
                                           "JSON (*.json)")
        if f:
            self.le_json.setText(f)

    def _filters_changed(self, *_):
        if getattr(self, "_loading", False):
            return
        cfg = self._ui_to_cfg(save=False)
        if self.camera is not None:
            self.camera.set_filters(FilterOptions.from_config(cfg))

    def _refresh_devices(self):
        from .camera import list_realsense_devices
        cur = self.cb_device.currentData() or self.cfg.cam_serial
        self._loading_dev = True
        self.cb_device.clear()
        self.cb_device.addItem("first camera found", "")
        for d in list_realsense_devices():
            usb = f" · USB {d['usb']}" if d["usb"] != "?" else ""
            self.cb_device.addItem(f"{d['name'].replace('Intel RealSense ', '')} · S/N {d['serial']}{usb}",
                                   d["serial"])
            self.cb_device.setItemData(self.cb_device.count() - 1, d["model"], Qt.UserRole + 1)
        i = self.cb_device.findData(cur)
        if i < 0 and cur:
            self.cb_device.addItem(f"S/N {cur} (not connected)", cur)
            i = self.cb_device.count() - 1
        self.cb_device.setCurrentIndex(max(i, 0))
        self._loading_dev = False

    def _device_changed(self, *_):
        if getattr(self, "_loading_dev", False) or getattr(self, "_loading", False):
            return
        from .camera import RECOMMENDED_DEPTH
        model = self.cb_device.currentData(Qt.UserRole + 1)
        if model in RECOMMENDED_DEPTH:
            w, h = RECOMMENDED_DEPTH[model]
            self.cb_res.setCurrentText(f"{w}x{h}")
            self._log(f"{model}: depth set to the recommended {w}x{h}")

    def _refresh_ports(self):
        from .turntable import list_serial_ports
        cur = self.cb_port.currentText() or self.cfg.turntable_port
        self.cb_port.clear()
        for dev, desc in list_serial_ports():
            self.cb_port.addItem(dev)
            self.cb_port.setItemData(self.cb_port.count() - 1, desc, Qt.ToolTipRole)
        if self.cb_port.findText(cur) < 0:
            self.cb_port.addItem(cur)
        self.cb_port.setCurrentText(cur)

    # ------------------------------------------------------------ config
    def _load_cfg_into_ui(self):
        c = self.cfg
        self._loading = True
        self.cb_res.setCurrentText(f"{c.cam_width}x{c.cam_height}")
        self.cb_cres.setCurrentText(f"{c.color_width}x{c.color_height}")
        self._refresh_devices()
        self.cb_fps.setCurrentText(str(c.cam_fps))
        self.cb_preset.setCurrentText(c.cam_preset)
        self.le_json.setText(c.preset_json)
        self.chk_temporal.setChecked(c.temporal_filter)
        self.sp_talpha.setValue(c.temporal_alpha)
        self.sp_tdelta.setValue(c.temporal_delta)
        self.cb_tpersist.setCurrentIndex(int(c.temporal_persistence))
        self.chk_spatial.setChecked(c.spatial_filter)
        self.sp_salpha.setValue(c.spatial_alpha)
        self.sp_sdelta.setValue(c.spatial_delta)
        self.sp_smag.setValue(int(c.spatial_magnitude))
        self.cb_port.setCurrentText(c.turntable_port)
        self.le_driver.setText(c.driver_dir)
        self.sp_views.setValue(c.views_per_pass)
        self.cb_passes.setCurrentIndex(max(0, min(2, int(c.passes) - 1)))
        self.chk_flat.setChecked(c.flat_bottom)
        self.chk_flat.setEnabled(int(c.passes) == 1)
        self.sp_settle.setValue(c.settle_s)
        self.sp_avg.setValue(c.avg_frames)
        self.sp_zmin.setValue(c.z_min_mm)
        self.sp_zmax.setValue(c.z_max_mm)
        self.sp_margin.setValue(c.radius_margin_mm)
        self.sp_rover.setValue(c.radius_override_mm)
        self.sp_voxel.setValue(c.voxel_mm)
        self.sp_fvoxel.setValue(c.fuse_voxel_mm)
        self.sp_pdepth.setValue(c.poisson_depth)
        self.cb_mesh.setCurrentIndex(0 if c.mesh_method == "tsdf" else 1)
        self.sp_smooth.setValue(int(c.smooth_iters))
        self.sp_mv.setValue(int(c.multiview_rounds))
        self.sp_erode.setValue(int(c.edge_erode_px))
        self.sp_trim.setValue(c.density_trim)
        self.chk_refine.setChecked(c.auto_refine_axis)
        self.chk_texture.setChecked(c.use_texture)
        self.chk_global.setChecked(c.global_refine)
        self.chk_tex_on.setChecked(c.texture)
        self.cb_tex_size.setCurrentText(str(c.texture_size))
        self.cb_tex_blend.setCurrentText(c.texture_blending)
        self.sp_tex_faces.setValue(int(c.texture_faces))
        self.chk_tex_refine.setChecked(c.texture_refine_poses)
        self.le_out.setText(c.output_dir)
        self.cb_units.setCurrentText(c.export_units)
        self._loading = False

    def _ui_to_cfg(self, save=True) -> ScanConfig:
        c = self.cfg
        cw, ch = self.cb_cres.currentText().split("x")
        c.color_width, c.color_height = int(cw), int(ch)
        c.cam_serial = self.cb_device.currentData() or ""
        w, h = self.cb_res.currentText().split("x")
        c.cam_width, c.cam_height = int(w), int(h)
        c.cam_fps = int(self.cb_fps.currentText())
        c.cam_preset = self.cb_preset.currentText()
        c.preset_json = self.le_json.text().strip()
        c.temporal_filter = self.chk_temporal.isChecked()
        c.temporal_alpha = self.sp_talpha.value()
        c.temporal_delta = self.sp_tdelta.value()
        c.temporal_persistence = self.cb_tpersist.currentIndex()
        c.spatial_filter = self.chk_spatial.isChecked()
        c.spatial_alpha = self.sp_salpha.value()
        c.spatial_delta = self.sp_sdelta.value()
        c.spatial_magnitude = self.sp_smag.value()
        c.turntable_port = self.cb_port.currentText().strip()
        c.driver_dir = self.le_driver.text().strip()
        c.views_per_pass = self.sp_views.value()
        c.passes = self.cb_passes.currentIndex() + 1
        c.flat_bottom = self.chk_flat.isChecked()
        c.settle_s = self.sp_settle.value()
        c.avg_frames = self.sp_avg.value()
        c.z_min_mm = self.sp_zmin.value()
        c.z_max_mm = self.sp_zmax.value()
        c.radius_margin_mm = self.sp_margin.value()
        c.radius_override_mm = self.sp_rover.value()
        c.voxel_mm = self.sp_voxel.value()
        c.fuse_voxel_mm = self.sp_fvoxel.value()
        c.poisson_depth = self.sp_pdepth.value()
        c.mesh_method = "tsdf" if self.cb_mesh.currentIndex() == 0 else "points"
        c.smooth_iters = self.sp_smooth.value()
        c.multiview_rounds = self.sp_mv.value()
        c.edge_erode_px = self.sp_erode.value()
        c.density_trim = self.sp_trim.value()
        c.auto_refine_axis = self.chk_refine.isChecked()
        c.use_texture = self.chk_texture.isChecked()
        c.global_refine = self.chk_global.isChecked()
        c.texture = self.chk_tex_on.isChecked()
        c.texture_size = int(self.cb_tex_size.currentText())
        c.texture_blending = self.cb_tex_blend.currentText()
        c.texture_faces = self.sp_tex_faces.value()
        c.texture_refine_poses = self.chk_tex_refine.isChecked()
        c.output_dir = self.le_out.text().strip()
        c.export_units = self.cb_units.currentText()
        if not save:
            return c
        try:
            c.save()
        except OSError as exc:
            self._log(f"could not save settings: {exc}")
        return c

    # ------------------------------------------------------------ helpers
    @Slot(str)
    def _log(self, msg):
        self.logw.appendPlainText(msg)

    def _set_banner(self, text, kind="idle"):
        self.banner.setText(text)
        self.banner.setStyleSheet(BANNER_STYLES[kind] + "border-radius:6px; padding:8px;")

    def _busy(self):
        return self.thread is not None

    def _update_buttons(self):
        connected = self.camera is not None
        busy = self._busy()
        waiting = self.worker is not None and getattr(self, "_waiting_flip", False)
        self.btn_connect.setText("Disconnect" if connected else "Connect")
        self.btn_connect.setEnabled(not busy)
        for w in (self.cb_source, self.cb_device, self.cb_cres, self.cb_res, self.cb_fps,
                  self.cb_preset, self.le_json,
                  self.cb_port, self.le_driver):
            w.setEnabled(not connected and not busy)
        self.btn_calib.setEnabled(connected and not busy)
        self.btn_test_rot.setEnabled(self.turntable is not None and not busy)
        self.btn_start.setEnabled(connected and self.turntable is not None
                                  and self.calib is not None and not busy)
        self.btn_continue.setEnabled(waiting)
        self.btn_continue.setVisible(waiting)
        self.btn_abort.setEnabled(busy)
        self.btn_reproc.setEnabled(not busy)
        has_res = self.result is not None
        self.btn_export.setEnabled(has_res and self.result.mesh is not None and not busy)
        self.btn_export_pc.setEnabled(has_res and self.result.merged is not None and not busy)

    def _update_calib_label(self):
        c = self.calib
        if c is None:
            self.lbl_calib.setText("<b style='color:#ff8a65'>Not calibrated.</b> Remove the object, "
                                   "press Calibrate and click on the turntable top.")
            self.viewer.set_table(None)
            return
        cam = c.camera_position()
        sign = {1: "+", -1: "−", 0: "unknown (learned on first scan)"}[int(c.rotation_sign)]
        txt = (f"Table radius {c.radius*1000:.1f} mm · camera {np.linalg.norm(cam)*1000:.0f} mm away, "
               f"{cam[2]*1000:.0f} mm up<br>Rotation direction {sign} · step scale {c.angle_scale:.4f}"
               f"<br><small>{c.created}{' · ' + c.notes if c.notes else ''}</small>")
        self.lbl_calib.setText(txt)
        self.viewer.set_table(c.radius, working_radius(c, self.cfg))

    # ------------------------------------------------------------ hardware
    @staticmethod
    def _calib_path_for(sim=False, serial=""):
        if sim:
            return CALIBRATION_FILE.with_name("table_calibration_sim.json")
        if serial:
            return CALIBRATION_FILE.with_name(f"table_calibration_{serial}.json")
        return CALIBRATION_FILE

    def _calib_file(self, sim=None) -> Path:
        """Calibration file of the connected camera (one per camera serial)."""
        if sim is None:
            sim = self.world is not None
        serial = getattr(self.camera, "serial", "") if (self.camera is not None and not sim) else ""
        return self._calib_path_for(sim, serial)

    def _load_camera_calibration(self):
        """Calibration for the connected camera. A calibration from before
        per-camera files existed was made with the D415 - adopt it for a D415."""
        path = self._calib_file()
        calib = TableCalibration.load(path)
        if calib is None and self.world is None and CALIBRATION_FILE.exists() \
                and getattr(self.camera, "model", "") in ("D415", ""):
            calib = TableCalibration.load(CALIBRATION_FILE)
            if calib is not None:
                calib.save(path)
                self._log("Using the existing turntable calibration for this D415.")
        return calib

    def _toggle_connect(self):
        if self.camera is not None:
            self._disconnect()
            return
        cfg = self._ui_to_cfg()
        sim = self.cb_source.currentIndex() == 1
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if sim:
                from .sim import SimCamera, SimTurntable, SimWorld
                self.world = SimWorld()
                self.camera = SimCamera(self.world).start()
                self.turntable = SimTurntable(self.world).connect()
                self.calib = self._load_camera_calibration()
                self._log("Simulator: calibrate by clicking on the dark disk.")
            else:
                from .camera import RealSenseCamera
                cam = RealSenseCamera(cfg.cam_width, cfg.cam_height, cfg.cam_fps,
                                      cfg.cam_preset, cfg.laser_power, cfg.preset_json,
                                      serial=cfg.cam_serial,
                                      color_size=(cfg.color_width, cfg.color_height))
                cam.set_filters(FilterOptions.from_config(cfg))
                self.camera = cam.start()
                self.calib = self._load_camera_calibration()
                if self.calib is not None and self.calib.camera_frame != "depth":
                    self._prev_calib = self.calib
                    self.calib = None
                    self._update_calib_label()
                    self._log("Capture now uses the native depth-sensor frame: please re-calibrate "
                              "the turntable once (learned direction/step scale are kept).")
                try:
                    from .turntable import HPTurntableAdapter
                    self.turntable = HPTurntableAdapter(cfg.turntable_port, cfg.driver_dir).connect()
                except Exception as exc:
                    self.turntable = None
                    self._log(f"Turntable: {exc}")
                    QMessageBox.warning(self, "Turntable", f"Camera connected, but the turntable "
                                        f"could not be opened:\n{exc}")
            self._update_calib_label()
            name = getattr(self.camera, "device_name", self.camera.name)
            tname = self.turntable.name if self.turntable else "turntable NOT connected"
            self.lbl_hw.setText(f"✔ {name}<br>{'✔' if self.turntable else '✘'} {tname}")
            self._log(f"Connected: {name}; {tname}")
            self._set_banner("Connected. " + ("Calibrate the turntable first." if self.calib is None
                                               else "Put the object on the turntable and press Start scan."),
                             "idle")
        except Exception as exc:
            self._disconnect()
            self._log(f"Connect failed: {exc}")
            QMessageBox.critical(self, "Connect failed", str(exc))
        finally:
            QApplication.restoreOverrideCursor()
            self._update_buttons()

    def _disconnect(self):
        if self.camera is not None:
            try:
                self.camera.stop()
            except Exception:
                pass
        if self.turntable is not None:
            try:
                self.turntable.close()
            except Exception:
                pass
        self.camera = self.turntable = self.world = None
        self.lbl_hw.setText("not connected")
        self.image.set_image(None)
        self._update_buttons()

    def _test_rotate(self, deg):
        self._run_task(lambda cb: self.turntable.rotate(deg), "Rotating…",
                       lambda _: self._set_banner(f"Rotated {deg}°.", "idle"))

    # ------------------------------------------------------------ preview
    def _update_preview(self):
        cam = self.camera
        if cam is None:
            return
        f = cam.latest()
        if f is None or f.timestamp == self._last_ts:
            return
        self._last_ts = f.timestamp
        if self.cb_view.currentIndex() == 1:
            d = f.depth
            valid = d > 0
            if valid.any():
                lo, hi = np.percentile(d[valid], [2, 98])
                t = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
            else:
                t = np.zeros_like(d)
            rgb = np.dstack([255 * np.clip(1.5 - abs(4 * t - 3), 0, 1),
                             255 * np.clip(1.5 - abs(4 * t - 2), 0, 1),
                             255 * np.clip(1.5 - abs(4 * t - 1), 0, 1)]).astype(np.uint8)
            rgb[~valid] = 0
        else:
            rgb = f.color.copy()
        circle = None
        if self.calib is not None and self.chk_volume.isChecked():
            cfg = self.cfg
            stride = 2 if f.depth.shape[1] > 700 else 1
            m = object_mask(f.depth, f.intr, self.calib, cfg, stride=stride)
            if stride > 1:
                m = np.repeat(np.repeat(m, stride, 0), stride, 1)[:rgb.shape[0], :rgb.shape[1]]
            rgb[m] = (0.55 * rgb[m] + 0.45 * np.array([60, 255, 90])).astype(np.uint8)
            # working circle at table height
            t = np.linspace(0, 2 * np.pi, 121)
            r = working_radius(self.calib, cfg)
            P = np.c_[np.cos(t) * r, np.sin(t) * r, np.zeros_like(t)]
            Pc = transform_points(np.linalg.inv(self.calib.T), P)
            ok = Pc[:, 2] > 0.05
            if ok.all():
                i = f.intr
                circle = np.c_[i.fx * Pc[:, 0] / Pc[:, 2] + i.cx, i.fy * Pc[:, 1] / Pc[:, 2] + i.cy]
        self.image.overlay_circle = circle
        rgb = np.ascontiguousarray(rgb)
        img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format_RGB888).copy()
        self.image.set_image(img)

    # ------------------------------------------------------------ calibration
    def _start_calibration(self):
        self.image.click_mode = True
        self.image.setCursorForMode()
        self.image.update()
        self._set_banner("Remove the object, then CLICK on the turntable top in the camera image "
                         "(Esc to cancel)", "action")

    def _escape(self):
        if self.image.click_mode:
            self.image.click_mode = False
            self.image.setCursorForMode()
            self.image.update()
            self._set_banner("Calibration cancelled.", "idle")

    def _image_clicked(self, u, v):
        if not self.image.click_mode:
            return
        self.image.click_mode = False
        self.image.setCursorForMode()
        old = self.calib or getattr(self, "_prev_calib", None)
        n_cal = max(15, self.sp_avg.value())

        def task(cb):
            cb.status("Calibrating: capturing a dense depth frame…")
            f = self.camera.capture_for_calibration(n_cal)
            c = calibrate_table(f.depth, f.intr, (u, v), log=cb.log)
            if old is not None:            # turntable properties survive re-placing the camera
                c.rotation_sign, c.angle_scale = old.rotation_sign, old.angle_scale
            return c

        def ok(c):
            self.calib = c
            c.camera_serial = getattr(self.camera, "serial", "")
            c.save(self._calib_file())
            self._update_calib_label()
            self._set_banner("Turntable calibrated. Put the object on the turntable (inside the "
                             "green circle) and press Start scan.", "ok")

        self._run_task(task, "Calibrating…", ok)

    # ------------------------------------------------------------ tasks
    def _run_task(self, fn, busy_text, on_done):
        # NOTE: all worker signals go to bound methods of this window so Qt
        # queues them onto the GUI thread (closures would run in the worker).
        self._set_banner(busy_text, "busy")
        self._on_done_cb = on_done
        w = Worker(fn)
        th = QThread(self)
        w.moveToThread(th)
        th.started.connect(w.run)
        w.log.connect(self._log)
        w.status.connect(self._on_status)
        w.progress.connect(self._on_progress)
        w.preview.connect(self._on_preview)
        w.need_flip.connect(self._on_need_flip)
        w.eta.connect(self._on_eta)
        w.done.connect(self._task_done)
        w.failed.connect(self._task_failed)
        w.aborted.connect(self._task_aborted)
        self.thread, self.worker = th, w
        self._update_buttons()
        th.start()

    def _finish_task(self):
        self._eta_end = None
        th = self.thread
        if th is not None:
            th.quit()
            th.wait()
        self.thread = None
        self.worker = None
        self._waiting_flip = False
        self._update_buttons()

    @Slot(str)
    def _on_status(self, s):
        self._set_banner(s, "busy")

    @Slot(object)
    def _task_done(self, res):
        self._finish_task()
        cb, self._on_done_cb = self._on_done_cb, None
        if cb is not None:
            try:
                cb(res)
            except Exception as exc:
                traceback.print_exc()
                self._task_failed(f"{type(exc).__name__}: {exc}")

    @Slot(str)
    def _task_failed(self, msg):
        self._finish_task()
        self._log("ERROR: " + msg)
        self._set_banner(msg, "error")
        QMessageBox.critical(self, "Error", msg)

    @Slot()
    def _task_aborted(self):
        self._finish_task()
        self._log("Aborted.")
        self._set_banner("Aborted.", "idle")

    @Slot(float, str)
    def _on_eta(self, sec, text):
        self._eta_end = time.time() + sec if sec > 0 else None
        self._eta_text = text
        self._tick_eta()

    def _tick_eta(self):
        end = getattr(self, "_eta_end", None)
        if end is None or self.worker is None:
            self.lbl_eta.setText("")
            self.progress.setFormat("%p%")
            return
        left = max(0, end - time.time())
        txt = f"{int(left) // 60}:{int(left) % 60:02d} left"
        self.progress.setFormat(f"%p%   ·   ~{txt}")
        self.lbl_eta.setText(f"⏱ ~{txt}  ({self._eta_text})" if self._eta_text else f"⏱ ~{txt}")

    @Slot(int, int)
    def _on_progress(self, done, total):
        self.progress.setMaximum(total)
        self.progress.setValue(done)

    @Slot(object)
    def _on_preview(self, data):
        pts, cols = data
        if self.cb_model.currentIndex() != 0:
            self.cb_model.blockSignals(True)
            self.cb_model.setCurrentIndex(0)
            self.cb_model.blockSignals(False)
        self.viewer.show_points(pts, cols)

    @Slot(int, int)
    def _on_need_flip(self, pass_idx, total):
        self._waiting_flip = True
        self._update_buttons()
        self._set_banner(f"FLIP THE OBJECT — lay it on a different side, keep it inside the green "
                         f"circle, then press Continue / Space   (pass {pass_idx + 1} of {total})",
                         "action")
        QApplication.beep()
        self.raise_()
        self.activateWindow()

    def _continue(self):
        if self.worker is not None and getattr(self, "_waiting_flip", False):
            self._waiting_flip = False
            self.worker.flip_event.set()
            self._set_banner("Continuing…", "busy")
            self._update_buttons()

    def _abort(self):
        if self.worker is not None:
            self.worker.abort_flag.set()
            self.worker.flip_event.set()
            self._set_banner("Aborting after the current step…", "busy")

    # ------------------------------------------------------------ scanning
    def _start_scan(self):
        cfg = self._ui_to_cfg()
        self._update_calib_label()
        cam, tt, calib = self.camera, self.turntable, self.calib
        cam.set_filters(FilterOptions.from_config(cfg))
        calib_file = self._calib_file()
        self.logw.appendPlainText("—" * 40)
        self._log(f"Scan: {cfg.passes} pass(es) × {cfg.views_per_pass} views")
        self.viewer.clear()
        self.viewer._fitted = False
        self.result = None

        def task(cb):
            sc = Scanner(cam, tt, calib, ScanConfig.from_dict(cfg.to_dict()), cb,
                         calib_file=calib_file)
            res = sc.run()
            return res, sc.calib

        def ok(out):
            res, new_calib = out
            self.calib = new_calib
            self._update_calib_label()
            self._got_result(res)

        self._run_task(task, "Scanning…", ok)

    def _reprocess(self):
        d = QFileDialog.getExistingDirectory(self, "Choose a scan session folder", self.le_out.text())
        if not d:
            return
        if not (Path(d) / "session.json").exists():
            QMessageBox.warning(self, "Reprocess", "That folder has no session.json")
            return
        cfg = ScanConfig.from_dict(self._ui_to_cfg().to_dict())
        self.logw.appendPlainText("—" * 40)
        self._log(f"Reprocessing {d}")
        self.viewer._fitted = False
        self._run_task(lambda cb: reprocess(d, cfg, cb), "Reprocessing…", self._got_result)

    def _got_result(self, res):
        self.result = res
        self._log(f"Saved to {res.session_dir}")
        self.cb_model.setCurrentIndex(2 if getattr(res, "textured", None) is not None else 1)
        self._show_result()
        extra = " Textured model: textured_model.obj / .glb." if getattr(res, "textured", None) else ""
        self._set_banner(f"Done! Saved in {res.session_dir.name}.{extra} Use Export for other formats.", "ok")
        self._update_buttons()

    def _show_result(self):
        r = self.result
        if r is None:
            return
        tex = getattr(r, "textured", None)
        if self.cb_model.currentIndex() == 2 and tex is not None:
            import open3d as o3d
            m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(tex.V),
                                          o3d.utility.Vector3iVector(tex.F.astype(np.int32)))
            m.vertex_colors = o3d.utility.Vector3dVector(tex.vertex_colors)
            self.viewer.show_mesh(m)
        elif self.cb_model.currentIndex() >= 1 and r.mesh is not None:
            self.viewer.show_mesh(r.mesh)
        elif r.merged is not None:
            self.viewer.show_points(np.asarray(r.merged.points), np.asarray(r.merged.colors), fit=True)

    def _export_mesh(self):
        if self.result is None or self.result.mesh is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export mesh", str(self.result.session_dir / ("scan.glb" if getattr(self.result, "textured", None)
                                                  else "scan.stl")),
            "Textured GLB (*.glb);;Textured OBJ (*.obj);;STL (*.stl);;PLY with vertex colours (*.ply)")
        if path:
            try:
                tex = getattr(self.result, "textured", None)
                if tex is not None and Path(path).suffix.lower() in (".glb", ".obj"):
                    tex.export(path, self.cb_units.currentText())
                    self._log(f"Exported textured mesh → {path} ({self.cb_units.currentText()})")
                    return
                export_mesh(self.result.mesh, path, self.cb_units.currentText())
                self._log(f"Exported mesh → {path} ({self.cb_units.currentText()})")
            except Exception as exc:
                QMessageBox.critical(self, "Export", str(exc))

    def _export_cloud(self):
        if self.result is None or self.result.merged is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export point cloud",
                                              str(self.result.session_dir / "scan_cloud.ply"),
                                              "PLY (*.ply);;PCD (*.pcd);;XYZ (*.xyz)")
        if path:
            try:
                export_cloud(self.result.merged, path, self.cb_units.currentText())
                self._log(f"Exported point cloud → {path}")
            except Exception as exc:
                QMessageBox.critical(self, "Export", str(exc))

    def closeEvent(self, ev):
        if self.worker is not None:
            self.worker.abort_flag.set()
            self.worker.flip_event.set()
        if self.thread is not None:
            self.thread.quit()
            self.thread.wait(5000)
        try:
            self._ui_to_cfg()
        except Exception:
            pass
        self._disconnect()
        super().closeEvent(ev)


def _dark_palette(app: QApplication):
    app.setStyle("Fusion")
    p = QPalette()
    base, alt, text = QColor(37, 38, 43), QColor(45, 47, 53), QColor(225, 225, 228)
    p.setColor(QPalette.Window, base)
    p.setColor(QPalette.WindowText, text)
    p.setColor(QPalette.Base, QColor(28, 29, 33))
    p.setColor(QPalette.AlternateBase, alt)
    p.setColor(QPalette.Text, text)
    p.setColor(QPalette.Button, alt)
    p.setColor(QPalette.ButtonText, text)
    p.setColor(QPalette.ToolTipBase, alt)
    p.setColor(QPalette.ToolTipText, text)
    p.setColor(QPalette.Highlight, QColor(29, 111, 209))
    p.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    p.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(110, 110, 115))
    p.setColor(QPalette.Disabled, QPalette.Text, QColor(110, 110, 115))
    app.setPalette(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description="RealSense D415 + HP turntable 3D scanner")
    ap.add_argument("--sim", action="store_true", help="start with the simulated camera/turntable")
    args, qt_args = ap.parse_known_args(argv)
    app = QApplication([sys.argv[0]] + qt_args)
    _dark_palette(app)
    w = MainWindow(sim=args.sim)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

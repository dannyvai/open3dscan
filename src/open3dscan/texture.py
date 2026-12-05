"""High-quality texture atlas for the scanned mesh.

Ported from shapekit's ``texture.py`` (Build Texture: mosaic + multiband) and
adapted to RGB-D turntable views, where every view's camera pose is known
from the scan registration:

0. (optional) photometric pose refinement - the turntable / ICP poses are
   not trusted blindly: Open3D's colour-map optimiser moves every camera so
   that all photos agree on the colour of each surface point.
1. visibility of every face in every view (ray casting against the mesh)
2. per-face best view: projected area x viewing angle x distance from the
   image centre, penalised near depth discontinuities (where small pose /
   calibration errors would paint background onto the object)
3. label smoothing between neighbouring faces
4. per-view colour gain correction (exposure differences)
5. charts = connected faces sharing a view; UVs = projection into that view;
   charts shelf-packed into a square atlas; pixels copied from the RAW RGB
   images (full camera resolution)
6. multiband seam levelling: low frequencies blended across all views that
   see a vertex, high frequencies (detail) from the single best view
7. OBJ+MTL+JPG and a self-contained GLB are written
"""
from __future__ import annotations

import json
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .geometry import Intrinsics, pose_delta


# ---------------------------------------------------------------------------
@dataclass
class TexView:
    image: np.ndarray      # HxWx3 uint8 RGB
    K: Intrinsics
    T_cam_obj: np.ndarray  # model -> camera (4x4)
    name: str
    raw: bool              # True = raw RGB camera image, False = colour resampled on depth grid


@dataclass
class TexturedMesh:
    V: np.ndarray          # (n,3) metres
    F: np.ndarray          # (m,3)
    UV: np.ndarray         # (m*3,2) per face corner, OBJ convention (v up)
    atlas: np.ndarray      # HxWx3 uint8 RGB
    vertex_colors: np.ndarray   # (n,3) 0..1, sampled from the atlas (for previews)
    files: dict

    def export(self, path, units="mm", jpeg_quality=95):
        path = Path(path)
        s = 1000.0 if units == "mm" else 1.0
        if path.suffix.lower() == ".glb":
            write_glb(path, self.V * s, self.F, self.UV, self.atlas, jpeg_quality)
        elif path.suffix.lower() == ".obj":
            write_obj(path, self.V * s, self.F, self.UV, self.atlas, jpeg_quality)
        else:
            raise ValueError("textured export supports .obj and .glb")
        return path


def _inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def load_views(session, view_poses, log=print) -> list[TexView]:
    views = []
    n_raw = 0
    for p, vid, T_obj_depth in view_poses:
        vm = session.meta["passes"][p]["views"][vid]
        f = session.load_frame(vm)
        if f.color_raw is not None:
            img, K, T_cd, raw = f.color_raw, f.cintr, np.asarray(f.T_cd), True
            n_raw += 1
        else:
            # colour resampled on the depth grid: pixels without depth got their
            # colour through a guessed depth (wrong parallax) -> replace them with
            # the colour of the nearest pixel that had real depth
            img, K, T_cd, raw = f.color.copy(), f.intr, np.eye(4), False
            bad = f.depth <= 0
            if bad.any() and (~bad).any():
                from scipy import ndimage
                _, (iy, ix) = ndimage.distance_transform_edt(bad, return_indices=True)
                img = img[iy, ix]
        T_obj_cam = T_obj_depth @ _inv(T_cd)
        views.append(TexView(np.ascontiguousarray(img), K, _inv(T_obj_cam), f"p{p}v{vid}", raw))
    if n_raw < len(views):
        log(f"  {len(views) - n_raw} view(s) have no raw RGB image (simulator or older session): "
            "using the depth-registered colour for those")
    return views


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def _project(T_cam_obj, K: Intrinsics, X):
    Xc = X @ T_cam_obj[:3, :3].T + T_cam_obj[:3, 3]
    z = Xc[:, 2]
    zz = np.maximum(z, 1e-9)
    return np.c_[Xc[:, 0] / zz * K.fx + K.cx, Xc[:, 1] / zz * K.fy + K.cy], z


def _render_depth(scene, T_cam_obj, K: Intrinsics, scale=1.0):
    w, h = int(round(K.width * scale)), int(round(K.height * scale))
    u = (np.arange(w) + 0.5) / scale - 0.5
    v = (np.arange(h) + 0.5) / scale - 0.5
    uu, vv = np.meshgrid(u, v)
    d = np.stack([(uu - K.cx) / K.fx, (vv - K.cy) / K.fy, np.ones_like(uu)], -1).reshape(-1, 3)
    T_obj_cam = _inv(T_cam_obj)
    dirs = d @ T_obj_cam[:3, :3].T
    org = np.repeat(T_obj_cam[:3, 3][None], len(dirs), 0)
    ans = scene.cast_rays(o3d.core.Tensor(np.c_[org, dirs].astype(np.float32)))
    t = ans["t_hit"].numpy().reshape(h, w)             # = depth along z (dir has z=1)
    t[~np.isfinite(t)] = 0
    return t.astype(np.float32)


def face_adjacency(F):
    nf = len(F)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e.sort(1)
    fid = np.tile(np.arange(nf), 3)
    key = e[:, 0].astype(np.int64) * (F.max() + 1) + e[:, 1]
    o = np.argsort(key)
    key, fid = key[o], fid[o]
    same = key[1:] == key[:-1]
    return fid[:-1][same], fid[1:][same]


def rasterize(tri, W, H, max_pixels=4_000_000):
    """Triangles (m,3,2) in pixel coords (pixel centres at integers) ->
    face id image (H,W) (-1 = empty) and barycentrics b0, b1."""
    ids = np.full((H, W), -1, np.int64)
    B0 = np.zeros((H, W), np.float32)
    B1 = np.zeros((H, W), np.float32)
    x0 = np.clip(np.floor(tri[:, :, 0].min(1)).astype(np.int64), 0, W - 1)
    x1 = np.clip(np.ceil(tri[:, :, 0].max(1)).astype(np.int64), 0, W - 1)
    y0 = np.clip(np.floor(tri[:, :, 1].min(1)).astype(np.int64), 0, H - 1)
    y1 = np.clip(np.ceil(tri[:, :, 1].max(1)).astype(np.int64), 0, H - 1)
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    cnt = bw * bh
    start = 0
    m = len(tri)
    while start < m:
        cs = np.cumsum(cnt[start:])
        end = start + max(1, int(np.searchsorted(cs, max_pixels)))
        sel = np.arange(start, min(end, m))
        c = cnt[sel]
        idx = np.repeat(sel, c)
        off = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        px = x0[idx] + off % bw[idx]
        py = y0[idx] + off // bw[idx]
        a, b, cc = tri[idx, 0], tri[idx, 1], tri[idx, 2]
        v0, v1 = b - a, cc - a
        v2 = np.c_[px, py] - a
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        l1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        l2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        l0 = 1 - l1 - l2
        eps = -1e-3
        inside = (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
        ids[py[inside], px[inside]] = idx[inside]
        B0[py[inside], px[inside]] = l0[inside]
        B1[py[inside], px[inside]] = l1[inside]
        start = sel[-1] + 1
    return ids, B0, B1


def _bilinear(img, x, y):
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(x).astype(np.int64), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, h - 2)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy) +
            (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy)


def _shelf_pack(w, h, use, size):
    order = np.argsort(-h)
    pos = np.zeros((len(w), 2), int)
    x, y, shelf_h = 6, 6, 0          # keep the corner for the grey patch
    for c in order:
        if not use[c]:
            continue
        cw, ch = int(w[c]), int(h[c])
        if cw > size or ch > size:
            return None
        if x + cw > size:
            y += shelf_h
            x, shelf_h = 0, 0
        if y + ch > size:
            return None
        pos[c] = (x, y)
        x += cw
        shelf_h = max(shelf_h, ch)
    return pos


# ---------------------------------------------------------------------------
# photometric pose refinement
# ---------------------------------------------------------------------------
def _render_colors(scene, mesh_colors, F, T_cam_obj, K: Intrinsics, scale):
    """Render vertex-coloured mesh into a view: (RGB float32, coverage mask)."""
    w, h = int(round(K.width * scale)), int(round(K.height * scale))
    u = (np.arange(w) + 0.5) / scale - 0.5
    v = (np.arange(h) + 0.5) / scale - 0.5
    uu, vv = np.meshgrid(u, v)
    d = np.stack([(uu - K.cx) / K.fx, (vv - K.cy) / K.fy, np.ones_like(uu)], -1).reshape(-1, 3)
    T_obj_cam = _inv(T_cam_obj)
    rays = np.c_[np.repeat(T_obj_cam[:3, 3][None], len(d), 0), d @ T_obj_cam[:3, :3].T]
    ans = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
    pid = ans["primitive_ids"].numpy().astype(np.int64)
    bary = ans["primitive_uvs"].numpy()
    hit = pid != np.iinfo(np.uint32).max
    hit &= pid < len(F)
    img = np.zeros((len(d), 3), np.float32)
    if hit.any():
        f = F[pid[hit]]
        b1, b2 = bary[hit, 0:1], bary[hit, 1:2]
        img[hit] = ((1 - b1 - b2) * mesh_colors[f[:, 0]] + b1 * mesh_colors[f[:, 1]]
                    + b2 * mesh_colors[f[:, 2]])
    return img.reshape(h, w, 3), hit.reshape(h, w)


def refine_poses_photometric(mesh, views, log=print, scales=(0.5, 1.0), max_shift_px=12.0,
                             deadband_px=0.5):
    """Align every photo to the model: render the mesh (consensus colours from
    all views) into the view, find the image shift that best matches the photo
    (OpenCV ECC on smoothed grey images, masked to the object) and turn it into
    a small camera rotation. Corrects turntable/ICP pose errors and small
    RGB-to-depth calibration errors - the turntable is never trusted blindly."""
    if not mesh.has_vertex_colors():
        return
    tm = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tm)
    F = np.asarray(mesh.triangles).astype(np.int64)
    VC = np.asarray(mesh.vertex_colors).astype(np.float32) * 255
    total = np.zeros(len(views))
    n_ok = np.zeros(len(views), bool)
    for scale in scales:
        for k, v in enumerate(views):
            ren, cov = _render_colors(scene, VC, F, v.T_cam_obj, v.K, scale)
            if cov.sum() < 500:
                continue
            w, h = cov.shape[1], cov.shape[0]
            img = cv2.resize(v.image, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
            g_t = cv2.GaussianBlur(cv2.cvtColor(ren, cv2.COLOR_RGB2GRAY), (0, 0), 1.5)
            g_i = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (0, 0), 1.5)
            mask = cv2.erode(cov.astype(np.uint8), np.ones((5, 5), np.uint8))
            if mask.sum() < 300 or g_t[mask > 0].std() < 3:
                continue                      # nothing to lock onto (uniform surface)
            warp = np.eye(2, 3, dtype=np.float32)
            try:
                cc, warp = cv2.findTransformECC(g_t, g_i, warp, cv2.MOTION_TRANSLATION,
                                                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4),
                                                mask, 5)
            except cv2.error:
                continue
            dx, dy = warp[0, 2] / scale, warp[1, 2] / scale       # full-res pixels
            if not np.isfinite(cc) or cc < 0.5 or np.hypot(dx, dy) > max_shift_px:
                continue
            n_ok[k] = True
            if np.hypot(dx, dy) < deadband_px:
                continue                      # already aligned: don't add jitter
            # image shift (dx, dy) == small camera rotation about its y / x axes
            a, b = dx / v.K.fx, -dy / v.K.fy
            R = cv2.Rodrigues(np.array([b, a, 0.0]))[0]
            D = np.eye(4)
            D[:3, :3] = R
            v.T_cam_obj = D @ v.T_cam_obj
            total[k] += np.hypot(dx, dy)
    if n_ok.any():
        log(f"  photo alignment to the model: {int(n_ok.sum())}/{len(views)} views locked on, "
            f"median correction {np.median(total[n_ok]):.2f} px, max {total[n_ok].max():.2f} px")
    else:
        log("  photo alignment to the model: no view had enough texture to lock on")


# ---------------------------------------------------------------------------
def build_texture(session, mesh, view_poses, cfg, log=print, progress=lambda s: None):
    t0 = time.time()
    size = int(getattr(cfg, "texture_size", 4096))
    blending = getattr(cfg, "texture_blending", "multiband")
    target_faces = int(getattr(cfg, "texture_faces", 200_000))
    mesh = o3d.geometry.TriangleMesh(mesh)
    if target_faces > 0 and len(mesh.triangles) > target_faces:
        mesh = mesh.simplify_quadric_decimation(target_faces)
        mesh.remove_unreferenced_vertices()
        mesh.remove_degenerate_triangles()
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.triangles).astype(np.int64)
    VC = np.asarray(mesh.vertex_colors) * 255 if mesh.has_vertex_colors() else None
    nf = len(F)
    progress("Texture: loading the colour images...")
    views = load_views(session, view_poses, log)
    log(f"Build texture: {nf:,} faces, {len(views)} views, atlas {size}x{size}, {blending}")
    if getattr(cfg, "texture_refine_poses", True) and len(views) >= 3:
        progress("Texture: refining camera poses photometrically...")
        try:
            refine_poses_photometric(mesh, views, log)
        except Exception as exc:
            log(f"  photometric refinement skipped: {exc}")

    progress("Texture: visibility and best view per face...")
    fn = np.asarray(mesh.triangle_normals)
    tv = V[F]
    farea = 0.5 * np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1)
    cen = tv.mean(1)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    rows, cols, vals = [], [], []
    vis_rgb = {}
    for k, v in enumerate(views):
        K = v.K
        T = v.T_cam_obj
        C = _inv(T)[:3, 3]
        uv, z = _project(T, K, cen)
        m = 0.01 * K.width
        inb = (z > 0) & (uv[:, 0] >= m) & (uv[:, 0] < K.width - m) & (uv[:, 1] >= m) & (uv[:, 1] < K.height - m)
        dirv = C - cen
        dist = np.linalg.norm(dirv, axis=1)
        cosang = np.sum(fn * dirv, axis=1) / np.maximum(dist, 1e-12)
        cand = np.nonzero(inb & (cosang > 0.1))[0]
        if len(cand) == 0:
            continue
        dirs = -dirv[cand] / dist[cand, None]
        rays = np.c_[np.repeat(C[None], len(cand), 0), dirs].astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))
        th = hit["t_hit"].numpy()
        pid = hit["primitive_ids"].numpy().astype(np.int64)
        visible = (pid == cand) | (np.abs(th - dist[cand]) < 0.0007)
        vis = cand[visible]
        if len(vis) == 0:
            continue
        ca, d_ = cosang[vis], dist[vis]
        area_px = farea[vis] * ca * (K.fx / d_) ** 2
        pu, pv = uv[vis, 0], uv[vis, 1]
        rc = np.hypot((pu - K.width / 2) / (K.width / 2), (pv - K.height / 2) / (K.height / 2))
        score = area_px * ca * (1 - 0.25 * np.clip(rc, 0, 1.4))
        # depth discontinuities (object silhouette, self-occlusion edges): a small
        # pose error there paints background / the wrong surface -> avoid
        dep = _render_depth(scene, T, K, 0.25)
        mx = cv2.dilate(dep, np.ones((3, 3), np.uint8))
        mn = cv2.erode(np.where(dep > 0, dep, 1e3).astype(np.float32), np.ones((3, 3), np.uint8))
        edge = (dep == 0) | ((mx - mn) > 0.01)                 # silhouette / occlusion jump
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ey = np.clip((pv * 0.25).astype(int), 0, edge.shape[0] - 1)
        ex = np.clip((pu * 0.25).astype(int), 0, edge.shape[1] - 1)
        score = np.where(edge[ey, ex], score * 0.15, score)
        if not v.raw:
            score *= 0.5                                   # prefer raw RGB images
        rows.append(vis)
        cols.append(np.full(len(vis), k))
        vals.append(score)
        vis_rgb[k] = (vis, pu, pv)
    if not rows:
        raise RuntimeError("no view sees the mesh")
    S = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(nf, len(views)))
    best = np.asarray(S.argmax(axis=1)).ravel()
    bestv = np.asarray(S.max(axis=1).todense()).ravel()
    label = np.where(bestv > 0, best, -1)

    # ---- label smoothing (shapekit): adopt the neighbours' view if nearly as good
    a, b = face_adjacency(F)
    nv_ = len(views)
    for _ in range(6):
        nb_lab = np.concatenate([label[b], label[a]])
        tgt = np.concatenate([a, b])
        ok = nb_lab >= 0
        key = tgt[ok].astype(np.int64) * (nv_ + 1) + nb_lab[ok]
        uk, cnt = np.unique(key, return_counts=True)
        f_of, l_of = uk // (nv_ + 1), uk % (nv_ + 1)
        o = np.lexsort((-cnt, f_of))
        f_of, l_of, cnt = f_of[o], l_of[o], cnt[o]
        first = np.concatenate([[True], f_of[1:] != f_of[:-1]])
        f_of, l_of, cnt = f_of[first], l_of[first], cnt[first]
        cand = (cnt >= 2) & (l_of != label[f_of])
        f_c, l_c = f_of[cand], l_of[cand]
        if len(f_c) == 0:
            break
        sc = np.asarray(S[f_c, l_c]).ravel()
        cur = np.where(label[f_c] >= 0, bestv[f_c], 0)
        switch = (sc >= 0.35 * cur) | (label[f_c] < 0)
        label[f_c[switch]] = l_c[switch]
    log(f"  {100 * (label >= 0).mean():.1f}% of faces seen by at least one view")

    # ---- per-view colour gain (shapekit "Calibrate Colors")
    gains = np.ones((len(views), 3))
    if VC is not None:
        ref = VC[F].mean(1) + 1
        for k, v in enumerate(views):
            if k not in vis_rgb:
                continue
            vis, pu, pv = vis_rgb[k]
            sel = np.nonzero(label[vis] == k)[0]
            if len(sel) < 200:
                sel = np.arange(len(vis))
            if len(sel) < 50:
                continue
            sel = sel[:: max(1, len(sel) // 5000)]
            c = v.image[np.clip(pv[sel].astype(int), 0, v.image.shape[0] - 1),
                        np.clip(pu[sel].astype(int), 0, v.image.shape[1] - 1)].astype(np.float64)
            gains[k] = np.clip(np.median(ref[vis[sel]] / (c + 1.0), axis=0), 0.6, 1.6)
        gains /= np.median(gains, axis=0)
        log(f"  colour gains: {gains.min():.2f}-{gains.max():.2f}")

    # ---- charts + atlas
    progress("Texture: packing charts into the atlas...")
    same = label[a] == label[b]
    A = sp.coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(nf, nf))
    nchart, chart = connected_components(A, directed=False)
    corner = np.zeros((nf, 3, 2))
    chart_view = np.full(nchart, -1)
    chart_view[chart] = label
    for k, v in enumerate(views):
        fsel = np.nonzero(label == k)[0]
        if len(fsel):
            uvv, _ = _project(v.T_cam_obj, v.K, V)
            corner[fsel] = uvv[F[fsel]]
    pmin, pmax = corner.min(1), corner.max(1)
    bx0 = np.full(nchart, np.inf); by0 = np.full(nchart, np.inf)
    bx1 = np.full(nchart, -np.inf); by1 = np.full(nchart, -np.inf)
    np.minimum.at(bx0, chart, pmin[:, 0]); np.minimum.at(by0, chart, pmin[:, 1])
    np.maximum.at(bx1, chart, pmax[:, 0]); np.maximum.at(by1, chart, pmax[:, 1])
    pad = 3
    labeled = chart_view >= 0
    boxes = np.stack([np.floor(bx0) - pad, np.floor(by0) - pad, np.ceil(bx1) + pad, np.ceil(by1) + pad], 1)
    boxes[~labeled] = 0
    bw, bh = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    total = (bw * bh)[labeled].sum()
    s = min(1.0, np.sqrt(0.70 * size * size / max(total, 1)))
    pos = None
    for _ in range(25):
        pos = _shelf_pack(np.ceil(bw * s) + 2, np.ceil(bh * s) + 2, labeled, size)
        if pos is not None:
            break
        s *= 0.93
    if pos is None:
        raise RuntimeError("could not pack the texture charts")
    log(f"  {nchart} charts, texel scale {s:.2f} of camera resolution")
    atlas = np.full((size, size, 3), 127, np.uint8)
    for k, v in enumerate(views):
        cs = np.nonzero(labeled & (chart_view == k))[0]
        if len(cs) == 0:
            continue
        img = np.clip(v.image.astype(np.float32) * gains[k][None, None], 0, 255).astype(np.uint8)
        for c in cs:
            x0, y0 = boxes[c, :2].astype(int)
            ax, ay = pos[c]
            tw, th = int(np.ceil(bw[c] * s)), int(np.ceil(bh[c] * s))
            if tw <= 0 or th <= 0:
                continue
            M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
            patch = cv2.warpAffine(img, M, (tw + 2, th + 2),
                                   flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
            atlas[ay:ay + th + 2, ax:ax + tw + 2] = patch[:min(th + 2, size - ay), :min(tw + 2, size - ax)]
    uv_px = np.zeros((nf, 3, 2))
    fl = label >= 0
    c_of = chart[fl]
    uv_px[fl] = (corner[fl] - boxes[c_of, None, :2]) * s + pos[c_of][:, None, :]
    if blending == "multiband" and fl.any():
        progress("Texture: multiband seam levelling...")
        _seam_leveling(V, F, views, label, S, vis_rgb, gains, atlas, uv_px, fl, log, scene=scene)
    uv_px[~fl] = [2, 2]
    # faces no view saw (e.g. a flat-closed base): neutral colour of the object
    fill = np.median(atlas[6:, 6:].reshape(-1, 3)[::97], axis=0) if fl.any() else np.array([127, 127, 127])
    if VC is not None and (~fl).any():
        fill = np.median(VC[F[~fl]].reshape(-1, 3), axis=0)
    atlas[0:5, 0:5] = np.clip(fill, 0, 255).astype(np.uint8)
    UV = (uv_px.reshape(-1, 2) + 0.5) / size
    UV[:, 1] = 1 - UV[:, 1]

    # vertex colours sampled from the atlas (preview in the GUI)
    vc = np.zeros((len(V), 3))
    cntv = np.zeros(len(V))
    samp = _bilinear(atlas.astype(np.float32), uv_px.reshape(-1, 2)[:, 0].clip(0, size - 1),
                     uv_px.reshape(-1, 2)[:, 1].clip(0, size - 1)) / 255.0
    np.add.at(vc, F.reshape(-1), samp)
    np.add.at(cntv, F.reshape(-1), 1)
    vc /= np.maximum(cntv, 1)[:, None]

    out_dir = Path(session.path)
    tm = TexturedMesh(V, F, UV, atlas, vc, {})
    units = getattr(cfg, "export_units", "mm")
    tm.files["obj"] = str(tm.export(out_dir / "textured_model.obj", units))
    tm.files["glb"] = str(tm.export(out_dir / "textured_model.glb", units))
    log(f"Texture done in {time.time() - t0:.0f} s -> textured_model.obj / .glb ({units})")
    return tm


def _seam_leveling(V, F, views, label, S, vis_rgb, gains, atlas, uv_px, fl, log, sigma=2.0,
                   vis_scale=0.5, scene=None, max_corr=35.0):
    """Two-band blending (shapekit): every vertex gets the score-weighted mean
    of its low-pass colour over all views that see it; each face corner's own
    view colour is pulled to that mean by a smooth correction field added to
    the atlas. Detail (high band) stays from the single best view."""
    nv, nf = len(V), len(F)
    bsum = np.zeros((nv, 3))
    wsum = np.zeros(nv)
    own = np.full((nf, 3, 3), np.nan)
    for k, v in enumerate(views):
        if k not in vis_rgb:
            continue
        vis = vis_rgb[k][0]
        small = cv2.resize(v.image, None, fx=vis_scale, fy=vis_scale, interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small.astype(np.float32), (0, 0), sigma)
        fv = F[vis]
        vids = np.unique(fv)
        uv, z = _project(v.T_cam_obj, v.K, V[vids])
        uv = (uv + 0.5) * vis_scale - 0.5
        h, w = small.shape[:2]
        ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] <= h - 1)
        if scene is not None:
            # samples on depth edges (silhouette / self-occlusion) see background
            # or another surface through the blur -> unreliable, skip them
            dep = _render_depth(scene, v.T_cam_obj, v.K, vis_scale)
            # only silhouettes and occlusion jumps (not steep but continuous
            # surfaces): jump to a neighbour > 1 cm, or background
            mx = cv2.dilate(dep, np.ones((3, 3), np.uint8))
            mn = cv2.erode(np.where(dep > 0, dep, 1e3).astype(np.float32), np.ones((3, 3), np.uint8))
            edge = (dep == 0) | ((mx - mn) > 0.01)
            edge = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            iy = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
            ix = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
            ok &= ~edge[iy, ix]
        col = np.full((len(vids), 3), np.nan)
        if ok.any():
            col[ok] = _bilinear(small, uv[ok, 0], uv[ok, 1]) * gains[k][None]
        sc = np.asarray(S[vis, k].todense()).ravel()
        wv = np.zeros(nv)
        np.add.at(wv, fv.ravel(), np.repeat(sc, 3))
        wk = np.sqrt(wv[vids])
        good = np.isfinite(col).all(1) & (wk > 0)
        bsum[vids[good]] += col[good] * wk[good, None]
        wsum[vids[good]] += wk[good]
        lut = np.full(nv, -1, np.int64)
        lut[vids] = np.arange(len(vids))
        fk = np.nonzero(label == k)[0]
        if len(fk):
            li = lut[F[fk]]
            okk = li >= 0
            c = np.full((len(fk), 3, 3), np.nan)
            c[okk] = col[li[okk]]
            own[fk] = c
    blend = bsum / np.maximum(wsum, 1e-12)[:, None]
    sampled = np.isfinite(own[fl]).all(-1).mean() if fl.any() else 0.0
    d = blend[F] - own
    # corners without a sample take the mean correction of their face's other corners
    fin = np.isfinite(d).all(-1)
    cnt = fin.sum(1)
    fmean = np.where(cnt[:, None] > 0, np.nansum(np.where(fin[..., None], d, 0), 1) / np.maximum(cnt, 1)[:, None], 0)
    d = np.where(fin[..., None], d, fmean[:, None, :])
    d[~np.isfinite(d)] = 0
    d[~fl] = 0
    d = np.clip(d, -max_corr, max_corr)
    log(f"  multiband: {sampled * 100:.0f}% of face corners sampled, median low-band correction "
        f"{np.median(np.abs(d[fl])):.1f} levels")
    size = atlas.shape[0]
    band = 1024
    fidx = np.nonzero(fl)[0]
    tri = uv_px[fidx]
    ymin, ymax = tri[:, :, 1].min(1), tri[:, :, 1].max(1)
    for y0 in range(0, size, band):
        y1 = min(size, y0 + band)
        m0, m1 = max(0, y0 - 8), min(size, y1 + 8)
        sel = np.nonzero((ymax >= m0 - 1) & (ymin <= m1 + 1))[0]
        if len(sel) == 0:
            continue
        P = tri[sel] - np.array([0, m0])
        ids, b0, b1 = rasterize(P, size, m1 - m0)
        cov = ids >= 0
        corr = np.zeros((m1 - m0, size, 3), np.float32)
        f = fidx[sel[ids[cov]]]
        l0, l1 = b0[cov][:, None], b1[cov][:, None]
        corr[cov] = l0 * d[f, 0] + l1 * d[f, 1] + (1 - l0 - l1) * d[f, 2]
        if cov.any() and (~cov).any():
            # extend into the chart padding from the nearest covered texel
            _, lab = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 3,
                                                     labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(cov)
            src = np.zeros(lab.max() + 1, np.int64)
            src[lab[ys, xs]] = ys * size + xs
            near = src[lab]
            far = (~cov) & (cv2.distanceTransform((~cov).astype(np.uint8), cv2.DIST_L2, 3) > 6)
            corr = corr.reshape(-1, 3)[near.reshape(-1)].reshape(corr.shape)
            corr[far] = 0
        # the correction is a low-frequency field: remove isolated spikes
        corr = np.dstack([cv2.medianBlur(np.ascontiguousarray(corr[:, :, c]), 5) for c in range(3)])
        a_ = atlas[y0:y1].astype(np.float32)
        atlas[y0:y1] = np.clip(a_ + corr[y0 - m0:y1 - m0], 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# writers
# ---------------------------------------------------------------------------
def write_obj(path, V, F, UV, atlas, jpeg_quality=95):
    path = Path(path)
    tex = path.with_name(path.stem + "_texture.jpg")
    mtl = path.with_suffix(".mtl")
    cv2.imwrite(str(tex), cv2.cvtColor(atlas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    mtl.write_text(f"newmtl material0\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd {tex.name}\n")
    nf = len(F)
    with open(path, "w") as fh:
        fh.write(f"mtllib {mtl.name}\no scan\n")
        fh.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in V))
        fh.write("".join(f"vt {u:.6f} {v:.6f}\n" for u, v in UV))
        fh.write("usemtl material0\n")
        Fi = F + 1
        T = np.arange(nf * 3).reshape(nf, 3) + 1
        fh.write("".join(f"f {a}/{ta} {b}/{tb} {c}/{tc}\n"
                         for (a, b, c), (ta, tb, tc) in zip(Fi, T)))
    return path


def write_glb(path, V, F, UV, atlas, jpeg_quality=95):
    """Self-contained binary glTF 2.0 (positions, uv, indices, embedded JPEG).
    Vertices are split per face corner so every corner has its own UV."""
    nf = len(F)
    pos = V[F.reshape(-1)].astype(np.float32)
    uv = UV.copy().astype(np.float32)
    uv[:, 1] = 1 - uv[:, 1]                       # glTF: v down
    # flat-ish normals help viewers that don't compute them
    n = np.cross(pos[1::3] - pos[0::3], pos[2::3] - pos[0::3])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    nor = np.repeat(n, 3, axis=0).astype(np.float32)
    idx = np.arange(nf * 3, dtype=np.uint32)
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(atlas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    img = jpg.tobytes()

    def pad4(b, fill=b"\x00"):
        return b + fill * ((4 - len(b) % 4) % 4)
    chunks, views_, off = [], [], 0
    for data, target in ((pos.tobytes(), 34962), (nor.tobytes(), 34962), (uv.tobytes(), 34962),
                         (idx.tobytes(), 34963), (img, None)):
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            bv["target"] = target
        views_.append(bv)
        data = pad4(data)
        chunks.append(data)
        off += len(data)
    binary = b"".join(chunks)
    n3 = len(pos)
    gltf = {
        "asset": {"version": "2.0", "generator": "open3dscan"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "scan"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                                    "indices": 3, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                                "metallicFactor": 0.0, "roughnessFactor": 1.0},
                       "doubleSided": True}],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": 4, "mimeType": "image/jpeg"}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views_,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": n3, "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": n3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": n3, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": n3, "type": "SCALAR"},
        ],
    }
    js = pad4(json.dumps(gltf, separators=(",", ":")).encode(), b" ")
    total = 12 + 8 + len(js) + 8 + len(binary)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(js), b"JSON"))
        fh.write(js)
        fh.write(struct.pack("<I4s", len(binary), b"BIN\x00"))
        fh.write(binary)
    return path

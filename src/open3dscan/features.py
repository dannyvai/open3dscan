"""Texture features (SIFT on the colour image) lifted to 3D, used to

* get an initial guess / tie-breaker when the shape alone is ambiguous
  (boxes, cylinders, open-topped partial scans), and
* anchor ICP: `joint_icp` minimises point-to-plane distance AND the distance
  between matched texture features, so flat faces can't slide.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

try:
    import cv2
    _CV_OK = True
except Exception:  # pragma: no cover
    cv2 = None
    _CV_OK = False

from .geometry import depth_to_image_points, transform_points, valid_depth_mask


@dataclass
class ViewFeatures:
    pts: np.ndarray        # (N,3) table frame of the view (metres)
    des: np.ndarray        # (N,128) float32 SIFT descriptors

    def transformed(self, T) -> "ViewFeatures":
        return ViewFeatures(transform_points(T, self.pts), self.des)

    def __len__(self):
        return len(self.pts)


EMPTY = ViewFeatures(np.zeros((0, 3)), np.zeros((0, 128), np.float32))
_sift = None


def available() -> bool:
    return _CV_OK


def extract(frame, calib, obj_mask: np.ndarray, max_kp: int = 3000) -> ViewFeatures:
    """SIFT keypoints on the object (mask dilated a little for context),
    keeping only those with valid depth; 3D = median of nearby depth points."""
    global _sift
    if not _CV_OK:
        return EMPTY
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=max_kp, contrastThreshold=0.02)
    m = obj_mask & valid_depth_mask(frame.depth)
    if m.sum() < 50:
        return EMPTY
    det_mask = ndimage.binary_dilation(m, iterations=6).astype(np.uint8) * 255
    gray = cv2.cvtColor(np.ascontiguousarray(frame.color), cv2.COLOR_RGB2GRAY)
    kps, des = _sift.detectAndCompute(gray, det_mask)
    if des is None or len(kps) == 0:
        return EMPTY
    P = depth_to_image_points(frame.depth, frame.intr)
    h, w = m.shape
    pts, keep = [], []
    for i, k in enumerate(kps):
        u, v = int(round(k.pt[0])), int(round(k.pt[1]))
        sl = (slice(max(v - 2, 0), min(v + 3, h)), slice(max(u - 2, 0), min(u + 3, w)))
        win = m[sl]
        if win.sum() >= 5:
            z = P[sl][win][:, 2]
            if z.max() - z.min() < 0.003:        # skip keypoints on depth edges
                pts.append(np.median(P[sl][win], axis=0))
                keep.append(i)
    if not keep:
        return EMPTY
    pts = transform_points(calib.T, np.asarray(pts, float))
    d = des[keep].astype(np.float32)
    d = np.sqrt(d / (np.abs(d).sum(1, keepdims=True) + 1e-7))     # RootSIFT (as in shapekit)
    return ViewFeatures(pts, d.astype(np.float32))


def match(src: ViewFeatures, dst: ViewFeatures, ratio: float = 0.8):
    """Ratio-test + mutual nearest neighbour matches -> (Ns,3), (Nd,3) pairs."""
    if len(src) < 3 or len(dst) < 3:
        return np.zeros((0, 3)), np.zeros((0, 3))
    bf = cv2.BFMatcher(cv2.NORM_L2)
    fwd = bf.knnMatch(src.des, dst.des, k=2)
    back = bf.match(dst.des, src.des)
    back_map = {m.queryIdx: m.trainIdx for m in back}
    pairs = []
    for mm in fwd:
        if len(mm) < 2:
            continue
        a, b = mm
        if a.distance < ratio * b.distance and back_map.get(a.trainIdx) == a.queryIdx:
            pairs.append((a.queryIdx, a.trainIdx))
    if not pairs:
        return np.zeros((0, 3)), np.zeros((0, 3))
    pairs = np.asarray(pairs)
    return src.pts[pairs[:, 0]], dst.pts[pairs[:, 1]]


def kabsch(X, Y):
    """Rigid T (4x4) minimising |R X + t - Y|."""
    cx, cy = X.mean(0), Y.mean(0)
    H = (X - cx).T @ (Y - cy)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = cy - R @ cx
    return T


def ransac_rigid(X, Y, thresh=0.004, iters=5000, min_sep=0.006, top=5, seed=0):
    """3-point RANSAC on 3D-3D matches. Returns a list of up to `top`
    distinct hypotheses [(T, n_inliers)], best first."""
    n = len(X)
    if n < 3:
        return []
    rng = np.random.default_rng(seed)
    hyps = []
    for _ in range(iters):
        i = rng.choice(n, 3, replace=False)
        a, b, c = X[i]
        if min(np.linalg.norm(a - b), np.linalg.norm(a - c), np.linalg.norm(b - c)) < min_sep:
            continue
        T = kabsch(X[i], Y[i])
        inl = np.linalg.norm(transform_points(T, X) - Y, axis=1) < thresh
        k = int(inl.sum())
        if k >= 3:
            hyps.append((k, T, inl))
    hyps.sort(key=lambda h: -h[0])
    out = []
    for k, T, inl in hyps:
        T = kabsch(X[inl], Y[inl])          # refit on inliers
        k = int((np.linalg.norm(transform_points(T, X) - Y, axis=1) < thresh).sum())
        if all(_rot_deg(T, T2) > 10 or np.linalg.norm(T[:3, 3] - T2[:3, 3]) > 0.01 for T2, _ in out):
            out.append((T, k))
        if len(out) >= top:
            break
    out.sort(key=lambda h: -h[1])
    return out


def _rot_deg(Ta, Tb):
    c = np.clip((np.trace(Ta[:3, :3].T @ Tb[:3, :3]) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(c)))


def agreement(T, X, Y, thresh=0.004) -> int:
    if len(X) == 0:
        return 0
    return int((np.linalg.norm(transform_points(T, X) - Y, axis=1) < thresh).sum())


def _exp(xi):
    w, t = xi[:3], xi[3:]
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-12:
        R = np.eye(3) + K
    else:
        R = np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def joint_icp(src_pts, tgt_pts, tgt_normals, init, voxel, feat_src=None, feat_tgt=None,
              feat_weight=0.3, iters=(30, 20, 20), feat_gate=0.008):
    """Point-to-plane ICP with texture-feature anchors.

    Minimises  sum_i rho(n_i . (T s_i - q_i))^2  +  W sum_k |T f_k - g_k|^2
    where the feature term carries ``feat_weight`` of the total influence.
    Features further than ``feat_gate`` after the current estimate are
    ignored (wrong matches drop out automatically).
    Returns (T, fitness, rmse, n_feature_inliers)."""
    tree = cKDTree(tgt_pts)
    T = init.copy()
    have_f = feat_src is not None and len(feat_src) >= 3
    res_fit, res_rmse, n_f = 0.0, 0.0, 0
    r = np.zeros(0)
    ok = np.zeros(len(src_pts), bool)
    for k, it in zip((4.0, 2.0, 1.0), iters):
        dmax = voxel * k
        for _ in range(it):
            P = transform_points(T, src_pts)
            d, idx = tree.query(P, distance_upper_bound=dmax)
            ok = np.isfinite(d)
            if ok.sum() < 20:
                break
            p, q, n = P[ok], tgt_pts[idx[ok]], tgt_normals[idx[ok]]
            r = np.sum((p - q) * n, axis=1)
            # Tukey weights
            c = dmax
            wgt = np.where(np.abs(r) < c, (1 - (r / c) ** 2) ** 2, 0.0)
            J = np.c_[np.cross(p, n), n]
            A = (J * wgt[:, None]).T @ J
            b = -(J * wgt[:, None]).T @ r
            n_f = 0
            if have_f:
                F = transform_points(T, feat_src)
                e = F - feat_tgt
                en = np.linalg.norm(e, axis=1)
                fin = en < max(feat_gate, 2 * dmax)
                n_f = int(fin.sum())
                if n_f >= 3:
                    W = feat_weight / (1 - feat_weight) * wgt.sum() / n_f
                    for fp, ee in zip(F[fin], e[fin]):
                        Jf = np.c_[-np.array([[0, -fp[2], fp[1]], [fp[2], 0, -fp[0]],
                                              [-fp[1], fp[0], 0]]), np.eye(3)]
                        A += W * Jf.T @ Jf
                        b -= W * Jf.T @ ee
            try:
                xi = np.linalg.solve(A + 1e-9 * np.eye(6), b)
            except np.linalg.LinAlgError:
                break
            T = _exp(xi) @ T
            if np.linalg.norm(xi) < 1e-7:
                break
        res_fit = float(ok.mean()) if len(ok) else 0.0
        rr = r[np.abs(r) < dmax] if len(r) else r
        res_rmse = float(np.sqrt(np.mean(rr ** 2))) if len(rr) else 0.0
    if have_f:
        n_f = agreement(T, feat_src, feat_tgt, 0.004)
    return T, res_fit, res_rmse, n_f

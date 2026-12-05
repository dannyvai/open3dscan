"""Point-cloud processing: segmentation, per-pass registration with loop
closure, flip alignment, fusion and Poisson meshing."""
from __future__ import annotations

import copy

import numpy as np
import open3d as o3d

from .camera import Frame
from . import features as F
from .config import ScanConfig
from .geometry import (TableCalibration, depth_to_image_points, pose_delta, rz,
                       transform_points, valid_depth_mask, z_angle_deg)

reg = o3d.pipelines.registration


# ---------------------------------------------------------------------------
# view extraction
# ---------------------------------------------------------------------------
def working_radius(calib: TableCalibration, cfg: ScanConfig) -> float:
    if cfg.radius_override_mm > 0:
        return cfg.radius_override_mm / 1000
    return max(calib.radius - cfg.radius_margin_mm / 1000, 0.02)


def object_mask(depth, intr, calib: TableCalibration, cfg: ScanConfig, stride=1):
    """Boolean mask (strided image) of pixels inside the scan volume."""
    d = depth[::stride, ::stride]
    from .geometry import Intrinsics
    si = Intrinsics(d.shape[1], d.shape[0], intr.fx / stride, intr.fy / stride,
                    intr.cx / stride, intr.cy / stride)
    P = depth_to_image_points(d, si)
    Pt = transform_points(calib.T, P.reshape(-1, 3)).reshape(P.shape)
    r = np.hypot(Pt[..., 0], Pt[..., 1])
    return ((d > 0) & (Pt[..., 2] > cfg.z_min_mm / 1000) & (Pt[..., 2] < cfg.z_max_mm / 1000)
            & (r < working_radius(calib, cfg)))


def view_mask(frame: Frame, calib: TableCalibration, cfg: ScanConfig):
    """Pixels used from a view: valid depth, inside the scan volume, and NOT
    within a few pixels of a depth discontinuity. Stereo depth smears across
    object edges ("edge fattening"); every view puts that fringe somewhere
    else, which shows up as doubled / layered walls in the fused model."""
    from scipy import ndimage
    d = frame.depth
    m = valid_depth_mask(d) & object_mask(d, frame.intr, calib, cfg)
    k = int(getattr(cfg, "edge_erode_px", 3))
    if k > 0:
        gy, gx = np.gradient(d)
        edge = (np.hypot(gx, gy) > 0.004) | (d <= 0)
        m &= ~ndimage.binary_dilation(edge, iterations=k)
    return m


def frame_to_view(frame: Frame, calib: TableCalibration, cfg: ScanConfig):
    """Segment the object out of one frame -> point cloud in the table frame
    with colours and normals oriented towards the camera. None if empty."""
    m = view_mask(frame, calib, cfg)
    P = depth_to_image_points(frame.depth, frame.intr)
    if m.sum() < 200:
        return None
    pts = transform_points(calib.T, P[m].astype(np.float64))
    cols = frame.color[m].astype(np.float64) / 255.0
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pcd.colors = o3d.utility.Vector3dVector(cols)
    pcd = pcd.voxel_down_sample(cfg.fuse_voxel_mm / 1000)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    if len(pcd.points) < 100:
        return None
    # drop small floating clusters (dust, table-edge remnants, hands)
    v = cfg.voxel_mm / 1000
    labels = np.asarray(pcd.cluster_dbscan(eps=4 * v, min_points=8))
    if labels.max() >= 0:
        counts = np.bincount(labels[labels >= 0])
        keep = np.isin(labels, np.nonzero(counts >= max(30, 0.03 * counts.max()))[0])
        pcd = pcd.select_by_index(np.nonzero(keep)[0])
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * v, max_nn=30))
    pcd.orient_normals_towards_camera_location(calib.camera_position())
    return pcd


def down(pcd, voxel):
    d = pcd.voxel_down_sample(voxel)
    if d.has_normals():
        d.normalize_normals()
    return d


# ---------------------------------------------------------------------------
# registration helpers
# ---------------------------------------------------------------------------
def icp(source, target, init, voxel, iters=(40, 30, 30)):
    T = init
    res = None
    for k, it in zip((4.0, 2.0, 1.0), iters):
        dist = voxel * k
        res = reg.registration_icp(
            source, target, dist, T,
            reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=dist)),
            reg.ICPConvergenceCriteria(max_iteration=it))
        T = res.transformation
    return T, res.fitness, res.inlier_rmse


class PassResult:
    def __init__(self):
        self.views: list[o3d.geometry.PointCloud] = []     # full-res, table frame
        self.views_d: list[o3d.geometry.PointCloud] = []   # downsampled
        self.feats: list[F.ViewFeatures] = []               # texture features (view frame)
        self.ids: list[int] = []                            # session view index of each view
        self.angles: list[float] = []                       # commanded, deg
        self.poses: list[np.ndarray] = []                   # view i -> view 0
        self.flags: list[str] = []
        self.model: o3d.geometry.PointCloud | None = None   # running model (preview)
        self.model_feats: F.ViewFeatures = F.EMPTY          # pooled features, object frame
        self.sign = 0
        self.moves: list[tuple[int, float, float]] = []     # detected object motion


def _arrays(pcd):
    return np.asarray(pcd.points), np.asarray(pcd.normals)


def _fitness(src_pts, tgt_pts, T, dist):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(tgt_pts).query(transform_points(T, src_pts), distance_upper_bound=dist)
    return float(np.isfinite(d).mean())


class PassRegistrar:
    """Incremental registration of the views of one 360 deg pass.

    Each new view is aligned to the growing model. Candidate starting poses:
    the turntable prediction and (if texture is available) a pose estimated
    from SIFT matches against all previous views. Every candidate is refined
    with feature-anchored ICP and the best is kept. If texture confirms a
    pose that differs from the turntable, the object moved on the table: the
    new pose is accepted (within generous limits) and the move is logged."""

    def __init__(self, calib: TableCalibration, cfg: ScanConfig, log=print):
        self.calib, self.cfg, self.log = calib, cfg, log
        self.voxel = cfg.voxel_mm / 1000
        self.r = PassResult()
        self.r.sign = calib.rotation_sign
        self.use_tex = bool(getattr(cfg, "use_texture", True)) and F.available()

    def predict(self, i):
        r, scale = self.r, self.calib.angle_scale
        d = r.angles[i] - r.angles[i - 1]
        return lambda s: r.poses[i - 1] @ rz(-s * scale * d)

    def add_view(self, pcd, angle_cmd, feats: "F.ViewFeatures | None" = None,
                 view_id: int | None = None) -> np.ndarray:
        r = self.r
        i = len(r.views)
        r.ids.append(i if view_id is None else view_id)
        feats = feats if (feats is not None and self.use_tex) else F.EMPTY
        r.views.append(pcd)
        r.views_d.append(down(pcd, self.voxel))
        r.feats.append(feats)
        r.angles.append(angle_cmd)
        if i == 0:
            r.poses.append(np.eye(4))
            r.flags.append("ref")
            r.model = copy.deepcopy(r.views_d[0])
            r.model_feats = feats
            return r.poses[0]
        pred = self.predict(i)
        src = r.views_d[i]
        if r.sign == 0:
            best = None
            for s in (+1, -1):
                init = pred(s)
                T, fit, rmse = icp(src, r.model, init, self.voxel)
                dev_deg, dev_m = pose_delta(init, T)
                ok = dev_deg < self.cfg.icp_max_dev_deg and dev_m * 1000 < self.cfg.icp_max_dev_mm
                score = (ok, fit - 0.005 * dev_deg)
                self.log(f"  direction test {s:+d}: fitness {fit:.3f}, deviation {dev_deg:.1f} deg")
                if best is None or score > best[0]:
                    best = (score, s)
            r.sign = best[1]
            self.log(f"Turntable rotation direction learned: {r.sign:+d}")
        init = pred(r.sign)
        mp, mn = _arrays(r.model)
        sp = np.asarray(src.points)
        # 1) shape-only ICP from the turntable prediction (the normal case)
        T, fit, rmse, _ = F.joint_icp(sp, mp, mn, init, self.voxel)
        flag = "icp"
        # 2) texture check: matches of this view against all previous views
        X, Y = F.match(feats, r.model_feats) if self.use_tex else (np.zeros((0, 3)),) * 2
        nf = F.agreement(T, X, Y) if len(X) else 0
        if len(X) >= 8:
            hyps = F.ransac_rigid(X, Y, thresh=0.004, iters=1500, top=1, seed=i)
            if hyps and hyps[0][1] >= 8 and hyps[0][1] >= 2 * max(nf, 3):
                # texture strongly disagrees with the turntable pose: the
                # object may have moved. Accept only if the shape agrees too.
                Tt, fit_t, rmse_t, nf_t = F.joint_icp(sp, mp, mn, hyps[0][0], self.voxel,
                                                      X, Y, feat_weight=0.2)
                if nf_t >= 8 and nf_t >= 2 * max(nf, 3) and fit_t >= fit - 0.03 \
                        and rmse_t <= rmse * 1.15:
                    T, fit, rmse, nf, flag = Tt, fit_t, rmse_t, nf_t, "texture"
        dev_deg, dev_m = pose_delta(init, T)
        # A pose far from the turntable prediction is accepted (up to 4x the
        # normal limits) when texture confirms it, or when the shape clearly
        # fits better there than at the prediction (a real slip; a symmetric
        # object sliding along itself fits about equally well at both).
        confirmed = flag == "texture" or nf >= 8
        if not confirmed and (dev_deg > self.cfg.icp_max_dev_deg
                              or dev_m * 1000 > self.cfg.icp_max_dev_mm):
            fit_pred = _fitness(sp, mp, init, self.voxel)
            fit_new = _fitness(sp, mp, T, self.voxel)
            if fit_new >= 0.6 and fit_new - fit_pred >= 0.15:
                confirmed = True
                flag = "shape"
        k_lim = 4.0 if confirmed else 1.0
        if (dev_deg > k_lim * self.cfg.icp_max_dev_deg or dev_m * 1000 > k_lim * self.cfg.icp_max_dev_mm
                or fit < 0.25):
            self.log(f"  view {i}: alignment unreliable (fitness {fit:.2f}, {nf}/{len(X)} texture matches agree, {dev_deg:.1f} deg / "
                     f"{dev_m*1000:.1f} mm off the turntable) - using turntable angle")
            T, flag = init, "turntable"
        elif dev_deg > 3.0 or dev_m > 0.003:      # smaller = ordinary ICP correction
            r.moves.append((i, dev_deg, dev_m * 1000))
            how = (f"{nf} texture matches agree, shape fits" if flag == "texture"
                   else "shape alignment" + (f", {nf} texture matches agree" if nf else ""))
            self.log(f"  view {i}: object moved on the table ({dev_deg:.1f} deg, {dev_m*1000:.1f} mm) - "
                     f"followed it ({how})")
        r.poses.append(T)
        r.flags.append(flag)
        r.model += copy.deepcopy(src).transform(T)
        r.model = down(r.model, self.voxel)
        if len(feats):
            ft = feats.transformed(T)
            r.model_feats = F.ViewFeatures(np.vstack([r.model_feats.pts, ft.pts])[-20000:],
                                           np.vstack([r.model_feats.des, ft.des])[-20000:])
        return T

    # ------------------------------------------------------------------
    def optimize(self, loop_deg=80.0):
        """Pose-graph optimisation with loop closures over the full turn.
        Pairwise edges use feature-anchored ICP when texture is available."""
        r, v = self.r, self.voxel
        n = len(r.views_d)
        if n < 3:
            return
        ang = [z_angle_deg(T) for T in r.poses]
        pg = reg.PoseGraph()
        for T in r.poses:
            pg.nodes.append(reg.PoseGraphNode(T))
        n_edges = 0
        arrs = [_arrays(p) for p in r.views_d]
        for i in range(n):
            for j in range(i + 1, n):
                sep = abs((ang[i] - ang[j] + 180) % 360 - 180)
                if j != i + 1 and sep > loop_deg:
                    continue
                init = np.linalg.inv(r.poses[j]) @ r.poses[i]
                X, Y = F.match(r.feats[i], r.feats[j]) if self.use_tex else (np.zeros((0, 3)),) * 2
                fw = 0.1 if len(X) >= 6 else 0.0
                Tij, fit, _, nf = F.joint_icp(arrs[i][0], arrs[j][0], arrs[j][1], init, v,
                                              X if fw else None, Y if fw else None,
                                              feat_weight=fw, iters=(15, 15, 15))
                dd, dm = pose_delta(init, Tij)
                if j != i + 1 and (fit < 0.3 or dd > 5 or dm > 0.01):
                    continue
                info = reg.get_information_matrix_from_point_clouds(
                    r.views_d[i], r.views_d[j], 1.5 * v, Tij)
                pg.edges.append(reg.PoseGraphEdge(i, j, Tij, info, uncertain=(j != i + 1)))
                n_edges += 1
        opt = reg.GlobalOptimizationOption(max_correspondence_distance=1.5 * v,
                                           edge_prune_threshold=0.25, reference_node=0)
        with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
            reg.global_optimization(pg, reg.GlobalOptimizationLevenbergMarquardt(),
                                    reg.GlobalOptimizationConvergenceCriteria(), opt)
        r.poses = [np.asarray(nd.pose) for nd in pg.nodes]
        gap = pose_delta(r.poses[-1], r.poses[0])
        self.log(f"Loop closure: {n_edges} constraints over {n} views")
        if r.moves:
            self.log(f"  object moved during this pass at view(s) {', '.join(str(m[0]) for m in r.moves)}")
        return gap

    def pooled_features(self) -> "F.ViewFeatures":
        pts, des = [], []
        for f, T in zip(self.r.feats, self.r.poses):
            if len(f):
                pts.append(f.transformed(T).pts)
                des.append(f.des)
        if not pts:
            return F.EMPTY
        return F.ViewFeatures(np.vstack(pts), np.vstack(des))

    def fused(self, voxel=None) -> o3d.geometry.PointCloud:
        voxel = voxel or self.cfg.fuse_voxel_mm / 1000
        out = o3d.geometry.PointCloud()
        for pcd, T in zip(self.r.views, self.r.poses):
            out += copy.deepcopy(pcd).transform(T)
        out = down(out, voxel)
        out, _ = out.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.5)
        return out


# ---------------------------------------------------------------------------
# aligning passes (after a flip)
# ---------------------------------------------------------------------------
def _fpfh(pcd, voxel):
    return reg.compute_fpfh_feature(pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=100))


def _score(source, target, T, dist):
    ev = reg.evaluate_registration(source, target, dist, T)
    ev2 = reg.evaluate_registration(target, source, dist, np.linalg.inv(T))
    sym = 0.5 * (ev.fitness + ev2.fitness)
    return sym - 0.1 * ev.inlier_rmse / dist, ev.fitness, ev.inlier_rmse


def align_clouds(source, target, voxel, log=print, tries=8, feat_src=None, feat_tgt=None,
                 n_global=300):
    """Align a flipped pass to the model.

    Candidates: FPFH RANSAC (several seeds), Fast Global Registration, a
    global search over random orientations and - if texture features are
    given - RANSAC on SIFT matches. Every candidate
    is refined with feature-anchored ICP; the winner maximises symmetric
    overlap, low rmse and (when texture exists) agreeing texture matches.
    Returns (T source->target, fitness, rmse)."""
    ext = np.linalg.norm(target.get_max_bound() - target.get_min_bound())
    fv = max(voxel * 2.5, ext / 60)
    s_d, t_d = down(source, fv), down(target, fv)   # keeps averaged outward normals
    sf, tf = _fpfh(s_d, fv), _fpfh(t_d, fv)
    cands = []
    for k in range(tries):
        o3d.utility.random.seed(1234 + k)
        res = reg.registration_ransac_based_on_feature_matching(
            s_d, t_d, sf, tf, True, 1.5 * fv,
            reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
             reg.CorrespondenceCheckerBasedOnDistance(1.5 * fv)],
            reg.RANSACConvergenceCriteria(200000, 0.999))
        cands.append(("shape", res.transformation))
    try:
        res = reg.registration_fgr_based_on_feature_matching(
            s_d, t_d, sf, tf, reg.FastGlobalRegistrationOption(maximum_correspondence_distance=fv))
        cands.append(("shape", res.transformation))
    except Exception:
        pass
    # global search: many random orientations (centroids aligned), coarse
    # ICP each, keep the distinct best. Catches the near-symmetric "almost
    # fits" that feature-based RANSAC can miss on boxes / partial scans.
    from scipy.spatial.transform import Rotation
    ca, cb = t_d.get_center(), s_d.get_center()
    coarse = []
    for Rk in Rotation.random(n_global, random_state=7).as_matrix():
        T0 = np.eye(4)
        T0[:3, :3] = Rk
        T0[:3, 3] = ca - Rk @ cb
        T, fit, rmse = icp(s_d, t_d, T0, fv, iters=(15, 10, 10))
        coarse.append((fit - 0.1 * rmse / fv, T))
    coarse.sort(key=lambda c: -c[0])
    kept = []
    for sc, T in coarse:
        if all(pose_delta(T, U)[0] > 5 or pose_delta(T, U)[1] > 0.004 for U in kept):
            kept.append(T)
        if len(kept) >= 6:
            break
    cands += [("global", T) for T in kept]
    X = Y = np.zeros((0, 3))
    if feat_src is not None and feat_tgt is not None and len(feat_src) and len(feat_tgt):
        X, Y = F.match(feat_src, feat_tgt, ratio=0.85)
        hyps = F.ransac_rigid(X, Y, thresh=0.004, iters=20000, top=4) if len(X) >= 6 else []
        for T, k in hyps:
            if k >= 6:
                cands.append(("texture", T))
        log(f"Flip alignment: {len(X)} texture matches, "
            f"{len([h for h in hyps if h[1] >= 6])} texture hypotheses"
            + (f" (best {hyps[0][1]} agreeing)" if hyps else ""))
    use_f = len(X) >= 6
    src_r, tgt_r = down(source, voxel), down(target, voxel)
    sp, (tp, tn) = np.asarray(src_r.points), _arrays(tgt_r)
    results = []
    for name, T0 in cands:
        T, _, _ = icp(s_d, t_d, T0, fv, iters=(30, 20, 20))      # coarse, shape only
        T_geo, _, _, _ = F.joint_icp(sp, tp, tn, T, voxel)
        outs = [T_geo]
        if use_f:
            T_tex, _, _, _ = F.joint_icp(sp, tp, tn, T0 if name == "texture" else T, voxel,
                                         X, Y, feat_weight=0.3)
            outs.append(T_tex)
        for Tf in outs:
            sc, f, e = _score(src_r, tgt_r, Tf, 2 * voxel)
            nf = F.agreement(Tf, X, Y, 0.004) if use_f else 0
            results.append([sc, Tf, f, e, nf, name])
    # Shape decides; texture breaks ties between near-equal shape fits
    # (symmetric / partial objects have several orientations that fit almost
    # equally well - only texture can tell them apart).
    best_geo = max(r[0] for r in results)
    close = [r for r in results if r[0] >= best_geo - 0.04]
    if use_f and max(r[4] for r in close) >= 6:
        close.sort(key=lambda r: (r[4], r[0]), reverse=True)
    else:
        close.sort(key=lambda r: -r[0])
    results = close
    _, T, fit, rmse, nf, name = results[0]
    log(f"Flip alignment: overlap {fit*100:.0f}%, rmse {rmse*1000:.2f} mm, "
        f"{nf} texture matches agree (winner from {name} candidate, {len(cands)} candidates)")
    return T, fit, rmse


# ---------------------------------------------------------------------------
# meshing
# ---------------------------------------------------------------------------
def build_mesh(pcd, cfg: ScanConfig, log=print) -> o3d.geometry.TriangleMesh:
    pcd = copy.deepcopy(pcd)
    pcd.normalize_normals()
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
        mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=int(cfg.poisson_depth), scale=1.1, linear_fit=False)
    dens = np.asarray(dens)
    if cfg.density_trim > 0:
        mesh.remove_vertices_by_mask(dens < np.quantile(dens, cfg.density_trim))
    bb = pcd.get_axis_aligned_bounding_box()
    bb = o3d.geometry.AxisAlignedBoundingBox(bb.min_bound - 0.003, bb.max_bound + 0.003)
    mesh = mesh.crop(bb)
    if len(mesh.triangles) == 0:
        return mesh
    tri_c, cnt, _ = mesh.cluster_connected_triangles()
    tri_c, cnt = np.asarray(tri_c), np.asarray(cnt)
    mesh.remove_triangles_by_mask(cnt[tri_c] < 0.05 * cnt.max())
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    log(f"Mesh: {len(mesh.vertices):,} vertices, {len(mesh.triangles):,} triangles, "
        f"watertight={mesh.is_watertight()}")
    return mesh


def clean_merged(pcd, cfg):
    out = down(pcd, cfg.fuse_voxel_mm / 1000)
    out, _ = out.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    return out


# ---------------------------------------------------------------------------
# global refinement over all passes (turntable treated as imprecise)
# ---------------------------------------------------------------------------
def global_refine(views_d, feats, poses, cam_pos, groups, voxel, log=print,
                  max_view_angle=70.0, use_tex=True):
    """Joint pose graph over every view of every pass.

    views_d : downsampled clouds, each in its own pass's table frame
    poses   : current view -> model transforms (pass transform included)
    cam_pos : camera centre of each view in its pass's table frame
    groups  : pass index of each view
    Edges connect every pair of views that look at the object from similar
    directions (within and ACROSS passes) - feature-anchored ICP. After the
    optimisation, views whose constraints disagree with the solution are
    rejected (like cameras breaking the turntable geometry in shapekit).
    Returns (poses, keep mask)."""
    n = len(views_d)
    arrs = [_arrays(p) for p in views_d]
    centre = np.mean([transform_points(T, a[0]).mean(0) for T, a in zip(poses, arrs)], axis=0)
    dirs = []
    for T, c in zip(poses, cam_pos):
        d = transform_points(T, c[None])[0] - centre
        dirs.append(d / max(np.linalg.norm(d), 1e-9))
    dirs = np.asarray(dirs)
    pg = reg.PoseGraph()
    for T in poses:
        pg.nodes.append(reg.PoseGraphNode(T))
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            consecutive = groups[i] == groups[j] and j == i + 1
            ang = np.degrees(np.arccos(np.clip(dirs[i] @ dirs[j], -1, 1)))
            if not consecutive and ang > max_view_angle:
                continue
            init = np.linalg.inv(poses[j]) @ poses[i]
            X, Y = F.match(feats[i], feats[j]) if use_tex else (np.zeros((0, 3)),) * 2
            fw = 0.1 if len(X) >= 6 else 0.0
            Tij, fit, _, _ = F.joint_icp(arrs[i][0], arrs[j][0], arrs[j][1], init, voxel,
                                         X if fw else None, Y if fw else None,
                                         feat_weight=fw, iters=(15, 15, 15))
            dd, dm = pose_delta(init, Tij)
            if not consecutive and (fit < 0.3 or dd > 6 or dm > 0.01):
                continue
            info = reg.get_information_matrix_from_point_clouds(views_d[i], views_d[j], 1.5 * voxel, Tij)
            uncertain = not consecutive
            pg.edges.append(reg.PoseGraphEdge(i, j, Tij, info, uncertain=uncertain))
            edges.append((i, j, Tij, groups[i] != groups[j]))
    n_cross = sum(1 for e in edges if e[3])
    opt = reg.GlobalOptimizationOption(max_correspondence_distance=1.5 * voxel,
                                       edge_prune_threshold=0.25, reference_node=0)
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
        reg.global_optimization(pg, reg.GlobalOptimizationLevenbergMarquardt(),
                                reg.GlobalOptimizationConvergenceCriteria(), opt)
    new = [np.asarray(nd.pose) for nd in pg.nodes]
    good = np.zeros(n)
    tot = np.zeros(n)
    for i, j, Tij, _ in edges:
        dd, dm = pose_delta(np.linalg.inv(new[j]) @ new[i], Tij)
        ok = dd < 1.5 and dm < 0.002
        for k in (i, j):
            tot[k] += 1
            good[k] += ok
    keep = (good >= 2) | (good >= 0.4 * np.maximum(tot, 1))
    keep[0] = True
    shift = [pose_delta(a, b) for a, b in zip(poses, new)]
    log(f"Global refinement: {len(edges)} constraints ({n_cross} across passes) over {n} views; "
        f"median correction {np.median([s[0] for s in shift]):.2f} deg / "
        f"{np.median([s[1] for s in shift])*1000:.2f} mm")
    if (~keep).any():
        log(f"  dropped {int((~keep).sum())} inconsistent view(s): "
            f"{', '.join(f'pass {groups[k] + 1} view {k}' for k in np.nonzero(~keep)[0])}")
    return new, keep


def fuse_views(views, poses, keep, voxel):
    out = o3d.geometry.PointCloud()
    for pcd, T, k in zip(views, poses, keep):
        if k:
            out += copy.deepcopy(pcd).transform(T)
    out = down(out, voxel)
    out, _ = out.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.5)
    return out


# ---------------------------------------------------------------------------
# multi-view ICP: every view against all its neighbours, repeated
# ---------------------------------------------------------------------------
def multiview_refine(views, poses, cam_pos, voxel=0.00075, rounds=3, max_view_angle=100.0,
                     log=print):
    """Refines each view against the fused model of the views that look at
    the object from a similar direction (excluding itself), several rounds.
    Sequential registration aligns each view once, against a model that
    already contains earlier errors; this removes the residual layering."""
    n = len(views)
    poses = [np.asarray(T).copy() for T in poses]
    vd = [v.voxel_down_sample(voxel) for v in views]
    centre = np.mean([transform_points(T, np.asarray(v.points)).mean(0) for T, v in zip(poses, vd)], axis=0)
    first = None
    for rnd in range(rounds):
        dirs = []
        for T, c in zip(poses, cam_pos):
            d = transform_points(T, np.asarray(c)[None])[0] - centre
            dirs.append(d / max(np.linalg.norm(d), 1e-9))
        dirs = np.asarray(dirs)
        moved = []
        for i in range(n):
            ang = np.degrees(np.arccos(np.clip(dirs @ dirs[i], -1, 1)))
            nb = [j for j in range(n) if j != i and ang[j] < max_view_angle]
            if len(nb) < 2:
                continue
            model = o3d.geometry.PointCloud()
            for j in nb:
                model += copy.deepcopy(vd[j]).transform(poses[j])
            model = model.voxel_down_sample(voxel)
            model.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=30))
            T = poses[i]
            for dist in (2.6 * voxel, 1.6 * voxel):
                T = reg.registration_icp(vd[i], model, dist, T,
                                         reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=dist)),
                                         reg.ICPConvergenceCriteria(max_iteration=30)).transformation
            dd, dm = pose_delta(poses[i], T)
            if dd < 3.0 and dm < 0.004:          # never jump: this is a refinement
                poses[i] = T
                moved.append((dd, dm))
        if moved:
            md = np.median([m[0] for m in moved]), np.median([m[1] for m in moved]) * 1000
            first = first or md
            if md[0] < 0.05 and md[1] < 0.03:
                break
    if first:
        log(f"Multi-view ICP: {n} views, {rnd + 1} round(s); first-round median correction "
            f"{first[0]:.2f} deg / {first[1]:.2f} mm, last {md[0]:.2f} deg / {md[1]:.2f} mm")
    return poses


# ---------------------------------------------------------------------------
# TSDF volumetric fusion -> Poisson -> Taubin
# ---------------------------------------------------------------------------
def tsdf_fuse(frames_poses, bounds, cfg, log=print):
    """frames_poses: iterable of (frame, mask, T_model_from_depthcam).
    Returns an oriented point cloud (with colours) sampled from the fused
    signed-distance volume, or None if fusion failed."""
    lo, hi = np.asarray(bounds[0]), np.asarray(bounds[1])
    pad = 0.006
    L = float(np.max(hi - lo) + 2 * pad)
    vox = max(float(getattr(cfg, "tsdf_voxel_mm", 0.4)) / 1000, L / 288)
    res = int(np.ceil(L / vox))
    vol = o3d.pipelines.integration.UniformTSDFVolume(
        length=L, resolution=res, sdf_trunc=max(5 * vox, 0.0015),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=(lo - pad).reshape(3, 1))
    n = 0
    for frame, mask, T in frames_poses:
        d = np.where(mask, frame.depth, 0).astype(np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(frame.color)), o3d.geometry.Image(d),
            depth_scale=1.0, depth_trunc=3.0, convert_rgb_to_intensity=False)
        K = frame.intr
        vol.integrate(rgbd, o3d.camera.PinholeCameraIntrinsic(K.width, K.height, K.fx, K.fy, K.cx, K.cy),
                      np.linalg.inv(T))
        n += 1
    pc = vol.extract_point_cloud()
    if len(pc.points) < 1000:
        return None
    if not pc.has_normals():
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * vox, max_nn=30))
    log(f"TSDF fusion: {n} depth frames, voxel {vox*1000:.2f} mm -> {len(pc.points):,} surface points")
    return pc


def smooth_mesh(mesh, iters, log=print):
    if iters <= 0 or len(mesh.triangles) == 0:
        return mesh
    m = mesh.filter_smooth_taubin(number_of_iterations=int(iters))
    m.compute_vertex_normals()
    return m


# ---------------------------------------------------------------------------
# single pass: close the base flat at table height
# ---------------------------------------------------------------------------
def add_flat_bottom(pcd, cfg, log=print, cell=0.0005):
    """For single-pass scans the object stands on the turntable, so its base
    is the table plane (z = 0 in the model frame). The footprint is taken
    from the lowest band of scanned wall points (closed and hole-filled) and
    filled with points at z = 0 (normals down), plus a short wall from the
    table up to where the scan starts. Poisson then gives a flat base."""
    from scipy import ndimage
    P = np.asarray(pcd.points)
    if len(P) < 100:
        return pcd
    zcut = cfg.z_min_mm / 1000
    band = P[P[:, 2] < zcut + 0.004]
    if len(band) < 30:
        log("Flat bottom: no wall points near the table - skipped")
        return pcd
    lo = band[:, :2].min(0) - 0.01
    hi = band[:, :2].max(0) + 0.01
    nx, ny = np.ceil((hi - lo) / cell).astype(int) + 1
    grid = np.zeros((ny, nx), bool)
    ij = np.floor((band[:, :2] - lo) / cell).astype(int)
    grid[ij[:, 1], ij[:, 0]] = True
    r = max(2, int(round(0.0025 / cell)))
    st = ndimage.generate_binary_structure(2, 1)
    grid = ndimage.binary_closing(grid, structure=st, iterations=r)
    grid = ndimage.binary_fill_holes(grid)
    grid = ndimage.binary_opening(grid, structure=st, iterations=1)
    if grid.sum() < 20:
        return pcd
    ys, xs = np.nonzero(grid)
    base = np.c_[lo[0] + (xs + 0.5) * cell, lo[1] + (ys + 0.5) * cell, np.zeros(len(xs))]
    # short wall from z=0 up to the first scanned height along the footprint outline
    edge = grid & ~ndimage.binary_erosion(grid, structure=st)
    ey, ex = np.nonzero(edge)
    dist = ndimage.distance_transform_edt(grid)
    gy, gx = np.gradient(dist)
    nrm = -np.c_[gx[ey, ex], gy[ey, ex]]
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    exy = np.c_[lo[0] + (ex + 0.5) * cell, lo[1] + (ey + 0.5) * cell]
    zs = np.arange(cell, zcut + 0.0015, cell)
    wall = np.concatenate([np.c_[exy, np.full(len(exy), z)] for z in zs]) if len(zs) else np.zeros((0, 3))
    wall_n = np.tile(np.c_[nrm, np.zeros(len(nrm))], (len(zs), 1)) if len(zs) else np.zeros((0, 3))
    cols = np.asarray(pcd.colors) if pcd.has_colors() else None
    out = o3d.geometry.PointCloud(pcd)
    add = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack([base, wall])))
    add.normals = o3d.utility.Vector3dVector(np.vstack([np.tile([0.0, 0.0, -1.0], (len(base), 1)), wall_n]))
    if cols is not None:
        c = np.median(cols[P[:, 2] < zcut + 0.004], axis=0) if len(band) else np.median(cols, 0)
        add.colors = o3d.utility.Vector3dVector(np.tile(c, (len(add.points), 1)))
    out += add
    area = grid.sum() * cell * cell * 1e4
    log(f"Flat bottom: base of {area:.1f} cm² closed at table height")
    return out

# open3dscan

Turntable 3D scanner using an **Intel RealSense D415** and the **HP 3D Automatic
Turntable** (DAVID TT-1), with a PySide6 GUI. You put the object on the table and press
Start. The app turns the table, captures depth views and aligns them on its own. When
it needs the object flipped it tells you, then it aligns the flipped pass to the first
one, merges everything and builds a coloured mesh.

The turntable is driven through `hp_turntable.py` from the sibling folder
`..\rotation_platform_hp`, so that folder needs to sit next to this one (you can change
the path in the GUI).

## Install & run (Windows)

```powershell
cd C:\workspace\open3dscan
uv sync
uv run open3dscan            # or double-click start_scanner.bat
uv run open3dscan --sim      # simulated camera + turntable, no hardware (start_simulator.bat)
```

Plug the D415 into a **USB 3** port. Close the RealSense Viewer first, because only one
program can use the camera at a time.

## Workflow

1. **Connect**: pick RealSense D415 and the turntable COM port (it is listed first
   when it's detected), then press Connect.
2. **Calibrate (once per camera placement)**: take everything off the turntable, press
   *Calibrate turntable* and click on the turntable top in the camera image. The app
   fits the table plane and edge circle and saves the result to
   `~/.open3dscan/table_calibration.json`. A green tint then shows what is inside the
   scan volume, and a blue ring marks the working circle.
3. **Scan**: put the object near the centre and press **Start scan**. The first pass is
   one full turn (24 views by default).
   *No flip needed?* Choose **Passes → 1 pass (single turn, no flip)**. The base the
   camera never sees is then closed **flat at table height**, since the object stands
   on the turntable. You get a closed model with a flat bottom, which is right for
   anything with a flat base, and the scan takes half the time. Set `Mesh trim` to 0
   for a fully watertight mesh, for example for 3D printing.
4. **Flip** (2–3 passes): the banner turns orange and the app beeps. Lay the object on a different
   side, keep it inside the circle, and press **Continue** (or Space).
5. When it finishes, the mesh appears in the 3D view. **Export mesh** writes STL, PLY
   (with colours), OBJ or GLB in mm by default.

Every scan is saved in `scans/scan_YYYYMMDD_HHMMSS/` with the raw depth and the raw
RGB image of each view (needed for the texture), `session.json`, the per-pass clouds, `merged_cloud.ply` and `mesh.ply`. To
re-run the processing with different settings (volume, voxel size, mesh detail), use
**Reprocess session…**. You don't need to rescan.

## How it works

* **Capture** is tuned for small objects:
  * The default is 1280×720 depth and colour at **6 fps**. That leaves USB bandwidth to
    spare and gives auto-exposure time to settle.
  * The default preset is **High Accuracy**. You can also load a RealSense Viewer
    `.json` file; that needs advanced mode, which you enable once in the Viewer.
  * Depth units are 0.1 mm and the laser runs at full power.
  * At every turntable stop the app discards the first frames and builds a **new**
    filter chain: depth→disparity, optional spatial filter, temporal filter,
    disparity→depth. Starting fresh at each stop means the temporal filter never mixes
    in depth from while the table was moving. The app then combines **20 frames**
    (15–30 recommended) with a per-pixel median that ignores zeros. It drops pixels
    that were valid in fewer than half the frames, or whose values flicker (large
    inter-quartile spread).
  * **Decimation and hole filling are never used.** The spatial filter is off by
    default. If you enable it, it runs mild (α 0.5, δ 20, magnitude 2) with its hole
    filling off.
  * Depth stays on the **native depth-sensor grid**. The app doesn't use `rs.align`.
    Instead it colours each depth pixel by projecting it into the RGB camera with the
    factory extrinsics, so geometry is never resampled.
  * The log reports the frame-to-frame depth noise inside the scan volume for every
    view, plus the expected noise after the median. Use it to tune the settings.
* **Table frame**: the turntable axis is +z, and the origin is the centre of the table
  top. Only points above `Ignore below` (3 mm by default) and inside the working radius
  are kept, so the table never ends up in the scan. The flip pass fills in the bottom.
* **Per-pass registration (follows the object if it moves)**: the turntable angle
  predicts each view's pose, and ICP against the growing model refines it. If the
  object slips on the table, the pose moves away from the prediction, and the app
  accepts that move when:
  * the texture confirms it (SIFT features on the colour image, matched against
    every earlier view), or
  * the shape fits clearly better at the new pose than at the prediction.

  The log reports each move, for example
  `view 8: object moved on the table (4.7 deg, 3.7 mm)`. A symmetric object sliding
  along itself fits about equally well in both poses, so it never counts as a move.
  After the full turn, a pose graph with loop closures (lightly anchored by texture)
  spreads out the remaining error.
* **Self-calibration**: on the first scan the app learns which way the table turns.
  After every pass it measures the real rotation axis (tilt and centre offset) and the
  real/commanded step ratio, then updates the saved calibration. The log shows the
  matching driver `UNITS_PER_DEGREE`, which is useful because the driver's 30.0 came
  from reading the dial.
* **Flip alignment**: the app collects candidate poses from three sources: FPFH
  shape features (RANSAC plus Fast Global Registration), a global search over 300
  random orientations, and texture (RANSAC on SIFT matches between the passes, in
  3D). It refines every candidate. **Shape decides**, and texture only chooses among
  candidates that fit almost equally well. Boxes and other near-symmetric or partial
  scans have several orientations like that, and only texture can tell them apart.
* **Mesh**: screened Poisson reconstruction with vertex colours. Low-support surfaces
  are trimmed (`Mesh trim` 0 gives a watertight mesh), and small floating pieces are
  removed.
* **Global refinement (the turntable isn't treated as exact)**: after the flip, every
  view of every pass goes into one pose graph. Edges connect views that look at the
  object from similar directions, within a pass and across passes, using
  feature-anchored ICP. Views whose constraints disagree with the solution are
  dropped (the same idea as shapekit rejecting cameras that break the turntable
  geometry). The final point cloud is fused from all the kept views.
* **Edge cleanup**: stereo depth smears across object edges ("edge fattening"), and
  every view puts that fringe somewhere else, which shows up as layered or doubled
  walls. Pixels within 3 px of a depth discontinuity are dropped from every view
  before registration and fusion. (`Edge cleanup (px)`)
* **Multi-view ICP**: after the global pose graph, every view is refined against the
  fused model of all its neighbouring views, from both passes, for up to 3 rounds.
  Sequential registration aligns each view only once, against a model that already
  contains earlier errors. On a real scan, this plus edge cleanup turned the layered
  box ends into single clean walls.
* **TSDF fusion**: the final surface comes from volumetric fusion of all the depth
  frames with their refined poses (0.4 mm voxels), not from raw points. Each view's
  noise is averaged away. The fused surface is then meshed with Poisson (watertight)
  and lightly Taubin-smoothed. (`Mesh from`, `Mesh smoothing`)
* **Texture map** (ported from shapekit's `texture.py`):
  * **Photo alignment**: the mesh is rendered with its consensus colours into each
    camera. ECC finds the image shift that best matches the real photo, and that
    shift becomes a small camera rotation. This absorbs leftover turntable or ICP
    pose error and small RGB-to-depth calibration error. In testing, cameras that
    were deliberately 5 px off came back to about 0.3 px.
  * **Best view per face**: the score is projected area × viewing angle × distance
    from the image centre. Faces near depth edges are penalised, because a small
    error there would paint background onto the object. The choices are then
    smoothed between neighbouring faces.
  * **Per-view colour gain correction.**
  * **Charts**: UVs come straight from projection into the source photo. The charts
    are shelf-packed into a 4096² atlas (2048 and 8192 are also available) and
    filled from the **raw RGB images** at full camera resolution.
  * **Multiband seam levelling**: the low frequencies are blended across every view
    that sees a vertex, and the detail comes from the best view. Samples on depth
    edges are skipped, and the correction field is median-filtered, so there are
    no bright specks.
  * Outputs: `textured_model.obj` (+ `.mtl` and `_texture.jpg`) and a self-contained
    `textured_model.glb`, in mm by default. The "Textured" item in the 3D view shows
    a preview.
* **Time remaining**: the bar next to the progress shows "~m:ss left", split into
  scanning and processing. Scanning time is measured from the views captured so
  far. Processing time is learned from your previous scans on the same PC, saved in
  `~/.open3dscan/timing.json`. The time you spend flipping the object isn't
  included.

On the simulator, the test (`uv run pytest -s`) reconstructs the test object with about
0.1 mm median surface error. It also detects a deliberate 2% turntable step error and
the reversed rotation direction.

## Tips for good scans

* **Camera height matters most.** Put the camera so it looks **down at about
  35–45°**. When it sits low (about 15 cm above the table, looking almost
  sideways), High Accuracy drops the object's top face. Each pass then becomes an
  open box, and lining up the flip gets much harder.

* **D415 or D435**: pick the camera under *Device*. If both are plugged in, they show up
  separately. Each camera keeps its own turntable calibration
  (`~/.open3dscan/table_calibration_<serial>.json`), and selecting one sets Intel's
  recommended depth resolution: 1280×720 for the D415, 848×480 for the D435. Because
  of its wider field of view, the D435 sees a small object with fewer pixels and
  more noise than the D415 at the same distance. Put it closer: its minimum distance
  is about 28 cm at 1280×720 and less at 848×480. The *Colour* setting
  (1280×720 or 1920×1080) only affects the texture, on either camera.
* **Distance**: the D415 needs about **45 cm** minimum at 1280×720. At 848×480 it can
  get closer, at lower resolution. Aim the camera down at about 25–35° so it sees the
  table top and the object's top.
* **Surfaces**: shiny, black or transparent surfaces don't scan well. Use a coat of
  scanning spray or dry shampoo.
* **Symmetric objects** (cylinders, spheres) give ICP nothing to lock on to. The
  turntable pose takes over automatically, but aligning after a flip can fail. Put a few
  small stickers or blobs of putty on the object.
* **Lighting**: keep it steady and indirect. The colour comes from the RGB camera.
* **Moving the camera**: if you move the camera or the turntable, calibrate again. The
  learned rotation direction and step scale carry over. Calibrations made before the
  native-depth-grid change are flagged, and the app asks you to calibrate once more.
* **Scan time**: at 6 fps with 20 frames, each view takes about 4 s, so 24 views is
  about 2 minutes per pass. If you need it faster, use 15 fps.

## Files

| file | purpose |
|---|---|
| `src/open3dscan/app.py` | PySide6 GUI |
| `src/open3dscan/scanner.py` | scan orchestration, sessions, reprocess, export |
| `src/open3dscan/pipeline.py` | segmentation, ICP, pose graph, flip alignment, Poisson |
| `src/open3dscan/geometry.py` | depth to points, turntable calibration, axis fitting |
| `src/open3dscan/camera.py` | RealSense capture thread + averaged capture |
| `src/open3dscan/turntable.py` | adapter for `rotation_platform_hp/hp_turntable.py` |
| `src/open3dscan/features.py` | SIFT/RootSIFT texture features in 3D, feature-anchored ICP, RANSAC |
| `src/open3dscan/texture.py` | texture atlas: photo alignment, best-view labelling, charts, multiband, OBJ/GLB |
| `src/open3dscan/sim.py` | ray-cast simulated D415 + turntable |
| `src/open3dscan/viewer.py` | pyqtgraph OpenGL 3D view |

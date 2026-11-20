# Porting TreeDBH to iOS

A guide for building the iOS version from the Android app in `android/`. The measuring logic is small and is
plain maths, so most of it ports line by line. The work is in the phone-specific parts: camera image, camera pose
and the model runtime. Read `android/README.md` first to see how the app is used.

**No depth (since Orb's reply to our 12 Nov email).** Orb wants the method to use only the camera positions and the
photos, like Orb Vision. **Do not use depth on iOS either**: no LiDAR, no `sceneDepth`, no raycasts or hit tests for
the distance. The distance comes only from the walk-around (camera positions + trunk edges, circle fit), so the iOS
version works on every iPhone and measures the same way as Orb Vision.

## The files, and what to port

| Android file | What it does | iOS |
|---|---|---|
| `TrunkMath.kt` | All the geometry: edge search in the mask, sub-pixel edges, angle between rays, DBH from angle + distance, circle fit for walk-around, breast-height column. No Android code in it. | Port line by line to Swift (`TrunkMath.swift`). Port `TrunkMathTest.kt` to XCTest too: same inputs, same expected numbers. If those tests pass, the maths is the same. |
| `TrunkAnalyzer.kt` | One camera frame to one reading: cuts the 96 px strip, runs the model, finds the edges, turns them into two world rays seen from above, sanity checks. No depth. | Port the logic; swap the image access and the ONNX calls (below). |
| `MainActivity.kt` | ARCore session (depth off), every frame: pose, ground plane; walk-around circle fit, kept photos (7 saved per tree), progress bar, screen. | Rewrite in SwiftUI + ARKit. Keep the thresholds in the table below. |
| `TreeStore.kt` | Saves each tree: photo JPG, one line in `trees.csv` (time, dbh_cm, fit_rms_cm, distance_m, places, span_deg, quick_dbh_cm, lat, lon, species, tape_cm, breast_height_m, ground_found, quality, note, photo, log, capture; quick_dbh_cm stays empty because the quick estimate is off), a `.jsonl` log of every frame, and `capture_<time>/` with 7 photos + Trees.json in Orb's layout. Share CSV, or everything as one zip. | Rewrite (FileManager + share sheet). Keep the **same CSV header**. |
| `BackgroundRenderer.kt` | Draws the camera image with OpenGL. | Not needed: `ARSCNView` / `RealityKit ARView` draws the camera for you. |
| `app/src/main/assets/trunk_strip_light.onnx` | The trunk mask model (11.4 MB). | Use the same file. |

## The model

- File: `android/app/src/main/assets/trunk_strip_light.onnx`. Siggi's light model (US22), exported from
  `TrunkSegNet(arch="light")`, opset 17.
- Input name `photo`, float32, shape `1 x 3 x H x 96` (NCHW, H can be any height). RGB scaled to 0..1, then
  normalised with mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.
- Output name `logits`: one logit per pixel, `1 x 1 x H x 96` (read it as H x 96). Trunk = logit > 0.
  (The file allows any width too, but the model was trained on 96 px strips, so always give it 96.)
- Runtime on iOS: ONNX Runtime has an iOS package (`onnxruntime-objc` on CocoaPods, or the Swift Package Manager
  package `onnxruntime-swift-package-manager`). This needs no conversion. Converting to Core ML is possible later if
  speed is a problem; first get it working with ONNX Runtime.
- On the S24 it takes 38 to 70 ms per frame on 4 CPU threads.

## One frame, step by step (what `TrunkAnalyzer.analyze` does)

The camera image is stored **sideways** (landscape) on both Android and iOS, while the phone is held upright. So
the trunk lies **across** the image: heights run along the image's x, and the trunk's width runs along the image's y.

1. **Scale** the image so its focal length is `fx = 320` px (what the model was trained on):
   `scale = 320 / fx`, scaled size = `(width * scale, height * scale)`.
2. **Breast height column**: once a ground plane is known, `TrunkMath.breastColumn` gives the image column that is
   1.3 m (setting) above the ground, at the distance of the walk-around circle, or 1 m before the circle exists.
   Without a ground plane use the image centre column `cx`. While the phone looks down (more than about 45 degrees),
   do not analyse: only look for the ground.
3. **Cut the strip**: 96 columns (at the scaled size) centred on that column, the full image height. Nearest-pixel
   sampling, YUV to RGB, normalise, run the model.
4. **Edges**: for each of the 17 columns in the middle of the strip (48 - 8 to 48 + 8), find the run of trunk
   pixels nearest the image's centre row (`trunkRun`). Reject the column if the run touches the image border (the
   trunk edge is not visible). Refine both ends to sub-pixel where the logit crosses 0 (`subPixelRun`). Drop runs
   whose middle is more than 4 px from the median middle (a branch). Need **at least 5** runs.
5. The two edges = median top and median bottom of the runs. **Angle** `a` between the rays through them
   (`angleBetween`). Reject if `a > 60 degrees` (too close).
6. **Walk-around** (the only method, no depth): every frame gives the two edge rays in world space (`worldRay`), seen
   from above (x, z only). These go to the circle fit; the DBH is the circle's diameter.

## Every frame in the screen code (`MainActivity`)

| Rule | Value |
|---|---|
| Blurred (walk-around skips the frame) | speed > 0.4 m/s or turn > 40 deg/s or gap > 0.5 s |
| Walk-around adds a place | after 1 s of stable tracking, edge rays not near vertical, moved >= 3 cm since the last place, max 400 |
| Circle fit | from 6 places, `fitCircleRobust` (RANSAC): circles from many groups of 4 places, the one most places agree with (lines within 1.5 cm) is fitted again; places after a tracking jump are outvoted |
| Believable fit | radius 0.5 to 75 cm, every camera at least 10 cm outside the trunk and under 5 m away |
| Walk-around **done** | span >= 30 degrees around the trunk and >= 8 places used (60 to 90 degrees is best; the bar is full at the target set in Settings: 45, 60 or 90 degrees, default 60) |
| Capture photos | keep a frame every 5 cm walked (max 60, thinned to every second when full); on save pick 7 spread evenly over the walked arc (`spreadPicks`) and write `capture_<time>/Trees.json` + images (see `TreeStore.kt`) |
| Tracking lost | > 150 ms: reset the measurement; message only after 300 ms |
| Ground plane | a horizontal upward plane at least 0.5 m below the camera |
| Camera and tracking | fixed focus (autofocus broke the S24's tracking), 30 fps, one update per camera frame; model on 2 threads so the tracking keeps its share of the processor |

## ARCore to ARKit

| ARCore (Android) | ARKit (iOS) | Watch out |
|---|---|---|
| `Frame.acquireCameraImage()` (YUV, 640 x 480 on the S24) | `ARFrame.capturedImage` (`CVPixelBuffer`, YCbCr 4:2:0 bi-planar, usually 1920 x 1440) | Bigger image; the scaling to fx 320 handles it. |
| `Camera.getImageIntrinsics()` | `ARCamera.intrinsics` (3 x 3, column-major: fx = `[0][0]`, fy = `[1][1]`, cx = `[2][0]`, cy = `[2][1]`) for `ARCamera.imageResolution` | |
| `Camera.getPose()` (position + quaternion) | `ARCamera.transform` (4 x 4 matrix; position = last column, rotation = top-left 3 x 3) | Both: camera looks along -Z, image x right = +X, image y down = -Y, world y is up. So `worldRay` and `breastColumn` should work unchanged, but **check it** (test below). |
| `Camera.getTrackingState()` | `ARCamera.trackingState` (`.normal`, `.limited(reason)`) | |
| `transformCoordinates2d(IMAGE_PIXELS -> VIEW)` | `ARFrame.displayTransform(for:viewportSize:)` (normalised image to normalised view) | Needed to draw the edges and strip on the screen. |
| `Plane`, `HORIZONTAL_UPWARD_FACING` | `ARPlaneAnchor` with `planeDetection = .horizontal` | Ground height = the anchor's `transform.columns.3.y`. |
| Fused location | Core Location | |
| (no depth) | Do **not** turn on `frameSemantics = .sceneDepth` or use raycasts for distance | Orb's rule: camera positions and photos only. |

## Checking the port

1. `TrunkMath` tests in XCTest give the same numbers as `TrunkMathTest.kt` (e.g. a 20 cm trunk seen from 1 m gives
   DBH 0.20 m; a quarter circle around a 20 cm trunk gives r = 0.10 m and span 90 degrees).
2. Camera convention: aim at something straight ahead; `worldRay` at the image centre should point the way the
   phone looks. Walk around a can or a bin: the map should show your positions on a circle around it.
3. A drink can or a bottle of known width indoors (good light, some texture around), then real trees with a tape:
   write `tape 23.5` in the note, export `trees.csv`, run `python android/tools/field_test.py trees.csv`.

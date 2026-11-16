# Porting TreeDBH to iOS

A guide for building the iOS version from the Android app in `android/`. The measuring logic is small and is
plain maths, so most of it ports line by line. The work is in the phone-specific parts: camera image, camera pose
and the model runtime. Read `android/README.md` first to see how the app is used.

**No depth (since Orb's reply to our 12 Nov email).** Orb wants the method to use only the camera positions and the
photos, like Orb Vision. The Android app no longer uses depth or hit tests: walk-around is the only method, so the
iOS version works on every iPhone, LiDAR or not. The depth and hit-test notes below are kept only as history.

## The files, and what to port

| Android file | What it does | iOS |
|---|---|---|
| `TrunkMath.kt` | All the geometry: edge search in the mask, sub-pixel edges, angle between rays, DBH from angle + distance, circle fit for walk-around, breast-height column. No Android code in it. | Port line by line to Swift (`TrunkMath.swift`). Port `TrunkMathTest.kt` to XCTest too: same inputs, same expected numbers. If those tests pass, the maths is the same. |
| `TrunkAnalyzer.kt` | One camera frame to one reading: cuts the 96 px strip, runs the model, finds the edges, turns them into two world rays seen from above, sanity checks. No depth. | Port the logic; swap the image access and the ONNX calls (below). |
| `MainActivity.kt` | ARCore session (depth off), every frame: pose, ground plane; walk-around circle fit, kept photos (7 saved per tree), progress bar, screen. | Rewrite in SwiftUI + ARKit. Keep the thresholds in the table below. |
| `TreeStore.kt` | Saves each tree: photo JPG, one line in `trees.csv` (time, dbh_cm, fit_rms_cm, distance_m, places, span_deg, lat, lon, note, photo, log, capture), a `.jsonl` log of every frame, and `capture_<time>/` with 7 photos + Trees.json in Orb's layout. Share CSV. | Rewrite (FileManager + share sheet). Keep the **same CSV header**. |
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
2. **Breast height column**: if a ground plane is known and there is a distance from earlier frames (0.2 to 5 m),
   `TrunkMath.breastColumn` gives the image column that is 1.3 m above the ground. Otherwise use the image centre
   column `cx`.
3. **Cut the strip**: 96 columns (at the scaled size) centred on that column, the full image height. Nearest-pixel
   sampling, YUV to RGB, normalise, run the model.
4. **Edges**: for each of the 17 columns in the middle of the strip (48 - 8 to 48 + 8), find the run of trunk
   pixels nearest the image's centre row (`trunkRun`). Reject the column if the run touches the image border (the
   trunk edge is not visible). Refine both ends to sub-pixel where the logit crosses 0 (`subPixelRun`). Drop runs
   whose middle is more than 4 px from the median middle (a branch). Need **at least 5** runs.
5. The two edges = median top and median bottom of the runs. **Angle** `a` between the rays through them
   (`angleBetween`). Reject if `a > 60 degrees` (too close).
6. *(Removed: the app no longer uses depth.)* **Distance to the trunk front `s`**:
   - First choice: AR hit tests on screen points between the two edges (at 15% to 85% of the way from one edge to
     the other). Need at least 2 hits. Reject if they spread more than 25% of their median.
   - Fallback: the depth map, sampled between the edges, only if it is fresh (< 1 s old) and has data. Reject if
     the spread (IQR) is more than 15% of the median.
7. *(Removed with step 6.)* **DBH**: `D = s / (1 - sin(a/2))` (distance to the centre), `DBH = 2 D sin(a/2)`. Reject if DBH > 1.5 m.
8. **Walk-around** (the method now): every frame gives the two edge rays in world space (`worldRay`), seen from above
   (x, z only). These go to the circle fit.

## Every frame in the screen code (`MainActivity`)

| Rule | Value |
|---|---|
| Blurred (walk-around skips the frame) | speed > 0.4 m/s or turn > 40 deg/s or gap > 0.5 s |
| Walk-around adds a place | after 1 s of stable tracking, edge rays not near vertical, moved >= 3 cm since the last place, max 400 |
| Circle fit | from 6 places; drop places whose lines miss the circle by > 2 cm, one at a time, keep >= 4 |
| Believable fit | radius 0.5 to 75 cm, every camera at least 10 cm outside the trunk and under 5 m away |
| Walk-around **done** | span >= 30 degrees around the trunk and >= 8 places used (60 to 90 degrees is best; the bar is full at 90) |
| Capture photos | keep a frame every 5 cm walked (max 60, thinned to every second when full); on save pick 7 spread evenly over the walked arc (`spreadPicks`) and write `capture_<time>/Trees.json` + images (see `TreeStore.kt`) |
| Tracking lost | > 150 ms: reset the measurement; message only after 300 ms |
| Ground plane | a horizontal upward plane at least 0.5 m below the camera |

## ARCore to ARKit

| ARCore (Android) | ARKit (iOS) | Watch out |
|---|---|---|
| `Frame.acquireCameraImage()` (YUV, 640 x 480 on the S24) | `ARFrame.capturedImage` (`CVPixelBuffer`, YCbCr 4:2:0 bi-planar, usually 1920 x 1440) | Bigger image; the scaling to fx 320 handles it. |
| `Camera.getImageIntrinsics()` | `ARCamera.intrinsics` (3 x 3, column-major: fx = `[0][0]`, fy = `[1][1]`, cx = `[2][0]`, cy = `[2][1]`) for `ARCamera.imageResolution` | |
| `Camera.getPose()` (position + quaternion) | `ARCamera.transform` (4 x 4 matrix; position = last column, rotation = top-left 3 x 3) | Both: camera looks along -Z, image x right = +X, image y down = -Y, world y is up. So `worldRay` and `breastColumn` should work unchanged, but **check it** (test below). |
| `Camera.getTrackingState()` | `ARCamera.trackingState` (`.normal`, `.limited(reason)`) | |
| `Frame.hitTest(x, y)` on `DepthPoint` / `Point` | `ARFrame.raycastQuery(from:allowing:alignment:)` with `.estimatedPlane` + `session.raycast`, or the older `ARFrame.hitTest(_:types: .featurePoint)` | Check whether the point is in view or normalised image coordinates. |
| Depth API (`acquireDepthImage16Bits`, mm, needs `& 0x1fff` on the S24) | `frameSemantics = .sceneDepth` / `.smoothedSceneDepth`: `ARFrame.sceneDepth.depthMap` (Float32 metres, 256 x 192, lined up with `capturedImage`) | **Only on LiDAR iPhones (Pro models).** Not needed any more: the app uses no depth, so every iPhone works. |
| `transformCoordinates2d(IMAGE_PIXELS -> VIEW)` | `ARFrame.displayTransform(for:viewportSize:)` (normalised image to normalised view) | Needed to draw the edges and strip on the screen. |
| `Plane`, `HORIZONTAL_UPWARD_FACING` | `ARPlaneAnchor` with `planeDetection = .horizontal` | Ground height = the anchor's `transform.columns.3.y`. |
| Fused location | Core Location | |

## Checking the port

1. `TrunkMath` tests in XCTest give the same numbers as `TrunkMathTest.kt` (e.g. a 20 cm trunk seen from 1 m gives
   DBH 0.20 m; a quarter circle around a 20 cm trunk gives r = 0.10 m and span 90 degrees).
2. Camera convention: aim at something straight ahead; `worldRay` at the image centre should point the way the
   phone looks. Walk around a can or a bin: the map should show your positions on a circle around it.
3. A drink can or a bottle of known width indoors (good light, some texture around), then real trees with a tape:
   write `tape 23.5` in the note, export `trees.csv`, run `python android/tools/field_test.py trees.csv`.

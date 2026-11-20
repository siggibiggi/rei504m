# TreeDBH: measure a tree's DBH with the phone

An Android app (all on the phone, no internet) for the REI504M industry project with Orb ehf (Group 3, 2026).
It measures the trunk diameter at breast height (DBH) of a real tree **without depth**, the way Orb asked
(Orb, reply to our email of 12 Nov 2026: the method should use the camera positions and the photos; Orb Vision has
no depth). ARCore depth is switched off.

How it measures:

- **Ground first.** You point the phone at the ground by your feet for a moment. ARCore finds the ground plane, and
  breast height is placed 1.3 m above it (1.37 m can be chosen in Settings). Until the ground is found, the app uses
  the photo centre as breast height.
- **Walk around.** You walk slowly around the trunk. In every frame the trunk mask model finds the trunk's two edges
  at breast height. With ARCore's camera position, each frame gives two lines that touch the trunk. The trunk circle
  is fitted to these lines with RANSAC: the circle that most places agree with wins, so places from after an ARCore
  tracking jump are outvoted. This is the project's two-step method (mask model, then geometry).
- **How far around.** A DBH needs at least 30 degrees around the trunk (and at least 8 places). The bar fills up to
  the target in Settings (45, 60 or 90 degrees, default 60). On Orb's first Haukadalur photos the two posed photos
  were only about 6 degrees apart, which is far too little.
- **Photos.** While you walk, the app keeps a photo every 5 cm walked, shows a thumbnail and gives a short buzz. When
  you save, it keeps **7 photos spread evenly around the trunk** with their camera positions, in the layout of Orb's
  datasets (`Trees.json`), so our own trees can be run through the project's scripts.
- **Saved with each tree:** DBH, fit quality, GPS position (last known location), species, tape value (optional),
  note, and a quality label: **Good** (60 degrees or more, fit within 1 cm, ground found), **OK** (30 degrees or
  more), **Check** (less).
- **Auto-save** (Settings): saves by itself when the target is reached, the fit is tight and the ground is known.

The trunk mask model is Sigurður Kjartansson's light phone model (US22: 2.85 million numbers, reads only a 96-pixel
strip around breast height), trained on Orb's dataset_5nov (job 15827986): 0.09 s per tree on 4 CPU threads, and on
366 synthetic test trees 1.31 cm MAE, 90% within 3 cm. It was trained on synthetic trees only.

The one-photo "quick estimate" (a distance model) is **switched off** (`QUICK_ON = false` in `MainActivity.kt`). It
was rejected for real trees and its two big models took processor time from ARCore's tracking. It is not shown and
not saved. The code stays for the record, and the `quick_dbh_cm` column stays empty.

## Results so far

- **Orb's real trees, on the phone:** the button "Test on Orb's real trees (Haukadalur)" runs the app's own model and
  circle fit on Orb's 47 real Haukadalur trees, with the camera positions Orb corrected on 19 Nov (3 photos per
  tree, no depth). On a Galaxy S24: **median error 1.43 cm, 80% within 3 cm, 41 of 47 trees measured**. Orb's photos
  are not in git (`app/src/main/assets/orb_replay/`), so without them the test says the photos are missing.
- **No live field test yet:** the app has not yet been tested by walking around real trees with a tape measure.

## Use
1. Point the phone down at the ground by your feet until the "Ground" step is done.
2. Hold the phone upright at chest height, about 1 m from the trunk, with the trunk through the cross. Good light
   helps ARCore keep track of where the phone is.
3. Walk slowly sideways around the trunk, keeping it in the cross. The bar fills up to the target (white mark at 30
   degrees, the least). The small map shows where you stood and the fitted trunk.
4. **Save tree**: add the tape value (DBH in cm) if you have one, the species (Birch, Spruce, Pine, Larch, Rowan,
   Willow, Aspen, or type another) and a note.
5. **Trees** lists the saved trees. Tap a tree to see its photos, edit, delete or share it. **CSV** shares
   `trees.csv`. **Export all** shares one zip with `trees.csv`, the photos, the frame logs and every tree's capture
   folder (`Trees.json` + 7 photos in Orb's layout).

Overlay: white box = the strip the model reads; blue dots = trunk pixels it found; the line between the two dots = the
trunk edges at breast height (red: problem, yellow: measuring, green: done).

## What is saved (on the phone: Android/data/is.hi.treedbh/files/trees/)
- `trees.csv`: one line per tree: `time, dbh_cm, fit_rms_cm, distance_m, places, span_deg, quick_dbh_cm, lat, lon,
  species, tape_cm, breast_height_m, ground_found, quality, note, photo, log, capture`.
- `tree_<time>.jpg`: a photo for the list. `tree_<time>.jsonl`: every analysed frame (speed, position, edges found)
  and the walk-around edge lines, to analyse later on a PC.
- `capture_<time>/Trees.json` + `images/tree_<time>_view_<0..6>.jpg`: the 7 photos as the camera stores them
  (sideways for an upright phone, like Orb's portrait photos) with, per photo, `CameraLocation` ("X=.. Y=.. Z=.."),
  `RotationQuaternionW/X/Y/Z`, `fx fy cx cy`, image size and time, and per tree `Species`, `Note`, `TapeDBHcm`,
  `AppDBHcm`, `BreastHeightM`, `AppCircle` and `GroundY`. Camera convention (ARCore, written in the file): quaternion
  camera-to-world, the camera looks along -Z, image x is +X, image y is -Y, world Y is up, metres.

## Field test (real trees with a tape)
1. For 10 to 20 trees of different sizes: measure the circumference at 1.3 m with a tape; DBH = circumference / 3.14.
2. Measure each tree in the app (walk 60 to 90 degrees around it).
3. `tools/field_test.py` reads the tape value from the **note**, not from the `tape_cm` column, so also write
   `tape <DBH in cm>` in the note (for example `tape 23.5`).
4. Export `trees.csv` and run `python tools/field_test.py trees.csv`: it prints the error against the tape (MAE,
   median, share within 3 cm), for all trees and by how far around the trunk they were measured.

## Build
Android Studio (AGP 9.5, Kotlin 2.2, minSdk 26, arm64 phones with ARCore), or from the command line with Android
Studio's JDK: `JAVA_HOME=".../Android Studio/jbr" ./gradlew.bat testDebugUnitTest assembleDebug`, then
`adb install -r app/build/outputs/apk/debug/app-debug.apk`.

Unit tests: **22**, all in one file, `app/src/test/java/is/hi/treedbh/TrunkMathTest.kt` (9 test classes in it:
`TrunkMathTest`, `WalkAroundTest`, `FullChainTest`, `SubPixelTest`, `CapturePhotosTest`,
`CapturePhotosClockwiseTest`, `RobustFitTest`, `TreeQualityTest`, `BreastHeightTest`): edge search and sub-pixel edges,
rays and camera geometry, DBH from angle and distance, the circle fit (known trunks, a bad photo dropped, pose
noise, places after a tracking jump outvoted), pixels to rays to circle, the 7 photos spread over the walk, the tape
value and Orb's position format, the quality label, and typed numbers and safe CSV text.

The model file `app/src/main/assets/trunk_strip_light.onnx` (11.4 MB) is exported from the project repo's
`TrunkSegNet(arch="light")` weights (opset 17, input 1 x 3 x H x 96, ImageNet mean/std, output logits). The quick
estimate's two models (`trunk_full.onnx`, `trunk_distance.onnx`) are not in git and are not needed, because the
quick estimate is off. `tools/export_distance.py` can still make them from JURECA's runs.

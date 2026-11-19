# TreeDBH: measure a tree's DBH with the phone

An Android app (all on the phone, no internet) for the REI504M industry project with Orb ehf (Group 3, 2026).
It measures the trunk diameter at breast height (1.3 m) of a real tree **without depth**, the way Orb asked
(Orb, reply to our email of 12 Nov 2026: the model should learn from the camera positions and the images; Orb Vision has no depth):

- **Walk around**: walk slowly around the trunk. In every frame the trunk mask model finds the trunk's two edges at
  breast height; with ARCore's camera position each frame gives two lines that touch the trunk. The trunk circle is
  fitted to the lines most places agree on (RANSAC: ARCore sometimes comes back from a tracking drop with the world
  shifted, and those places are outvoted), the project's two-step method, 0.39 cm on Orb's synthetic trees.
  ARCore depth is switched off.
- The photos must be taken far enough apart: on Orb's real Haukadalur trees the two posed photos were only about
  6 degrees apart and the distance could not be found well. The app shows a bar for how far around the trunk you
  are: at least 30 degrees for a DBH, 60 to 90 degrees is best.
- **Quick estimate** (not shown on screen since 16 Nov, only saved: rough, one photo at a time, about every 1.5 s): a model trained on Orb's synthetic trees guesses
  the distance to the trunk from the photo and the trunk mask ("the NN learns from the imagery"), and
  DBH = 2 D sin(a/2) from the trunk edges. On Orb's 47 real Haukadalur trees this model gave 2.41 cm median error
  (with the JURECA scripts' full-photo masks; the phone version is not yet tested on real trees).
  The S24's photo is narrower than Orb's at the same lens scale, so the border is padded; a rough check on Orb's
  sample photos reads the distance about 5% short with that padding (tools/export_distance.py). Shown and saved next to the walk-around DBH,
  never instead of it. On 154 public real trees standing 1.5 to 8 m away it failed (distance read at half;
  its model only saw 0.1 to 1.3 m), see tools/offline_public_trees.py. It also places breast height (only within 0.2 to 1.3 m) before the walk-around circle exists.
- Each saved tree also keeps **7 photos spread around the trunk with their cameras**, in the layout of Orb's
  datasets (Trees.json), so our own real trees with a tape DBH can be run through the project's scripts.

The trunk mask model is Sigurður Kjartansson's light phone model (US22: 2.85 million numbers, only a 96-pixel strip
around breast height), trained on Orb's dataset_5nov (job 15827986): 0.09 s per tree on 4 CPU threads; on 366
synthetic test trees 1.31 cm, 90% within 3 cm. It has never seen a real tree, so the field test below is the real test.

## Use
1. Hold the phone upright at chest height, 0.5 to 1.5 m from the trunk, with the trunk through the cross.
2. Wait for tracking (good light, some detail in view; slide the phone slowly sideways at first).
3. Walk slowly sideways around the trunk, keeping it in the cross. The bar fills up to 90 degrees (white mark at
   30 degrees, the least). The small map shows where you stood and the fitted trunk.
4. **Save tree**. In the note, write the tape value if you have one, for example `tape 23.5` (cm), and the species.
5. **Trees** shows the saved trees; **Export CSV** shares `trees.csv`.

Overlay: white box = the strip the model reads; blue dots = trunk pixels it found; the line between the two dots = the
trunk edges at breast height (red: problem, yellow: measuring, green: enough of the trunk seen).

## What is saved (on the phone: Android/data/is.hi.treedbh/files/trees/)
- `trees.csv`: one line per tree: time, DBH, fit quality (cm), distance, places used, degrees around the trunk, quick estimate,
  GPS, note, photo, log and capture folder names.
- `tree_<time>.jpg`: a photo for the list; `tree_<time>.jsonl`: every analysed frame (speed, position, edges found)
  and the walk-around edge lines, to analyse later on a PC.
- `capture_<time>/Trees.json` + `images/tree_<time>_view_<0..6>.jpg`: the 7 photos as the camera stores them
  (sideways for an upright phone, like Orb's portrait photos) with, per photo, `CameraLocation` ("X=.. Y=.. Z=.."),
  `RotationQuaternionW/X/Y/Z`, `fx fy cx cy`, and per tree `TapeDBHcm` (from the note), `AppDBHcm`, `QuickDBHcm`, `AppCircle`,
  `GroundY`. Camera convention (ARCore, written in the file): quaternion camera-to-world, the camera looks along -Z,
  image x is +X, image y is -Y, world Y is up, metres. Copy the folder with `adb pull`.

## Field test (real trees with a tape)
1. For 10 to 20 trees of different sizes: measure the circumference at 1.3 m with a tape; DBH = circumference / 3.14.
2. Measure each tree in the app (walk 60 to 90 degrees around it) and put `tape <DBH in cm>` in the note.
3. Export `trees.csv` and run `python tools/field_test.py trees.csv`: it prints the error against the tape (MAE,
   median, share within 3 cm), for all trees and by how far around the trunk they were measured.

## Build
Android Studio (AGP 9.5, Kotlin 2.2, compileSdk 37, minSdk 26), or from the command line with Android Studio's JDK:
`JAVA_HOME=".../Android Studio/jbr" ./gradlew.bat testDebugUnitTest assembleDebug`, then
`adb install -r app/build/outputs/apk/debug/app-debug.apk`. Unit tests (20): `TrunkMathTest` (edge
search, rays), `WalkAroundTest` (circle fit on known trunks, outlier dropped, pose noise), `FullChainTest` (pixels to
rays to circle), `CapturePhotosTest` (7 photos spread over the walk, tape value, position format).
The model file `app/src/main/assets/trunk_strip_light.onnx` is exported from the project repo's
`TrunkSegNet(arch="light")` weights (opset 17, input 1 x 3 x H x 96, ImageNet mean/std, output logits).
The quick estimate's two models (`trunk_full.onnx` 58 MB, `trunk_distance.onnx` 46 MB) are not in git. Make them with
`python tools/export_distance.py <folder with seg_15825247_seed0 and dist_15824994_seed0 from JURECA's runs> app/src/main/assets`
(checks ONNX against PyTorch and the padding on Orb's sample photos). Without them the app works and the quick
estimate is off. With them the debug APK is about 146 MB.

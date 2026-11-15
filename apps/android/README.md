# TreeDBH: measure a tree's DBH with the phone

An Android app (all on the phone, no internet) for the REI504M industry project with Orb ehf (Group 3, 2026).
It measures the trunk diameter at breast height (1.3 m) of a real tree, live, with two methods at once:

- **Live depth**: hold the phone still. The trunk mask model finds the trunk's two edges at breast height, ARCore
  gives the distance to the front of the trunk (first its own 3D points on the trunk from hit tests, the depth map
  only as a fallback, because on the S24 it froze and gave wrong numbers), and DBH = 2 D sin(a/2) with D = s / (1 - sin(a/2))
  (a = angle between the edges, s = distance to the front, D = distance to the trunk centre).
- **Walk around**: walk slowly around the trunk (a quarter circle is plenty). Every frame gives the two edge lines
  from ARCore's camera position; the trunk circle is fitted to all lines (the project's two-step geometry, which gave
  0.39 cm on Orb's synthetic trees). No depth needed, so it also works where ARCore depth is weak.

The trunk mask model is Sigurður Kjartansson's light phone model (US22: 2.85 million numbers, only a 96-pixel strip
around breast height), trained on Orb's dataset_5nov (job 15827986): 0.09 s per tree on 4 CPU threads; on 366
synthetic test trees 1.31 cm, 90% within 3 cm. It has never seen a real tree, so the field test below is the real test.

## Use
1. Hold the phone upright at chest height, 0.5 to 1.5 m from the trunk, with the trunk through the cross.
2. Wait for tracking (good light, some detail in view; slide the phone slowly sideways at first).
3. **Live (depth)**: keep still until it says *Locked*, then **Save tree**.
   **Walk around**: walk slowly sideways around the trunk, keeping it in the cross, until it says *Done* (30 degrees
   or more), then **Save tree**. The small map shows where you stood and the fitted trunk.
4. In the note, write the tape value if you have one, for example `tape 23.5` (cm), and the species.
5. **Trees** shows the saved trees; **Export CSV** shares `trees.csv`.

Overlay: white box = the strip the model reads; blue dots = trunk pixels it found; the line between the two dots = the
trunk edges at breast height (red: problem, yellow: measuring, green: locked).

## What is saved (on the phone: Android/data/is.hi.treedbh/files/trees/)
- `trees.csv`: one line per tree: time, mode, DBH shown, spread, distance, frames, **both** DBH values (live depth
  and walk around), walk-around coverage (degrees, places), GPS, note, photo and log file names.
- `tree_<time>.jpg`: the photo; `tree_<time>.jsonl`: every analysed frame (speed, depth DBH, distance, position)
  and the walk-around edge lines, to analyse later on a PC.

## Field test (real trees with a tape)
1. For 10 to 20 trees of different sizes: measure the circumference at 1.3 m with a tape; DBH = circumference / 3.14.
2. Measure each tree in the app (live, then walk around, or both: both numbers are saved anyway) and put
   `tape <DBH in cm>` in the note.
3. Export `trees.csv` and run `python tools/field_test.py trees.csv`: it prints the error of both methods
   against the tape (MAE, median, share within 3 cm).

## Build
Android Studio (AGP 9.5, Kotlin 2.2, compileSdk 37, minSdk 26), or from the command line with Android Studio's JDK:
`JAVA_HOME=".../Android Studio/jbr" ./gradlew.bat testDebugUnitTest assembleDebug`, then
`adb install -r app/build/outputs/apk/debug/app-debug.apk`. Unit tests: `TrunkMathTest` (DBH formula, edge
search, rays) and `WalkAroundTest` (circle fit on known trunks, outlier dropped, pose noise).
The model file `app/src/main/assets/trunk_strip_light.onnx` is exported from the project repo's
`TrunkSegNet(arch="light")` weights (opset 17, input 1 x 3 x H x 96, ImageNet mean/std, output logits).

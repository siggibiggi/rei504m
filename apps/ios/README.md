# TreeScan 2.0: the phone app on an iPhone, without depth

The iPhone version of Soukaïna's Android app **TreeDBH 2.0** ([`apps/android`](../android/README.md), PRs 14 to 16),
built from her [`apps/IOS_PORT.md`](../IOS_PORT.md). It measures a tree's DBH at breast height with the project's light trunk mask model
(Siggi's US22 model, `trunk_strip_light.onnx`, the same file as on Android) and the project's geometry.

**No depth (Orb's rule, reply to our 12 Nov email).** No LiDAR, no `sceneDepth`, no raycasts or hit tests. The DBH
comes only from walking around the tree: in every frame the model finds the trunk's two edges at breast height, and
with ARKit's camera position each frame gives two lines that touch the trunk; the trunk circle is fitted to these
lines with RANSAC. So it works on every iPhone with ARKit and measures the same way as Orb Vision and the Android app.
Version 1.1 (LiDAR "Live" mode, depth maps saved per photo) is gone; it was never in git, and Óli keeps it as
`TreeScan-iOS_v1.1_LiDAR_backup.zip`.

## The same as the Android app

Line by line from the Kotlin, with the same numbers:

| | |
|---|---|
| Ground first | point the phone at the ground; breast height is placed 1.3 m (or 1.37 m) above ARKit's ground plane, at the walk-around distance (1 m until the circle exists); photo centre until the ground is found; no analysis while looking down |
| Walk around | a place is added after 1 s of stable tracking, when not blurred (speed > 0.4 m/s, turn > 40°/s or gap > 0.5 s) and 3 cm or more from the last place, max 400 |
| Circle fit | from 6 places, `fitCircleRobust` (RANSAC, 150 groups of 4, lines within 1.5 cm, seed 1). The random numbers are java.util.Random's, so the iPhone draws the same groups as Android |
| Believable | radius 0.5 to 75 cm, every agreeing camera at least 10 cm outside the trunk and under 5 m away |
| Done | 30° or more around the trunk and at least 8 places; the bar fills to the target in Settings (45, 60 or 90°, default 60) |
| Photos | one kept every 5 cm walked (max 60, thinned when full), with a thumbnail and a buzz; on save 7 spread evenly over the walk (`spreadPicks`) go into `capture_<time>/Trees.json` + images in Orb's layout |
| Tracking lost | over 150 ms: the measurement restarts; message after 300 ms |
| Camera | fixed focus (the lens and so fx stay the same while walking); a 4:3 30 fps format if the iPhone has one; model on 2 threads |
| Save | tape DBH (optional), species buttons (Birch, Spruce, Pine, Larch, Rowan, Willow, Aspen or typed), note, GPS (if under 2 minutes old); quality **Good** / **OK** / **Check**; auto-save (Settings) |
| Trees | list with quality, tap a tree for its photos, edit, delete, share as zip; **CSV** shares `trees.csv`, **Export all** one zip |
| Test on Orb's trees | the app's own model and circle fit on Orb's photos and camera positions (see below) |

Differences: the tape field can also take the circumference (a normal tape around the trunk), turned into the DBH;
the files are in the Files app (On My iPhone, TreeScan, trees) instead of Android/data.

## What is checked

- **All 22 Android unit tests**, ported to XCTest with the same inputs and expected numbers
  (`TreeScanTests/TrunkMathTests.swift`), pass on the iOS simulator. Three more: the Swift random generator gives
  exactly Java's numbers (printed by Java 23), `trees.csv` has the Android header and columns and `Trees.json` the
  Android layout (save, edit, delete), and the whole chain on real photos (below).
- **The whole chain** (model, strip at breast height, edges, rays, circle fit, through the app's `OrbReplay`) on Orb's
  30 synthetic trees of Sprint 1 (`Sprint 1/Orb_small_dataset_2026`, 7 photos each, camera positions as given), in the
  simulator: **29 of 30 trees measured, median error 1.51 cm, 62% within 3 cm**. A separate Python version of the same
  steps gives the same DBH on all 29 trees (largest difference 0.00 cm), so the port does what the Android steps do.
  This is not the real-tree number: Soukaïna's 1.43 cm is on Orb's 47 real Haukadalur trees with Orb's corrected
  camera positions, which are not here (see below).
- Built and installed on the iPhone 15 Pro (Release, 21 Nov).

Not checked yet: anything that needs walking with the phone: ARKit's ground plane, the overlay on the picture, live
tracking outdoors, and a field test against a tape.

## Test on Orb's real trees (Haukadalur)

Trees, then **Test on Orb's real trees**. It needs Orb's photos, which are not in git: ask Soukaïna for her
`orb_replay` folder (the Android app's `app/src/main/assets/orb_replay`). Copy it into the app without building:
Finder, the iPhone, Files, TreeScan (or the Files app, On My iPhone, TreeScan), so that `orb_replay/trees.json` is
there. Then Run the test: on her Galaxy S24 it gave median 1.43 cm, 80% within 3 cm, 41 of 47 trees.

`tools/orb_to_replay.py` makes the same folder from any Orb `Trees.json` (for example the synthetic trees above):

```bash
python3 tools/orb_to_replay.py path/to/Orb_small_dataset_2026/Trees.json ~/orb_replay
```

The same test runs on the Mac in the simulator, with a CSV of every tree:

```bash
TEST_RUNNER_ORB_REPLAY_DIR=~/orb_replay TEST_RUNNER_ORB_REPLAY_OUT=/tmp/replay.csv xcodebuild test -project TreeScan.xcodeproj -scheme TreeScan -destination 'platform=iOS Simulator,name=iPhone 17'
```

## In the field

1. **Ground**: point the phone at the ground by your feet until the Ground step turns green.
2. **Trunk**: hold the phone upright at chest height, about 1 m from the trunk, trunk through the cross.
3. **Walk**: walk slowly sideways around the trunk, keeping it in the cross. The phone buzzes for every photo
   caught; the bar fills to the target (white mark: 30°, the least).
4. **Save tree**: tape value if you have one, species, note. New tree starts over.

Overlay: white box = the strip the model reads; blue dots = trunk pixels; the line = trunk edges at breast height
(red: problem, yellow: measuring, green: done). Map: where you stood and the fitted trunk.

## What is saved (Files app: On My iPhone, TreeScan, trees)

The same files and columns as the Android app:

- `trees.csv`: `time, dbh_cm, fit_rms_cm, distance_m, places, span_deg, quick_dbh_cm, lat, lon, species, tape_cm,
  breast_height_m, ground_found, quality, note, photo, log, capture` (`quick_dbh_cm` stays empty: the quick estimate
  is off in both apps).
- `tree_<time>.jpg` (upright photo), `tree_<time>.jsonl` (every analysed frame and the walk-around edge lines).
- `capture_<time>/Trees.json` + `images/tree_<time>_view_<0..6>.jpg`: the 7 photos as the camera stores them
  (1920 x 1440, sideways for an upright phone, like Orb's portrait photos) with `CameraLocation`,
  `RotationQuaternionW/X/Y/Z`, `fx fy cx cy`, size and time; per tree `Species`, `Note`, `TapeDBHcm`, `AppDBHcm`,
  `BreastHeightM`, `AppCircle`, `GroundY`. Camera convention as ARCore's: quaternion camera-to-world, camera looks
  along -Z, image x = +X, image y = -Y, world Y up, metres.

Field test against the tape, the same script for both phones (it reads the tape value from the note, so also write
`tape 23.5` in the note):

```bash
python ../android/tools/field_test.py ~/Downloads/trees.csv
```

Trees saved with version 1.1 are still on the phone in On My iPhone, TreeScan, TreeScan (the old LiDAR format); the
new app does not show them.

## Build

`TreeScan.xcodeproj` is made from `project.yml` by XcodeGen (`xcodegen generate` in this folder); the signing team
is in `project.yml` (`DEVELOPMENT_TEAM`, Óli's), so it survives regenerating; put your own team there (or choose it
under Signing & Capabilities in Xcode) to build on your own iPhone. Open the project in Xcode, choose the iPhone and press Run. With a
free Apple ID the app stops opening after 7 days; press Run again to renew it (the data stays).

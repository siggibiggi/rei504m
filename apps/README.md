# Phone apps

The phone app measures a real tree's DBH at 1.3 m, all on the phone, with the project's light trunk mask model
(US22) and the same geometry as `scripts/mask_geometry.py`.

| Folder | What | Who |
|---|---|---|
| `android/` | **TreeDBH** for Android (Kotlin, Jetpack Compose, ARCore, ONNX Runtime). Runs on a Galaxy S24. | Soukaïna |
| `ios/` | **TreeScan 2.0** for iPhone (Swift, SwiftUI, ARKit, ONNX Runtime), ported line by line from the Android app. No depth: the same walk-around circle fit. Runs on an iPhone 15 Pro. | Óli |
| `IOS_PORT.md` | Everything needed to port the app to iOS: what each part does, the numbers it uses, and the ARKit names for the ARCore parts. | |

Start with `android/README.md` (how the app is used, what it saves, the field test with a tape measure), then
`IOS_PORT.md` and `ios/README.md` (what the iPhone app does the same and what is checked).

Both apps should write the same `trees.csv` (same columns), so `android/tools/field_test.py` works for both phones.

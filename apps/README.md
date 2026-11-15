# Phone apps

The phone app measures a real tree's DBH at 1.3 m, all on the phone, with the project's light trunk mask model
(US22) and the same geometry as `scripts/mask_geometry.py`.

| Folder | What | Who |
|---|---|---|
| `android/` | **TreeDBH** for Android (Kotlin, Jetpack Compose, ARCore, ONNX Runtime). Runs on a Galaxy S24. | Soukaïna |
| `ios/` | Not started. The iOS version, ported from the Android app. | Óli |
| `IOS_PORT.md` | Everything needed to port the app to iOS: what each part does, the numbers it uses, and the ARKit names for the ARCore parts. | |

Start with `android/README.md` (how the app is used, what it saves, the field test with a tape measure), then
`IOS_PORT.md`.

Both apps should write the same `trees.csv` (same columns), so `android/tools/field_test.py` works for both phones.

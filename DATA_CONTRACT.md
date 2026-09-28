# Data contract

Draft v0.1, to be agreed by Soukaïna, Óli and Siggi on 29 September 2026.

This file fixes the format of the data that passes from one part of the pipeline to the next.
As long as everyone follows it, the three of us can work at the same time: the model and the
loader are built on fake data in this format, and the real data plugs in later.

Rules:
- Change it only when all three agree, and raise the version number when you do.
- Values marked PROPOSED are open until the meeting.
- All lengths are in metres.

## 1. Source data from Orb (read only)

`Trees.json` is one object with a single key, `Elements`, holding the list of trees (30 in the sample).

Per tree:

| Field | Type | Meaning |
|---|---|---|
| `GroundLevel` | float | Height of the bottom of the tree, about -1.30 |
| `DBH` | float | Diameter at breast height (1.3 m) |
| `Species` | string | Unreal asset name, for example `PVE_Aleppo_Pine_01` |
| `Circles` | list | 73 to 1013 circles, each `{Centre, Normal, Radius}` |
| `Views` | list | Always 7 views |

`Centre`, `Normal` and `CameraLocation` are strings like `"X=0.080 Y=-1.538 Z=-0.113"` and must be parsed.

Per view: `Image` (PNG, 1280 x 720), `Depth[mm]` (EXR), `CameraLocation`,
`RotationQuaternionW/X/Y/Z`. The intrinsics (`fx, fy, cx, cy`) are constant and `M11` to `M44`
can be ignored, as Orb's data description says.

Conventions checked on all 30 sample trees:
- Right handed, Y points up.
- The origin is at breast height: twice the radius of the circle nearest Y = 0 matches `DBH` within 1.1 mm.
- The circle chain starts 11 to 30 cm below `GroundLevel`.
- Camera location and rotation carry noise on purpose.

Tree id: `tree_<i>`, where `i` is the index in `Elements`. It matches the image names `images/tree_<i>_view_<j>.png`.

## 2. Settings

| Name | Value | Status |
|---|---|---|
| `K`, circles per tree after resampling | 64 | PROPOSED, until Orb answers |
| `V`, views per tree | 7 | Fixed by the data |
| Image size given to the model | 3 x 360 x 640 (half resolution, keeps 16:9) | PROPOSED |
| Depth maps | Not used in Sprint 2 | PROPOSED |
| Split by tree, seed 42 | 20 train, 5 validation, 5 test | PROPOSED |

## 3. Processed data (Óli produces it)

One file per dataset version, `processed/sample_v1.npz`. We keep few large files because
`$PROJECT` is over its file limit. `N` is the number of trees.

| Key | dtype | Shape | Content |
|---|---|---|---|
| `tree_id` | str | `[N]` | `tree_0`, `tree_1`, ... |
| `species` | str | `[N]` | Unreal asset name |
| `dbh` | float32 | `[N]` | Metres |
| `ground_level` | float32 | `[N]` | Metres |
| `circles` | float32 | `[N, K, 7]` | centre x, y, z, normal x, y, z, radius. Clipped at ground level, evenly spaced in height, ordered bottom to top |
| `poses` | float32 | `[N, 7, 7]` | camera x, y, z, quaternion w, x, y, z. Views in order 0 to 6 |
| `image_paths` | str | `[N, 7]` | Relative to the data folder, for example `images/tree_0_view_0.png` |

The split goes in `processed/split_v1.json`: `{"train": [...], "val": [...], "test": [...]}` with tree ids.

## 4. One batch (Soukaïna's loader produces it, Siggi's model uses it)

The dummy batch generator produces exactly this too, with random values.
`B` is the batch size.

| Key | dtype | Shape | Content |
|---|---|---|---|
| `views` | float32 | `[B, 7, 3, 360, 640]` | RGB scaled to 0 to 1, then ImageNet mean and std |
| `view_mask` | bool | `[B, 7]` | True for a real view, False for a view dropped by augmentation (its pixels are 0) |
| `poses` | float32 | `[B, 7, 7]` | As in section 3 |
| `circles` | float32 | `[B, K, 7]` | As in section 3 |
| `dbh` | float32 | `[B]` | Metres |
| `tree_id` | list of str | `B` items | For logging and error analysis |

Augmentation only changes `views`, `view_mask` and `poses`. It never flips, rotates or crops,
because that would break the link between the image, the pose and the circles.

## 5. Model output (Siggi's model produces it)

| Model | Key | dtype | Shape |
|---|---|---|---|
| DBH baseline, Sprint 2 | `dbh_pred` | float32 | `[B]`, metres |
| Circle model, Sprint 3 | `circles_pred` | float32 | `[B, K, 7]`, same layout as `circles` |

The loss and the metrics take `(output, batch)`.

## 6. Where files live on DEEP

A group folder in `$SCRATCH`, readable only by the three of us (name decided on 29 September):

```
<group folder>/
  raw/         Orb's zip and Trees.json, never edited
  processed/   sample_v1.npz, split_v1.json
  runs/        checkpoints and logs, one folder per run
```

Nothing goes in `$PROJECT`, and data never goes into Git.

## 7. Who owns what

| Part | Owner |
|---|---|
| Section 3, parser and resampling | Óli |
| Section 4, dummy generator, data loader, augmentation | Soukaïna |
| Section 5, model and loss | Siggi |

## Open questions for 29 September

- Is K = 64 enough? Orb has not answered yet.
- Is 360 x 640 small enough to fit a batch on a 16 GB V100?
- 20 / 5 / 5 split on 30 trees: is 5 test trees acceptable for a pipeline check?
- Name of the group folder on `$SCRATCH`.

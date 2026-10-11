# Data contract

Version 0.2, 11 October 2026. Agreed by Soukaïna, Óli and Siggi through the review of the
pull request that brings it into main.

This file fixes the format of the data that passes from one part of the pipeline to the next.
As long as everyone follows it, the three of us can work at the same time.

Rules:
- Change it only when all three agree, and raise the version number when you do.
- Values marked TO CONFIRM are waiting for an answer from Orb.
- All lengths are in metres.

Changes since 0.1 (29 September):
- Circles are kept only within ±1.3 m of breast height (`sample_v2`), because a model trained
  on the whole tree learned the heights instead of the thickness (sample runs, 10-11 October).
- Circles are spaced evenly along the trunk, not evenly in height (this is what the parser does).
- `tree_8` is left out of the sample: its circle list mixes two stems.
- DEEP is the main system, and Orb's big dataset (5,380 trees) is read where Orb put it.
- Section 5 now describes what the model and the metrics really produce.

## 1. Source data from Orb (read only)

`Trees.json` is one object with a single key, `Elements`, holding the list of trees.

| Dataset | Trees | Where |
|---|---|---|
| Sample | 30 | group folder, `raw/` |
| Big dataset | 5,380 (75,320 image files) | DEEP: `/p/scratch/joaiml/orb/datasets/5k_unique` |

Both have the same format. Per tree:

| Field | Type | Meaning |
|---|---|---|
| `GroundLevel` | float | Height of the bottom of the tree, about -1.30 |
| `DBH` | float | Diameter at breast height (1.3 m) |
| `Species` | string | Unreal asset name, for example `PVE_Aleppo_Pine_01` |
| `Circles` | list | 73 to 1013 circles in the sample, each `{Centre, Normal, Radius}`, sorted by height |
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
- Multi-stem trees: in `tree_8` (`Tree_Elder_01`) the list mixes a main stem and a second stem
  2.3 m away, sorted by height. It is the only such tree in the sample. It is left out until
  Orb says how multi-stem trees should be handled.

Tree id: `tree_<i>`, where `i` is the index in `Elements`. It matches the image names `images/tree_<i>_view_<j>.png`.

## 2. Settings

| Name | Value | Status |
|---|---|---|
| `K`, circles per tree after resampling | 64 | Agreed |
| Circle range | From `GroundLevel` up to Y = +1.3 m (±1.3 m around breast height) | TO CONFIRM by Orb |
| Circle spacing | Evenly along the trunk (arc length) | Agreed |
| `V`, views per tree | 7 | Fixed by the data |
| Image size given to the model | 3 x 360 x 640 (half resolution, keeps 16:9) | Agreed |
| Depth maps | Not used in Sprint 2 | Agreed |
| Split of the sample | By tree, seed 42, 19 train / 5 val / 5 test, without `tree_8` | Agreed |
| Split of the big dataset | By tree, seed 42, read the tree ids from the npz | To do (Sprint 3) |
| Accuracy target | DBH error of about 3 cm, as good as today's methods | TO CONFIRM by Orb |

## 3. Processed data (Óli produces it)

One file per dataset version in `processed/`. `N` is the number of trees.

| File | Circles |
|---|---|
| `sample_v1.npz` | Whole tree (used by the first runs, kept for comparison) |
| `sample_v2.npz` | Only up to Y = +1.3 m (current) |

| Key | dtype | Shape | Content |
|---|---|---|---|
| `tree_id` | str | `[N]` | `tree_0`, `tree_1`, ... |
| `species` | str | `[N]` | Unreal asset name |
| `dbh` | float32 | `[N]` | Metres |
| `ground_level` | float32 | `[N]` | Metres |
| `circles` | float32 | `[N, K, 7]` | centre x, y, z, normal x, y, z, radius. From ground level up, evenly spaced along the trunk, ordered bottom to top |
| `poses` | float32 | `[N, 7, 7]` | camera x, y, z, quaternion w, x, y, z. Views in order 0 to 6 |
| `image_paths` | str | `[N, 7]` | Relative to the image folder, for example `images/tree_0_view_0.png` |

Text arrays are normal string arrays, so the file loads with `allow_pickle=False`.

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

## 5. Model output and metrics

The model takes `(views, view_mask)` and returns `circles_pred`, float32 `[B, K, 7]`, in the
same layout as `circles`. The predicted DBH is twice the radius of the predicted circle nearest
to Y = 0.

`scripts/train.py` reports, for the val and test trees, in centimetres:
- DBH MAE and RMSE, and the share of trees within 3 cm
- mean radius error and mean centre error over the K circles
- the same DBH numbers for guessing the average training DBH for every tree, which the model has to beat

## 6. Where files live

| System | Group folder | Access |
|---|---|---|
| DEEP (main) | `/p/scratch/joaiml/rei504m_group3/<data folder>` | Hidden folder: only people who know the data folder name (DEEP has no ACLs) |
| JURECA | `/p/scratch/training2654/rei504m_group3/<data folder>` | ACL: only named members |

The data folder name is shared inside the group only. In it:

```
raw/          Orb's sample zip and Trees.json, never edited
processed/    sample_v1.npz, sample_v2.npz, split_v1.json
runs/         one folder per run, plus the job output files
torch_cache/  pretrained ResNet weights, downloaded once
```

Orb's big dataset is not copied: the parser and the loader read it where Orb put it.
`$SCRATCH` is deleted after 90 days without use. Nothing goes in `$PROJECT`, and data never goes into Git.

## 7. Who owns what

| Part | Owner |
|---|---|
| Section 3, parser, resampling and split | Óli |
| Section 4, dummy generator, data loader, augmentation | Soukaïna |
| Section 5, model and loss | Siggi |
| Section 5, training script and metrics, cluster jobs | Soukaïna |

## Open questions

- Orb: confirm the ±1.3 m range and the 3 cm target.
- Orb: should multi-stem trees be split into separate stems, or only the main stem kept?
- Orb: how should the overlap between predicted and true circles be measured?
- Big dataset: split, multi-stem detection and fast loading (Sprint 3).

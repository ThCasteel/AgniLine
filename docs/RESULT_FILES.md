# Result files of the release

These files hold the scores behind the table in [README Results](../README.md#results). With them
you can check every number of that table. They are in the release
[v1.0-submission](https://github.com/ThCasteel/AgniLine/releases/tag/v1.0-submission), not in the
repository.

The scores come from one run of `burnmap.train.holdout score` and `burnmap.train.holdout decide`
on a computer cluster of the University of Florida on 2026-12-06. The two AgniLine models were
scored as PyTorch models: each is the mean logit of its 5 fold networks, with the two shifted tile
grids of the ENVI tool. No score was changed after that run. We renamed the methods and the
columns. We added three columns that we calculated from the other columns (`missed_completely`,
`false_burn`, `map_area_ha`). We left out the geometry, the planar area, and the rows of a one-grid
tile rule that the run also wrote as a report.

The files are CSV (UTF-8, comma, one header row). An empty cell means "no value". `True` and
`False` are flags. Distances are in meters. Areas are in hectares (ha) or acres. IoU and the
fractions have no unit.

## Files

Size in bytes. The SHA-256 values are also in the release notes.

| File | Size (bytes) | SHA-256 | What it holds |
|---|---|---|---|
| `test_fire_scores.csv` | 1,231,914 | `4e180f7281f5e8a972ccca24d66de34073eb4a26ebd5c14cfb1ea142c973b148` | Scores of each test fire, each method and each post-fire image: 398 fires with the first post-fire image and 380 fires with a later one, for 6 methods (4,668 rows) |
| `test_nofire_scores.csv` | 128,391 | `27bf27e09cdab13233a7d564f5175de86fc90bbf5ce6f5361050ea9bd99e0528` | Scores of the 249 no-fire test scenes, for 6 methods (1,494 rows) |
| `fires.csv` | 341,498 | `573a6141d008b28425a993ae28595c44eaccd72a49636ac06cca85242f5776c5` | Every fire of the study: development fire or test fire, fold, scored or not (2,786 rows) |
| `test_fires_not_scored.csv` | 1,780 | `b295287523a3dc1d00e75ead4a12943b1dd50a5f12bd6c7c1b023362716baf89` | The 23 test fires that were not scored |
| `norm_stats_v1.json` | 1,456 | `beb53237381c0f5c795779b7eef00fe98c0cf75eba86f6c35833731c0a5c5f8b` | The normalization statistics of both models (a copy of the file that the models used) |
| `data_register_v1.csv` | 5,606 | `84d0a7bdfdf1b1b506273aaa639b4300fb1e6247e9991cf05ef7b39e2cea6af6` | The source downloads with URL, download time (UTC) and SHA-256 (20 rows) |
| `recompute_results.py` | 649 | `c3a31085f41c1653ccaa0583234bb8f3c801e0ee9bec192a1e82d96afb79679e` | A short script that recomputes the Results table (see below) |

## Method names

| Name in the files | Method in the README |
|---|---|
| `agniline_vit` | AgniLine ViT v1.0.0 (run R11 of `configs/train_v1.yaml`) |
| `agniline_cnn` | AgniLine CNN v1.0.0 (run R2 of `configs/train_v1.yaml`) |
| `blue_marble` | Blue Marble Burn, small (`bmb_small`) |
| `dnbr_otsu` | dNBR with Otsu threshold (`dnbr_otsu`) |
| `dnbr` | dNBR, threshold 42 (`dnbr42`) |
| `rbr` | RBR, threshold 35 (`rbr35`) |

## Recompute the Results table

Run `recompute_results.py` in the folder that holds the files (Python with pandas), or run this
code:

```python
import pandas as pd  # run in the folder that holds the release CSV files

s = pd.read_csv("test_fire_scores.csv").query("post_image == 'first'")  # 398 fires x 6 methods
n = pd.read_csv("test_nofire_scores.csv")  # 249 no-fire scenes x 6 methods
g = s.groupby("method")
t = g.iou.agg(["mean", "median"]).round(3).add_suffix("_iou")
t[["mean_assd_m", "median_assd_m"]] = g.assd_m.agg(["mean", "median"]).round().astype(int)
t["mean_hd95_m"], t["fires_missed"] = g.hd95_m.mean().round().astype(int), g.missed_completely.sum()
t["nofire_false_burn"] = n.groupby("method").false_burn.sum()
print(t.sort_values("mean_iou", ascending=False).to_string())
```

It prints:

```text
              mean_iou  median_iou  mean_assd_m  median_assd_m  mean_hd95_m  fires_missed  nofire_false_burn
method
agniline_vit     0.870       0.971          579             53         2234             7                  2
agniline_cnn     0.845       0.961          685             66         2776             2                 18
blue_marble      0.741       0.883         1175            505         5010            14                211
dnbr_otsu        0.417       0.386         3596           3293         7963            24                244
dnbr             0.400       0.327         4287           5021         9639             0                223
rbr              0.391       0.318         4371           4969         9741             0                227
```

The means and medians of ASSD and HD95 skip the empty cells: a map with no burned pixel has no
perimeter, so it has no distance. The paired confidence intervals of the README use the column
`bootstrap_group` of `fires.csv` and `oof.paired_group_bootstrap` in
[`src/burnmap/train/oof.py`](../src/burnmap/train/oof.py) (10,000 draws, seed 20261109, 95 %
percentile interval). Sort the fires by `event_id` first, because the interval depends on the
order of the fires.

## test_fire_scores.csv

One row for each test fire, method and post-fire image.

| Column | Unit | Meaning |
|---|---|---|
| `event_id` | | MTBS fire ID (`Event_ID`) |
| `method` | | Method name (see "Method names") |
| `post_image` | | `first`: the image pair of the Results table, the last clear image 1 to 60 days before the fire start and the first clear image 1 to 45 days after the fire end. `later`: the same pre-fire image and a later clear image, 15 to 75 days after the fire end and at least 10 days after the first one (380 fires have it) |
| `iou` | none, 0 to 1 | Intersection over union of the burned pixels, on the 30 m fire grid, over the scored pixels only. It is 1 when neither the map nor the reference has a burned pixel |
| `assd_m` | m | Average symmetric surface distance between the outer rings of the map polygons and the MTBS perimeter: points every 10 m, distances in both directions. Empty when the map has no burned pixel |
| `hd95_m` | m | The larger of the two directed 95th percentiles of the same distances. Empty when the map has no burned pixel |
| `missed_completely` | flag | `True` when the scored reference has burned pixels and the map marks none of them (`tp_px` = 0 and `fn_px` > 0). This is "Fires missed completely" in the README |
| `empty_map` | flag | `True` when the map has no burned pixel after the clean-up |
| `omission` | none, 0 to 1 | `fn_px / (tp_px + fn_px)`: the part of the reference that the map misses. Empty when no reference pixel is scored |
| `commission` | none, 0 to 1 | `fp_px / (tp_px + fp_px)`: the part of the map outside the reference. Empty when the map has no scored burned pixel |
| `tp_px` | pixels (30 m) | Scored pixels that are burned in the map and in the reference |
| `fp_px` | pixels (30 m) | Scored pixels that are burned in the map only |
| `fn_px` | pixels (30 m) | Scored pixels that are burned in the reference only |
| `map_burned_px` | pixels (30 m) | Burned pixels of the map on the whole fire grid, scored or not |
| `map_area_ha` | ha | Area of the map polygons (after the Douglas–Peucker simplification of 15 m), geodesic on the WGS 84 ellipsoid |
| `map_area_acres` | acres | The same area in international acres (1 acre = 4,046.8564224 m²) |
| `observable_frac` | none, 0 to 1 | Part of the fire grid where both images have data |
| `threshold` | see text | Threshold of the method. Probability 0.5 for the three models. 42 for `dnbr` and 35 for `rbr`, on the scale 1000 × dNBR minus its median. For `dnbr_otsu`, the Otsu value of this image pair on the same scale; it can be far outside −2000 to 2000 when the image has extreme NBR values |
| `dnbr_median` | none | Median of 1000 × dNBR over the observable pixels of the fire grid. The three index methods subtract it. Empty for the three models |
| `image_source` | | `sentinel2_l2a`, or `hls` (Harmonized Landsat and Sentinel-2) when Sentinel-2 L2A could not give every required image (1 test fire) |
| `s2_baseline_class` | | Sentinel-2 processing baseline of the two images: `ge04` (04.00 or later, the offset of −1000 DN was removed), `lt04` (before 04.00), `ge04,lt04` (one image of each). Empty for HLS |
| `platform_pre`, `platform_post` | | Satellite or product of each image: `2A`, `2B` (Sentinel-2A, 2B), `HLS.L30`, `HLS.S30` |
| `utm_epsg` | | EPSG code of the fire grid (WGS 84 / UTM north, 30 m pixels). Distances are measured in this CRS |

Scored pixels: every pixel of the fire grid except (a) pixels whose center is within 30 m of the
MTBS perimeter line, (b) other MTBS burns of the same time window, buffered by 30 m, (c) pixels
where one of the two images has no data, for example under cloud (Sentinel-2: the SCL classes
0, 1, 8, 9, 10 and 11, and 1 pixel around them; HLS: the Fmask bits), and (d) water in the
post-fire image. All methods use the same clean-up of the map: a 3 × 3 majority
filter (burned when 5 of 9 pixels are burned), then burned patches and holes smaller than 45
pixels (4.05 ha) are removed (4-connected).

## test_nofire_scores.csv

One row for each no-fire test scene and method. A no-fire scene is a place where the land changed
but nothing burned. Every scored pixel of such a scene is unburned, so each burned pixel of the
map is a false burn. Image pair: the same rule as the `first` pair of the fires.

| Column | Unit | Meaning |
|---|---|---|
| `scene_id` | | Scene ID. [`configs/negatives_catalogue_v1.csv`](../configs/negatives_catalogue_v1.csv) (column `id`) gives the place, the dates and the reason for each scene |
| `scene_group` | | Kind of land change, for example `mountain_shadow`, `crop_harvest`, `city` (26 kinds in the test scenes) |
| `method` | | Method name |
| `false_burn` | flag | `True` when the map marks at least one scored pixel as burned (`false_burn_px` > 0). This is "No-fire scenes with a false burn" in the README |
| `false_burn_frac` | none, 0 to 1 | `false_burn_px / scored_px`. Empty when the scene has no scored pixel |
| `false_burn_px` | pixels (30 m) | Scored pixels that the map marks as burned |
| `scored_px` | pixels (30 m) | Pixels where both images have data and the post-fire image has no water flag |
| `map_burned_px` | pixels (30 m) | Burned pixels of the map on the whole scene grid, scored or not |
| `empty_map` | flag | `True` when the map has no burned pixel after the clean-up |
| `platform_pre`, `platform_post` | | `2A`, `2B`, `2C`, or `2A+2B` (two satellites on the same day) |

The scene `NEG_salt_flat_048` has no scored pixel, so 248 scenes count. The README gives the mean
of `false_burn_frac` in percent: for example 0.011 % for AgniLine ViT.

## fires.csv

One row for each fire of the study (2,365 development fires and 421 test fires).

| Column | Unit | Meaning |
|---|---|---|
| `event_id` | | MTBS fire ID |
| `fire_name` | | MTBS fire name |
| `state` | | The first two letters of the MTBS fire ID (US state) |
| `ignition_date` | date | MTBS ignition date (YYYY-MM-DD) |
| `mtbs_acres` | acres | Burned area that MTBS gives (`BurnBndAc`) |
| `mtbs_ha` | ha | `mtbs_acres` × 0.40468564224, rounded to 0.01 ha |
| `epa_l1`, `epa_l2`, `epa_l3` | | EPA ecoregion code of Level I, II and III with the largest overlap with the perimeter |
| `strat_group` | | Ecoregion group that stratified the splits and the folds: the Level II code of most fires of the fire's cluster (`L1:8` joins a small group) |
| `split` | | `train` (development fire) or `test` (ignition in 2022) |
| `fold` | 0 to 4 | Development fires only: the fold of the fire. The model of this fold did not train on the fire and gave its out-of-fold score. Empty for test fires |
| `status` | | `scored`, or `not_scored`: the data pipeline rejected the fire, so it has no image stack and no score |
| `bootstrap_group` | | Fires that the bootstrap resamples together. Fires are in one group when they are in one cluster, when their perimeters are 20,000 m apart or less, or when their image areas overlap (EPSG:5070). The group ID is the smallest `event_id` of the group |
| `far_from_training` | flag | Test fires only: `True` when the perimeter is more than 20,000 m from every development-fire perimeter and the image area overlaps no image area of a development fire (EPSG:5070). 110 test fires, 106 of them scored |
| `utm_epsg` | | EPSG code of the fire grid |

Counts: 2,300 development fires scored and 65 not scored; 398 test fires scored and 23 not scored.

## test_fires_not_scored.csv

The 23 test fires that the data pipeline rejected. The columns are `event_id`, `fire_name`,
`state`, `ignition_date`, `mtbs_acres`, `mtbs_ha`, `epa_l2` and `strat_group`. They have the same
meaning as in `fires.csv`.

The file has no rejection code. The code of each fire is only in the records of our cluster runs.
At least 15 of the 23 fires have the code R05 (no image with 70 % or more valid pixels in the
core zone). See [Rejection codes and flags](PIPELINE.md#rejection-codes-and-flags).

## norm_stats_v1.json

The mean and the standard deviation (ddof 0) of each of the 6 bands, in surface reflectance (no
unit). They come from the 2,300 scored development fires, the images `pre_near` and `post_early`
(4,600 images, 3,136,682,152 pixels). Both models standardize their input with them. The file is a
byte-for-byte copy: its SHA-256 is
`beb53237381c0f5c795779b7eef00fe98c0cf75eba86f6c35833731c0a5c5f8b`, the value
`norm_stats_sha256` in both `*_export.json` files of the release. Put it at
`$DATA/stats/norm_stats_v1.json`, or give it to `burnmap.train.onnx_eval` or
`burnmap.train.holdout score` with `--norm-stats norm_stats_v1.json`.
The fields `git_commit`, `config_sha256` and `train_config_sha256` refer to our development
repository (not public) and to the configs with their original comments. Thus they do not match
the files of this repository.

## data_register_v1.csv

The source files of the pipeline, downloaded on 2026-11-10: MTBS perimeters (USFS EDW), EPA
Level III ecoregions, GACC boundaries and the FIRMS VIIRS yearly files. Column
`sha256_or_item_list` gives the SHA-256 of each file. The files on the servers can change, for
example when MTBS adds or changes fires. A new download can thus differ from ours. Compare the
SHA-256 of your file with this table. The MTBS file that we used is
`S_USA.MTBS_BURN_AREA_BOUNDARY.gdb.zip`, SHA-256
`d7603f32e6605ae8109f0befe1fd4f0202da625fc5fcf8341a336232d482094f`.

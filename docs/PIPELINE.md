# AgniLine data pipeline

This guide tells you how to make the data of AgniLine from public sources, and how to train,
score and export the two models. It covers the fire list, the splits and folds, the image stacks,
the control pairs, the no-fire scenes, the layout of the files on disk and the keys. The Python
package of AgniLine has the name `burnmap`. Every parameter is in [`configs/`](../configs/).
[Configs of the release](#configs-of-the-release) tells which configs made the release v1.0.0.

**Contents:** [Before you start](#before-you-start) · [Keys](#keys) · [Overview](#overview) ·
[1. Source files](#1-source-files) · [2. Fire list, splits and folds](#2-fire-list-splits-and-folds) ·
[3. Fire image stacks](#3-fire-image-stacks) · [4. Control pairs](#4-control-pairs) ·
[5. No-fire scenes](#5-no-fire-scenes) · [6. Fuel layers (optional)](#6-fuel-layers-optional) ·
[7. Normalization statistics](#7-normalization-statistics) ·
[On a computer cluster](#on-a-computer-cluster) · [Layout on disk](#layout-on-disk) ·
[Rejection codes and flags](#rejection-codes-and-flags) ·
[Training, scoring and export](#training-scoring-and-export) ·
[Configs of the release](#configs-of-the-release)

## Before you start

- Install uv and the project as the [README](../README.md) says (`uv sync --locked`). Training,
  scoring and export also need the group `train` (`uv sync --locked --group train`).
- Run every command from the root of the repository. The commands find `configs/` there. The
  commands are for bash: Linux, macOS, or Git Bash on Windows.
- Choose a data root outside the repository, and make the folder before the first command. The
  code takes it from `--root`, or from the environment variable `BURNMAP_DATA`. In this guide,
  `$DATA` is the data root. Data never goes into the repository.
- The data root needs about 250 GB of free disk space. The training cache needs about 153 GiB more.
- The steps download data from the internet: the MTBS burn perimeters (USDA Forest Service), the
  EPA ecoregions, the GACC boundaries (NIFC), the NASA FIRMS fire detections, and Sentinel-2 L2A,
  HLS and MODIS data from Microsoft Planetary Computer. The optional fuel layers come from
  LANDFIRE.
- The steps also need the First Point files of the challenge: the area of interest and the
  pre-fire and post-fire GeoTIFFs. They are not in this repository (see
  [1. Source files](#1-source-files)).
- Staging the full data set takes about 1 to 2 days. Use a computer cluster for it (see
  [On a computer cluster](#on-a-computer-cluster)).

```bash
export DATA=/path/to/data   # the data root
mkdir -p "$DATA"
```

## Keys

Set a key in the environment only. Never write a key into a file.

| Variable | Needed for | What it is |
|---|---|---|
| `FIRMS_MAP_KEY` | The fire dates of First Point only | Your personal NASA FIRMS map key. `burnmap.data.firms_api` uses it to get the VIIRS fire detections of First Point (2026) from the FIRMS area API, because the yearly FIRMS files end in 2025. Without the key, First Point has no fire dates, and `verify --stage dates` fails. No other step needs the key. |
| `PC_SDK_SUBSCRIPTION_KEY` | Optional | A Microsoft Planetary Computer subscription key. The package `planetary-computer` reads it when it signs the addresses of the images. The pipeline also runs without it. |

```bash
read -rs FIRMS_MAP_KEY && export FIRMS_MAP_KEY   # type the key and press Enter; the key does not show
```

The code never writes a key or a signed image address (an address that holds `sig=`) to a file.
The download log keeps the text `{key}` in place of the key. `burnmap.data.register --verify`
searches the files under the data root for `sig=`, and for the value of `FIRMS_MAP_KEY` when this
variable is set. It fails when it finds one. The `sig=` search skips the `*.md` and `*.docx` files
directly in the data root, because notes can contain `sig=` as text.

## Overview

Do the steps in this order. All modules are in `burnmap.data`.

| Step | Modules | Writes under `$DATA` |
|---|---|---|
| [1. Source files](#1-source-files) | `download`, `firms_api`, `register` | `raw/`, `register/`, `pool/mtbs_all_5070.gpkg` |
| [2. Fire list, splits and folds](#2-fire-list-splits-and-folds) | `pool`, `grids`, `event_dates`, `folds`, `verify` | `pool/`, `splits/`, `grids/`, `dates/` |
| [3. Fire image stacks](#3-fire-image-stacks) | `stage_list`, `stage`, `merge_qa`, `verify` | `lists/`, `stacks/`, `qa/` |
| [4. Control pairs](#4-control-pairs) | `stage_ctrl` | `controls/` |
| [5. No-fire scenes](#5-no-fire-scenes) | `negatives`, `stage_neg` | `negatives/` |
| [6. Fuel layers (optional)](#6-fuel-layers-optional) | `fuel` | `raw/landfire/`, `fuel/` |
| [7. Normalization statistics](#7-normalization-statistics) | `normstats` | `stats/` |

Our run gave 2,788 fires: 2,365 development fires, 421 test fires and the two check fires (Pine
Gulch and First Point). It staged 2,700 fire stacks (88 fires were rejected by a rule), about 2,535
control pairs and 1,295 no-fire scenes (1,046 for training in the set `neg_dev`, 249 held out in
the set `neg_test`).

## 1. Source files

Download the static sources. The first command only lists the files.

```bash
uv run python -m burnmap.data.download --root "$DATA" --dry-run
uv run python -m burnmap.data.download --root "$DATA"
```

The command puts these files in `raw/`: the MTBS burn perimeters, the EPA Level III ecoregions,
the GACC boundaries and the yearly NASA FIRMS VIIRS 375 m files of the United States (S-NPP 2017 to
2025, NOAA-20 2020 to 2025). The addresses are in `configs/data_v1.yaml` (`sources`). No file needs
a key. A file that has data is not downloaded again. Each download adds one row to
`raw/download_log.tsv`. `--only mtbs,eco,gacc,firms` limits the run to some of these folders. The
sites can change their files. We downloaded our MTBS, ecoregion and GACC files on 2026-11-10.

Put the First Point files of the challenge in `raw/dev/first_point/`. These files are not in the
repository. The commands `firms_api`, `pool`, `grids`, `event_dates` and `stage` read them.

- `pre/` and `post/`: the supplied pre-fire and post-fire GeoTIFFs. The stager uses the files of
  the clear pair, 2026-02-06 and 2026-02-21. It finds them by the last date (yyyymmdd) in the file
  name.
- `aoi/First_Point_2026_AOI.gpkg`: the area of interest.

Get the fire detections of First Point. The first command lists the requests and needs no key and
no network. The second command needs `FIRMS_MAP_KEY`.

```bash
uv run python -m burnmap.data.firms_api --root "$DATA" --dry-run
uv run python -m burnmap.data.firms_api --root "$DATA"
```

Then convert the MTBS perimeters, register every file and check the sources:

```bash
uv run python -m burnmap.data.register --root "$DATA" --convert --init --network-checks --verify
```

- `--convert` writes `raw/mtbs/mtbs_5070.gpkg` (all MTBS perimeters in EPSG:5070) and
  `pool/mtbs_all_5070.gpkg` (the perimeters with ignition from 2017 to 2026, for the mask of other
  burns).
- `--init` writes `raw/SHA256SUMS` and the source register `register/data_register_v1.csv`.
- `--network-checks` writes `register/stac_checks_v1.json`: two checks of the Planetary Computer
  catalog.
- `--verify` checks the files. It exits with status 1 when a check fails.

After each new download, run `uv run python -m burnmap.data.register --root "$DATA" --init` again,
because `raw/SHA256SUMS` also covers the download log.

## 2. Fire list, splits and folds

```bash
uv run python -m burnmap.data.pool --root "$DATA" --config configs/data_v1.yaml
uv run python -m burnmap.data.verify --root "$DATA" --stage splits
uv run python -m burnmap.data.grids --root "$DATA" --config configs/data_v1.yaml
uv run python -m burnmap.data.event_dates --root "$DATA" --config configs/data_v1.yaml
uv run python -m burnmap.data.verify --root "$DATA" --stage grids,dates
uv run python -m burnmap.data.folds --root "$DATA" --config configs/data_v1.yaml
uv run python -m burnmap.data.verify --root "$DATA" --stage folds
```

Each `verify` command prints every failed check. It exits with a status other than 0 when a check
fails. The checks of `splits` and `folds` build the table a second time and compare the two
tables. The `dates` check needs the First Point dates (see [Keys](#keys)). Without them, use
`--stage grids` only. In our runs, `pool` took 5 to 12 minutes, and `folds` took 20 minutes or
more.

- **Fire list.** `pool` keeps an MTBS fire when all of these are true:
  - the type is Wildfire or Wildland Fire Use;
  - the assessment is Initial or Extended;
  - the MTBS record has a pre-fire scene ID;
  - the fire has 100 acres or more;
  - the ignition is from 2018 to 2026;
  - the fire is in the EPA Level III ecoregions of the conterminous US;
  - the fire is more than 25 km from our two check fires, Pine Gulch and First Point.

  Every fire that passes is used. `pool/pool_log_v1.csv` gives the count after each rule.
  `pool/distribution_v1.csv` gives the fires by EPA Level II ecoregion.
  `pool/distribution_dims_v1.csv` gives the fires and their acres by Level II ecoregion, Level III
  ecoregion, GACC, year and size class.
- **Splits.** A fire with ignition in 2022 is a test fire (split `test`). Every other fire is a
  development fire (split `train`). Training and the out-of-fold comparison of the model designs
  never read the test fires. Fires that are 10 km apart or less, or whose grids overlap, are in one
  cluster.
- **Grids.** `grids` gives each fire one grid: WGS 84 / UTM north (EPSG:326zz), 30 m pixels, north
  up. The grid covers the bounding box of the perimeter plus 8,000 m on each side. The grid of
  First Point covers its area of interest, with no extra margin.
- **Fire dates.** `event_dates` uses the VIIRS detections within 750 m of the perimeter, from 5 days
  before to 120 days after the MTBS ignition date. The start t0 is the first detection day or the
  ignition day, whichever is earlier. The end t1 is the last detection day. When no detection is on
  or after the ignition day, t1 is the ignition day plus 7 days (flag F08). With no detection, t0
  is the ignition day and t1 is 7 days later (flag F02).
- **Folds.** `folds` puts the development fires in 5 folds for cross-validation. Fires of one
  cluster, fires that are 20 km apart or less, and fires whose grids overlap are in one fold unit.
  A unit is never split, so no image pixel is in two folds. In each ecoregion group, each unit goes
  to the fold with the fewest fires of that group. The check requires that each fold is within 20 %
  of the mean fold size. The seed is 20261109. Our folds have 447 to 525 fires.

Outputs: `splits/splits_v1.parquet` and `splits/folds_v1.parquet` (GeoParquet, EPSG:5070, with the
fire perimeter, each with a `.sha256` file), `splits/folds_log_v1.csv`, `grids/grids_v1.parquet`
and `dates/event_dates_v1.parquet`.

## 3. Fire image stacks

The stager makes one image stack for each fire: up to four images on the grid of the fire, one QA
layer for each image, and the label. It reads the images from Planetary Computer.

Make the list of the fires:

```bash
mkdir -p "$DATA/lists"
uv run python -m burnmap.data.stage_list --root "$DATA" --order dev,toy10,train,test > "$DATA/lists/stage_v1.txt"
```

The list starts with the two check fires (`dev`: Pine Gulch `CO3933610852620200731` and First Point
`first_point`). Then come ten development fires (`toy10`: for each of the ten EPA Level II
ecoregions with the most fires, the fire with the smallest grid), every development fire (`train`)
and every test fire (`test`). Each fire is on the list one time.

Stage one fire:

```bash
uv run python -m burnmap.data.stage --root "$DATA" --config configs/data_v1.yaml --event-id <Event_ID>
```

Do this for every line of the list (see [On a computer cluster](#on-a-computer-cluster)). Try the
first 12 fires before the full list:

```bash
uv run python -m burnmap.data.stage_list --root "$DATA" --order dev,toy10 > "$DATA/lists/small_v1.txt"
for id in $(cat "$DATA/lists/small_v1.txt"); do
  uv run python -m burnmap.data.stage --root "$DATA" --config configs/data_v1.yaml --event-id "$id"
done
uv run python -m burnmap.data.verify --root "$DATA" --stage stacks --list "$DATA/lists/small_v1.txt"
```

The stager ends with one of these exit statuses:

- 0: the fire is staged, or it is skipped because it has a finished stack, or a rule rejects it. A
  rejected fire gets the file `qa/rejections/<Event_ID>.json` with the code (see
  [Rejection codes and flags](#rejection-codes-and-flags)).
- 6: the grid of the fire has a wrong affine transform or CRS (code R06). Stop all other stagers
  and find the cause.
- Any other value: a failure without a rejection file, for example a network error. Run the same
  command again.

When you run the command again, a fire with a finished stack (the file `.complete`) is skipped. A
rejected fire is staged again. To stage a finished fire again, add `--force`.

First Point has no reference perimeter, so its stack has no `label.tif`. The stager makes the First
Point stack from the supplied GeoTIFFs (`--source local`, the default). `--source stac` reads the
same two days from Planetary Computer.

When every fire has a stack or a rejection file, merge the records and check every stack:

```bash
uv run python -m burnmap.data.merge_qa --root "$DATA"
uv run python -m burnmap.data.verify --root "$DATA" --stage stacks --all
```

`merge_qa` writes `qa/manifest_v1.parquet` (GeoParquet, EPSG:5070: one row per staged fire, with
the fire perimeter) and `qa/rejections_v1.csv` (one row per rejected fire). It stops and writes
nothing when a fire has a finished stack and also a rejection file. Stage that fire again with
`--force`, then run `merge_qa` again. `verify --stage stacks --all` checks every stack and prints the
number of staged and rejected fires by EPA Level II ecoregion and rejection code. It also stages
two fires again into a temporary folder and checks that every raster is the same, so it needs the
network.

### How the stager chooses the images

| Role | Days searched | Day taken | Required |
|---|---|---|---|
| `pre_near` | t0 − 60 to t0 − 1 | the latest | yes |
| `pre_prev` | t0 − 120 to 10 days before `pre_near` | the latest | no |
| `post_early` | t1 + 1 to t1 + 45 | the earliest | yes |
| `post_late` | t1 + 15 to t1 + 75, and 10 days or more after `post_early` | the earliest | no |

- The stager tries Sentinel-2 L2A (`sentinel-2-l2a`) first. When it cannot get every required
  image, it tries HLS v2.0 (`hls2-l30` and `hls2-s30`). All images of one fire come from one of the
  two sources.
- It skips a day when the mean cloud cover of its tiles is above 80 %. It tries at most 8 days for
  one role.
- It takes the first day on which 90 % or more of the pixels in the core zone (the perimeter plus
  2,000 m) are valid. When no day gets to 90 %, it takes the best day with 70 % or more and sets
  flag F06.
- Invalid pixels are no data. Sentinel-2: the scene classes (SCL) 0, 1, 8, 9, 10 and 11 (no data,
  saturated or defective, cloud, thin cirrus, snow), plus one pixel around them. HLS: the Fmask
  bits cloud, cloud-adjacent and snow, aerosol level 3, and fill. There is no compositing and no
  gap fill.
- Reflectance ρ is stored as int16 = round(10⁴ · ρ), with no data −32768. Negative values are
  kept. For Sentinel-2 L2A of processing baseline 04.00 or later, ρ = 10⁻⁴ · (DN − 1000). For
  other images, ρ = 10⁻⁴ · DN.
- The 10 m and 20 m Sentinel-2 bands are averaged by area to the 30 m grid. QA layers use the
  nearest neighbor. HLS tiles in the UTM zone of the grid are not resampled. HLS tiles of another
  zone are resampled bilinearly, and their pixels get the QA bit `warped`.

## 4. Control pairs

A control pair shows the ground of a fire one year before the fire, on the same two days of the
year, with no fire. Its label has no burned pixel. Training uses control pairs to learn which
change is not a burn.

Stage the control pairs after the fire stacks: a control pair needs the finished stack of its fire.
Run the first command for every line of `lists/stage_v1.txt`, then check:

```bash
uv run python -m burnmap.data.stage_ctrl --root "$DATA" --config configs/controls_v1.yaml --event-id <Event_ID>
uv run python -m burnmap.data.stage_ctrl --root "$DATA" --config configs/controls_v1.yaml --verify
```

- `pre_ctrl` mirrors `pre_near`, and `post_ctrl` mirrors `post_early`. The control day of each
  image is the day of the fire image minus 365 days. The stager searches 20 days on each side and
  tries the nearest days first.
- It uses the image source of the fire stack (Sentinel-2 L2A or HLS) and the validity rule of the
  fire images. Every control day is before t0 of the fire.
- `label_ctrl.tif` is 0 everywhere, and 255 where another MTBS burn can show: a burn with ignition
  from 270 days before `pre_ctrl` to 80 days after `post_ctrl`, plus 30 m.
- Some fires get no control pair, for example when the images of the year before are too cloudy
  (code RC5). This is not an error: training then uses a null pair (two pre-fire images) for that
  fire. First Point has no control pair.
- Exit status 0: staged, skipped, or rejected with a file in `controls/qa/rejections/`. Another
  status is a failure without a file, for example a network error. Run the command again.
- When you stage a fire again, its control pair becomes old. Then `--verify` fails, and the next
  call of the stager makes the control pair again.

## 5. No-fire scenes

A no-fire scene is a place where the land changes, or looks burned, but nothing burned: for
example mountain shadow, crop harvest, cities, drought and beaches. Every pixel of its label is
unburned. The candidate places are in `configs/negatives_catalogue_v1.csv`: one row per place, with
the scene group, the longitude, the latitude and the dates t0 and t1. The scene groups are in
`configs/negatives_v1.yaml`.

Build the table of scenes after the folds. This takes about 45 minutes, because it reads the MODIS
burned area (MCD64A1) from Planetary Computer.

```bash
uv run python -m burnmap.data.negatives --root "$DATA" --config configs/negatives_v1.yaml --allow-short
```

The table build rejects a candidate when:

- N01: a VIIRS fire detection or a MODIS burned pixel is in its area, from 90 days before t0 to
  45 days after t1. A place outside the United States needs MODIS data for every month of this
  time.
- N02: its area is less than 30 km from the grid of a fire.
- N03: an MTBS burn is in its area, with ignition from 270 days before t0 to 80 days after t1.
- N04: it is outside the limits of `configs/negatives_v1.yaml`: latitude 1° N to 80° N, and at
  least 1° from the antimeridian.

The area of a scene is a 4 km square at the place, plus 8,000 m on each side (about 20 km). Each
scene has its own WGS 84 / UTM north grid with 30 m pixels. About 20 % of the scenes of each group
are held out for the final test (set `neg_test`). The other scenes (set `neg_dev`) get the folds 0
to 4. Scenes whose areas are less than 30 km apart always get the same set and the same fold.
`--allow-short` writes the table also when a group has fewer scenes than its target (50 scenes;
100 for mountain shadow), or when fewer than half of the scenes are in the conterminous US.

The build writes `negatives/negatives_v1.parquet` (GeoParquet, EPSG:4326, with an `epsg` column),
`negatives/negatives_log_v1.csv` (every candidate with its check results),
`negatives/grids/grids_v1.parquet` and the list `negatives/lists/stage_neg_v1.txt`.

Then stage every scene of that list and check. The no-fire scenes use Sentinel-2 L2A only.

```bash
uv run python -m burnmap.data.stage_neg --root "$DATA" --config configs/negatives_v1.yaml --event-id <Event_ID>
uv run python -m burnmap.data.negatives --root "$DATA" --config configs/negatives_v1.yaml --verify
```

The stacks go into `negatives/stacks/<set>/<Event_ID>/`, with the files of a fire stack. Exit
status 0: staged, skipped, or rejected with a file in `negatives/qa/rejections/`. The exit status
is 1 after a wrong grid (R06), and `--verify` lists every R06 file.

## 6. Fuel layers (optional)

The fuel layers are a training target of one experiment (run `R12` in `configs/train_v1.yaml`).
They are never a model input, and the two released models do not use them. They come from LANDFIRE
FBFM40: five versions (LF2016, LF2022, LF2023, LF2024 and LF2025) of 3.1 to 3.4 GB each, 16.6 GB in
all. Download and extract each version. The addresses are in `configs/fuel_v1.yaml`.

```bash
mkdir -p "$DATA/downloads/landfire"
curl -L --fail -o "$DATA/downloads/landfire/LF2016_FBFM40_CONUS.zip" https://landfire.gov/data-downloads/CONUS_LF2016/LF2016_FBFM40_CONUS.zip
uv run python -m burnmap.data.fuel --root "$DATA" --config configs/fuel_v1.yaml --extract LF2016 --zip "$DATA/downloads/landfire/LF2016_FBFM40_CONUS.zip"
```

`--extract` writes `raw/landfire/<version>_FBFM40_CONUS.tif` and prints its SHA-256. It stops when
the size of the archive or the SHA-256 of the `.tif` differs from the config (the config has a
SHA-256 for LF2016 only). It keeps the SHA-256 in a file next to the `.tif`. Extract all five
versions before the next step.

Stage the no-fire scenes first: the version for a scene follows the day of its `pre_near` image.
Then make the list, write the file of each event, and check:

```bash
uv run python -m burnmap.data.fuel --root "$DATA" --config configs/fuel_v1.yaml --list > "$DATA/lists/fuel_v1.txt"
uv run python -m burnmap.data.fuel --root "$DATA" --config configs/fuel_v1.yaml --event-id <Event_ID>
uv run python -m burnmap.data.fuel --root "$DATA" --config configs/fuel_v1.yaml --verify --hash-sources
```

Run the second command for every line of `lists/fuel_v1.txt`. It reads only local files. An event
uses the newest version of a year before its ignition year (fires of 2018 to 2022 use LF2016). For
a no-fire scene, the year of its `pre_near` image takes the place of the ignition year. The output
is `fuel/<Event_ID>/fuel_fbfm40.tif` on the grid of the event (uint8: 0 non-burnable,
1 agriculture, 2 grass, 3 grass-shrub and shrub, 4 timber and slash, 255 no data) and
`meta.json`. An event with no version, or outside LANDFIRE, gets one file in `fuel/_log/` and no
layer. This is not an error. `--verify` merges these files into `fuel/fuel_log_v1.csv`.

## 7. Normalization statistics

```bash
uv run python -m burnmap.data.normstats --root "$DATA" --folds "$DATA/splits/folds_v1.parquet" --out "$DATA/stats/norm_stats_v1.json"
```

The file has one mean and one standard deviation per band, in reflectance. They come from the
valid pixels of the `pre_near` and `post_early` images of all development fires. Test fires and
no-fire scenes never enter. The command stops when a development fire has neither a finished stack
nor a rejection file. The training cache copies this file, and the export writes its values into
the ENVI preprocessor of the model.

## On a computer cluster

The stagers `stage`, `stage_ctrl`, `stage_neg` and `fuel --event-id` work on one event per call.
Run them as job arrays. In your job script, each task gives one Event_ID of its list to
`--event-id`: when the task IDs start at 0, task i takes line i + 1. The tasks of one array do not
depend on each other. Do not start two arrays that stage the same events at the same time.

| Array | List | Resources of one task in our runs |
|---|---|---|
| Fire stacks | `lists/stage_v1.txt` | 2 CPUs, 6 GB of memory, 1 hour |
| Control pairs, after the fire stacks | `lists/stage_v1.txt` | 2 CPUs, 6 GB of memory, 1 hour |
| No-fire scenes | `negatives/lists/stage_neg_v1.txt` | 2 CPUs, 6 GB of memory, 1 hour |
| Fuel layers, after the no-fire scenes | `lists/fuel_v1.txt` | 1 CPU, 4 GB of memory, 20 minutes |

- Run `uv sync --locked` one time, then use `uv run --no-sync` in the tasks, so that the tasks do
  not change the environment.
- We ran at most 12 tasks at the same time, because Planetary Computer limits how many access
  tokens one network address can get per minute.
- When a task stops at its time limit or runs out of memory, run it again with more resources, for
  example 24 GB and 2 hours.
- If the cluster limits the size of a job array, submit the list in parts.
- Exit status 6 of the fire stager (R06): cancel the array and find the cause first.
- A failed image read can print a signed address. Filter the job logs, for example with
  `sed -E 's/sig=[^&[:space:]]*/sig=REDACTED/g'`, and keep them out of the data root.

## Layout on disk

| Folder under `$DATA` | Content |
|---|---|
| `raw/` | The downloaded sources (`mtbs/`, `eco/`, `gacc/`, `firms/`), the First Point files (`dev/first_point/`), the extracted LANDFIRE files (`landfire/`), `SHA256SUMS` and `download_log.tsv` |
| `register/` | `data_register_v1.csv` (one row per source file, with its SHA-256) and `stac_checks_v1.json` |
| `pool/` | `pool_v1.gpkg`, `pool_log_v1.csv`, `distribution_v1.csv`, `distribution_v1.png`, `distribution_dims_v1.csv` and `mtbs_all_5070.gpkg` |
| `splits/` | `splits_v1.parquet` and `folds_v1.parquet` (each with a `.sha256` file), `folds_log_v1.csv` |
| `grids/`, `dates/` | `grids_v1.parquet`, `event_dates_v1.parquet` |
| `lists/` | The lists of Event_IDs: `stage_v1.txt`, `small_v1.txt`, `fuel_v1.txt`, `cache_train_v1.txt` |
| `stacks/<split>/<Event_ID>/` | The image stack of a fire. `<split>` is `dev` (Pine Gulch, First Point), `train` or `test` |
| `qa/` | `rejections/<Event_ID>.json` (one file per rejected fire), `manifest_v1.parquet` and `rejections_v1.csv` |
| `controls/` | `stacks/<split>/<Event_ID>/` (the control pairs) and `qa/rejections/` |
| `negatives/` | `negatives_v1.parquet`, `negatives_log_v1.csv`, `grids/grids_v1.parquet`, `lists/stage_neg_v1.txt`, `stacks/<set>/<Event_ID>/` (`<set>` is `neg_dev` or `neg_test`) and `qa/rejections/` |
| `downloads/landfire/` | The LANDFIRE archives |
| `fuel/` | `<Event_ID>/fuel_fbfm40.tif` with `meta.json`, `_log/` and `fuel_log_v1.csv` |
| `stats/` | `norm_stats_v1.json` |
| `cache/train_v1/` | The training cache |

Files of one fire stack:

| File | Content |
|---|---|
| `<role>.tif` | One image: 6 bands (blue, green, red, narrow NIR B8A, SWIR 1.6 µm, SWIR 2.2 µm), int16 = round(10⁴ · ρ), no data −32768. The roles are `pre_near`, `pre_prev`, `post_early` and `post_late`. |
| `<role>_qa.tif` | uint8 QA bits of the image: bit 0 shadow suspect, bit 1 water, bit 2 warped from another UTM zone, bit 4 SCL unclassified. These are flags only: the pixels keep their reflectance. |
| `label.tif` | uint8: 1 burned (the pixel center is inside the MTBS perimeter), 0 unburned, 255 ignore. Ignore: the pixels within 30 m of the perimeter line, and other MTBS burns with ignition from 270 days before t0 to 80 days after t1, plus 30 m. |
| `meta.json` | Event_ID, split, image source (tier), EPSG code, affine transform and shape of the grid; for each role the day, the STAC item IDs and the valid fractions; the Sentinel-2 processing baselines, the flags, the label statistics, t0 and t1; the git commit, the SHA-256 of the config and of `uv.lock`, and the build time. Item IDs only, never a URL. |
| `quicklook.png` | A picture of the stack in SWIR 2.2 µm, NIR and red |
| `.complete` | Written last. A stack without this file is not finished. |

All rasters are Cloud Optimized GeoTIFFs (DEFLATE, predictor 2, 512 px blocks) on the grid of the
fire: WGS 84 / UTM north (EPSG:326zz), 30 m pixels, north up. The stager reads every raster back
after the write and checks its CRS, transform, shape, data type and no-data value. A control pair
has the files `pre_ctrl.tif`, `pre_ctrl_qa.tif`, `post_ctrl.tif`, `post_ctrl_qa.tif`,
`label_ctrl.tif`, `meta.json`, `quicklook.png` and `.complete`, on the grid of its fire.

## Rejection codes and flags

The pool step removes these fires. `pool/pool_log_v1.csv` gives the code of each rule and the number
of fires that are left after it:

| Code | Meaning |
|---|---|
| R01 | The perimeter geometry is empty or not valid |
| R02 | The fire is outside the EPA Level III ecoregions of the conterminous US |
| R03 | The fire is 25 km or less from Pine Gulch or First Point |

The stager writes a rejection file, and the fire has no stack:

| Code | Meaning |
|---|---|
| R04 | No image for a required role (`pre_near` or `post_early`), from either image source |
| R05 | No image of a required role has 70 % or more valid pixels in the core zone |
| R06 | The grid has a wrong affine transform or CRS. The fire stager exits with status 6 |
| R07 | In an image, more than 1 % of the valid pixels of a band are outside the reflectance range −0.05 to 1.5 |
| R08 | The area of the label differs from the area of the perimeter by more than 2 % |
| R09 | Fewer than 100 burned pixels |

Control pairs: RC1 (the fire has no finished stack), RC4 (no image in a control window), RC5 (no day
meets the validity rule) and R07. No-fire scenes: N01 to N04 in `negatives/negatives_log_v1.csv`
(see [5. No-fire scenes](#5-no-fire-scenes)), and R04 to R07 in `negatives/qa/rejections/`.

Flags are in `meta.json` (`flags`). A fire with a flag is still used.

| Flag | Meaning |
|---|---|
| F01 | The detections span more than 60 days, or the gap between two consecutive detection days is more than 14 days |
| F02 | No VIIRS detection (the dates are t0 = ignition, t1 = t0 + 7 days), or only low-confidence detections |
| F03 | Low severity: the median dNBR (× 1000) in the burned pixels minus the median in a ring 1 to 3 km outside the perimeter is below 50 |
| F04 | More than 5 % of the valid pixels of an image come from a tile of another UTM zone |
| F05 | `pre_prev` or `post_late` is missing |
| F06 | An image was taken with 70 % to 90 % valid pixels in the core zone |
| F07 | A supplied GeoTIFF without SCL: a brightness rule found the clouds |
| F08 | The end of the fire is not sure: the last detection is less than 14 days before the end of the search, or no detection is on or after the ignition day |

## Training, scoring and export

The two released models are runs of `configs/train_v1.yaml`: AgniLine CNN is the run `R2`, and
AgniLine ViT is the run `R11`. The other runs in the config are the designs that we compared with
them. The commands also call a run an arm (`--arm`, `--arms`). Each released model is the mean of
5 fold models. The fold model f trains on the development fires and `neg_dev` scenes of the other
four folds, with the seed f. It stops when the mean IoU per fire on fold f has not increased for
12 epochs (60 epochs at most).

Training needs an NVIDIA GPU: AgniLine ViT needs about 30 GB of GPU memory at the training batch
size of 32, and AgniLine CNN needs about 3 GB.

**Set up.** Run these commands one time. Keep the folder `$BURNMAP_WEIGHTS` outside the data root
and outside the repository. `gpu_check` exits with status 0 when PyTorch can train on the GPU. The
last command gets the pretrained encoder of AgniLine ViT (Prithvi-EO-2.0-300M, 1.33 GB). When the
file is not in `$BURNMAP_WEIGHTS` yet, the command downloads it from Hugging Face at the revision
in `configs/train_v1.yaml`, checks its SHA-256 and puts it there. It prints the path of the file.
The code checks the SHA-256 of the file again each time it loads it.

```bash
uv sync --locked --group train
export RUNS=/path/to/runs                 # the training runs, the scores and the exports
export BURNMAP_WEIGHTS=/path/to/weights   # the pretrained model files
uv run --group train python -m burnmap.train.gpu_check
uv run --group train python -c "import os; from burnmap.config import load_config; from burnmap.train.vit import fetch_pretrained; print(fetch_pretrained(load_config('configs/train_v1.yaml')['model']['vit']['weights'], os.environ['BURNMAP_WEIGHTS'], download=True))"
```

AgniLine CNN starts from ResNet-34 weights trained on ImageNet. The package
segmentation-models-pytorch downloads them the first time, so the training computer needs internet
access then. For the Blue Marble baseline, put the ONNX file of Blue Marble Burn small (Hugging
Face `Civimatica/blue-marble-burn`) in `$BURNMAP_WEIGHTS/baselines/`, with the name
`blue_marble_burn_small_512.onnx`. The code uses this file only when its SHA-256 equals the value
in `configs/baselines_onnx_v1.yaml`.

**Training cache.** Write the list of every development fire and every `neg_dev` scene, then build
the cache:

```bash
uv run python - "$DATA" > "$DATA/lists/cache_train_v1.txt" << 'EOF'
import sys
from pathlib import Path

from burnmap.train import neg_eval, oof

root = Path(sys.argv[1])
fires = oof.read_folds(root / "splits/folds_v1.parquet", ["train"])["Event_ID"].astype(str)
scenes = neg_eval.read_scenes(root / "negatives/negatives_v1.parquet", "neg_dev")["Event_ID"].astype(str)
print(*sorted(set(fires)), *sorted(set(scenes)), sep="\n")
EOF
uv run python -m burnmap.train.cache --root "$DATA" --list "$DATA/lists/cache_train_v1.txt" --out "$DATA/cache/train_v1" --workers 14
```

The cache (about 153 GiB) holds the stacks, the control pairs and, where they exist, the fuel layers
as uncompressed arrays, with a copy of the normalization statistics. It never holds a test fire or
a `neg_test` scene. Training reads the cache with memory mapping, so a cache on a local disk is
faster than a cache on a network disk. `--workers` is the number of processes. Our cache job had
14 CPUs and 100 GB of memory.

**Train.** Train the 5 fold models of each model:

```bash
for run in R2 R11; do
  for fold in 0 1 2 3 4; do
    uv run --group train python -m burnmap.train.loop --config configs/train_v1.yaml \
      --data "$DATA/cache/train_v1" --folds "$DATA/splits/folds_v1.parquet" \
      --fold "$fold" --run "$run" --runs "$RUNS" --workers 5
  done
done
```

The 10 fold runs do not depend on each other. On a cluster, run each one as a GPU job. Our jobs had
1 NVIDIA B200 GPU, 7 CPUs and 58 GB of memory each. `--workers` is the number of data-loader
processes. A run writes the folder `$RUNS/R2/fold<f>/` (AgniLine ViT: `$RUNS/stretch/R11/fold<f>/`,
because R11 has `stretch: true` in the config) with `best.ckpt`, `last.ckpt`, `heldout.parquet`
(the scores of the fires of fold f), `heldout_neg.parquet` (the scores of the `neg_dev` scenes of
fold f) and, last, `run_log.json`. When a run stops, run the same command again: the run continues
from `last.ckpt`. A folder with `run_log.json` holds a finished run. The command refuses a folder
that has files but neither `last.ckpt` nor `run_log.json`: delete that folder, then run the command
again.

The cost of our training jobs, each on one NVIDIA B200 GPU:

| | AgniLine CNN (run `R2`) | AgniLine ViT (run `R11`) |
|---|---|---|
| Wall time of one fold job | 1.5 to 2.5 h | 3.6 to 6.7 h |
| GPU-hours: the sum of the 5 fold jobs | 10.9 | 24.2 |
| Epochs of one fold | 37 to 60 | 39 to 54 |
| Epoch of the best checkpoint (counted from 1) | 25 to 60 | 27 to 42 |

The wall time is the time of the whole job. It includes the copy of the cache to the local disk of
the node and the scores of the held-out fold. Three of the 5 CNN folds ran to the limit of 60
epochs. Each ViT fold stopped 12 epochs after its best epoch.

To get the out-of-fold scores (each development fire scored by the fold model that did not train
on it), join the held-out scores into one table per model. The table is `oof.parquet` in the folder
of the model (`$RUNS/R2/`, `$RUNS/stretch/R11/`).

```bash
uv run python -m burnmap.train.oof --root "$DATA" --runs "$RUNS" --folds "$DATA/splits/folds_v1.parquet" --arms R2,R11
```

**Score the test fires.** The training code never reads the test fires or the `neg_test` scenes.
Of the training and scoring commands in this guide, only `burnmap.train.holdout` reads them.

```bash
uv run --group train python -m burnmap.train.holdout score --root "$DATA" --runs "$RUNS" \
  --arms R2,R11 --device cuda \
  --out "$RUNS/holdout/test_arms.parquet" --neg-out "$RUNS/holdout/neg_test_arms.parquet"
uv run --group train python -m burnmap.train.holdout score --root "$DATA" \
  --models dnbr42,rbr35,dnbr_otsu,bmb_small \
  --out "$RUNS/holdout/test_baselines.parquet" --neg-out "$RUNS/holdout/neg_test_baselines.parquet"
uv run --group train python -m burnmap.train.holdout decide --root "$DATA" \
  --tables "$RUNS/holdout/test_arms.parquet,$RUNS/holdout/test_baselines.parquet" \
  --neg-tables "$RUNS/holdout/neg_test_arms.parquet,$RUNS/holdout/neg_test_baselines.parquet" \
  --out "$RUNS/holdout/holdout_report.json"
```

- The first command scores each model as the mean logit of its 5 fold models, on the GPU, with the
  two shifted tile grids of the ENVI tool (`configs/inference_v1.yaml`). It scores every test fire
  that has a finished stack (398 of the 421 test fires) with the first post-fire image and, where it
  is staged, with the later post-fire image. It also scores every `neg_test` scene.
  This command took 4,208 s on one NVIDIA B200 GPU for both models (3,455 s of it for the fires).
- The second command scores the baselines on the CPU: dNBR with the threshold 42, RBR with the
  threshold 35, dNBR with an Otsu threshold, and Blue Marble (`bmb_small`). Without the Blue Marble
  file, remove `bmb_small` from `--models`.
- A `score` command that stops continues when you run it again: each fire is one file in
  `<out>.parts/`.
- `decide` writes one JSON file. Its keys include:
  - `summaries`: every method, on all test fires, and on the test fires that are more than 20 km
    from every development fire and share no image pixel with one;
  - `comparisons`: paired comparisons of each of the two models with every other method;
  - `no_fire`: every method, on the `neg_test` scenes;
  - `c33`: the paired comparison of AgniLine ViT with AgniLine CNN. This one comparison chose
    AgniLine ViT as the default model.

**Export to ONNX.**

```bash
uv run --group train python -m burnmap.train.export --runs "$RUNS" --arm R11 --root "$DATA" \
  --out "$RUNS/export/AgniLine_ViT_v1.0.0.onnx"
uv run --group train python -m burnmap.train.export --runs "$RUNS" --arm R2 --root "$DATA" \
  --out "$RUNS/export/AgniLine_CNN_v1.0.0.onnx"
```

The export puts the 5 fold models into one ONNX file that gives their mean logit. Input `x`:
float32 (1, 12, 512, 512), standardized reflectance, the 6 pre-fire bands first. Output `logit`:
(1, 1, 512, 512). The file has opset 18 (or 17 when the first export method fails) and must be
smaller than 2 GiB. The export compares ONNX Runtime with PyTorch on 3 random tensors (absolute
tolerance 10⁻⁴). Next to the model it writes `<name>_preprocessor.py` and
`<name>_postprocessor.py` (the ENVI scripts, with the values of `stats/norm_stats_v1.json`) and
`<name>_export.json` (the report). It exits with status 1 when a check fails. The export runs on
the CPU. Our export job for AgniLine ViT had 16 CPUs and 64 GB of memory. It took 1,334 s (a repeat export of the 5 ViT
checkpoints; the run time of the export of the released file is not recorded). The export of AgniLine
CNN took 35 s on a Windows computer.

To compare an export with its PyTorch model, score the export on every 40th test fire, then add its
table to `--tables` of `decide`. The report then has the key `onnx_agreement`.

```bash
uv run --group train python -m burnmap.train.holdout score --root "$DATA" --models agniline_vit \
  --file agniline_vit="$RUNS/export/AgniLine_ViT_v1.0.0.onnx" --shard 0/40 \
  --out "$RUNS/holdout/test_vit_onnx.parquet"
```

The code accepts the file only when its SHA-256 equals `models.agniline_vit.sha256` in
`configs/baselines_onnx_v1.yaml`, the SHA-256 of our export. For a new export, put its SHA-256 there
first.

To make the ENVI model file (`<name>.envi.onnx`) from an export, use `burnmap.envi.run`. It needs
ENVI 6.3 with the ENVI Deep Learning Runtime, and the staged stacks of Pine Gulch and First Point.
See [ENVI_TOOL.md](ENVI_TOOL.md).

```bash
uv run python -m burnmap.envi.run --onnx "$RUNS/export/AgniLine_ViT_v1.0.0.onnx" --root "$DATA" --out <new empty folder>
```

## Configs of the release

The release v1.0.0 comes from these configs. Every value of a step is in its config. Do not change
a config file when you repeat a step.

| Step or model | Config |
|---|---|
| Source files, fire list, splits, folds, fire image stacks (steps 1 to 3) | [`data_v1.yaml`](../configs/data_v1.yaml) |
| Control pairs (step 4) | [`controls_v1.yaml`](../configs/controls_v1.yaml) |
| No-fire scenes (step 5) | [`negatives_v1.yaml`](../configs/negatives_v1.yaml) and the list [`negatives_catalogue_v1.csv`](../configs/negatives_catalogue_v1.csv) |
| Normalization statistics (step 7: with `data_v1.yaml`), training cache, training, test scoring, ONNX export | [`train_v1.yaml`](../configs/train_v1.yaml) |
| AgniLine CNN | run `R2` of `train_v1.yaml` |
| AgniLine ViT | run `R11` of `train_v1.yaml` |
| Tile blend of the scoring and of the ENVI tool | [`inference_v1.yaml`](../configs/inference_v1.yaml) |
| Baselines scored as ONNX models (Blue Marble) | [`baselines_onnx_v1.yaml`](../configs/baselines_onnx_v1.yaml) |
| The ENVI tool and its check | [`envi_v1.yaml`](../configs/envi_v1.yaml) |
| Fuel layers (optional step 6) | [`fuel_v1.yaml`](../configs/fuel_v1.yaml) |

Neither released model uses the fuel layers: `aux.fuel.enabled` is `false` in runs `R2` and `R11`
(only the run `R12` of the study sets it to `true`). The step 6 command and the cache command read
`fuel_v1.yaml` for the fuel layers that exist.

`train_v2.yaml`, `train_v2f.yaml`, `vit_experiments_v1.yaml`, `vit_extend.yaml`,
`vit_last_block.yaml` and `field_test_v1.yaml` are later experiments. They did not change the
release v1.0.0. The first two are copies of `train_v1.yaml` with new runs and rules, the next
three change single values of ViT training experiments (arms, epoch limit, learning rate of the
last block), and the last one chooses scenes for field tests of the ENVI tool.

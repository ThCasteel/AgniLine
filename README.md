<img src="docs/figures/storymap/t2_header_logo.svg" alt="AgniLine, GoGators" width="620">

# AgniLine: burn perimeters from two Sentinel-2 images

**AgniLine maps the burned area of a wildfire from one pre-fire and one post-fire Sentinel-2 image.**
It gives a burn perimeter polygon, a burn probability for each 30 m pixel and a burned/unburned map.
A deep-learning change-detection model compares the two dates. We trained it on about 2,300 US
wildfires that MTBS (Monitoring Trends in Burn Severity) mapped from 2018 to 2026. The model runs as
one ONNX file in an ENVI tool, so an analyst can make a perimeter with no code.

On the 398 test fires of 2022, our default model **AgniLine ViT** gets a mean IoU of **0.870** against
the MTBS perimeters, and the faster **AgniLine CNN** gets 0.845. Blue Marble, a ready-made burn model,
gets 0.741. A fixed threshold on dNBR (differenced Normalized Burn Ratio) gets 0.400
([Results](#results)).

AgniLine is the entry of the University of Florida ASPRS Student Chapter (team "GoGators") in the
2026 ASPRS GeoChallenge, sponsored by NV5. The Python package, the files of the ENVI tool and the
environment variables use the name `burnmap`.

| | |
|---|---|
| **StoryMap** | [AgniLine: Wildfire Burn Perimeters](https://storymaps.arcgis.com/stories/419eca59ef674161a28bff5d38701801) |
| **Release** | [`v1.0-submission`](https://github.com/ThCasteel/AgniLine/releases/tag/v1.0-submission): the model files and the ENVI tool zip |
| **ENVI tool** | "AgniLine Burn Perimeter" for ENVI 6.3 with the ENVI Deep Learning Runtime 4.0.1 |
| **Models** | AgniLine ViT v1.0.0 (default, more accurate) and AgniLine CNN v1.0.0 (faster) |
| **License** | Code: [MIT](LICENSE). The AgniLine ViT model files contain the Prithvi-EO-2.0-300M weights (NASA and IBM) under Apache-2.0: [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt). Data: see [Data](#data) |
| **Questions** | [GitHub issues](https://github.com/ThCasteel/AgniLine/issues) |

> **Check it in 15 minutes.** Download `AgniLine_ENVI_Tool_v1.0.0.zip` from the release and unzip it.
> Close ENVI and run `install.bat`. Start ENVI and open the two supplied First Point files (see
> "Example" in [Map a burn in ENVI](#map-a-burn-in-envi)). Start the tool and keep the defaults.
> With no NVIDIA GPU, set Advanced > Processing Runtime to CPU. Click OK. Expect 3 polygons,
> 26,183 burned pixels and 2,358 ha. AgniLine CNN gives 23,386 burned pixels on the GPU and 23,387
> on the CPU. If the run stops, see [If the run stops](docs/ENVI_TOOL.md#if-the-run-stops).

**Contents:** [Results](#results) · [How it works](#how-it-works) · [Install](#install) ·
[Map a burn in ENVI](#map-a-burn-in-envi) · [Notebook](#run-a-model-without-envi-notebook) ·
[Reproduce the results](#reproduce-the-results) · [Validation](#validation) · [Data](#data) ·
[Limitations](#limitations) · [Repository layout](#repository-layout) ·
[Team and license](#team-citation-and-license)

## Results

We scored 398 US wildfires of 2022 (the test fires). The test set has 421 fires. The other 23 failed
a fixed rule of the data pipeline, so we did not score them. At least 15 of the 23 had no clear image
(no image with 70 % or more valid pixels near the fire). 20 of the 23 are fires in Idaho (7),
Washington (6), Montana (4) and Oregon (3) that started from July to September 2022. Their median
size is 5,464 acres (2,211 ha), compared with 2,491 acres (1,008 ha) for the 398 scored fires. The release
lists the 23 fires in `test_fires_not_scored.csv` ([Install](#install)). Reference: the MTBS
perimeters. Image pair: the last clear image before the fire and the first clear image after it.

| Method | Mean IoU ↑ | Median IoU ↑ | Mean ASSD (m) ↓ | Median ASSD (m) ↓ | Mean HD95 (m) ↓ | Fires missed completely (of 398) ↓ | No-fire scenes with a false burn (of 248) ↓ |
|---|---|---|---|---|---|---|---|
| **AgniLine ViT v1.0.0** (default, more accurate) | **0.870** | **0.971** | **579** | **53** | **2,234** | 7 | **2** |
| AgniLine CNN v1.0.0 (faster) | 0.845 | 0.961 | 685 | 66 | 2,776 | 2 | 18 |
| [Blue Marble](https://huggingface.co/Civimatica/blue-marble-burn) (ready-made model) | 0.741 | 0.883 | 1,175 | 505 | 5,010 | 14 | 211 |
| dNBR with Otsu threshold | 0.417 | 0.386 | 3,596 | 3,293 | 7,963 | 24 | 244 |
| dNBR | 0.400 | 0.327 | 4,287 | 5,021 | 9,639 | 0 | 223 |
| RBR | 0.391 | 0.318 | 4,371 | 4,969 | 9,741 | 0 | 227 |

- **Fires missed completely:** the map has no burned pixel inside the MTBS perimeter. dNBR and RBR miss
  no fire because they also mark large areas of other land.
- **No-fire scene with a false burn:** the map keeps a burned patch after the clean-up (at least
  45 pixels, 4.05 ha).
- **Paired differences** (95 % confidence interval, paired bootstrap over 231 spatial groups of fires):
  AgniLine ViT − AgniLine CNN: IoU +0.025 [+0.015, +0.037], ASSD −105 m [−196, −12].
  AgniLine ViT − Blue Marble: IoU +0.129 [+0.111, +0.150], ASSD −594 m [−709, −490].
- **Fires far from all training fires** (106 fires more than 20 km from every training fire, with
  no shared image area): AgniLine ViT IoU 0.883 and ASSD 328 m; AgniLine CNN 0.849 and 521 m; Blue Marble 0.733
  and 1,056 m.
- **Later post-fire image** (380 fires that have both images): AgniLine ViT IoU 0.839 (0.876 with the
  first clear image), AgniLine CNN 0.811 (0.854), Blue Marble 0.684 (0.753).
- **Model choice.** We used the scores of the test fires one time, to choose AgniLine ViT as the
  default over AgniLine CNN. Thus the AgniLine ViT numbers can be a little optimistic. We wrote the
  scoring rules before the scoring.

**Result data.** The release has the score of each test fire and each no-fire scene as CSV files
(`test_fire_scores.csv`, `test_nofire_scores.csv`). The command `python recompute_results.py`
(needs pandas), run in the folder of the files, prints the table above. Every column is described
in [docs/RESULT_FILES.md](docs/RESULT_FILES.md).

<details>
<summary><b>Metric definitions</b></summary>

- **IoU:** intersection over union of the burned pixels on the 30 m grid. IoU leaves out the pixels
  within 30 m of the MTBS perimeter line on either side (a band about 60 m wide; for the median test
  fire its area is about 14 % of the burned area). It also leaves out the pixels with no data or cloud
  on either date, post-fire water and other MTBS burns of the time window. Cloud shadow is not left
  out. Leaving out these pixels raises IoU; we did not measure by how much.
- **ASSD:** the mean of the distances from our perimeter to the MTBS perimeter and from the MTBS
  perimeter to ours.
- **HD95:** the larger of two 95th percentiles: of the distances from our perimeter to the MTBS
  perimeter, and from the MTBS perimeter to ours.
- ASSD and HD95 use the outer lines of the polygons (holes are not used). They are measured along the
  whole perimeter lines, with no band left out. The means and medians of ASSD and HD95 use the fires
  where the map of the method is not empty.
- Both models and all baselines use the same perimeter clean-up.
- These scores come from the PyTorch models (`burnmap.train.holdout`). The AgniLine ViT ONNX file matched
  the PyTorch scores to within 0.00014 in IoU and 1.7 m in ASSD on 10 test fires (20 image pairs).

</details>

<details>
<summary><b>More results</b></summary>

- **No-fire scenes:** 249 held-out scenes of land that changes with no fire, for example mountain
  shadow, crop harvest, cities, drought and beaches. They cover 26 of the 28 kinds of land of the
  1,046 training scenes, but are in other 30 km blocks (20 % of the blocks of each kind). One scene has no
  pixel to score, so 248 scenes count. Blue Marble and dNBR did not train on such scenes. On
  average, AgniLine ViT marks 0.011 % of the observed pixels of a scene as burned (95 % confidence
  interval [0, 0.033]), AgniLine CNN 0.057 % [0.013, 0.122], Blue Marble 3.3 % [2.4, 4.3] and dNBR
  18 % [16, 21].
- **Why the mean ASSD is much higher than the median:** on the 71 fires where the ASSD of AgniLine ViT
  is above 1,000 m, the median commission error is 0.33 (the share of the mapped burn that is outside
  the MTBS perimeter). The median omission error is 0.02 (the share of the MTBS burn that the map
  misses). The error comes mostly from extra burned patches away from the MTBS fire. Some can be
  burns that MTBS does not map. AgniLine ViT has an IoU of 0.9 or more on 290 fires (73 %) and below
  0.5 on 29 fires (7 %).
- **By ecoregion** (EPA Level I ecoregions with 50 or more test fires; each fire belongs to the region
  that holds a point inside its perimeter). Mean IoU of AgniLine ViT, then AgniLine CNN: Great Plains (166
  fires) 0.878, 0.863; Northwestern Forested Mountains (79) 0.874, 0.830; Eastern Temperate Forests
  (71) 0.741, 0.707; North American Deserts (50) 0.965, 0.938.
- **Later variants.** After the model choice, we also scored three later variants on the test fires:
  two variants of AgniLine ViT (mean IoU 0.870 and 0.867) and AgniLine CNN with a longer epoch limit
  (0.845, the same scores as AgniLine CNN). None replaced the released models
  (`configs/train_v2.yaml`, `configs/train_v2f.yaml`).

</details>

## How it works

![Workflow](docs/figures/workflow.png)

**Figure 1. Workflow.** The two images (6 bands each, 30 m pixels) are cut into 512 px tiles. Each
tile keeps only its center 384 px, so every kept pixel has 1.92 km of context. The network gives a
burn probability for each pixel. A fixed clean-up makes the perimeter: threshold 0.5, a 3 × 3
majority filter, removal of patches and holes under 45 px (4.05 ha), and a polygon simplified with a
15 m tolerance. Images and burn probability: Pine Gulch fire, Colorado, 2020. In the figure, steps 4
to 7 show the clean-up on a toy grid.

1. **Images.** One pre-fire and one post-fire image: Sentinel-2 L2A, HLS v2.0 (Harmonized Landsat and
   Sentinel-2), or GeoTIFFs in the same format as the supplied First Point files. There is no compositing and
   no gap fill: cloud pixels stay empty (no data), and the model makes no prediction there.
2. **Masks and reflectance.** Clouds come from the scene classification (SCL) or Fmask layer, or from
   a brightness rule when there is no QA layer. Reflectance is DN × 10⁻⁴, after the −1000 DN offset
   of Sentinel-2 L2A processing baseline 04.00 and later.
3. **Grid.** One WGS 84 / UTM north grid per fire (EPSG:326zz), 30 m pixels, north up. The 10 m and
   20 m bands are area-averaged to the grid. Bands: blue, green, red, narrow NIR (B8A), SWIR 1.6 µm,
   SWIR 2.2 µm.
4. **Model.** The network reads 12 standardized bands (6 pre-fire, then 6 post-fire) and gives one
   logit per pixel. Each model file gives the mean logit of 5 models, one from each training fold. The
   tool runs the model on two tile grids that are shifted by 192 px and blends them, so the perimeter
   has no straight edges at the tile seams.
5. **Perimeter.** Threshold, clean-up and polygon as in Figure 1.

### The two models

Both models are Siamese: one encoder reads the pre-fire and the post-fire tile with the same weights,
and a U-Net decoder gives one logit for each 30 m pixel. They differ in how they look at the land.

| | **AgniLine ViT** (default, more accurate) | **AgniLine CNN** (faster) |
|---|---|---|
| Network | Vision transformer | Convolutional network (U-Net, FC-Siam-diff) |
| How it reads a tile of 512 × 512 px (15.4 km) | As 1,024 patches of 480 m; each patch can use all the others | In small windows (7 × 7, then 3 × 3 px), on 5 levels with cells of 60 m to 960 m |
| Encoder, and the images it learned from before our training | [Prithvi-EO-2.0-300M](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M) (NASA and IBM): satellite images (HLS) | ResNet-34: ordinary photos (ImageNet) |
| What our training changes | LoRA adapters (rank 8), a neck, a small convolution branch for fine detail, the decoder; the encoder stays frozen | All weights |
| How it compares the two dates | Pre-fire features, post-fire features and their absolute difference, on 4 levels of the encoder and 3 levels of the small branch | Post-fire minus pre-fire features, on 5 levels |
| Parameters of one fold model (changed by our training) | 313 million (8.8 million) | 24 million (24 million) |
| File (5 fold models) | `AgniLine_ViT_v1.0.0.onnx`, 1.41 GB | `AgniLine_CNN_v1.0.0.onnx`, 0.49 GB |
| Time of the ENVI tool on the supplied First Point images: NVIDIA RTX 5070 Ti, CPU (AMD Ryzen 9 7900X) | 55 s, 333 s | 24 s, 32 s |
| Memory of a run on the CPU | About 13 GB | About 4 GB |
| Use it for | The final perimeter | A computer with no NVIDIA GPU, a quick first map, or a second look when AgniLine ViT shows no burn |

On most fires, the two models give almost the same map: on 324 of the 398 test fires, their IoU
values differ by 0.05 or less. AgniLine ViT has the higher IoU on 313 fires and marks less unburned
land. AgniLine CNN misses fewer fires completely (2, not 7), but on the 7 fires that AgniLine ViT
misses, the maps of AgniLine CNN are poor (IoU 0.58 or less). The full network of each model, with
every level, join and weight count, is in [docs/MODELS.md](docs/MODELS.md).

<details>
<summary><b>How we measured time and memory</b></summary>

The times are wall-clock times of the whole ENVI tool (headless task engine, release model files) for the
two supplied First Point images (701 × 701 px of 20 m; a grid of 468 × 468 px of 30 m). We used one
desktop: NVIDIA RTX 5070 Ti with 16 GB, AMD Ryzen 9 7900X with 12 cores. On a full Sentinel-2 tile,
AgniLine ViT takes 218 to 244 s on the GPU, and AgniLine CNN takes 199 to 251 s on the CPU. We did
not time AgniLine ViT on the CPU or AgniLine CNN on the GPU on a full tile. A first run after the
install can be slower.

Memory: AgniLine ViT on the CPU about 13.5 GB (peak private bytes, measured with an earlier export of
the same five networks), and about 5.4 GB of GPU memory (same export). AgniLine CNN on the CPU about
4 GB on the example, and up to 4.9 GB (working set) on a full tile.

</details>

**Training.** Each training example is a pair of single-date images, the same form as the two images
of a new fire. A threshold on dNBR also marks land that changed for other reasons
([Figure 3](#the-baseline-to-beat)). To teach the models which change is not a burn, training also
uses control pairs (the same place one year earlier, no fire), null pairs (two pre-fire dates) and
no-fire scenes (for example mountain shadow, crop harvest and cities). Data: [Data](#data). Model
choice: [Validation](#validation).

## Install

### The ENVI tool without Python (Windows)

This is the easy way for analysts. You need only ENVI 6.3 with the ENVI Deep Learning Runtime 4.0.1.
You need no administrator rights for the tool itself. The Deep Learning Runtime is a separate NV5
install (an administrator may need to do it). To check that it is there, open the ENVI Toolbox. It
must have Deep Learning > Pixel Segmentation > Deep Learning Pixel Classification. Windows also lists
"ENVI Deep Learning Runtime 4.0.1" as an installed program.

1. Download `AgniLine_ENVI_Tool_v1.0.0.zip` (1.9 GB) from the release
   [v1.0-submission](https://github.com/ThCasteel/AgniLine/releases/tag/v1.0-submission). Unzip the
   whole file: `install.bat` must run from the unzipped folder, not from inside the zip.
2. Close ENVI first: the script may not see a running ENVI. Double-click `install.bat`. It copies
   the tool and both models to your ENVI user folders and checks each file. It replaces an earlier
   install of the tool.
3. Start ENVI. The tool is in the Toolbox: GeoChallenge > AgniLine Burn Perimeter.

To remove the tool, close ENVI and double-click `uninstall.bat`. To copy the files by hand, see
[docs/ENVI_TOOL.md](docs/ENVI_TOOL.md#install). To use the tool, go on with
[Map a burn in ENVI](#map-a-burn-in-envi).

Memory for a run on the CPU: AgniLine ViT needs about 13 GB of free memory. With 16 GB of RAM or
less, use AgniLine CNN (about 4 GB). NV5 lists an NVIDIA driver 537.13 or later (optional, but
recommended) and 8 GB of GPU memory (recommended) for the Deep Learning Runtime. AgniLine ViT used
about 5.4 GB of GPU memory on the example. Our test GPU (RTX 5070 Ti, compute capability 12.0) is
outside the range that NV5 lists (3.5 to 8.6), but it works.

### The repository with Python

This install is for developers, for training and for the
[notebook](#run-a-model-without-envi-notebook). We tested it on Windows 11, macOS on Apple silicon and
Linux. On Windows, run all commands of this README in Git Bash (it comes with Git).

Requirements:

- [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 and the
  required packages, at the versions in `uv.lock`. You do not need conda, Docker or the GDAL
  command-line programs.
- For the ENVI tool: ENVI 6.3 with the ENVI Deep Learning Runtime 4.0.1 (tested on Windows 11). An
  NVIDIA GPU is optional; the tool also runs on the CPU.
- For training only: a Linux computer with an NVIDIA GPU. AgniLine ViT needs about 30 GB of GPU memory
  at the training batch size; AgniLine CNN needs about 3 GB.

```bash
git clone https://github.com/ThCasteel/AgniLine.git
cd AgniLine
git switch --detach v1.0-submission
uv sync --locked
```

**Model files.** The model files are not in the repository. They are files of the release
[v1.0-submission](https://github.com/ThCasteel/AgniLine/releases/tag/v1.0-submission). Put them in the
folder `models/`. The ENVI tool needs only the two `.envi.onnx` files (1.9 GB):

```bash
curl -L --create-dirs -o models/AgniLine_ViT_v1.0.0.envi.onnx https://github.com/ThCasteel/AgniLine/releases/download/v1.0-submission/AgniLine_ViT_v1.0.0.envi.onnx
curl -L --create-dirs -o models/AgniLine_CNN_v1.0.0.envi.onnx https://github.com/ThCasteel/AgniLine/releases/download/v1.0-submission/AgniLine_CNN_v1.0.0.envi.onnx
```

You can also download the two files from the
[release page](https://github.com/ThCasteel/AgniLine/releases/tag/v1.0-submission) with a web browser.
Then make the folder `models` in the repository folder `AgniLine`, and move the files into it.

**Install the ENVI tool from the repository.** Start ENVI one time before this step: deploy needs
the user folders that ENVI makes. Then, in the repository folder, install each model with one
command:

```bash
uv run python -m burnmap.envi.deploy --model models/AgniLine_ViT_v1.0.0.envi.onnx
uv run python -m burnmap.envi.deploy --model models/AgniLine_CNN_v1.0.0.envi.onnx
```

Deploy finds the ENVI user folders and the IDL of the ENVI install. Then close ENVI and start it
again. You do not need administrator rights.

- Add `--group train` to `uv sync` for training and export. It installs torch 2.11 (the CUDA 12.8
  build on Linux and Windows, the CPU build on macOS), TorchGeo, segmentation-models-pytorch,
  Lightning and `onnx==1.18.0`.
- The code takes the data folder from `--root` or from the environment variable `BURNMAP_DATA`. No
  data is stored in the repository.
- Keys come from the environment only: `FIRMS_MAP_KEY` (NASA FIRMS; only for the fire dates of First
  Point) and `PC_SDK_SUBSCRIPTION_KEY` (optional, Microsoft Planetary Computer). Do not write a key to
  a file.

<details>
<summary><b>Files of the release</b></summary>

| File | Size (bytes) | Use | SHA-256 |
|---|---|---|---|
| `AgniLine_ENVI_Tool_v1.0.0.zip` | 1,899,724,457 | The ENVI tool with both models, for a Windows install with no Python | `1bc2e792227a32615215b1712c8c795f233c845d4902f5c95ca45f60163104fb` |
| `AgniLine_ViT_v1.0.0.envi.onnx` | 1,410,410,138 | AgniLine ViT for the ENVI tool | `b06b887f0a5dea97fdfeaf640961e82a8818da02ca2ce91c7a629f1f98733ae2` |
| `AgniLine_CNN_v1.0.0.envi.onnx` | 489,072,714 | AgniLine CNN for the ENVI tool | `a99d390798c03a6df83efe14ad28991be87a57ed2541e5171f2387856be8fe76` |
| `AgniLine_ViT_v1.0.0.onnx` | 1,410,401,193 | AgniLine ViT: scoring and input of the ENVI package build | `170cb871d8ed8220ebafd64199209697eb753526fe99deb2e97d523288ac01aa` |
| `AgniLine_CNN_v1.0.0.onnx` | 489,063,766 | AgniLine CNN: scoring and input of the ENVI package build | `f0c8112dc31c7435f8d57a7078f14f41e7a00e73c3f08131cb51f245d352503a` |
| `AgniLine_ViT_v1.0.0_preprocessor.py`, `AgniLine_CNN_v1.0.0_preprocessor.py` | 12,506 | The ENVI preprocessor in the `.envi.onnx` file | `0d275f869a1aa315e361da2641785628dea7aa14263ca6839a6fdfd7a2bafe34` |
| `AgniLine_ViT_v1.0.0_postprocessor.py`, `AgniLine_CNN_v1.0.0_postprocessor.py` | 2,002 | The ENVI postprocessor in the `.envi.onnx` file | `6a79b6d2fff6de4f6f646babc3c33f26e19641c92a8fc999a420f01aebcf3729` |
| `AgniLine_ViT_v1.0.0_export.json` | 5,774 | Export record: checkpoints, configs and statistics, with their SHA-256 | `5dec85571a1212b88e7f7f289b30b21ae4553a948922b1a47d8b3fa40c6f9ab8` |
| `AgniLine_CNN_v1.0.0_export.json` | 5,424 | Export record of AgniLine CNN | `d5acf2856978f1666d5901a8abd13b9f6c31ceaab8856b569be2439ca73dd8d4` |
| `test_fire_scores.csv` | 1,231,914 | Scores of each test fire, method and image pair (IoU, ASSD, HD95, errors) | `4e180f7281f5e8a972ccca24d66de34073eb4a26ebd5c14cfb1ea142c973b148` |
| `test_nofire_scores.csv` | 128,391 | False burns of each no-fire scene and method | `27bf27e09cdab13233a7d564f5175de86fc90bbf5ce6f5361050ea9bd99e0528` |
| `fires.csv` | 341,498 | The fire list: development fires and test fires, with their fold | `573a6141d008b28425a993ae28595c44eaccd72a49636ac06cca85242f5776c5` |
| `test_fires_not_scored.csv` | 1,780 | The 23 test fires that we did not score | `b295287523a3dc1d00e75ead4a12943b1dd50a5f12bd6c7c1b023362716baf89` |
| `norm_stats_v1.json` | 1,456 | Normalization statistics (mean and sd of the 6 bands), for scoring ONNX files | `beb53237381c0f5c795779b7eef00fe98c0cf75eba86f6c35833731c0a5c5f8b` |
| `data_register_v1.csv` | 5,606 | SHA-256 of each source download of 2026-11-10 | `84d0a7bdfdf1b1b506273aaa639b4300fb1e6247e9991cf05ef7b39e2cea6af6` |
| `recompute_results.py` | 649 | Prints the Results table from the two score files (needs pandas) | `c3a31085f41c1653ccaa0583234bb8f3c801e0ee9bec192a1e82d96afb79679e` |

To check a file: `sha256sum <file>` (Linux, macOS, Git Bash) or `Get-FileHash <file>` (PowerShell).
The columns of the CSV files are in [docs/RESULT_FILES.md](docs/RESULT_FILES.md). AgniLine ViT
contains the weights of Prithvi-EO-2.0-300M (Apache-2.0).

</details>

<details>
<summary><b>ENVI and ONNX versions</b></summary>

ENVI runs the model in its own environment. These versions apply to the ONNX files and to the ENVI
scripts in `envi/`. They do not limit the training code.

| Component | ENVI 6.3 + Deep Learning Runtime 4.0.1 | This repository |
|---|---|---|
| Python | 3.12 (3.12.7) | 3.12 |
| ONNX | 1.18.0 | `onnx==1.18.0` (group `train`, for the export) |
| ONNX Runtime | 1.20.2 (`onnxruntime-gpu`) | `onnxruntime==1.20.1` (CPU; 1.20.2 has no CPU wheel on PyPI). The notebook can use `onnxruntime-gpu==1.20.2` |
| CUDA runtime; cuDNN | 12.9; 9.10 | not needed for the ONNX files |

Export contract: one file below 2 GiB; input `x` float32 `(1, 12, 512, 512)`; output `logit`
`(1, 1, 512, 512)`; IR version ≤ 10; `ai.onnx` opset ≤ 21. The export uses opset 18, or opset 17
when the first export method fails: AgniLine ViT has opset 18, AgniLine CNN has opset 17. The scripts
in `envi/` import only the modules that the ENVI sandbox allows.

</details>

## Map a burn in ENVI

The ENVI tool is the operational path. After the install, the analyst uses only ENVI: ENVI runs
the model. Full guide: [docs/ENVI_TOOL.md](docs/ENVI_TOOL.md).

**Install the tool one time**, with the zip of the release ([The ENVI tool without
Python](#the-envi-tool-without-python-windows)) or from the repository ([The repository with
Python](#the-repository-with-python)). Then do these four steps:

1. **Open the two images in ENVI.** Use the files as the product gives them (product DN), or
   reflectance. The tool accepts any north-up map projection with an EPSG code. It converts the
   rasters to a 30 m grid in WGS 84 / UTM north itself. The tool reads one scene for each date. If the
   fire lies on two or more scenes, join them first
   ([how to join](docs/ENVI_TOOL.md#join-the-scenes-of-one-date)).
2. **Start the tool.** In the Toolbox, double-click GeoChallenge > AgniLine Burn Perimeter. One task
   dialog opens, as for ENVI's own Deep Learning tools.
3. **Fill in the dialog.** For each date, select the rasters and the product: Sentinel-2 HLS,
   Sentinel-2 Level-2A (the default) or Landsat HLS. A Sentinel-2 product that you open by its
   `MTD_MSIL2A.xml` has several rasters: for each date, select `10m-S2MSI2A ...` and
   `20m-S2MSI2A ...`. The tool finds the rest: the bands, the DN offset and the QA layer (SCL or
   Fmask). Leave the QA field empty. The dialog puts the QA layer that it finds into the field and
   writes "Found: ..." under it. Select the model (AgniLine ViT is the default; with no NVIDIA GPU,
   AgniLine CNN is much faster) and a path for each output. Give new file names in a folder that
   exists: the tool never replaces a file. The Advanced tab has the runtime (CUDA on an NVIDIA GPU,
   the default, or CPU), the GPU, the BOA offset (the DN offset) of each date, the cloud mask, the
   target UTM zone, the tile blend and Save Model Input. With no NVIDIA GPU, set the runtime to CPU.
4. **Click OK.** A progress dialog shows each step. Cancel stops the run and deletes its files.
   When the rasters do not match the product (for example Sentinel-2 Level-2A files with the product
   Sentinel-2 HLS), the tool stops with a message that names the product to set. The tool does not
   accept Landsat Collection 2 Level-2 and Sentinel-2 Level-1C: use Landsat HLS or Level-2A. If the
   run stops, see [If the run stops](docs/ENVI_TOOL.md#if-the-run-stops).

ENVI then shows the result. This animation shows one session, from the two images to the burn
perimeter (it shows only a short part of the run). A screen recording of the same steps (MP4, 28 s) is
here: [g4_envi_session_recording.mp4](docs/figures/storymap/g4_envi_session_recording.mp4).

![One session in ENVI 6.3: the view zooms to each click](docs/figures/storymap/g4_envi_session.gif)

The tool writes four files:

| Output | Format | Content |
|---|---|---|
| Classification | Cloud Optimized GeoTIFF, byte, 30 m | 0 = Unburned, 1 = Burned (yellow), 255 = no observation (no data or cloud) |
| Burn probability | Cloud Optimized GeoTIFF, float32, 30 m | 0 to 1, viridis colors; −1 = no observation |
| Perimeter | GeoPackage, layer `perimeter`, WGS 84 / UTM north CRS of the grid (meters) | One polygon for each burned region, with `area_m2` (geodesic area, m²) and `pixels` |
| Perimeter | GeoJSON, WGS 84 longitude and latitude | The same polygons |

The grid is in the UTM zone of the inputs, or in the Target UTM Zone of the Advanced tab. For
inputs with no UTM zone, or in two UTM zones, it is the zone of the center of the area of both
dates. Each output records the run: producer, software, model, input file names, product, what the
tool found for each date (input kind, DN offset and its source, QA layer, cloud rule, coordinate
system), the grid CRS, the Advanced options, warnings, pre-fire and post-fire dates and creation
time (UTC). Open the files in ArcGIS Pro, QGIS or ENVI.

We tested the tool without the dialog (ENVI task engine) on the supplied First Point files, on full
Sentinel-2 L2A tiles (First Point and Pine Gulch) and on HLS files. We also ran AgniLine ViT from the
dialog on the First Point files and on joined First Point scenes. Each time, the result was the
same as the run without the dialog (0 different pixels). Known limits of the tool:
[docs/ENVI_TOOL.md](docs/ENVI_TOOL.md#known-limits).

**Example.** The supplied images are in [`examples/first_point/`](examples/first_point/):
`FirstPoint_PreFire_02_20260206.tif` and `FirstPoint_PostFire_02_20260221.tif`. Use the files as
supplied, with no crop and no new projection. Use the default options of the dialog and a path for
each output. You get these results. Add up the fields `pixels` and `area_m2` of the GeoPackage to
compare. The run takes 55 s (AgniLine ViT) or 24 s (AgniLine CNN) on the GPU, and 333 s or 32 s on
the CPU ([The two models](#the-two-models)).

| Model | Polygons | Burned pixels | Burned area |
|---|---|---|---|
| AgniLine ViT | 3 | 26,183 | 2,358 ha (5,828 acres) |
| AgniLine CNN | 3 | 23,386 (23,387 on the CPU) | 2,106 ha (5,205 acres) |

<details>
<summary><b>Check the example files before the run</b></summary>

| File | Size (bytes) | SHA-256 |
|---|---|---|
| `FirstPoint_PreFire_02_20260206.tif` | 7,315,318 | `a232b07eb4d829d05d09b23a70b56ec2835107cfb9646321b77f495e9480c0b2` |
| `FirstPoint_PostFire_02_20260221.tif` | 7,007,986 | `966022bb1132dad5d085b12172f255dce55f5ed1a0d8496e2c23998e3975a5f4` |

</details>

## Run a model without ENVI (notebook)

`notebooks/AgniLine_demo.py` is a short [marimo](https://marimo.io/) notebook. It runs one model on one
image pair, shows the burn probability and the burned area, and writes both maps as GeoTIFFs
(`burn_probability.tif`, `burn_class.tif`). The notebook takes two kinds of input. Set them in the
settings cell.

| Input | `GEOCHALLENGE` | `DN_OFFSET` |
|---|---|---|
| Two GeoTIFFs on the same 30 m grid, each with the 6 bands B2, B3, B4, B8A, B11 and B12 as product DN | `False` (default) | `-1000` for Sentinel-2 L2A with processing baseline 04.00 or later; `0` for HLS |
| The supplied files of the challenge: 10 bands, 20 m pixels, for example `FirstPoint_PreFire_02_20260206.tif` and `FirstPoint_PostFire_02_20260221.tif` | `True` | `0` (these files have no DN offset) |

With `GEOCHALLENGE = True`, the notebook keeps the bands B2, B3, B4, B8A, B11 and B12. It averages
them by area to a 30 m grid, as the ENVI tool does (DN 0 is no data). For the First Point files the
grid has 468 × 468 pixels. The notebook stops with a message when `DN_OFFSET` is not 0 in this
mode, or when the pixels of the inputs are not 30 m.

Put the files `<model>.onnx`, `<model>_preprocessor.py` and `<model>_postprocessor.py` from the
release into `models/`. Set the paths, the model and the DN offset in the settings cell. To run the
notebook as a script, with no browser, use `python notebooks/AgniLine_demo.py` in place of
`marimo edit notebooks/AgniLine_demo.py`.

On the CPU:

```bash
uv run --with marimo marimo edit notebooks/AgniLine_demo.py
```

On an NVIDIA GPU (Windows or Linux), add the GPU build of ONNX Runtime (1.20.2, the version in
ENVI 6.3) and the group `train`. Its PyTorch package brings the CUDA and cuDNN libraries (a download of
about 3 GB the first time). The notebook prints where the model runs: `CUDAExecutionProvider` is the
GPU, `CPUExecutionProvider` is the CPU.

```bash
uv run --group train --with marimo --with onnxruntime-gpu==1.20.2 marimo edit notebooks/AgniLine_demo.py
```

<details>
<summary><b>Result of the notebook on the First Point example</b></summary>

The notebook ran on the supplied First Point pair (pre-fire 2026-02-06, post-fire 2026-02-21)
with `GEOCHALLENGE = True`, `DN_OFFSET = 0`, no cloud mask and a threshold of 0.5, on the GPU
(`CUDAExecutionProvider`):

| Model | Burned pixels (30 m) | Area | ENVI tool, burned pixels | Difference |
|---|---|---|---|---|
| AgniLine CNN | 23,505 | 2,115 ha | 23,386 (GPU) | +119 pixels (+0.5 %) |
| AgniLine ViT | 26,369 | 2,373 ha | 26,183 | +186 pixels (+0.7 %) |

The numbers differ from the ENVI tool because the notebook runs one tile grid and a plain 0.5
threshold. The ENVI tool blends a second, shifted tile grid and cleans up the perimeter. A run on
the CPU can differ from a run on the GPU by a few pixels (the ENVI tool gave 23,387 pixels for the
CNN on the CPU).

</details>

## Reproduce the results

Every parameter is in [`configs/`](configs/). This list shows what is fixed, and what can still
differ:

- **Files.** Each release file has a SHA-256 value ([Install](#install)). `install.bat` checks the
  SHA-256 of the 8 files that it copies.
- **Packages and parameters.** `uv.lock` fixes every Python package version (the file that we used
  for training is the same as the file in this repository). The seeds and all other parameters are in
  `configs/` (data seed 20261109; fold f trains with seed f).
- **Staging.** The verify step stages the two smallest fires again and compares every raster array
  (passed on 2026-11-10, 2026-11-14 and 2026-11-17).
- **Training.** A second training of AgniLine CNN on the same type of GPU (NVIDIA B200), with a later
  code version and a longer epoch limit, gave the same validation score at every shared epoch, the
  same chosen checkpoints and the same scores on the held-out fires of each fold. We trained
  AgniLine ViT only once. Training uses bf16 mixed precision, and Lightning is not set to be
  deterministic, so a new training on other hardware can differ a little. The released model files
  are the reference.
- **ENVI tool.** A run from the dialog and a run from the task engine gave 0 different pixels
  (3 pairs). CPU and GPU can differ by a few pixels: on the example, AgniLine ViT gave 26,183
  burned pixels on both, and AgniLine CNN gave 23,387 on the CPU and 23,386 on the GPU.
- **ONNX files.** The ONNX file of AgniLine ViT matched the PyTorch scores to within 0.00014 IoU and 1.7 m
  ASSD on 10 test fires (20 image pairs). At export, the largest difference between ONNX Runtime and
  PyTorch on random inputs was 1.1e-5 (AgniLine ViT) and 7.6e-6 (AgniLine CNN), below the limit
  of 1e-4.
- **Source data.** `configs/data_v1.yaml` downloads the MTBS perimeters from a live USFS address,
  with no fixed hash. A new MTBS download can differ from ours. The release has
  `data_register_v1.csv`: the SHA-256 of each source download of 2026-11-10. Compare it with the
  SHA-256 of your download.

<details>
<summary><b>Pipeline details: configs, steps, training cost and scoring of the release files</b></summary>

**Which configs made v1.0.0.**

| Config | What it fixes |
|---|---|
| `data_v1.yaml` | Sources, fire list, splits, grids, fire dates, image choice, masks, labels |
| `controls_v1.yaml` | Control pairs |
| `negatives_v1.yaml`, `negatives_catalogue_v1.csv` | No-fire scenes and their catalog |
| `train_v1.yaml` | Training, the two released arms (`R2` is AgniLine CNN, `R11` is AgniLine ViT), the gates and the export limits |
| `inference_v1.yaml` | Tiles, tile blend and perimeter clean-up |
| `envi_v1.yaml` | The ENVI tool and its model files |
| `baselines_onnx_v1.yaml` | The Blue Marble baseline (and one baseline that we did not run) |

`train_v2.yaml`, `train_v2f.yaml`, `vit_experiments_v1.yaml`, `vit_extend.yaml`,
`vit_last_block.yaml`, `field_test_v1.yaml` and `fuel_v1.yaml` are later experiments or field-test
tools. They did not change v1.0.0: the two released arms train with the fuel head off.


| Step | Main commands (`uv run python -m ...`) | Guide |
|---|---|---|
| 1. Download and register the source files: MTBS perimeters, ecoregions, GACC (Geographic Area Coordination Center) boundaries, VIIRS fire detections | `burnmap.data.download`, `burnmap.data.register` | [Source files](docs/PIPELINE.md#1-source-files) |
| 2. Make the fire list, the grids, the fire dates, the splits (2022 held out) and the 5 folds | `burnmap.data.pool`, `grids`, `event_dates`, `folds` | [Fire list, splits and folds](docs/PIPELINE.md#2-fire-list-splits-and-folds) |
| 3. Stage the fire image stacks, the control pairs and the no-fire scenes | `burnmap.data.stage`, `stage_ctrl`, `negatives`, `stage_neg` | [Fire image stacks](docs/PIPELINE.md#3-fire-image-stacks), [control pairs](docs/PIPELINE.md#4-control-pairs), [no-fire scenes](docs/PIPELINE.md#5-no-fire-scenes) |
| 4. Compute the normalization statistics and build the training cache | `burnmap.data.normstats`, `burnmap.train.cache` | [Normalization statistics](docs/PIPELINE.md#7-normalization-statistics), [training](docs/PIPELINE.md#training-scoring-and-export) |
| 5. Train the 5 fold models of each model and join the out-of-fold scores | `burnmap.train.loop`, `burnmap.train.oof` | [Training, scoring and export](docs/PIPELINE.md#training-scoring-and-export) |
| 6. Score the test fires, the baselines and the no-fire scenes | `burnmap.train.holdout` | [Training, scoring and export](docs/PIPELINE.md#training-scoring-and-export) |
| 7. Export a model to ONNX and build its ENVI model file | `burnmap.train.export`, `burnmap.envi.run` | [Training, scoring and export](docs/PIPELINE.md#training-scoring-and-export), [Model files](docs/ENVI_TOOL.md#model-files) |

The data root needs about 250 GB of free disk space, and the training cache of step 4 needs about
153 GiB more. Staging the full data set takes about 1 to 2 days: use a computer cluster for steps 1
to 4 ([docs/PIPELINE.md](docs/PIPELINE.md#on-a-computer-cluster)). Steps 5 and 6 need an NVIDIA GPU:
AgniLine ViT needs about 30 GB of GPU memory at the training batch size. We ran steps 2 to 6 and the
ONNX export of AgniLine ViT on HiPerGator (University of Florida). We ran the ONNX export of
AgniLine CNN and built both ENVI model files on a Windows workstation with ENVI 6.3. The comparison
of the model designs with the gates of [Validation](#validation) uses `burnmap.train.baselines` and
`burnmap.train.gates` (see `--help` of each).

**Cost of our training.**

Each fold job used one NVIDIA B200 GPU (7 CPUs, 58 GB of memory). The table gives the 5 fold jobs of
each model. The epoch of the best checkpoint is counted from 1.

| | AgniLine CNN | AgniLine ViT |
|---|---|---|
| Wall time of one fold job | 1.5 to 2.5 h | 3.6 to 6.7 h |
| GPU-hours of the 5 folds | 10.9 | 24.2 |
| Epoch of the best checkpoint | 25 to 60 | 27 to 42 |


**Score an ONNX file of the release on staged test fires.**

You can do this on any computer. First download `AgniLine_ViT_v1.0.0.onnx` from the release into
`models/`, in the same way as the `.envi.onnx` files in [Install](#install). `$DATA` is the data root
(see [docs/PIPELINE.md](docs/PIPELINE.md#before-you-start)). It must hold the staged test fires
(steps 1 to 3). The code reads the normalization statistics (the lists `mean` and `sd`, 6 values
each) from `$DATA/stats/norm_stats_v1.json`, which step 4 makes. Without step 4, download
`norm_stats_v1.json` from the release and give it with `--norm-stats`. It is the file of our training:
its SHA-256 is the value in both export records. Then run:

```bash
uv run python -m burnmap.train.onnx_eval --root "$DATA" --split test --models agniline_vit \
    --file agniline_vit=models/AgniLine_ViT_v1.0.0.onnx --norm-stats norm_stats_v1.json \
    --out scores.parquet --perimeters perimeters/
```

This writes one row of metrics for each fire, model and image pair (the first post-fire image and,
where it is staged, the later one). It also writes one perimeter GeoPackage for each fire, from the
first image pair. The code uses the file only when its SHA-256 equals the value in
`configs/baselines_onnx_v1.yaml`. This command uses one tile grid. The scores in
[Results](#results) use the two shifted tile grids of the ENVI tool, so they can differ from the
scores of this command. For the two tile grids, use `burnmap.train.holdout score` with the same
`--models` and `--file` options ([docs/PIPELINE.md](docs/PIPELINE.md#training-scoring-and-export)).

</details>

<details>
<summary><b>Key parameters</b> (all from <code>configs/</code>)</summary>

| Step | Parameter | Value | Unit | Reason |
|---|---|---|---|---|
| Grid | pixel size | 30 | m | MTBS labels are 30 m products; HLS is 30 m |
| Grid | area around a training perimeter | 8,000 | m | Context around each training fire |
| Grid | CRS | WGS 84 / UTM north, one zone per fire | EPSG:326zz | Distances and areas in meters |
| Fire dates | VIIRS 375 m detection buffer | 750 | m | Detections inside the perimeter + buffer give the fire start and end |
| Images | pre-fire window | 60 to 1 days before the fire start, latest first | days | The last clear image before the fire (the "first pre-fire image" of the challenge) |
| Images | post-fire window | 1 to 45 days after the fire end, earliest first | days | First clear image after the fire |
| Images | valid pixels near the fire (perimeter + 2,000 m) | ≥ 0.90; 0.70 to 0.90 with a flag | fraction | No gap fill; realistic cloud holes |
| Masks | SCL classes that are not valid; dilation | 0, 1, 8, 9, 10, 11; 1 pixel | class; px | Shadow, water and unclassified are flags only |
| Reflectance | scale and offset | 10⁻⁴ · (DN − 1000) for baseline ≥ 04.00, else 10⁻⁴ · DN | unitless | Sentinel-2 L2A baseline 04.00 adds 1000 DN |
| Reflectance | storage | int16 = round(10⁴ · ρ), no data −32768 | — | No clamp |
| Resampling | reflectance; HLS tiles of another UTM zone; QA | area average; bilinear; nearest | — | Classes are never averaged |
| Labels | band along the perimeter that is not scored | 30 | m | Pixel-center rule |
| Labels | other MTBS burns in the time window | ignored, buffered by 30 m | m | A fresh burn is never labeled unburned |
| Training | crop | 256 × 256 | px | 7.68 km |
| Training | pairs | real 0.80, control 0.10, null 0.05, swap 0.05 | fraction | Change that is not a burn |
| Training | no-fire crops | 0.15 of each epoch | fraction | Land that changes without fire |
| Training | optimizer | AdamW, lr 3 × 10⁻⁴, weight decay 10⁻², batch 32, bf16, ≤ 60 epochs | — | |
| Training | early stop | 12 epochs with no gain in mean IoU per fire on the held-out fold | epochs | Same metric as the gates |
| Inference | tile, margin, stride | 512, 64, 384; reflect padding | px | Every kept pixel has 1.92 km of context |
| Inference | tile blend | two passes, the second shifted by 192 px | px | No seams at tile edges |
| Perimeter | threshold | p ≥ 0.5 | probability | Fixed; never tuned on a held-out fold |
| Perimeter | majority filter | 3 × 3, burned if ≥ 5 of 9 | px | Removes single-pixel noise |
| Perimeter | minimum patch and hole | 45 (4-connected) | px (4.05 ha) | Removes small false patches |
| Perimeter | Douglas–Peucker tolerance | 15 | m | Half a pixel |
| Evaluation | bootstrap | 10,000 draws over spatial groups, 95 % percentile interval | — | Uncertainty that respects space |

Output formats: rasters are Cloud Optimized GeoTIFF with an explicit `nodata` and `dtype`; tables
are GeoParquet; vectors are GeoPackage. One UTM zone per fire for rasters; EPSG:5070 only for vector
work across fires. Nothing is measured in EPSG:4326.

</details>

## Validation

![How we chose the two models](docs/figures/storymap/d4_model_choice.png)

**Figure 2. How we chose the two models.** The 2,365 development fires are cut into 5 folds of 447
to 525 fires (2,300 of them have an image pair and trained the models). Fires in different folds are
at least 20 km apart, so no image pixel is in two folds. Each model design trains 5 times, and the
model that did not train on a fire scores that fire. Fixed rules, called gates (`gates` in
`configs/train_v1.yaml`), compare the designs with each other and with the baselines. The best CNN
and the best transformer then go to the test on the 421 fires of 2022 ([Results](#results)).

- **Reference:** MTBS perimeters (USFS). IoU uses the 30 m grid and leaves out some pixels (see
  [Metric definitions](#results)). ASSD and HD95 use the outer lines of the polygons, sampled every
  10 m, and no band is left out.

<details>
<summary><b>Baselines in detail</b></summary>

- **Baselines:** we scored five methods; four are in the Results table. Every baseline uses the same
  perimeter clean-up as our models. The parentheses give the name of each baseline in the configs.
  - Three burn indices, on the scale of 1000 × dNBR minus the median dNBR of the image pair: dNBR
    with the fixed threshold 42 (`dnbr42`), RBR = dNBR / (pre-fire NBR + 1.001) with the fixed
    threshold 35 (`rbr35`), and dNBR with an Otsu threshold for each image pair (`dnbr_otsu`). The
    thresholds 42 and 35 are the limits between unchanged and low burn severity in Parks et al.
    (2014), Table 3, all plots.
  - A per-pixel network on the same 12 bands (`b5`). We scored it only out of fold, on the 2,300
    development fires with an image pair (mean IoU 0.697, mean ASSD 1,625 m), not on the test
    fires. It is in the out-of-fold comparison only.
  - [Blue Marble Burn small](https://huggingface.co/Civimatica/blue-marble-burn) (`bmb_small`), a
    ready-made ONNX model trained on US fires of 2018 to 2021. It expects 13 Sentinel-2 bands. We
    gave it our 6 bands and set the other 7 inputs to 0 after its normalization (`onnx_eval.py`).
  - A model of Prithvi-EO-2.0-300M for burn scars is in `configs/baselines_onnx_v1.yaml`, but we
    did not run it.

</details>

- **Uncertainty:** paired bootstrap over spatial groups of fires, 10,000 draws, 95 % percentile
  interval. A comparison uses only the fires that both methods scored.
- **No leakage:** training and gate code never read the 2022 fires or the held-out no-fire scenes.
  The normalization statistics use the training fires only.
- **Training folds (out-of-fold):** AgniLine ViT mean IoU 0.897 and ASSD 556 m; AgniLine CNN 0.872 and 768 m;
  Blue Marble 0.780 and 1,130 m (2,300 development fires with an image pair). These scores chose
  the designs, so they are optimistic. The scores on the test fires in [Results](#results) are the
  reported accuracy.

### The baseline to beat

![Where a simple index fails](docs/figures/storymap/s6_index_examples.png)

**Figure 3. Where a simple index fails.** The picture shows what dNBR with Otsu threshold marks as
burned (purple) on four development fires, with the MTBS perimeter (white) and the IoU. The
post-fire image is in true color, 30 m pixels. The index agrees with MTBS on a clear, severe burn
(Wiltse). It misses more than half of the Hendrix burn. It finds the Butte burn, but it also marks
farm fields around it. On County Line its threshold falls below zero, so it marks about three
quarters of the image. AgniLine ViT has an IoU of 0.99, 0.98, 0.97 and 0.91 on these fires, each time
with a fold model that did not train on the fire. The scores on all test fires are in
[Results](#results).

## Data

![The training data at a glance](docs/figures/dataset.png)

**Figure 4. The training data.** (a) Each mark is one US wildfire from MTBS (2018 to 2026, at least
100 acres): blue circles are the 2,365 development fires, and orange triangles are the 421 test
fires of 2022. (b) Fires by year of ignition: the colored bar counts the fires with a ready image
stack, and the open bar counts all fires. (c) Candidate places for no-fire scenes (1,668 in 28 scene
groups); 1,295 scenes are staged (1,046 for training, 249 held out). Maps: (a) EPSG:5070, (c)
EPSG:8857.

<details>
<summary><b>Figures 6 and 7: the training examples</b></summary>

![The kinds of training examples](docs/figures/storymap/d8_training_examples.png)

**Figure 5. The kinds of training examples and their shares.** The first two rows show Pine Gulch,
which is not a training fire. Fire pair: the images before and after a fire, and the label from the
MTBS perimeter (white line). Control pair: the same place one year earlier, with no fire; every pixel
is unburned. No-fire scene of the group "mountain shadow": the shadows grow in winter, but nothing
burned. Colors: SWIR 2.2 µm, NIR, red (Sentinel-2 B12, B8A, B04); gray: clouds; black: cloud shadow.
Each image stays on its own UTM grid (30 m).

![The mix of the training examples](docs/figures/storymap/d3_training_mix.png)

**Figure 6. The mix of the training examples.** Left: the share of each kind of example. Null pair:
two images from before a fire. Swapped pair: a fire pair in reverse order. Right: the 1,046 no-fire
scenes of the training, by type of land or change.

</details>

Staged data: 2,700 fire image stacks, about 2,535 control pairs and 1,295 no-fire scenes. 88 fires
failed a fixed rule (for example no clear image). Layout of the stacks:
[docs/PIPELINE.md](docs/PIPELINE.md).

Check fires, not used in training: Pine Gulch 2020 (Colorado, MTBS `CO3933610852620200731`,
EPSG:32612) and First Point 2026 (Florida, EPSG:32617; the supplied 20 m GeoTIFFs, no reference
perimeter).

<details>
<summary><b>Data sources and licenses</b></summary>

| Dataset | Access | Version or date | Native CRS · resolution | License |
|---|---|---|---|---|
| Sentinel-2 L2A | Planetary Computer STAC, `sentinel-2-l2a` | images of 2017 to 2026 | UTM · 10 / 20 m | Copernicus Sentinel data, free and open |
| HLS v2.0 (fallback) | Planetary Computer STAC, `hls2-l30`, `hls2-s30` | images of 2020 to 2026 | UTM · 30 m | NASA open data |
| MTBS burn perimeters (reference and labels) | USFS EDW, `S_USA.MTBS_BURN_AREA_BOUNDARY` | downloaded 2026-11-10 | NAD83 geographic | Public domain (US Government) |
| VIIRS 375 m active fire (fire dates) | NASA FIRMS | 2017 to 2025 | WGS 84 points | NASA open data |
| EPA Level III ecoregions (report groups) | EPA | `us_eco_l3.zip` | Albers | Public domain (US Government) |
| GACC boundaries (report attribute) | NIFC ArcGIS service | downloaded 2026-11-10 | WGS 84 | NIFC open data |
| LANDFIRE FBFM40 (training experiment only) | landfire.gov | LF 2016 to 2025 | CONUS Albers · 30 m | Public domain (US Government) |
| MODIS MCD64A1 v6.1 (check of no-fire scenes) | Planetary Computer STAC, `modis-64A1-061` | — | Sinusoidal · 500 m | NASA open data |
| ESA WorldCover (no-fire scene catalog) | ESA | 2021 v200 | WGS 84 · 10 m | CC BY 4.0 |
| First Point 2026 images and area of interest | supplied by the challenge; not in this repository | pre 2026-02-06, post 2026-02-21 | EPSG:32617 · 20 m | Copernicus Sentinel-2 data, free and open |
| Prithvi-EO-2.0-300M (AgniLine ViT encoder) | Hugging Face `ibm-nasa-geospatial/Prithvi-EO-2.0-300M`, fixed revision and SHA-256 | 2.0 | — | Apache-2.0 |
| Blue Marble Burn small (baseline) | [Hugging Face `Civimatica/blue-marble-burn`](https://huggingface.co/Civimatica/blue-marble-burn), ONNX file, SHA-256 in `configs/baselines_onnx_v1.yaml` | — | — | Apache-2.0 |

</details>

## Limitations

- **Clouds, smoke and shadow.** The Sentinel-2 SCL layer has no smoke class, and thin cloud can stay
  in an image. Cloud pixels get no prediction. The clean-up fills gaps under 45 pixels (4.05 ha) inside
  a burn; larger gaps stay empty. Terrain and cloud shadow can look like a burn; control pairs and
  mountain-shadow scenes train against this.
- **Narrow burns where the vegetation is green again.** AgniLine ViT sees the image in 480 m patches. We
  scored the development fires with the later post-fire image, each with a fold model that did not
  train on the fire. AgniLine ViT missed 30 of these fires completely. Half of them (15 of 30) were
  narrow burns (less than about 720 m wide) in scenes with a low dNBR, where the vegetation was green
  again. Of the 179 development fires of this kind, AgniLine ViT missed 15 and AgniLine CNN missed 6.
  If you expect such a burn, also run AgniLine CNN.
- **Labels.** MTBS maps fires of 500 acres or more in the East and 1,000 acres or more in the West.
  A burn that MTBS does not map is labeled unburned. Some "false" area of a baseline can thus be a
  real burn. MTBS also does not draw unburned land inside a fire, so a correct hole in a map lowers the
  IoU.
- **Minimum size.** The grid is 30 m. Patches and holes under 45 pixels (4.05 ha) are removed.
- **Eastern forests.** In the Eastern Temperate Forests (71 test fires), the mean IoU is 0.741
  for AgniLine ViT and 0.707 for AgniLine CNN. On all 398 test fires it is 0.870 and 0.845. Expect
  weaker maps there ([Results](#results)). We did not study the reason.
- **Test image pairs.** We chose the image pairs of the test fires with the MTBS perimeter: the
  images must be clear inside the perimeter plus 2 km. An analyst with no perimeter chooses the
  images by eye. The images of a new fire can thus be less clear than the test images.
- **Time after the fire.** The models are best with the first clear image after the fire. With a
  later image, the mean IoU of both models is about 0.04 lower ([Results](#results)).
- **Burn probability.** The burn probability is a model score from 0 to 1: the sigmoid of the mean
  logit of the 5 fold networks (the tool also averages the logits of its two shifted tile grids).
  We did not check its calibration. Do not read it as the chance of a burn.
- **Sensors and years.** Development fires are from 2018 to 2026. Sentinel-2C images start in 2025, and
  processing baseline 04.00 starts in 2022.
- **Geography.** All development fires are in the conterminous US. Outside the US, the models saw only
  no-fire scenes.
- **First Point.** About half of the valid area is open water. The area of interest is a provisional
  circle with a radius of 7 km. There is no reference perimeter. The supplied GeoTIFFs have no QA
  band, so a brightness rule replaces SCL.

## Repository layout

<details>
<summary><b>Folder tree</b></summary>

```
.
├── configs/        every parameter (data, training, inference, ENVI tool, baselines)
├── docs/           ENVI_TOOL.md (the ENVI tool), PIPELINE.md (data, training, scoring),
│                   MODELS.md (the two networks), RESULT_FILES.md (the score files),
│                   figures/, tables/
├── envi/           the ENVI preprocessor and postprocessor scripts of the model
├── envi_task/      the ENVI tool: task, dialog, IDL routine, Python helper
├── examples/       first_point/: the two supplied First Point images of the example
├── notebooks/      AgniLine_demo.py: run one model on one image pair (marimo)
├── src/burnmap/
│   ├── data/       fire list, splits, folds, grids, fire dates, labels, staging, no-fire scenes
│   ├── envi/       ENVI package build and check (run), tool install (deploy)
│   ├── imagery/    STAC search, scene choice, masks, radiometry, COG writer, supplied GeoTIFFs
│   └── train/      dataset, models, loss, training loop, evaluator, baselines, gates, export, scoring
├── LICENSE
├── LICENSES/       license text of the Prithvi-EO-2.0-300M weights (Apache-2.0)
├── pyproject.toml
└── uv.lock
```

</details>

The model files are too large for the repository. They are files of the release
[v1.0-submission](https://github.com/ThCasteel/AgniLine/releases/tag/v1.0-submission). To use them
with the code, download them into a folder `models/` of your copy (the commands are in
[Install](#install)). The zip install of the ENVI tool does not need this folder.

## Team, citation and license

**Team contributions.** AgniLine was developed by the University of Florida ASPRS Student Chapter
GeoChallenge team "GoGators", under the supervision of Dr. Benjamin Wilkinson, faculty advisor.

| Role group | Members |
|---|---|
| Project Leadership | Anusha Chaudhary, Mohammad Safaei |
| Data Preparation | Briar Pierce, Patrick Gawienczuk, Thomas Casteel, G. N. Tanjina Hasnat, Bewuket Teferra |
| ENVI Integration and Workflow Development | Thomas Casteel, William Bramley, Olivia Zhang |
| Model Validation and Reproducibility | Mohammad Safaei, Thomas Casteel, Briar Pierce |
| Documentation and Design | Chi Q. Mai, Thomas Casteel, Anusha Chaudhary, Matthew Hill, Yat Chi Kwan |

**Acknowledgements.** We gratefully acknowledge NV5 for sponsoring the 2026 American Society for
Photogrammetry and Remote Sensing (ASPRS) GeoChallenge and providing the software and technical
resources that made our participation possible. We thank the ASPRS for hosting this competition and
fostering innovation among students and professionals, as well as the ASPRS Florida Region for its
ongoing encouragement and engagement with our student chapter.

We also acknowledge UFIT Research Computing for providing us the computation resources and support that
have contributed to the results reported in this project. URL: <https://it.ufl.edu/rc>

We also thank the University of Florida Department of Geography, the Geomatics program, and the School
of Forest, Fisheries, and Geomatics Sciences for their support throughout the challenge. Above all, we are
deeply grateful to our faculty advisor
[Dr. Benjamin Wilkinson](https://ffgs.ifas.ufl.edu/faculty/--wilkinson-benjamin/) for his mentorship and
support.

![Logos of the team and its partners](docs/figures/storymap/t1_logos.png)

**Data and models.** Training and evaluation ran on HiPerGator (UFIT Research Computing, University
of Florida). Imagery from the Copernicus Sentinel-2 mission and NASA HLS, through the Microsoft
Planetary Computer. Burn perimeters from MTBS (USGS and USDA Forest Service). The AgniLine ViT encoder is
Prithvi-EO-2.0 (NASA and IBM).

```bibtex
@misc{agniline2026,
  title  = {AgniLine: burn perimeters from one pre-fire and one post-fire Sentinel-2 image},
  author = {{AgniLine team, University of Florida ASPRS Student Chapter}},
  year   = {2026},
  url    = {https://github.com/ThCasteel/AgniLine}
}
```

**License.** The code is under the [MIT License](LICENSE). Licenses of the data and of the pretrained
models: see [Data](#data). The AgniLine ViT model files contain the weights of Prithvi-EO-2.0-300M
(NASA and IBM), which are under the Apache-2.0 license. The text is in
[`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt). We added LoRA adapters and new layers, and we
exported the networks to ONNX.

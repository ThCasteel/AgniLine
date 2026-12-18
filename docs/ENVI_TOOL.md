# ENVI tool: AgniLine Burn Perimeter

AgniLine Burn Perimeter is a tool for ENVI 6.3. It maps the burned area of a wildfire from one image before the fire and one image after the fire. It runs an AgniLine model with the ENVI Deep Learning Runtime and writes four files:

- a classification raster: Unburned, Burned or no observation;
- a burn probability raster;
- the burn perimeter as a GeoPackage, in the WGS 84 / UTM north coordinate system of the grid (meters);
- the same burn perimeter as GeoJSON, in WGS 84 longitude and latitude.

The tool takes Sentinel-2 Level-2A, HLS v2.0 S30 and HLS v2.0 L30 images. It finds the bands, the DN offset and the QA layer (cloud mask) of each image itself. The outputs are on a 30 m grid. For the models and their results, see the [README](../README.md).

## Contents

1. [Requirements](#requirements)
2. [Install](#install): from the zip (no Python) or from the repository, check the install
3. [Run the tool](#run-the-tool): the dialog, the Advanced tab, progress and Cancel, the display, run times
4. [Inputs](#inputs): rasters (and [how to join the scenes of one date](#join-the-scenes-of-one-date)), products, bands, pixel values, DN offset, clouds, coordinate systems
5. [Steps of a run](#steps-of-a-run)
6. [Outputs](#outputs): output paths, rasters, metadata, perimeter
7. [Run the task from a script](#run-the-task-from-a-script)
8. [How the tool was checked](#how-the-tool-was-checked)
9. [If the run stops](#if-the-run-stops): the messages and what to do
10. [Known limits](#known-limits)
11. [Remove the tool](#remove-the-tool)

## Requirements

- ENVI 6.3 (with IDL 9.3) and the ENVI Deep Learning Runtime 4.0.1. The tool runs a Python helper in ENVI's embedded Python (with numpy) through the IDL-Python bridge.
- The Deep Learning Runtime is a separate NV5 install: ENVI 6.3 does not include it, and the AgniLine installer does not check for it. To see that it is installed, look for one of these:
  - the program "ENVI Deep Learning Runtime 4.0.1" in the list of installed programs of Windows;
  - in ENVI, the Toolbox item Deep Learning > Pixel Segmentation > Deep Learning Pixel Classification;
  - the folder `uninsENVIDL401` in the ENVI install folder (for example `C:\Program Files\NV5\ENVI63`).

  The NV5 installer writes into `Program Files`, so it can need an administrator. What the tool does when the Deep Learning Runtime is missing was not tested.
- An NVIDIA GPU is optional. Without a GPU, set Processing Runtime to CPU **before** you click OK. CUDA on a computer without an NVIDIA GPU was not tested, and the tool does not check for a GPU driver before the run (see [If the run stops](#if-the-run-stops)).
- NV5 lists these for the Deep Learning Runtime 4.0.1 (release notes of the Deep Learning Runtime 4.0.1): an NVIDIA driver 537.13 or later on Windows (the notes call the driver optional but recommended) and 8 GB of GPU memory (recommended). The test computer has an NVIDIA RTX 5070 Ti with 16 GB, which is outside the compute capability range that NV5 lists (3.5 to 8.6). The Deep Learning Runtime 4.0.1 still ran AgniLine on it with CUDA.
- Memory (RAM): AgniLine ViT on the CPU used about 13.5 GB (peak private bytes). With 16 GB of RAM or less, use AgniLine CNN, which used about 4 GB on the example. AgniLine ViT on the GPU used about 5.4 GB of GPU memory. For the values and the full-tile numbers, see [Run time](#run-time).
- For the install from the zip: nothing more. For the install from the repository: [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 and the packages of `uv.lock`.
- Disk space: the two model files need 1.9 GB together, and the install copies them into the ENVI user folder.
- The tool was tested on Windows.

## Install

There are two ways. The zip needs no Python and is the easy way on Windows. The install from the
repository is for developers.

### Install from the zip (no Python)

Download `AgniLine_ENVI_Tool_v1.0.0.zip` (1.9 GB) from the release [v1.0-submission](https://github.com/ThCasteel/AgniLine/releases/tag/v1.0-submission) and unzip
it. Extract the whole zip, and run `install.bat` from the extracted folder, not from inside the zip: the script reads the folder `files\` next to itself. Close ENVI, double-click `install.bat`, then start ENVI. The tool is in the Toolbox: GeoChallenge >
AgniLine Burn Perimeter.

- Close ENVI first. The script does not stop for a running ENVI that it cannot see: it looks only for processes named `envi`, `idl`, `idlde` and `taskengine`. ENVI 6.3 runs as `idlrt.exe` or `envi_idl.exe`, so the script may not see a running ENVI.
- The script copies the files to `%USERPROFILE%\.idl\envi\custom_code6_3\burnmap` and
  `%USERPROFILE%\.idl\envi\extensions6_3`, and checks the SHA-256 of the 8 files that it copies against
  `burnmap_deploy_manifest.json`. It makes these folders when they do not exist. When a check fails, it prints the file and "Run install.bat again."
- It replaces an earlier install of the tool: it deletes the `burnmap` folder first.
- The SAVE files in the zip are built with IDL 9.3, so the zip is for ENVI 6.3.
- You do not need administrator rights for the zip. The ENVI Deep Learning Runtime 4.0.1 is a separate install (see [Requirements](#requirements)).

To remove the tool, close ENVI and double-click `uninstall.bat`.

**Manual install.** `install.bat` only copies files. You can do the same by hand:

1. Extract the whole zip and close ENVI.
2. Delete the folder `%USERPROFILE%\.idl\envi\custom_code6_3\burnmap` when it exists.
3. Copy the folder `files\custom_code\burnmap` to `%USERPROFILE%\.idl\envi\custom_code6_3\`, so that its 8 files are in `...\custom_code6_3\burnmap\`.
4. Copy `files\extensions\burnmap_perimeter_ui.sav` to `%USERPROFILE%\.idl\envi\extensions6_3\`.
5. Start ENVI.

To remove the tool by hand, delete the `burnmap` folder and `burnmap_perimeter_ui.sav`. This manual install is derived from the script and was not run by hand.

### Install from the repository

**1. Get the repository and its Python environment.**

```bash
git clone https://github.com/ThCasteel/AgniLine.git
cd AgniLine
git switch --detach v1.0-submission
uv sync --locked
```

**2. Download the two model files** of the release [v1.0-submission](https://github.com/ThCasteel/AgniLine/releases/tag/v1.0-submission) into the folder `models/`. This folder is not part of the repository: make it in the repository folder `AgniLine`, or let curl make it (`--create-dirs`). Run the commands of steps 2 and 3 in the repository folder: they use the path `models/`.

| Model | File | Size |
|---|---|---|
| AgniLine ViT v1.0.0 (more accurate; the default) | [AgniLine_ViT_v1.0.0.envi.onnx](https://github.com/ThCasteel/AgniLine/releases/download/v1.0-submission/AgniLine_ViT_v1.0.0.envi.onnx) | 1.4 GB |
| AgniLine CNN v1.0.0 (faster) | [AgniLine_CNN_v1.0.0.envi.onnx](https://github.com/ThCasteel/AgniLine/releases/download/v1.0-submission/AgniLine_CNN_v1.0.0.envi.onnx) | 489 MB |

For example with curl:

```bash
curl -L --create-dirs -o models/AgniLine_ViT_v1.0.0.envi.onnx https://github.com/ThCasteel/AgniLine/releases/download/v1.0-submission/AgniLine_ViT_v1.0.0.envi.onnx
curl -L --create-dirs -o models/AgniLine_CNN_v1.0.0.envi.onnx https://github.com/ThCasteel/AgniLine/releases/download/v1.0-submission/AgniLine_CNN_v1.0.0.envi.onnx
```

On Windows, run these commands in Git Bash (it comes with Git). In Windows PowerShell, write `curl.exe` in place of `curl`.

**3. Install the tool with each model.** Start ENVI one time before this step: deploy needs the user folders that ENVI makes.

```bash
uv run python -m burnmap.envi.deploy --model models/AgniLine_ViT_v1.0.0.envi.onnx
uv run python -m burnmap.envi.deploy --model models/AgniLine_CNN_v1.0.0.envi.onnx
```

**4. Close ENVI and start it again.** The tool is in the Toolbox: GeoChallenge > AgniLine Burn Perimeter. If ENVI runs inside an IDL session (IDL Workbench, VS Code), start a new IDL session too: an old session can keep the routines of an earlier install.

- You do not need administrator rights.
- Install both models. The Model list of the dialog always shows both. A model whose file is not installed stops the run with a message that names the file.
- Deploy prints the values that it writes, and one line for each model: installed from a file, kept (installed before), or NOT INSTALLED.

### What deploy installs

Deploy writes the tool into the ENVI folders in your home folder: `.idl/envi/` (on Windows `%USERPROFILE%\.idl\envi\`). It uses the folders `custom_code<a>_<b>` and `extensions<a>_<b>` of the highest ENVI version that has both, for example `custom_code6_3` and `extensions6_3`. ENVI reads only these installed files.

| File | Folder | What it is |
|---|---|---|
| `burnmap_perimeter.task` | `custom_code<a>_<b>/burnmap/` | The ENVI task `AgniLinePerimeter`: its parameters, lists and defaults, filled in from `configs/` |
| `burnmap_perimeter.style` | `custom_code<a>_<b>/burnmap/` | The layout of the dialog |
| `burnmap_perimeter.sav` | `custom_code<a>_<b>/burnmap/` | The task routine: an IDL SAVE file, built from `envi_task/burnmap_perimeter.pro` |
| `burnmap_envi.py` | `custom_code<a>_<b>/burnmap/` | The Python helper (standard library and numpy only) |
| `burnmap_envi.json` | `custom_code<a>_<b>/burnmap/` | The values of the helper, from `configs/` (ENVI's Python has no YAML reader) |
| `AgniLine_ViT_v1.0.0.envi.onnx`, `AgniLine_CNN_v1.0.0.envi.onnx` | `custom_code<a>_<b>/burnmap/` | Copies of the model files |
| `burnmap_deploy_manifest.json` | `custom_code<a>_<b>/burnmap/` | The list of the installed files and their SHA-256 |
| `burnmap_perimeter_ui.sav` | `extensions<a>_<b>/` | The Toolbox item and the dialog, built from `envi_task/burnmap_perimeter_ui.pro` |

- Deploy builds the SAVE files with ENVI's `idl.exe` in a temporary folder. A SAVE file holds compiled routines, so it can also run with an ENVI runtime license (not tested). A runtime license cannot compile `.pro` files.
- Deploy writes each file to a temporary name, reads it back, checks its SHA-256 and then renames it.
- The install folder and the tool files have the name `burnmap`, the name of the Python package.

### Deploy options

| Option | Use |
|---|---|
| `--model <file>` | Install this model file. Its file name must be a file of `tool.models` in `configs/envi_v1.yaml`. The folder can be any folder. |
| `--dry-run` | Build the SAVE files and print the deploy plan. Write nothing. |
| `--uninstall` | Remove the tool (see [Remove the tool](#remove-the-tool)). |
| `--custom-code <folder>`, `--extensions <folder>` | Use these ENVI folders, for example when deploy does not find the ENVI user folders. |
| `--idl <file>` | The IDL executable for the SAVE build. Without this option, deploy uses the environment variable `BURNMAP_IDL`, else the newest NV5 install (for example `C:\Program Files\NV5\ENVI63\IDL93\bin\bin.x86_64\idl.exe`). |
| `--source` | Install the IDL source files (`.pro`) in place of the SAVE files. For development only: ENVI then compiles them, and this needs an ENVI and IDL development license. |
| `--source-dir`, `--config`, `--data-config`, `--train-config`, `--inference-config` | Other source and config files. The defaults are `envi_task/`, `configs/envi_v1.yaml`, `configs/data_v1.yaml`, `configs/train_v1.yaml` and `configs/inference_v1.yaml`. |

### Update the tool

- Run deploy again after each change of `envi_task/` or `configs/`. Do not edit the installed files.
- A deploy without `--model` keeps each model that an earlier deploy installed, when the installed file did not change. After the install, you can delete the downloaded model files.
- Deploy does not replace a file that it did not write, or an installed file that was changed. It stops before the first write and names the file. Move that file away first.
- Deploy removes the files of the last install that it does not write again.
- Deploy checks the configs and stops with a message when a value is not usable. The model list, the products, the lists of the Advanced tab, the class colors, the band names and the producer come from `configs/envi_v1.yaml`. The tile blend comes from `configs/inference_v1.yaml`.

### Model files

Each `.envi.onnx` file holds the ONNX model, its two ENVI scripts (the preprocessor and the postprocessor; their sources are in `envi/`) and the ENVI metadata of the model, for example a tile of 512 x 512 pixels and a tile overlap of 64 pixels. Deploy stops when a model has another tile or overlap.

You do not need to build these files: they are files of the release. To build one again, `burnmap.envi.run` gives an `.onnx` file of the release to ENVI's ConfigureOnnxModel task. The files `<stem>_preprocessor.py`, `<stem>_postprocessor.py` and `<stem>_export.json` of the release must be next to the `.onnx` file. The command then compares ENVI with ONNX Runtime on the image stacks of Pine Gulch and First Point, so it also needs ENVI and these stacks from the data pipeline (see [Fire image stacks](PIPELINE.md#3-fire-image-stacks)). See `uv run python -m burnmap.envi.run --help`.

### Check the install

Run the tool on the GeoChallenge images `FirstPoint_PreFire_02_20260206.tif` and `FirstPoint_PostFire_02_20260221.tif` (supplied by the challenge, not in this repository) with the default options. You get:

- AgniLine ViT: 3 polygons, 26,183 burned pixels (CUDA and CPU);
- AgniLine CNN: 3 polygons, 23,386 burned pixels on CUDA (23,387 on CPU).

## Run the tool

Open the rasters of both dates in ENVI. Then double-click Toolbox > GeoChallenge > AgniLine Burn Perimeter. ENVI opens one task dialog, as for its own Deep Learning tools. The dialog is not modal: you can use ENVI while it is open. The tooltip of the Toolbox item is "Maps the burned area and its perimeter from one pre-fire and one post-fire image."

### Main tab

| Field | What to give |
|---|---|
| Pre-fire Rasters | One raster or more of the pre-fire date, in any order (see [Rasters of each date](#rasters-of-each-date)). |
| Pre-fire Product | Sentinel-2 HLS, Sentinel-2 Level-2A (the default) or Landsat HLS (see [Products](#products)). |
| Pre-fire QA Raster | Optional. Leave it empty: the dialog finds the QA layer and puts it into this field (see below). A raster that you select here wins. |
| Post-fire Rasters, Post-fire Product, Post-fire QA Raster | The same for the post-fire date. |
| Model | AgniLine ViT v1.0.0 (more accurate), the default, or AgniLine CNN v1.0.0 (faster). |
| Output Classification Raster | The path of the classification (`.tif`). |
| Output Burn Probability Raster | The path of the burn probability (`.tif`). |
| Output Burn Perimeter (GeoPackage) | A path that ends in `.gpkg`. |
| Output Burn Perimeter (GeoJSON) | A path that ends in `.geojson`. |

- Without an NVIDIA GPU, set Processing Runtime to CPU (Advanced tab) before you click OK, and select AgniLine CNN: on the CPU it is about 10 times faster than AgniLine ViT (see [Run time](#run-time)). CUDA on a computer without an NVIDIA GPU was not tested.
- The four output paths are optional. Give a path for each file that you want to keep, and type its extension (see [Output paths](#output-paths)).
- The rows of the two output rasters have a "Display result" box. Both boxes are selected. The perimeter rows have no box: ENVI displays the perimeter after each run with burned pixels.

**The QA fields.** At first, the row under each QA field is blank. When you select the rasters or the product of a date, the dialog searches for the QA layer as the task does. It writes one of these texts under the QA field:

- `Found: <file and band> (found in the input)`, `(found in the product)` or `(found next to the input)`. The QA field then holds that raster.
- `Found: none. The task masks bright pixels as cloud.` The QA field stays empty.
- `Not found: <message>`. The search stopped, for example because a band is missing or the rasters look like another product. A run stops with the same message.
- `Given: <file>`. You selected the QA raster yourself. The dialog does not replace a raster that you selected.

When you clear the QA field, the row is blank again: the task then searches when it runs. A Sentinel-2 product raster or an SCL file that the search opens stays open in the Data Manager.

### Advanced tab

| Option | Values | What it does |
|---|---|---|
| Processing Runtime | CUDA (default), CPU | CUDA runs the model on an NVIDIA GPU. CPU is slower. |
| CUDA Device ID | 0 (default) | The GPU for CUDA. 0 is the first GPU. The task stops before the work starts when the computer has no GPU with this ID. Without a CUDA driver, the task cannot check the ID, and the output metadata says "not checked". |
| Pre-fire BOA Offset, Post-fire BOA Offset | Automatic (default), 0, -1000 | The DN offset of the date. Automatic: the tool finds it (see [DN offset](#dn-offset)). 0 or -1000 sets it. |
| Cloud Mask | Automatic (default), Bright-pixel rule, None (already masked) | Automatic: the QA layer of each date, else the bright-pixel rule. The two other values apply to both dates (see [QA layer and clouds](#qa-layer-and-clouds)). |
| Target UTM Zone (EPSG) | 0 (default) | 0 is automatic (see [Coordinate system](#coordinate-system)). Else type a WGS 84 / UTM north code from 32601 to 32660: the outputs are then on a grid in that zone. |
| Tile Blend | Two-pass blend (default), Single pass (faster; differs from the shipped result) | Two-pass blend runs the model two times and blends the results, so that no straight edges show at the tile seams. Single pass is about 2 times faster, but the result differs near the tile edges. |
| Save Model Input | off (default) | Keeps the model input of the first model pass (see below). |

- The probability threshold, the clean-up and the simplification of the perimeter are fixed. They are not options.
- The output metadata records each option that is not the default.
- Target UTM Zone is a number field. The dialog does not check the code. The task checks it before the work starts and stops for a value that is not 0 or 32601 to 32660. The field holds a 16-bit number: ENVI changes a typed number above 65535 without a message (for example, 98154 becomes 32618). The output metadata item `target crs` gives the zone of the run.
- Save Model Input writes `<stem>_input.tif` next to the classification, where `<stem>` is the classification file name without its extension: for example `classification_input.tif` next to `classification.tif`. It is a Cloud Optimized GeoTIFF with 14 int32 bands: `pre_blue` to `pre_swir22`, `post_blue` to `post_swir22` (DN), then `pre_qa` and `post_qa`. It is on the grid with the tile pad at the bottom and the right (see [Steps of a run](#steps-of-a-run)), and it has no data ignore value. The file must not exist before the run.

### Progress and Cancel

Click OK. ENVI shows a progress dialog with the step, the percent and a Cancel button. The steps are:

- Loading the model
- Checking the inputs
- Finding the products and the QA layers
- Making the model grid
- Averaging the pre-fire bands to the grid
- Averaging the post-fire bands to the grid
- Resampling the pre-fire QA raster and Resampling the post-fire QA raster (only for a date with a QA layer)
- Finding the DN offsets
- Writing the model input
- Classifying with the model
- Making the classification
- Writing the classification raster
- Writing the burn probability raster
- Writing the burn perimeter

With the two-pass blend, "Writing the model input" and "Classifying with the model" come two times, with "(1 of 2)" and "(2 of 2)". During the classification, ENVI shows its own steps "Inferring - Step: n/N".

- "Loading the model" stays at 0 % while ENVI reads the model file: about 8 to 10 s for AgniLine CNN and about 30 s for AgniLine ViT. ENVI is busy during the load.
- **Cancel** stops the run at the start of the next step. A Cancel during the classification stops it at once. A Cancel during the model load takes effect after the load, because ENVI sees a Cancel only at a progress message (not tested). The tool deletes the files of the run. ENVI shows no error, and it opens the dialog again with your values.
- **Errors.** An error stops the run, and ENVI shows the message. The message starts with the parameter or the step, then gives the cause, for example `PRE_RASTERS: No nir band for product ...`. The tool loads the model before it checks the output paths and the inputs, so most errors come after "Loading the model". For the messages and what to do, see [If the run stops](#if-the-run-stops). After an error, the output files that the run wrote stay, so that you can examine them. The tool deletes the `.hdr` and `.aux.xml` files that it wrote.

The menu next to OK has ENVI's own items Save Parameter Values, Restore Parameter Values and Run Task in the Background.

- **Save and Restore Parameter Values** keep the values of the dialog in a file and read them again. A QA raster of another tile or time than the rasters of its date stops the run. So a restored QA raster of another date also stops the run with a message (not tested in the dialog).
- **Run Task in the Background**: the dialog closes, and ENVI opens the Job Console. ENVI does not display the outputs: click "Display results" in the Job Console, or open the output files. ENVI keeps its job folder `%TEMP%\Dynamic_Task_<number>` (about 40 KB) after the job, also after ENVI closes. You can delete old job folders by hand when no ENVI process and no background job runs.

### After the run

ENVI adds the outputs to the Data Manager (and no other item of the run) and displays them. From the top, the layers are: the perimeter (the GeoJSON file, shown as `<name>.geojson [REPROJECTED]`), the probability and the classification. The probability covers the classification until you hide it.

- **Classification:** an ENVI classification with the band "Burn Class" and the classes Unburned (black) and Burned (yellow). The Layer Manager shows a legend. ENVI does not display class 0 (Unburned) by default, because its preference "Classification First Class Off" is Yes. To display Unburned, select its check box in the Layer Manager. The tool does not change your preferences.
- **Probability:** the band "Burned Probability", with the viridis color table (dark violet at 0, yellow at 1) and a linear stretch from 0 to 1.
- Pixels without an observation are transparent in both rasters.
- **Perimeter:** ENVI draws it as a red line of 1 pixel. The tool cannot set this color. To see the line better, zoom in, or change the color or the thickness of the layer in ENVI. Steps from the ENVI help (not tested in the dialog): in the Layer Manager, right-click the perimeter layer and select Properties (or double-click the layer); in the Vector Properties dialog, set Line Color and Line Thickness, then click OK. The StoryMap figures with an orange line were made another way: an IDL script that sets the properties COLOR and THICKNESS of the `ENVIVectorLayer`. A hand-written `.evs` symbology file next to the GeoJSON file had no effect. After a run with burned pixels, ENVI always displays the perimeter. Without burned pixels, ENVI shows no error and displays no perimeter.
- **View Metadata** (right-click the layer): Raster shows the data ignore value, Spectral the band name, Time the acquisition time, and Supplementary the items of the [output metadata](#output-metadata).
- **Color bar:** in the ENVI toolbar, click the Annotations drop-down list, then Color Bar. ENVI adds a viridis bar with the labels 0.00, 0.50 and 1.00 as the layer "New Annotation". The tool cannot add the bar, because ENVI has no API for it. When you close that layer, ENVI writes `New_Annotation.anz` into the output folder.
- ENVI writes a pyramid file `<name>.tif.enp` next to each raster that it displays. This is ENVI's file, not an output of the tool.

### Run time

Wall time of the whole ENVI tool (the release model files, the task engine without a dialog, the two-pass blend). One Windows desktop: NVIDIA RTX 5070 Ti with 16 GB, AMD Ryzen 9 7900X with 12 cores.

| Input | Model and runtime | Time |
|---|---|---|
| First Point GeoChallenge images (701 x 701 pixels of 20 m; grid of 468 x 468 pixels of 30 m) | AgniLine CNN, CUDA | 24 s |
| | AgniLine CNN, CPU | 32 s |
| | AgniLine ViT, CUDA | 55 s |
| | AgniLine ViT, CPU | 333 s |
| A full Sentinel-2 tile (grid of 3660 x 3660 pixels) | AgniLine CNN, CPU | 199 to 251 s |
| | AgniLine ViT, CUDA | 218 to 244 s |
| A full Sentinel-2 tile in EPSG:4326 (converted) | AgniLine CNN, CPU | about 11 min |

- Not timed on a full tile: AgniLine ViT on the CPU and AgniLine CNN on CUDA. AgniLine ViT on the CPU on a full tile takes much longer than the times above (not measured): use AgniLine CNN.
- A first run after the install can be slower (36.7 s for AgniLine CNN on CUDA in the first run after a zip install).
- A single pass takes about half the time of the two-pass blend on AgniLine CNN (tests of an earlier build, not repeated with the release build; not measured for AgniLine ViT).
- Memory. AgniLine ViT on the CPU: about 13.5 GB (peak private bytes) on the example. AgniLine ViT on CUDA: about 5.4 GB of GPU memory above the desktop use. These two values were measured with an earlier export of the same five networks, not with the release file. AgniLine CNN on the CPU: about 4 GB on the example. With AgniLine CNN on the CPU, a full Sentinel-2 tile used up to 4.9 GB (working set). Memory of AgniLine ViT on a full tile: not recorded.
- For each model pass, the tool also writes a temporary model input of up to 1.2 GB into ENVI's temporary folder, and deletes it after the pass.

## Inputs

### Rasters of each date

Give one raster or more for each date, in any order. For example:

- the GeoTIFFs of the GeoChallenge (10 bands, B2 to B12);
- a Sentinel-2 Level-2A product that you open by its `MTD_MSIL2A.xml`: select its 10 m raster and its 20 m raster;
- the band files of a Sentinel-2 Level-2A product: the files of a SAFE folder, or Cloud Optimized GeoTIFFs, for example from Microsoft Planetary Computer;
- a band stack, for example the output of Radiometric Calibration;
- the single-band files of HLS v2.0 S30 or L30.

Rules:

- The tool takes all bands of a date from one scene. This scene is the tile and the time of the first raster whose file name, or the name of its `.SAFE` folder, has a tile or a time. A byte raster, for example a QA raster, does not count. A raster without a tile and a time in its name, for example a GeoChallenge GeoTIFF, fits every scene.
- The tool makes no mosaic. It does not use a raster of another tile or time, and it writes a warning. If the fire is on two or more tiles, join the tiles of each date into one raster first (see [Join the scenes of one date](#join-the-scenes-of-one-date)).
- When the scene of the first raster does not have all six bands, the run stops and names the rasters of the other scene.
- The outputs cover only the area that all band rasters of both dates cover. When the two dates have no common area, the run stops. When the two dates use rasters of different tiles, the tool writes a warning.
- The tool writes its warnings to the ENVI log and to the output metadata item `warnings`.

### Join the scenes of one date

When the fire is on more than one tile, join the tiles of each date into one raster before you run the tool. The tool does not do this. This is what the team did for the joined images of the StoryMap (First Point and Pine Gulch). The team used Python (rasterio), not ENVI.

1. Use only tiles of one satellite pass: one date, one UTM zone and one processing baseline.
2. Make one 20 m GeoTIFF for each tile, with 7 named bands in this order: `B02`, `B03`, `B04`, `B8A`, `B11`, `B12`, `SCL`. `B02`, `B03` and `B04` are the mean of 2 x 2 pixels of the 10 m band (DN 0 left out). `B8A`, `B11`, `B12` and `SCL` are copied from the 20 m files. The values are the DN of the product (uint16), and DN 0 is no data. The band names are the band descriptions of the GeoTIFF.
3. Join the tile files of the date with `rasterio.merge`, with the method `"first"` and no data 0. The pixels are copied with no resampling, because the tiles share the UTM zone and the 20 m grid. Where tiles overlap, the first tile that has data wins.
4. Add the GeoTIFF item `BOA_OFFSET` (-1000 when the product name has the processing baseline N0400 or higher, else 0), and put the date in the file name (for example `FirstPoint_PreFire_20260206_mosaic.tif`).
5. Select the joined files in the tool. It finds the band named `SCL` and reads `BOA_OFFSET`, so leave Advanced > BOA Offset at Automatic. In the runs of the team, no Advanced option was set.

A short example for per-tile stacks that you made (the script of the team is not in this repository, so this example is not the same code, and it was not run in this form):

```python
import rasterio
from rasterio.merge import merge

tiles = ["T17RMK_pre.tif", "T17RML_pre.tif", "T17RNK_pre.tif", "T17RNL_pre.tif"]  # 7 bands each
srcs = [rasterio.open(path) for path in tiles]
data, transform = merge(srcs, nodata=0, method="first")  # no resampling, first tile with data wins
profile = srcs[0].profile
profile.update(height=data.shape[1], width=data.shape[2], transform=transform, nodata=0)
with rasterio.open("FirstPoint_PreFire_20260206_joined.tif", "w", **profile) as dst:
    dst.write(data)
    dst.descriptions = srcs[0].descriptions  # B02 B03 B04 B8A B11 B12 SCL
    dst.update_tags(BOA_OFFSET="-1000")  # -1000: baseline 04.00 or later; else 0
for src in srcs:
    src.close()
```

- Keep a band named `SCL`. Never average or resample SCL with a mean: resample it only by nearest neighbor. Without a QA layer, the tool uses the bright-pixel rule (see [QA layer and clouds](#qa-layer-and-clouds)).
- A joined file with no product metadata (no `BOA_OFFSET` item and no product name) can need Advanced > Pre-fire BOA Offset and Post-fire BOA Offset. Set -1000 for a Sentinel-2 Level-2A product of processing baseline 04.00 or later (Nxxyy of N0400 or higher in the product name; all products from 2022-01-25), and 0 for an older baseline, for HLS and for the GeoChallenge files. The Advanced BOA Offset was tested only on test band files, not on a joined image.
- ENVI's own Mosaicking tools (Toolbox > Mosaicking: Pixel Based Mosaicking, Quick Mosaic, Seamless Mosaic) were not tested with this tool. A probe of ENVI's mosaic function on Pine Gulch stacks kept the band names and the no data value, but no ENVI mosaic was given to the tool. If you join with ENVI, set the BOA offsets yourself, and check that the joined `SCL` raster keeps its name or select it as the QA raster.

**The joined images of the team.**

| | First Point | Pine Gulch |
|---|---|---|
| Pre-fire image | Sentinel-2B, 2026-02-06 | Sentinel-2A, 2020-07-18 |
| Post-fire image | Sentinel-2C, 2026-02-21 | Sentinel-2B, 2020-10-01 |
| Tiles | 17RMK, 17RML, 17RNK, 17RNL (relative orbit 97) | 12SXJ, 12SYJ (relative orbit 41) |
| Processing baseline | 05.12 (`BOA_OFFSET` -1000) | 02.12 (`BOA_OFFSET` 0) |
| Joined image | 10,491 x 10,491 pixels of 20 m (209.8 km square), WGS 84 / UTM zone 17N (EPSG:32617) | A window of 4,500 x 2,850 pixels of 20 m (90 km x 57 km), WGS 84 / UTM zone 12N (EPSG:32612) |

<details>
<summary>Product names of the joined images</summary>

- First Point, pre-fire: `S2B_MSIL2A_20260206T160339_N0512_R097_T17{RMK,RML,RNK,RNL}_20260206T213114`
- First Point, post-fire: `S2C_MSIL2A_20260221T160301_N0512_R097_T17{RMK,RML,RNK,RNL}_20260221T192217`
- Pine Gulch, pre-fire: `S2A_MSIL2A_20200718T175921_N0212_R041_T12SXJ_20201101T150710` and `..._T12SYJ_20201027T082740`
- Pine Gulch, post-fire: `S2B_MSIL2A_20201001T180059_N0212_R041_T12SXJ_20201004T064759` and `..._T12SYJ_20201004T065449`

The Pine Gulch result in StoryMap section 4.4 does not come from joined images. It comes from a run on staged 30 m stacks of the same two dates (tiles 12SXJ, 12SYJ and 13SBD), with Advanced > Cloud Mask set to None (already masked).

</details>

Results of the tool on the joined images (AgniLine ViT, CUDA, default options):

- First Point: the burned area that touches the supplied 7 km circle is one polygon of 3,924 ha (9,697 acres). The tool also marked 10 other areas; the nearest is 16.5 km away. A run from the dialog and a run with the task engine gave the same pixels and the same 11 polygons (0 different pixels).
- Pine Gulch: 2 polygons of 53,174 ha in total (the MTBS perimeter is 55,901 ha, geodesic), IoU 0.943 and ASSD 236 m against MTBS.

### Products

Select the product of each date:

| Product (label in the dialog) | Takes | DN offset | QA layer |
|---|---|---|---|
| Sentinel-2 HLS | HLS v2.0 S30 files (`HLS.S30.<tile>.<time>.v2.0.<band>.tif`) | 0 | Fmask |
| Sentinel-2 Level-2A (default) | Sentinel-2 L2A: a product opened by `MTD_MSIL2A.xml`, its band files, a band stack, the GeoChallenge GeoTIFFs, Sentinel-2 L2A reflectance | found by the tool | SCL |
| Landsat HLS | HLS v2.0 L30 files only (Landsat 8 and 9) | 0 | Fmask |

- The tool finds the input kind from this evidence:
  - the names `MTD_MSIL2A.xml`, a MSIL2A product name, the band file names of a product, and the names `HLS.S30` and `HLS.L30`;
  - ENVI's SCL raster of a product;
  - the GeoTIFF item `BOA_OFFSET`;
  - the layout of the GeoChallenge GeoTIFFs (ten bands B2 to B12, uint16);
  - the L30 band set (B02 to B07 at 30 m, and no B08, B8A or B12).
- When the rasters look like another product, the run stops and names the product to set. Without evidence, the tool uses your choice, and the data rule of the [DN offset](#dn-offset) can still stop the run.
- Landsat HLS needs evidence: `HLS.L30` file names or the L30 band set.
- The tool always refuses Landsat Collection 2 Level-2 and Landsat 4 to 7 (use Landsat HLS), and Sentinel-2 Level-1C (top-of-atmosphere reflectance: use Level-2A).
- The two dates must fit together: Sentinel-2 Level-2A on both dates, or the two HLS products in any mix. Else the run stops and names both products.

### Bands

The tool takes six bands for each date:

| Role | Sentinel-2 Level-2A | Sentinel-2 HLS | Landsat HLS | Wavelength range (µm) |
|---|---|---|---|---|
| blue | B02 or B2 | B02 | B02 | 0.45 to 0.51 |
| green | B03 or B3 | B03 | B03 | 0.53 to 0.59 |
| red | B04 or B4 | B04 | B04 | 0.64 to 0.67 |
| narrow near infrared | B8A | B8A | B05 | 0.85 to 0.88 |
| shortwave infrared 1.6 µm | B11 | B11 | B06 | 1.57 to 1.65 |
| shortwave infrared 2.2 µm | B12 | B12 | B07 | 2.11 to 2.29 |

- The tool compares these names with the band names of each raster, and with the parts of the file name of a single-band file. Case is ignored. When no name agrees, it takes the band whose center wavelength is in the range of the role, nearest to the center of the range. A wavelength above 100 is read as nanometres.
- When two rasters have a band for the same role, the band with the smaller pixel size wins (for Sentinel-2, the 10 m band before the 20 m band), in any input order. The tool compares pixel sizes in meters on the ground. Then the better name match wins, then the first raster.
- A byte raster (for example TCI, SCL or Fmask) gives no band of a role.

### Pixel values and nodata

- The bands can hold the DN of the product, as the file gives them, or reflectance (unitless; for example the output of Radiometric Calibration).
- A floating-point raster whose 99th percentile of valid values is 2.0 or less is reflectance. The tool converts it to DN = round(10,000 x reflectance), with offset 0. Other floating-point values must be whole numbers (DN).
- All bands of one date must be of one kind. Reflectance and DN in one date stop the run.
- Nodata: DN 0, DN -9999 and the ENVI data ignore value of each raster. A band value of exactly 0 is nodata also for HLS.

### DN offset

Sentinel-2 Level-2A products of processing baseline 04.00 or later (from 2022-01-25) have a DN offset of -1000: reflectance = (DN - 1000) / 10,000. HLS v2.0 has no offset. The model needs the correct offset.

For Sentinel-2 Level-2A, the Automatic offset of each date comes from these rules, in this order:

1. **Band values.** Reflectance, or a valid DN below 0, means that the offset is already applied: 0.
2. **Metadata.** The offset that these sources give:
   - ENVI's reflectance offset and gain of the bands;
   - the GeoTIFF items `BOA_OFFSET` or `PROCESSING_BASELINE`;
   - a `MTD_MSIL2A.xml` with the tile and the time of the raster, next to the raster (in the same folder, up to 4 folders above, or in a product folder next to it): its `BOA_ADD_OFFSET`, else its processing baseline;
   - the processing baseline `Nxxyy` in the product name;
   - HLS names and the GeoChallenge layout: 0.
3. **Data rule.** p1 is the 1st percentile of the blue DN on the valid, cloud-free pixels. 800 DN or less gives 0. 1000 to 1500 DN gives -1000. Other values give no decision.

- When two sources give different offsets, the run stops: for example two metadata items, the band values and the metadata, or the data rule and the metadata. A data rule without a decision does not stop the run when another rule decides.
- When only the data rule decides, the acquisition date must agree (before 2022-01-25: 0; from 2022-01-25: -1000). Else the run stops.
- When no rule decides, the run stops. The message gives p1 and names the Advanced option to set (Pre-fire BOA Offset or Post-fire BOA Offset).
- For the HLS products the offset is 0. The data rule still runs: when it gives -1000, the run stops, because the data look like Sentinel-2 Level-2A with the -1000 DN offset.
- An Advanced offset (0 or -1000) skips these rules. The data rule still runs: when it gives the other value, the tool writes a warning and continues.
- The output metadata records the offset of each date, its source and the result of the data rule.

### QA layer and clouds

The QA layer of a date marks clouds: the scene classification (SCL) of Sentinel-2 Level-2A, or the Fmask of HLS. When the QA field is empty, the tool searches the rasters of the scene of the date. The first rule that finds a QA layer wins:

1. a band named SCL or Fmask in an input raster;
2. the SCL raster of a product opened by `MTD_MSIL2A.xml`;
3. a file next to the rasters with the same tile and time: `<tile>_<time>_SCL_20m.tif` or `.jp2` (in the folder, in `../R20m` or in a product folder), or the `<granule>.Fmask.tif` file of HLS.

- When the first rule that finds a QA layer finds two or more, the run stops and lists them.
- The type of the QA layer must be the type of the product: SCL for Sentinel-2 Level-2A, Fmask for the HLS products. Else the run stops with a message that starts with `PRE_QA_RASTER:` or `POST_QA_RASTER:`.
- A QA raster that you select wins. It can be a single-band QA raster or a raster with one band named SCL or Fmask. When its name gives no type (for example a renamed file), it takes the type of the product. A QA raster of another tile or time than the rasters of its date stops the run.
- The tool does not use a QA layer of another scene in the input, and it writes a warning.
- The tool resamples the QA layer to the grid by nearest neighbor, never by an average. A grid pixel outside the QA raster is masked.
- The run stops when a QA band holds values that are not whole numbers, or SCL values outside 0 to 11.

What the tool masks as cloud:

- **SCL:** the classes 0, 1, 8, 9, 10 and 11 (no data, saturated or defective, cloud medium probability, cloud high probability, thin cirrus, snow), grown by 1 pixel.
- **Fmask:** the fill value 255, the bits for cloud, adjacent to cloud and snow, and the high aerosol level.
- **No QA layer** (for example the GeoChallenge GeoTIFFs): the bright-pixel rule. A pixel with a blue reflectance above 0.15 is cloud. This rule also removes bright ground.

The Advanced option Cloud Mask can set the bright-pixel rule, or None (already masked), for both dates. Use None only for rasters whose clouds are already nodata. With these two values, the tool does not search QA layers, and it does not use a QA raster that you selected (a warning says so).

### Coordinate system

The model grid is WGS 84 / UTM north (EPSG:32601 to EPSG:32660), with 30 m pixels. The rasters can be in any north-up map projection that ENVI reads. The two dates can be in different coordinate systems.

- **Grid zone:** the Target UTM Zone of the Advanced tab, when you set it. Else the UTM zone of the inputs, when their UTM rasters (north or south) have one zone. Else (no UTM raster, or two zones) the UTM zone of the center of the common area of both dates. A QA raster has no effect on this choice.
- A raster in the grid zone (UTM north) is not reprojected. The tool only averages its bands to 30 m.
- A raster in UTM south of the grid zone (EPSG:327zz) gets the UTM north code: northing - 10,000,000 m, no reprojection.
- The tool converts a raster in any other coordinate system, for example EPSG:4326, EPSG:3857 or another UTM zone. The values go by nearest neighbor onto a 5 m grid that is aligned with the 30 m grid, then by area average to 30 m (nodata is left out). A QA band takes the source pixel at the center of each grid pixel. The tool never uses bilinear or cubic resampling.
- The tool refuses a rotated raster and a raster without a map projection.
- **Rasters without an EPSG code in ENVI:** the tool accepts a GeoTIFF whose GeoTIFF keys are exactly WGS 84 / UTM north or south (HLS v2.0 files can have this form). It reads these keys from the file itself. It refuses other rasters without an EPSG code: give such a raster a coordinate system with an EPSG code.
- The output metadata records the coordinate system of each date and what the tool did with it.

## Steps of a run

1. **Checks before the work.** The tool checks the Advanced options and loads the model. It checks that the model has a tile of 512 x 512 pixels and a tile overlap of 64 pixels, the CUDA Device ID (for CUDA) and the output paths.
2. **Coordinate systems.** It checks the coordinate system of each raster and QA raster.
3. **Plan of each date.** It finds the input kind, the six bands of one scene, the offset metadata and the QA layer of each date. Then it checks that the two dates fit together.
4. **Grid.** It selects the grid zone and makes the 30 m grid: the common area of the band rasters, with its edges moved outward to multiples of 30 m.
5. **Bands on the grid.** It averages the bands of each date to 30 m by area, with the rule of the training pipeline (GDAL "average"). A source pixel that is nodata in one selected band of its raster is left out of the mean of all bands of that raster. A 30 m pixel without a valid source pixel is nodata (DN 0).
6. **QA bands.** Nearest neighbor to the grid.
7. **DN offset and cloud rule** of each date (see [DN offset](#dn-offset)).
8. **Model input.** 14 bands as int32: the 6 pre-fire bands, the 6 post-fire bands, the pre-fire QA band and the post-fire QA band. The tool pads this stack at the bottom and the right with mirrored values, so that ENVI cuts the model tiles at the same positions as the training pipeline. The tool removes the pad before the clean-up, so the pad never gets into an output.
9. **Model.** ENVI's Deep Learning Pixel Classification runs the model. With the two-pass blend, the model runs a second time on tiles moved by 192 pixels (half of the tile step of 384 pixels). The tool then blends the two results. The weight of each pass is low near its own tile seams.
10. **Observation.** A pixel has no observation when a date has no data or a cloud there.
11. **Clean-up.** This is the rule that the evaluation of the models used. A pixel is burned when its probability is 0.5 or more and it has an observation. Then a 3 x 3 majority filter runs (5 of 9 pixels). Then the tool removes burned regions smaller than 45 pixels (4.05 ha) and fills holes smaller than 45 pixels that do not touch the edge of the raster (4-connected).
12. **Outputs.** The tool writes the four files and their metadata. It reads each output back and checks it: for a raster the coordinate system, the grid, the size, the data type, the nodata value and every pixel value; for a perimeter file the coordinate system and the number of features.
13. **End.** It closes its intermediate objects and deletes its temporary files.

## Outputs

### Output paths

- All four paths are optional. Without a path:
  - a raster gets a temporary name in ENVI's temporary folder;
  - the GeoPackage is deleted at the end of the run;
  - the GeoJSON file gets a temporary name in ENVI's temporary folder (`%TEMP%` for a run from the dialog). With burned pixels, it is the perimeter layer, and it stays after ENVI closes. Without burned pixels, the tool deletes it.
- Give a path for each file that you want to keep. Type the extension (`.tif`, `.gpkg`, `.geojson`): ENVI does not add it to a path that you type, and ENVI opens a vector file by its extension.
- The tool never replaces a file. It stops before the work starts when:
  - a file exists at an output path;
  - two outputs have the same path;
  - a perimeter path does not end in `.gpkg` or `.geojson` (case is ignored);
  - an old metadata file is next to an output: for a raster `<stem>.hdr`, `<name>.hdr` or `<name>.aux.xml` (for example `classification.hdr`, `classification.tif.hdr` or `classification.tif.aux.xml`), for a perimeter file `<name>.aux.xml`. ENVI and GDAL would read an old file with the new output;
  - two outputs would use the same metadata file (for example `x.tif` and `x.tiff` would both have the header `x.hdr`).
- Make a new folder for each run, before the run. The tool does not check the folder before the work: a folder that does not exist stops the run when the tool writes the file.

### Classification raster

A Cloud Optimized GeoTIFF of type byte, with one band, on the 30 m grid in the grid UTM zone.

| Value | Meaning |
|---|---|
| 0 | Unburned (black) |
| 1 | Burned (yellow, RGB 240, 228, 66) |
| 255 | No observation: no data on a date, or cloud. This is the nodata value (transparent). |

- The band name is "Burn Class". The ENVI header makes the file an ENVI classification with class names and colors, so ENVI shows a legend. GDAL reads the class names from `<name>.tif.aux.xml`.
- A pixel without an observation can be 1 (Burned): the majority filter and the hole filling can make it burned. Its probability is still -1. The classification is the mask that the evaluation of the models scored.
- This raster is the exact pixel record of the result. The perimeter is simplified (see [Burn perimeter](#burn-perimeter)).

### Burn probability raster

A Cloud Optimized GeoTIFF of type float32, with one band, on the same grid. The values go from 0 to 1 (unitless): the probability that the pixel is burned. -1 is no observation and the nodata value.

- The band name is "Burned Probability". The ENVI header gives the viridis color table and a linear stretch from 0 to 1. Viridis is safe for color-blind readers, and its high end is yellow, as the Burned class.

Both rasters have DEFLATE compression and tiles of 512 x 512 pixels. The overviews use nearest neighbor for the classification and the average for the probability. ENVI writes no overviews for a raster smaller than 512 pixels.

### Metadata files

Next to each raster, the tool writes two metadata files. Keep them next to the `.tif` when you copy or move the outputs.

| File | Read by | What it holds |
|---|---|---|
| `<stem>.hdr`, for example `classification.hdr` | ENVI | An ENVI header: the band name, the data ignore value, the classes or the color table and stretch, the acquisition time and the [output metadata](#output-metadata). It has no map information: the georeference comes only from the TIFF. |
| `<name>.tif.aux.xml` | GDAL (QGIS, ArcGIS Pro, rasterio) | The output metadata as dataset metadata, and the band name. For the classification also the class names. |

- ENVI 6.3 reads these items only from the header. Without the `.hdr`, ENVI opens the file as a byte or float raster without band name, classes and color table. Without the `.aux.xml`, GDAL has no items and no class names.
- The header is ASCII. In each header value, the tool writes ";" for a comma, a parenthesis for a brace, and a letter with an accent as the same letter without the accent (é as e). For example, the producer is "UF ASPRS Student Chapter; NV5 GeoAI Challenge 2026" in the header.
- The GeoPackage and the GeoJSON file have no metadata files.

### Output metadata

All four outputs record the same items of the run. The items give only the base names of files, never a folder. A URL loses its query part, so no token of a signed URL gets into an output.

| Item | Value |
|---|---|
| `producer` | UF ASPRS Student Chapter, NV5 GeoAI Challenge 2026 |
| `software` | AgniLine Burn Perimeter 1.0.0 (ENVI task AgniLinePerimeter) |
| `model` | The label and the file of the model, for example "AgniLine CNN v1.0.0 (faster) (AgniLine_CNN_v1.0.0.envi.onnx)". For INPUT_MODEL, the file name only. |
| `model date` | The model date in the ENVI metadata of the model file, or "none" |
| `tiling` | The tile rule, for example "2 grids (offsets 0 and 192 px) with a Hann-ratio blend; tiles 512 px with 64 px overlap" |
| `pre fire rasters`, `post fire rasters` | The file names of the input rasters, in input order |
| `pre fire qa raster`, `post fire qa raster` | The file name of the QA raster, or "none" |
| `pre fire product`, `post fire product` | The label of the product |
| `pre fire date`, `post fire date` | The acquisition date (yyyy-mm-dd), or "none" |
| `pre fire date source`, `post fire date source` | "ENVI metadata", "file name" or "none" |
| `pre fire kind`, `post fire kind` | The input kind that the tool found, and its evidence |
| `pre fire scene`, `post fire scene` | The tile and the time of the bands, for example "tile 17RNK; time 20260206T160339" |
| `pre fire bands`, `post fire bands` | The band of each role: the raster and band, the pixel size on the ground, and how the tool selected it (band name, file name or wavelength) |
| `pre fire band values`, `post fire band values` | DN, DN with valid values below 0, or reflectance that the tool converted to DN |
| `pre fire boa offset`, `post fire boa offset` | The DN offset, its source and the result of the data rule |
| `pre fire qa source`, `post fire qa source` | The QA layer and how the tool found it, or why there is none |
| `pre fire cloud mask`, `post fire cloud mask` | The cloud rule: scl, fmask, brightness or none |
| `pre fire crs`, `post fire crs` | The coordinate system of the date and what the tool did, for example "EPSG:32617 (no reprojection)" |
| `target crs` | The grid coordinate system and its rule, for example "EPSG:32617 (the UTM zone of the inputs)" |
| `advanced options` | The Advanced options that are not the default, or "none" |
| `warnings` | The warnings of the run, or "none" |
| `processing runtime` | CPU or CUDA; for CUDA with the device, for example "CUDA (CUDA device 0 of 1)" |
| `created` | The UTC time of the run, yyyy-mm-ddThh:mm:ssZ |

- The two rasters also have the items `grid crs` (for example "EPSG:32617"), `grid pixel size` ("30 m") and `value meaning` ("0 Unburned; 1 Burned; 255 no observation", or "p(burned); unitless; 0 to 1; -1 no observation").
- The names in the table are those of the ENVI header. The `.aux.xml` files and the layer metadata of the GeoPackage use upper case with "_" (for example `PRE_FIRE_RASTERS`), and a list is JSON text. The GeoJSON file has the items in its member `agniline`, with "_" (for example `pre_fire_rasters`).
- **Acquisition date** of a date: when its rasters have an ENVI acquisition time, the day of that time ("none" when the rasters give two days). Else exactly one date in their file names: 8 digits yyyymmdd, or the yyyyddd of an HLS file name. Else "none": also when the names have two dates, for example a Sentinel-2 product name with another processing date. The `acquisition time` of both rasters is the post-fire date. Without a post-fire date, the rasters have no acquisition time.

### Burn perimeter

Two files have the same polygons in the same order. There is one polygon for each 4-connected burned region of the classification. A hole in a region is an inner ring.

| Field | Type | Value |
|---|---|---|
| `class_name` | text | "Burned" |
| `area_m2` | real | The geodesic area of the simplified polygon on the WGS 84 ellipsoid, outer ring minus holes, in m² |
| `pixels` | integer | The number of burned pixels of the region in the classification |

- The polygons follow the pixel edges of the burned regions, simplified with the Douglas-Peucker method at 15 m in the grid coordinate system. The simplification keeps the topology: it adds no crossing or contact between rings. This is the rule of the evaluation of the models. For the exact pixel edges, use the classification raster.
- `area_m2` is not the number of pixels x 900 m², which is the area in the UTM plane. On First Point, the two areas differ by 0.08 % (the UTM scale factor).

**GeoPackage** (`.gpkg`): GeoPackage 1.4 with one layer, `perimeter`, and the columns `fid`, `geom` (POLYGON), `class_name`, `area_m2` and `pixels`. The coordinates are easting and northing in meters in the grid UTM zone (EPSG:326zz), not rounded. The description of the layer (in `gpkg_contents`) is JSON text that describes the file. The layer metadata holds the output metadata. The tool writes the GeoPackage itself, because ENVI 6.3 has no GeoPackage writer. GDAL and ENVI read it. ENVI does not add the GeoPackage to the Data Manager, because ENVI opens a GeoPackage only through a temporary file of its session.

**GeoJSON** (`.geojson`): RFC 7946, UTF-8. WGS 84 longitude and latitude in degrees, with 8 decimals (about 1 mm). Outer rings go counterclockwise, holes clockwise. The FeatureCollection has a `description` sentence and the member `agniline`: `grid_crs`, `res_m`, `coordinates`, `decimals`, `area_unit`, `simplification` (for example "Douglas-Peucker 15 m, topology preserved, in EPSG:32617"), `revision` and the output metadata. ENVI displays this file after the run.

**Without burned pixels**, the GeoPackage has an empty `perimeter` layer, and the GeoJSON file has `"features": []`. ENVI displays no perimeter, because ENVI 6.3 cannot open a GeoJSON file without features.

## Run the task from a script

The ENVI task name is `AgniLinePerimeter`. The output folder must exist before the run (see [Output paths](#output-paths)). An IDL example:

```idl
e = ENVI(/HEADLESS)
file_mkdir, 'C:/out'
task = ENVITask('AgniLinePerimeter')
task.PRE_RASTERS = [e.OpenRaster('C:/data/FirstPoint_PreFire_02_20260206.tif')]
task.POST_RASTERS = [e.OpenRaster('C:/data/FirstPoint_PostFire_02_20260221.tif')]
task.MODEL = 'AgniLine CNN v1.0.0 (faster)'
task.RUNTIME = 'CPU'
task.OUTPUT_CLASSIFICATION_URI = 'C:/out/classification.tif'
task.OUTPUT_PROBABILITY_URI = 'C:/out/probability.tif'
task.OUTPUT_PERIMETER_URI = 'C:/out/perimeter.gpkg'
task.OUTPUT_PERIMETER_GEOJSON_URI = 'C:/out/perimeter.geojson'
task.Execute
```

ENVI's task engine runs the task without the ENVI user interface. It reads one request as JSON on its standard input and writes the output parameters as JSON on its standard output. Called as below, the task engine does not find the installed task by its name. In `taskName`, give the path of the installed task file `burnmap_perimeter.task` (see [What deploy installs](#what-deploy-installs)). For example, in the Windows Command Prompt:

```bat
"C:\Program Files\NV5\ENVI63\IDL93\bin\bin.x86_64\taskengine.exe" ENVI < request.json
```

with `request.json`:

```json
{
  "taskName": "C:/Users/<user>/.idl/envi/custom_code6_3/burnmap/burnmap_perimeter.task",
  "inputParameters": {
    "PRE_RASTERS": [{"url": "C:/data/FirstPoint_PreFire_02_20260206.tif", "factory": "URLRaster"}],
    "POST_RASTERS": [{"url": "C:/data/FirstPoint_PostFire_02_20260221.tif", "factory": "URLRaster"}],
    "MODEL": "AgniLine CNN v1.0.0 (faster)",
    "RUNTIME": "CPU",
    "OUTPUT_CLASSIFICATION_URI": "C:/out/classification.tif",
    "OUTPUT_PROBABILITY_URI": "C:/out/probability.tif",
    "OUTPUT_PERIMETER_URI": "C:/out/perimeter.gpkg",
    "OUTPUT_PERIMETER_GEOJSON_URI": "C:/out/perimeter.geojson"
  }
}
```

The answer has `outputParameters`: OUTPUT_CLASSIFICATION and OUTPUT_PROBABILITY (each with its `url` and its header as `auxiliary_url`) and OUTPUT_PERIMETER (the `url` of the GeoJSON file). A failed task exits with a code that is not 0 and writes the error to its standard error. The Python module `burnmap.envi.taskengine` of this repository runs such requests.

| Parameter | Name in the dialog | Type | Default |
|---|---|---|---|
| PRE_RASTERS, POST_RASTERS | Pre-fire Rasters, Post-fire Rasters | ENVIRasterArray, required | |
| PRE_PRODUCT, POST_PRODUCT | Pre-fire Product, Post-fire Product | String | "Sentinel-2 Level-2A" |
| PRE_QA_RASTER, POST_QA_RASTER | Pre-fire QA Raster, Post-fire QA Raster | ENVIRaster | not set (the tool searches) |
| MODEL | Model | String | "AgniLine ViT v1.0.0 (more accurate)" |
| INPUT_MODEL | (scripts only) | ENVIDeepLearningOnnxModel | not set |
| RUNTIME | Processing Runtime | String: "CUDA" or "CPU" | "CUDA" |
| CUDA_DEVICE_ID | CUDA Device ID | UInt | 0 |
| PRE_BOA_OFFSET, POST_BOA_OFFSET | Pre-fire BOA Offset, Post-fire BOA Offset | String: "Automatic", "0" or "-1000" | "Automatic" |
| CLOUD_MASK | Cloud Mask | String: "Automatic", "Bright-pixel rule" or "None (already masked)" | "Automatic" |
| TARGET_EPSG | Target UTM Zone (EPSG) | UInt: 0 or 32601 to 32660 | 0 |
| TILE_BLEND | Tile Blend | String: "Two-pass blend" or "Single pass (faster; differs from the shipped result)" | "Two-pass blend" |
| SAVE_MODEL_INPUT | Save Model Input | Bool | false |
| OUTPUT_CLASSIFICATION_URI, OUTPUT_PROBABILITY_URI | Output Classification Raster, Output Burn Probability Raster | ENVIURI | a temporary file |
| OUTPUT_PERIMETER_URI | Output Burn Perimeter (GeoPackage) | ENVIURI | not kept |
| OUTPUT_PERIMETER_GEOJSON_URI | Output Burn Perimeter (GeoJSON) | ENVIURI | a temporary file |
| OUTPUT_CLASSIFICATION, OUTPUT_PROBABILITY | (outputs) | ENVIRaster | |
| OUTPUT_PERIMETER | (output) | ENVIVector | |

- Give PRE_PRODUCT, POST_PRODUCT, MODEL and the choices of the Advanced tab as the labels of the lists, as the table shows them. ENVI refuses every other value, also a key such as "none" for TILE_BLEND, before the task starts: "Parameter ... failed validation: Value not found in CHOICE_LIST: ...". This message does not list the labels.
- A raster of a Sentinel-2 product opened by `MTD_MSIL2A.xml` needs `dataset_index` in a task engine request, for example `{"url": "<folder>/MTD_MSIL2A.xml", "factory": "URLRaster", "dataset_index": 0}`. Use 0 for the 10 m raster and 4 for the 20 m raster (the ENVI 6.3 order: 0 10 m, 1 AOT, 2 WVP, 3 TCI, 4 20 m, 5 SCL, 6 60 m). Without it, ENVI refuses the request.
- INPUT_MODEL is a model file (`.envi.onnx`) in place of the installed model. In IDL, give `ENVIDeepLearningOnnxModel('<file>')`. In a task engine request, give `{"url": "<file>", "factory": "DeepLearningOnnxModel"}`. When it is set, the task ignores MODEL. The model must have a tile of 512 x 512 pixels and a tile overlap of 64 pixels, else the task stops before the work starts.
- OUTPUT_PERIMETER is the GeoJSON file as ENVI opens it. Without burned pixels it is not set (`!null`), and the task engine answer has no OUTPUT_PERIMETER. No output object points to the GeoPackage: set OUTPUT_PERIMETER_URI to keep it. The value `'*'` is refused.
- After a Cancel, the task ends without an error and without outputs.

## How the tool was checked

- **Agreement with the training pipeline.** With one model pass on CPU, the burn probability of the tool is bit-equal to the training pipeline on every observed pixel (AgniLine CNN, on First Point and on two fires of the training data, ROSE and OWYHEE). The classification is equal to the mask that the evaluation scored. With the two-pass blend, the probability differs from the blend of the pipeline by at most 6e-8, with no class change. For AgniLine ViT, ENVI on CPU gives exactly the probability of ONNX Runtime (Pine Gulch and First Point).
- **CUDA and CPU** give nearly the same result. On First Point with AgniLine CNN, 1 classification pixel differs, and the probability differs by at most 0.0015.
- **Inputs that ran** with the ENVI task engine: the GeoChallenge GeoTIFFs; full Sentinel-2 L2A tiles of First Point (as band files, as band stacks and as a product opened by `MTD_MSIL2A.xml`) and of Pine Gulch (as band files); HLS v2.0 L30 and S30 files; copies in UTM south, EPSG:4326 and EPSG:3857; the files of both dates in a mixed order. The refusals (Landsat Collection 2, Level-1C, wrong products, mixed product families, an offset that the tool cannot decide, a CUDA device that does not exist) stopped with no output file.
- **From the dialog** in the ENVI user interface: AgniLine CNN on CPU and CUDA, AgniLine ViT on CUDA, Cancel, Run Task in the Background and the QA search of the dialog. A run from the dialog gave the same pixels as the run with the task engine (0 different pixels in 3 pairs).
- **The zip install.** After the install of the zip files, the tool ran with the task engine on the two supplied First Point images, on CUDA, with both models (2026-12-18). AgniLine ViT gave 3 polygons and 26,183 burned pixels, and AgniLine CNN gave 3 polygons and 23,386 burned pixels, the same numbers as before. This test ran on the development computer. A clean Windows account was not tested, and nobody ran the manual install by hand.

## If the run stops

When a run stops, ENVI shows a message. The message has the form `<parameter or step>: <cause>`. Python error names are removed. How the ENVI 6.3 dialog shows the message (its title and layout) was not recorded: look for the text. After an error, the files that the run wrote stay, but the tool deletes their `.hdr` and `.aux.xml` files.

**The order of the checks.** The tool checks in this order: the Advanced options, then the model load ("Loading the model": about 8 to 10 s for AgniLine CNN and about 30 s for AgniLine ViT), then the CUDA device, then the output paths, then the inputs. So the message of an Advanced option comes at once (about 4 s), and most other messages come after "Loading the model".

- **The output folder is not checked before the run.** A folder that does not exist stops the run only when the tool writes its first output, and this is after both model passes. A long run on the CPU is then lost. Make the output folder first. (With Save Model Input, the file `<stem>_input.tif` is written before the model runs, so a missing folder of the classification then stops the run earlier.)
- **Only the endings `.gpkg` and `.geojson` are checked** (case is ignored). A raster path without `.tif` is not refused, and ENVI does not add the ending.
- **No burned pixel is not an error.** The run ends with no message. ENVI shows the classification and the probability, but no perimeter, because the GeoJSON file has no features (see [Burn perimeter](#burn-perimeter)).
- **Warnings do not stop a run.** They are in the ENVI log and in the item `warnings` of the output metadata (right-click a raster layer > View Metadata > Supplementary).

| Message starts with | What to do |
|---|---|
| `Advanced options:` (the target UTM zone must be 0 or 32601 to 32660) | Set Target UTM Zone (EPSG) to 0 or to a WGS 84 / UTM north code. |
| `CUDA_DEVICE_ID:` (CUDA device N does not exist) | Set Advanced > CUDA Device ID to 0, or set Processing Runtime to CPU. Without an NVIDIA driver, the tool cannot check the ID and does not stop: it writes "not checked" in the item `processing runtime`, and ENVI decides. CUDA on a computer without an NVIDIA GPU was not tested: set Processing Runtime to CPU. |
| `MODEL:` (the model file is missing) <br> `Tool files:` (`burnmap_envi.py` or `burnmap_envi.json` is missing) <br> `AgniLine Burn Perimeter:` (IDL cannot find the task routine, or the `.task` or `.style` file is missing) | The messages tell you to run a `uv` command. After the install from the zip: close ENVI and run `install.bat` again. It deletes and copies the `burnmap` folder again and checks the SHA-256 of the 8 files. Then start ENVI. After the install from the repository, run the `uv run python -m burnmap.envi.deploy` command in the message. |
| `MODEL:` (the model has a tile of W x H px and an overlap that the tool does not use) | Use an AgniLine model file. This message comes only with INPUT_MODEL in a script. |
| `OUTPUT_PERIMETER_URI:`, `OUTPUT_CLASSIFICATION_URI:` and the other output names (the file exists, or a folder exists at that path) | The tool never replaces a file, and a stopped run leaves its files. Use a new folder or new names, or delete the old files. |
| `OUTPUT_CLASSIFICATION_URI:` and the other output names (an old `.hdr` or `.aux.xml` file is next to the output) | ENVI and GDAL would read the old file with the new output. Move or delete it, or give another file name. |
| `OUTPUT_PERIMETER_URI:` (the file name does not end in `.gpkg`) | Give a name that ends in `.gpkg`. The same rule applies to `.geojson`. A raster path that ends in `.hdr` is refused: give a name that ends in `.tif`. |
| `Output files:` (two outputs have the same file, or the same metadata file) | Give a different file name before the extension to each output (for example `x.tif` and `x.tiff` use the same `x.hdr`). |
| `OUTPUT_PERIMETER_URI and OUTPUT_PERIMETER_GEOJSON_URI:` (the GeoPackage cannot be written: unable to open database file) | The output folder does not exist (seen after about 23 s on the CPU with AgniLine CNN, in a test of an earlier build). Make the folder and run again. |
| `PRE_RASTERS:` or `POST_RASTERS:` (No `<role>` band for product ...) | The rasters of the date have no band of that role. The roles are checked in this order: blue, green, red, nir, swir16, swir22. A Sentinel-2 product opened by `MTD_MSIL2A.xml` gives 7 rasters: select both `10m-S2MSI2A` and `20m-S2MSI2A`, or all six band files. With only the 10 m raster the message names nir, and with only the 20 m raster it names blue. |
| `PRE_RASTERS:` or `POST_RASTERS:` (the tool takes all bands from one scene; "Give all pre-fire bands of one scene") | The bands come from two tiles or two times. Give the bands of one tile and one time. Join the tiles first (see [Join the scenes of one date](#join-the-scenes-of-one-date)). |
| `PRE_RASTERS:` or `POST_RASTERS:` (the rasters look like X, not Y. Set the product to X) | Set Pre-fire Product or Post-fire Product to the product that the message names. |
| `PRE_RASTERS:` or `POST_RASTERS:` (Landsat Collection 2 Level-2, Landsat 4 to 7, Sentinel-2 Level-1C, or HLS L30 and S30 files in one date) | The tool refuses these inputs. Use HLS v2.0 L30 for Landsat, or the Level-2A product of the Sentinel-2 scene. Give one kind of HLS file in one date. |
| `PRE_PRODUCT and POST_PRODUCT:` (the model was never trained on these two products in one fire) | Give both dates as Sentinel-2 HLS or Landsat HLS (they can be mixed), or both as Sentinel-2 Level-2A. |
| `PRE_RASTERS:` or `POST_RASTERS:` (the bands hold values that are not integers and not reflectance) | The bands are not DN and not reflectance. Give the DN of the product, or reflectance (at most 2). |
| `PRE_BOA_OFFSET:` or `POST_BOA_OFFSET:` (Cannot tell the BOA offset ...; or the data rule and a date, a metadata item or the product disagree; or the bands mix reflectance and DN) | Set Advanced > Pre-fire BOA Offset or Post-fire BOA Offset: -1000 for a Sentinel-2 Level-2A product of processing baseline 04.00 or later (N0400 or higher in the product name; all products from 2022-01-25), 0 for an older baseline (for example N0212), for HLS and for the GeoChallenge files. A message that blames mixed bands: give all bands of the date as DN, or all as reflectance. See [DN offset](#dn-offset). The message names the option, not the value. |
| `PRE_QA_RASTER:` or `POST_QA_RASTER:` | The QA raster is not usable: two QA layers were found, the type does not fit the product (SCL or Fmask), it is of another scene, or its values are not an SCL layer. Give the right QA raster, or leave the field empty, or set Cloud Mask in the Advanced options. |
| `PRE_RASTERS:` or `POST_RASTERS:` (no standard map projection; the raster is rotated; no EPSG code and the keys are not WGS 84 / UTM) | Give the raster a north-up map projection that ENVI can convert, for example WGS 84 / UTM, with an EPSG code. A rotated raster, and a raster without an EPSG code in another projection, were not tested in ENVI. |
| `PRE_RASTERS and POST_RASTERS:` (do not overlap) | Give two dates that cover a common area. Not tested in ENVI. |
| `PRE_RASTERS:` or `POST_RASTERS:` (ENVI gives the raster the coordinate system `UTM_Zone_..._Northern_Hemisphere` but the GeoTIFF keys give the southern hemisphere, or the other way) | ENVI 6.3 can give a GeoTIFF without an EPSG code the system of an earlier GeoTIFF of the same UTM zone number in the session. Close ENVI, start it again, open only the rasters of this fire, and run the tool again. |
| `Parameter ... failed validation: Value not found in CHOICE_LIST` and `... failed hydration ...` | These come only in scripts or the task engine. Use the labels of the lists exactly, and give `dataset_index` for a raster of `MTD_MSIL2A.xml` (see [Run the task from a script](#run-the-task-from-a-script)). |
| Any other message | Open an issue at https://github.com/ThCasteel/AgniLine/issues. Give the full message and the item `warnings` of the output metadata. |

## Known limits

- **One scene for each date.** The tool makes no mosaic. Join the tiles of each date into one raster first. A raster whose name and folders have no tile and no time fits every scene: the tool cannot see that it is of another date.
- **Grid start.** The result changes a little with the position of the 30 m grid against the data. On First Point, a grid that starts one 30 m column further west gave 3.2 % less burned area (IoU 0.964). A shift of the data by 10 m or 20 m changed the area by up to 1.8 % (IoU 0.968 or more). The grid follows the area of the inputs, so a converted raster, a cropped raster or a raster with more nodata columns can give another grid start than the original file. Measured on one fire.
- **Converted rasters.** A converted raster takes longer (see [Run time](#run-time)). On First Point, copies in EPSG:4326 and EPSG:3857 gave IoU 0.970 and 0.966 against the original file (burned area -1.8 % and -2.5 %). Most of this difference comes from the grid start. A copy in UTM south gave the same result as the original file.
- **Files without an EPSG code.** Two GeoTIFFs without an EPSG code can have the same UTM zone number. When ENVI 6.3 opens both in one session, it can give the second file the hemisphere (north or south) of the first file. The tool reads the GeoTIFF keys of the file itself. When ENVI and the file disagree, the run stops: close ENVI and start it again.
- **DN offset.** A Sentinel-2 Level-2A raster without offset metadata, whose blue p1 is between 800 and 1000 DN or above 1500 DN, needs the Advanced BOA Offset of its date. Under an HLS product, a p1 far above 1500 DN (for example renamed Landsat Collection 2 bands) does not stop the run.
- **Level-1C files.** The tool finds Level-1C by `MTD_MSIL1C.xml` (also next to the rasters), a MSIL1C product name, and the band file names of a Level-1C SAFE. A Level-1C band file that was converted to `.tif` and lost these names is not found.
- **Bright-pixel rule.** Without a QA layer, for example with the GeoChallenge GeoTIFFs, the tool masks bright pixels as cloud. This also removes bright ground.
- **SCL clouds near tile edges.** ENVI runs the preprocessor of the model on each tile of 512 x 512 pixels, so the SCL cloud mask grows by 1 pixel within each tile. Near the tile edges, the mask can then differ from the training pipeline, which masked whole scenes. In synthetic tests, the logit differed from the pipeline by up to 0.39, and no class changed. Not measured on real clouds.
- **Very low burn scores.** At a model logit of about -38 or lower, the model gives the same values as for nodata. The tool then marks the pixel as no observation (255 and -1). This did not occur on 7.5 million observed pixels of 16 scenes (lowest logit -15.8). The burned area and the perimeter do not change.
- **Model load.** Each run loads the model file again. A Cancel during the load takes effect after the load.
- **Perimeter display.** ENVI draws the perimeter as a thin red line, and the tool cannot change it. Next to the yellow Burned class, the line has a low contrast (about 2:1). Zoom in, or change the color or the thickness of the layer in ENVI (see [After the run](#after-the-run)).
- **Metadata files.** Keep the `.hdr` and `.aux.xml` files next to each `.tif`. A run stops when an old `.hdr` or `.aux.xml` file is next to an output path: use a new folder for each run. When the folder of a raster is read-only, ENVI writes and looks for headers in its auxiliary file folder (ENVI help, Preferences, "Auxiliary File Directory"). So a copy of an output without its `.hdr` in a read-only folder can get a header from that folder (not tested).
- **Temporary files.** The tool deletes its own temporary files. ENVI's own files of a run stay in ENVI's temporary folders: the files of the Deep Learning Runtime and, for Run Task in the Background, `%TEMP%\Dynamic_Task_<number>`. ENVI deletes its session folder when the session ends. A GeoJSON file without a path stays in `%TEMP%` after a run from the dialog with burned pixels.
- **Versions.** The tool was tested with ENVI 6.3, IDL 9.3 and the Deep Learning Runtime 4.0.1. Deploy builds the SAVE files with the IDL of your ENVI install. Other versions are not tested.
- **Not tested:**
  - a runtime-only ENVI license;
  - Save and Restore Parameter Values in the dialog;
  - Run Task in the Background on CUDA or without perimeter paths;
  - a Cancel click during the model load;
  - CUDA on a second GPU;
  - CUDA on a computer without an NVIDIA GPU or driver, and a run without the ENVI Deep Learning Runtime;
  - an install on a clean Windows account, and what Windows shows when you run `install.bat` from a downloaded zip;
  - the manual install steps (nobody ran them by hand);
  - Level-1C opened by `MTD_MSIL1C.xml` in ENVI;
  - Landsat 4 to 7 files (no sample);
  - GeoTIFFs without an EPSG code from other producers, and real HLS files of the southern hemisphere;
  - in ENVI: a rotated raster, a raster without an EPSG code in another projection, two dates without a common area, and the warning for rasters of another tile.

## Remove the tool

After an install from the zip: close ENVI and double-click `uninstall.bat` of the zip. It deletes
the `burnmap` folder in `custom_code6_3` and `burnmap_perimeter_ui.sav` in `extensions6_3`.

After an install from the repository: close ENVI. Then, in the repository folder:

```bash
uv run python -m burnmap.envi.deploy --uninstall
```

- The command removes the files of the last install that did not change: the task, the style, the SAVE files, the helper, its JSON file, the model files and the manifest. Then it removes the Python cache of the helper that ENVI's Python wrote, and the `burnmap` folder when it is empty.
- A file that changed after the install stays. The command names it and exits with code 1. Then move or delete that file yourself, and run the command again: it then removes the manifest, the Python cache and the empty folder.
- Add `--dry-run` to see the list first. Give `--custom-code` and `--extensions` again if you used them for the install.

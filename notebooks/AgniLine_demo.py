r"""AgniLine on one image pair: a short marimo notebook.

On the CPU:

    uv run --with marimo marimo edit notebooks/AgniLine_demo.py

On an NVIDIA GPU (Windows or Linux): add the GPU build of ONNX Runtime (1.20.2, the version in
ENVI 6.3) and the group "train", whose PyTorch brings the CUDA and cuDNN libraries (a download of
about 3 GB the first time):

    uv run --group train --with marimo --with onnxruntime-gpu==1.20.2 \
        marimo edit notebooks/AgniLine_demo.py

With DEVICE = "auto" the notebook uses the GPU when it can and prints where the model runs. To run
it as a script, without the browser, use "python notebooks/AgniLine_demo.py" in place of
"marimo edit notebooks/AgniLine_demo.py".

Inputs: two GeoTIFFs of the same area, one before and one after the fire, in one of two forms:
- GEOCHALLENGE = False: two files on the same 30 m grid (same CRS, transform and size), with
  6 bands each in this order: B2, B3, B4, B8A, B11, B12, as product DN (Sentinel-2 L2A or HLS).
- GEOCHALLENGE = True: the supplied 10-band, 20 m GeoTIFFs of the challenge, for example
  FirstPoint_PreFire_02_20260206.tif and FirstPoint_PostFire_02_20260221.tif. The notebook keeps
  the bands B2, B3, B4, B8A, B11 and B12 and averages them to the 30 m grid that the ENVI tool
  makes for these files (DN 0 is no data). These files have no DN offset: set DN_OFFSET = 0.
Put the release files of the model in models/ (the .onnx file and its _preprocessor.py and
_postprocessor.py). This notebook runs one tile pass and a plain 0.5 threshold. The ENVI tool also
blends a second, shifted tile pass and cleans up the perimeter, so its map can differ a little.
"""

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import importlib.util
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import onnxruntime as ort
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject

    from burnmap.envi import tiles

    return Path, Resampling, from_origin, importlib, np, ort, plt, rasterio, reproject, tiles


@app.cell
def _(Path):
    # ---- Settings: change these -------------------------------------------------------------
    PRE_TIF = Path("data/pre_fire.tif")  # 6 bands: B2, B3, B4, B8A, B11, B12 (DN)
    POST_TIF = Path("data/post_fire.tif")  # same grid as PRE_TIF
    # True: PRE_TIF and POST_TIF are the supplied 10-band, 20 m files of the challenge (DN offset 0)
    GEOCHALLENGE = False
    MODEL = "AgniLine_CNN_v1.0.0"  # or "AgniLine_ViT_v1.0.0" (slower on a CPU)
    MODELS_DIR = Path("models")
    # -1000: Sentinel-2 L2A, processing baseline 04.00 or later; 0: HLS and the GeoChallenge files
    DN_OFFSET = -1000
    CLOUD_MASK = "none"  # "none" or "brightness" (this notebook has no QA layer)
    THRESHOLD = 0.5
    OUT_DIR = Path("output")
    DEVICE = "auto"  # "auto": an NVIDIA GPU when ONNX Runtime can use one, else the CPU; "cpu"
    return (
        CLOUD_MASK, DEVICE, DN_OFFSET, GEOCHALLENGE, MODEL, MODELS_DIR, OUT_DIR, POST_TIF, PRE_TIF,
        THRESHOLD,
    )  # fmt: skip


@app.cell
def _(DN_OFFSET, GEOCHALLENGE, POST_TIF, PRE_TIF, Resampling, from_origin, np, rasterio, reproject):
    # Read the two images and stack them as the ENVI tool does: pre, post, one QA band per date.
    if GEOCHALLENGE and DN_OFFSET != 0:
        raise ValueError(f"DN_OFFSET is {DN_OFFSET}: the GeoChallenge files have no DN offset, "
                         "so set DN_OFFSET = 0")  # fmt: skip

    def read(path):
        """The 6 bands B2, B3, B4, B8A, B11, B12 as DN, and the profile of their grid."""
        with rasterio.open(path) as src:
            if not GEOCHALLENGE:
                return src.read(), src.profile
            if src.count != 10:
                raise ValueError(f"{path} has {src.count} bands: a GeoChallenge file has 10")
            dn = src.read([1, 2, 3, 8, 9, 10])  # B2, B3, B4, B8A, B11, B12 of the 10 bands
            crs, transform, (west, south, east, north) = src.crs, src.transform, src.bounds
        # As the ENVI tool: a 30 m grid whose edges are the file edges, moved out to multiples of
        # 30 m, and the area average of the DN. DN 0 in one band is no data in all bands.
        x0, x1 = np.floor(west / 30) * 30, np.ceil(east / 30) * 30
        y0, y1 = np.floor(south / 30) * 30, np.ceil(north / 30) * 30
        profile = {"driver": "GTiff", "crs": crs, "transform": from_origin(x0, y1, 30, 30),
                   "width": round((x1 - x0) / 30), "height": round((y1 - y0) / 30), "count": 6,
                   "dtype": dn.dtype.name, "nodata": 0}  # fmt: skip
        dn[:, (dn == 0).any(axis=0)] = 0
        out = np.zeros((6, profile["height"], profile["width"]), dtype=dn.dtype)
        reproject(dn, out, src_transform=transform, src_crs=crs, src_nodata=0,
                  dst_transform=profile["transform"], dst_crs=crs, dst_nodata=0,
                  resampling=Resampling.average)  # fmt: skip
        return out, profile

    (pre, profile), (post, post_profile) = read(PRE_TIF), read(POST_TIF)
    if any(post_profile[key] != profile[key] for key in ("crs", "transform", "width", "height")):
        raise ValueError("the two images are not on the same grid")
    if pre.shape[0] != 6 or post.shape[0] != 6:
        raise ValueError("each image needs 6 bands: B2, B3, B4, B8A, B11, B12 (for the supplied "
                         "10-band files of the challenge, set GEOCHALLENGE = True)")  # fmt: skip
    pixel = (profile["transform"].a, -profile["transform"].e)
    if not np.allclose(pixel, 30):
        raise ValueError(f"the pixels are {pixel[0]:g} m x {pixel[1]:g} m, but the model needs "
                         "30 m pixels (for the supplied 20 m files of the challenge, set "
                         "GEOCHALLENGE = True)")  # fmt: skip
    qa = np.zeros((2, *pre.shape[1:]), dtype=np.int32)
    stack = np.concatenate([pre, post, qa]).astype(np.int32)
    print(f"stack {stack.shape}, CRS {profile['crs']}, pixels {pixel[0]:g} m")
    return post, pre, profile, stack


@app.cell
def _(CLOUD_MASK, DEVICE, DN_OFFSET, MODEL, MODELS_DIR, importlib, np, ort, stack, tiles):
    # Run the model: the ENVI preprocessor, the ONNX model on 512 px tiles, the postprocessor.
    def load(name):
        spec = importlib.util.spec_from_file_location(name, MODELS_DIR / f"{MODEL}_{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    pre_mod, post_mod = load("preprocessor"), load("postprocessor")
    meta = {"tile_info": []}
    for date in ("pre", "post"):
        meta[f"boa_offset_{date}"] = DN_OFFSET
        meta[f"cloud_mask_{date}"] = CLOUD_MASK
    shared = {}
    chip = np.ascontiguousarray(stack.transpose(1, 2, 0))[np.newaxis]
    (x,) = pre_mod.preprocessor([chip], meta, shared)
    x, nodata = x[0], shared["nodata_mask"][0]

    # The GPU build of ONNX Runtime has the CUDA provider. It needs the CUDA and cuDNN libraries:
    # PyTorch with CUDA brings them, and importing torch first loads them.
    _providers = ["CPUExecutionProvider"]
    if DEVICE == "auto" and "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            import torch as _torch  # noqa: F401
        except ImportError:
            pass
        _providers.insert(0, "CUDAExecutionProvider")
    session = ort.InferenceSession(str(MODELS_DIR / f"{MODEL}.onnx"), providers=_providers)
    print(f"ONNX Runtime {ort.__version__}: {MODEL} runs on {session.get_providers()[0]}")
    name_in, name_out = session.get_inputs()[0].name, session.get_outputs()[0].name

    def predict_tiles(batch):
        return np.stack([session.run([name_out], {name_in: t[np.newaxis]})[0][0, 0]
                         for t in batch.astype(np.float32)])  # fmt: skip

    logit = tiles.predict_tool_rule(x, predict_tiles, 512, 64, 1)
    (bands,) = post_mod.postprocessor([logit[np.newaxis, np.newaxis]], {},
                                      {"nodata_mask": nodata[np.newaxis]})  # fmt: skip
    probability = np.where(nodata, np.nan, bands[0, :, :, 1]).astype(np.float32)
    return nodata, probability


@app.cell
def _(THRESHOLD, nodata, np, probability, profile):
    burned = (probability >= THRESHOLD) & ~nodata
    pixel_m2 = abs(profile["transform"].a * profile["transform"].e)
    print(f"burned pixels: {int(burned.sum()):,}; area: {burned.sum() * pixel_m2 / 1e4:,.0f} ha")
    return (burned,)


@app.cell
def _(burned, np, plt, post, pre, probability, profile):
    # Simple figures: false colour (B12, B8A, B4) before and after, probability, burned map.
    def rgb(img):
        bands = img[[5, 3, 2]].astype(float)
        nd = profile.get("nodata")
        if nd is not None:
            bands[:, (img == nd).any(0)] = np.nan  # no-data pixels stay blank
        lo, hi = np.nanpercentile(bands, [2, 98])
        return np.clip((bands - lo) / (hi - lo), 0, 1).transpose(1, 2, 0)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    for ax, img, title in [(axes[0], rgb(pre), "Pre-fire"), (axes[1], rgb(post), "Post-fire")]:
        ax.imshow(img)
        ax.set_title(title)
    im = axes[2].imshow(probability, cmap="viridis", vmin=0, vmax=1)
    axes[2].set_title("Burn probability")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    axes[3].imshow(burned, cmap="gray")
    axes[3].set_title("Burned (p ≥ threshold)")
    for ax in axes:
        ax.set_axis_off()
    fig.tight_layout()
    fig  # noqa: B018 (marimo shows the last expression)
    return


@app.cell
def _(OUT_DIR, burned, nodata, np, probability, profile, rasterio):
    # Export: burn probability (float32, nodata -1) and classification (byte: 0, 1; 255 nodata).
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = {**profile, "count": 1, "compress": "deflate"}
    with rasterio.open(OUT_DIR / "burn_probability.tif", "w",
                       **{**base, "dtype": "float32", "nodata": -1.0}) as dst:  # fmt: skip
        dst.write(np.where(nodata, -1.0, probability).astype(np.float32), 1)
    with rasterio.open(OUT_DIR / "burn_class.tif", "w",
                       **{**base, "dtype": "uint8", "nodata": 255}) as dst:  # fmt: skip
        dst.write(np.where(nodata, 255, burned).astype(np.uint8), 1)
    print(f"written to {OUT_DIR.resolve()}")
    return


if __name__ == "__main__":
    app.run()

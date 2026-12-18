"""ENVI preprocessor of the burnmap model.

ENVI calls preprocessor() one time for each chip, before the model runs.
This file runs in the ENVI sandbox. It imports only modules that the sandbox allows (numpy).

Input: data[0] with shape [1, ROWS, COLUMNS, 14]:
- bands 0 to 5: the pre-fire image; bands 6 to 11: the post-fire image. DN of Sentinel-2 L2A
  (also the supplied GeoChallenge GeoTIFFs) or of HLS v2.0 (S30 or L30); the two dates may come
  from different products. The band order of each image is blue, green, red, nir (narrow),
  swir16, swir22: Sentinel-2 and HLS S30 B02, B03, B04, B8A, B11, B12; HLS L30 B02, B03, B04,
  B05, B06, B07.
- band 12: the QA band of the pre-fire image; band 13: the QA band of the post-fire image. The
  scene classification (SCL) for Sentinel-2 L2A, Fmask for HLS, or any value when the image has
  no QA band. QA bands reach the 30 m grid by nearest neighbour, never by average.

The raster must have NO data ignore value. ENVI 6.3 + Deep Learning Runtime 4.0.1 sets the
output of every pixel where ANY band equals the data ignore value to (0, 0), after the
postprocessor; the QA bands hold 0 for valid pixels (Fmask 0 is clear), so a data ignore value
of 0 would erase valid pixels. Nodata is found here, from the DN values (step 1). When the two
dates come from different products, use an int32 or float32 raster: uint16 cannot hold negative
HLS values and int16 cannot hold Sentinel-2 DN above 32767.

Output: one array with shape [1, 12, ROWS, COLUMNS], float32, standardized reflectance.

Two metadata keys per date are required (ENVI's INPUT_METADATA): boa_offset_<date> and
cloud_mask_<date>, with <date> pre and post. A missing key or a value that is not allowed is
refused, because each one would change pixels with no other sign of an error.

Steps for each image (date):
1. A pixel is nodata when one of its 6 bands is not a finite number or is one of the DN nodata
   values in CONSTANTS["dn_nodata"]: 0 (Sentinel-2 L2A, supplied GeoTIFFs) and -9999 (HLS).
   Sentinel-2 DN is never negative. An HLS band with reflectance exactly 0 also becomes nodata.
2. stored = round(DN + offset), offset = metadata["boa_offset_<date>"]. The offset is ADDED to
   the DN: -1000 for Sentinel-2 L2A with processing baseline 04.00 or later; 0 for HLS, the
   supplied GeoChallenge GeoTIFFs and older baselines. Only the values in
   CONSTANTS["dn_offsets"] are accepted. The key "boa_offset" (with no date)
   is refused.
3. A pixel is also nodata when stored is above STORED_MAX or not above STORED_MIN. The
   training data cannot hold such values, so the model never saw them.
4. Clouds become nodata, with the rule of the training pipeline (burnmap.imagery.masks) that
   metadata["cloud_mask_<date>"] names:
   - "scl": SCL classes in CONSTANTS["scl"]["invalid"], dilated by CONSTANTS["scl"]["dilate_px"]
     pixels (square window; outside the chip counts as clear);
   - "fmask": the Fmask fill value, the bits in CONSTANTS["fmask"]["invalid_bits"] (cloud,
     adjacent to cloud, snow), and aerosol level CONSTANTS["fmask"]["invalid_aerosol_level"];
   - "brightness": no QA band (the supplied GeoTIFFs): blue reflectance above
     CONSTANTS["brightness"]["max"];
   - "none": the image is already masked; the QA band is not read.
5. reflectance = SCALE * stored. There is no clip at zero.
6. z = (reflectance - MEAN) / SD for each band.
7. Nodata pixels get the value FILL (0) in all 6 bands of that image.

ENVI's ConfigureOnnxModel task tests the scripts with a random uint8 chip and a metadata
dictionary that holds only the keys "inputs" and "outputs" (ENVI 6.3 with Deep Learning
Runtime 4.0.1). That test call uses offset 0 and cloud mask "none". A classification always
adds "tile_info" and ENVI's other keys, so a missing key there is still refused.

postprocessor() reads shared["nodata_mask"]: True where a pixel is nodata on one of the dates.

The constants below are not in this file in the repository. `burnmap.train.export` writes a
copy of this file next to the ONNX model, with the constants of the trained model in the
CONSTANTS block. Give that copy to the ENVI ConfigureOnnxModel task.
"""

import numpy as np

# BEGIN CONSTANTS (burnmap.train.export writes this block; do not edit it by hand)
CONSTANTS = None
# END CONSTANTS

NODATA_KEY = "nodata_mask"
OFFSET_KEY = "boa_offset_"  # followed by the name of the date: "pre" or "post"
CLOUD_KEY = "cloud_mask_"  # followed by the name of the date
SINGLE_DATE_KEY = "boa_offset"  # an offset key with no date; refused here
CONFIGURE_TEST_KEYS = {"inputs", "outputs"}  # the only keys of ConfigureOnnxModel's test call
CONFIGURE_TEST_CLOUD_MASK = "none"


def _is_configure_test(metadata):
    """True for ENVI's ConfigureOnnxModel test call: only the keys "inputs" and "outputs"."""
    return isinstance(metadata, dict) and bool(metadata) and set(metadata) <= CONFIGURE_TEST_KEYS


def _offset_help():
    keys = " and ".join(OFFSET_KEY + date for date in CONSTANTS["dates"])
    return (
        f"This model needs the metadata keys {keys}. Each offset is ADDED to the DN of its "
        f"image. Allowed values: {CONSTANTS['dn_offsets']} (-1000 for Sentinel-2 L2A with "
        "processing baseline 04.00 or later; 0 for HLS, the supplied GeoTIFFs and older "
        "baselines)."
    )


def _cloud_help():
    keys = " and ".join(CLOUD_KEY + date for date in CONSTANTS["dates"])
    return (
        f"This model needs the metadata keys {keys}, one of {CONSTANTS['cloud_masks']}: "
        "'scl' (Sentinel-2 L2A; its QA band holds the scene classification), 'fmask' (HLS; its "
        "QA band holds Fmask), 'brightness' (no QA band, as in the supplied GeoTIFFs), 'none' "
        "(the image is already masked)."
    )


def _offset(metadata, date):
    """DN offset of one date from the ENVI metadata. Every error names the keys and values."""
    if not isinstance(metadata, dict):
        raise ValueError(f"No metadata dictionary. {_offset_help()}")
    if SINGLE_DATE_KEY in metadata:
        raise ValueError(
            f"The metadata has the key {SINGLE_DATE_KEY!r}, with no date (a positive "
            f"value that is subtracted). It is not used by this model. {_offset_help()}"
        )
    key = OFFSET_KEY + date
    if key not in metadata or metadata[key] is None:
        raise ValueError(f"The metadata has no {key}. {_offset_help()}")
    value = metadata[key]
    try:
        offset = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} = {value!r} is not a number. {_offset_help()}") from None
    if offset not in [float(v) for v in CONSTANTS["dn_offsets"]]:
        raise ValueError(f"{key} = {value!r} is not an allowed offset. {_offset_help()}")
    return offset


def _cloud_mask(metadata, date):
    """Cloud mask rule of one date from the ENVI metadata."""
    key = CLOUD_KEY + date
    if key not in metadata or metadata[key] is None:
        raise ValueError(f"The metadata has no {key}. {_cloud_help()}")
    value = metadata[key]
    if not isinstance(value, str) or value.strip().lower() not in CONSTANTS["cloud_masks"]:
        raise ValueError(f"{key} = {value!r} is not an allowed cloud mask. {_cloud_help()}")
    return value.strip().lower()


def _dilate(mask, pixels):
    """Binary dilation of (1, ROWS, COLUMNS) by `pixels` with a square window. Pixels outside
    the chip count as False, as in scipy.ndimage.binary_dilation (border_value 0)."""
    if pixels <= 0:
        return mask
    rows, columns = mask.shape[1], mask.shape[2]
    padded = np.zeros((1, rows + 2 * pixels, columns + 2 * pixels), dtype=bool)
    padded[:, pixels : pixels + rows, pixels : pixels + columns] = mask
    out = np.zeros_like(mask)
    for dr in range(2 * pixels + 1):
        for dc in range(2 * pixels + 1):
            out |= padded[:, dr : dr + rows, dc : dc + columns]
    return out


def _clouds(rule, qa, reflectance):
    """(1, ROWS, COLUMNS) bool: cloud pixels of one date under `rule` (step 4)."""
    if rule == "none":
        return np.zeros(qa.shape, dtype=bool)
    if rule == "brightness":
        cfg = CONSTANTS["brightness"]
        with np.errstate(invalid="ignore"):
            return reflectance[..., int(cfg["band"])] > float(cfg["max"])
    finite = np.isfinite(qa)
    code = np.where(finite, np.rint(np.where(finite, qa, 0)), 0).astype(np.int64)
    if rule == "scl":
        cfg = CONSTANTS["scl"]
        return _dilate(np.isin(code, cfg["invalid"]) | ~finite, int(cfg["dilate_px"]))
    cfg = CONSTANTS["fmask"]  # rule == "fmask"
    bad = (code == int(cfg["fill"])) | ~finite
    for bit in cfg["invalid_bits"]:
        bad |= ((code >> int(bit)) & 1) == 1
    low, high = (int(b) for b in cfg["aerosol_bits"])
    level = (((code >> high) & 1) << 1) | ((code >> low) & 1)
    return bad | (level == int(cfg["invalid_aerosol_level"]))


def preprocessor(data, metadata, shared, **kwargs):
    """Convert one ENVI chip [1, ROWS, COLUMNS, 14] to the model input [1, 12, ROWS, COLUMNS]."""
    if CONSTANTS is None:
        raise ValueError(
            "This preprocessor has no constants. Use the copy that burnmap.train.export writes "
            "next to the ONNX model."
        )
    dates = list(CONSTANTS["dates"])
    mean = np.asarray(CONSTANTS["mean"], dtype=np.float64)
    sd = np.asarray(CONSTANTS["sd"], dtype=np.float64)
    bands = mean.size
    channels = (bands + 1) * len(dates)  # 6 bands per date, then one QA band per date
    chip = np.asarray(data[0], dtype=np.float64)
    if chip.ndim != 4 or chip.shape[0] != 1 or chip.shape[3] != channels:
        raise ValueError(
            f"The chip has shape {chip.shape}. The model needs [1, ROWS, COLUMNS, {channels}]: "
            f"{bands} bands for each of {dates}, then one QA band for each date."
        )
    if _is_configure_test(metadata):
        offsets = [0.0] * len(dates)
        rules = [CONFIGURE_TEST_CLOUD_MASK] * len(dates)
    else:
        offsets = [_offset(metadata, date) for date in dates]  # every offset before any mask
        rules = [_cloud_mask(metadata, date) for date in dates]
    rows, columns = chip.shape[1], chip.shape[2]
    x = np.empty((1, bands * len(dates), rows, columns), dtype=np.float32)
    nodata = np.zeros((1, rows, columns), dtype=bool)
    for index in range(len(dates)):
        dn = chip[..., index * bands : (index + 1) * bands]
        qa = chip[..., bands * len(dates) + index]
        stored = np.rint(dn + offsets[index])
        bad = (
            ~np.isfinite(dn)
            | np.isin(dn, CONSTANTS["dn_nodata"])
            | (stored > CONSTANTS["stored_max"])
            | (stored <= CONSTANTS["stored_min"])
        ).any(axis=-1)
        reflectance = stored * CONSTANTS["scale"]
        bad |= _clouds(rules[index], qa, reflectance)
        z = (reflectance - mean) / sd
        z[bad] = CONSTANTS["fill"]
        x[:, index * bands : (index + 1) * bands] = z.transpose(0, 3, 1, 2)
        nodata |= bad
    if isinstance(shared, dict):
        shared[NODATA_KEY] = nodata
    return [np.ascontiguousarray(x)]

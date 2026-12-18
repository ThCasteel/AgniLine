"""Python helper of the ENVI tool "AgniLine Burn Perimeter" (docs/ENVI_TOOL.md).

The IDL shell `burnmap_perimeter.pro` calls these functions through the IDL-Python bridge. The
file runs in ENVI's embedded Python (CPython 3.14, numpy 2.5) and in the project environment
(Python 3.12). It imports only the standard library and numpy: no burnmap module, no scipy.

Units and conventions:
- The model grid is metres in one WGS 84 / UTM north CRS, given by its EPSG code (EPSG:326zz,
  for example 32617, UTM zone 17N; `utm_check`). Grids are north up. No distance or area is
  measured in longitude and latitude. An input raster in another CRS is prepared for that grid
  (`crs_plan`): UTM north of the grid zone as it is, UTM south (EPSG:327zz) by a new label
  (northing - 10,000,000 m, no resampling), any other CRS by conversion (`regrid_strip`,
  `sample_nearest`; the IDL routine transforms the coordinates with ENVI).
- Wavelengths are micrometres. A wavelength above 100 is read as nanometres and divided by 1000.
- Arrays are numpy arrays in band, row, column order. Values are product DN (no offset applied),
  or reflectance that `prepare_dn` converts to DN = round(rho / reflectance_scale).
  An IDL array [columns, rows, bands] arrives as (bands, rows, columns), and [columns, rows]
  as (rows, columns).
- A grid is a dict {"epsg", "x0", "y1", "res", "width", "height"}: x0 is the west edge and y1
  the north edge in metres, res the pixel size in metres, width and height in pixels.
- A source georeference is a dict {"epsg", "x0", "y1", "dx", "dy"}: the west edge and the north
  edge of the raster in metres, and the pixel width and pixel height in metres (both positive).
- A footprint is a dict {"epsg", "west", "south", "east", "north"} in metres.

Configuration: `burnmap_envi.json` next to this file, written by `burnmap.envi.deploy` from
configs/ (ENVI's Python has no YAML reader). No value in this file is a parameter; every value
comes from these keys:
- `res_m`: pixel size of the model grid in metres (configs/data_v1.yaml grid.res_m).
- `threshold`: burned where p >= threshold (configs/train_v1.yaml threshold).
- `evaluator`: the clean-up of the gate evaluator (configs/train_v1.yaml evaluator):
  `majority_window_px`, `majority_min`, `min_component_px`, `connectivity` (4 or 8), and
  `simplify_m`, the Douglas-Peucker tolerance of the perimeter in metres.
- `roles`: the band order of one date, [blue, green, red, nir, swir16, swir22]
  (configs/data_v1.yaml bands).
- `dates`: the names of the two dates, [pre, post] (configs/train_v1.yaml input.order). The
  INPUT_METADATA keys are boa_offset_<date> and cloud_mask_<date>.
- `products`: configs/envi_v1.yaml tool.products, the product drop-down list: one entry per
  product of the tool (the keys `hls_s30`, `s2l2a` and `hls_l30`, in the order of the list), with
  `label`, `family` (the two dates must have one family), `band_names` (per role, the accepted
  band names), `boa_offset` ("auto": the tool finds it; or the DN offset of the product) and `qa`
  (the QA layer type that the product needs: "scl" or "fmask"). The input kind, the BOA offset
  of "auto" and the QA raster are detected (Input detection, below).
- `offset_rule`: the data rule of the BOA offset (configs/envi_v1.yaml tool.offset_rule):
  `no_offset_max_dn` and `offset_range_dn` [low, high] (the 1st percentile of the blue DN on the
  valid, QA-clear grid pixels) and `date_check` ("yyyy-mm-dd"; a cross-check that can only
  stop). `s2l2a_offset`: `offset_dn` (-1000) and `baseline` (4.0) of Sentinel-2 L2A
  (configs/data_v1.yaml s2l2a.offset_dn and offset_baseline).
- `reflectance_p99_max`: a floating raster whose valid 99th percentile is at most this value is
  reflectance (unitless; configs/envi_v1.yaml). `reflectance_scale`: reflectance per DN
  (configs/data_v1.yaml conventions.reflectance.scale, 1e-4).
- `qa_rules`: the cloud rules of the QA layers for the data rule (configs/data_v1.yaml):
  `scl_invalid`, `fmask_fill`, `fmask_bits`, `fmask_invalid_bits`,
  `fmask_invalid_aerosol_level`.
- `reproject`: `subgrid_k` (the sub-grid of a converted raster has pixels of res_m / k) and
  `densify_points` (points per footprint edge); configs/envi_v1.yaml tool.reproject.
- `advanced`: the Advanced options (configs/envi_v1.yaml tool.advanced): `boa_offsets` (labels:
  the first is "Automatic", the others are DN offsets), `cloud_masks` ({label: preprocessor
  rule or null for "Automatic"}), `tile_blends` ({label: tile blend method}) and
  `save_model_input` (the default).
- `wavelength_um`: per role, [low, high] in micrometres (configs/envi_v1.yaml
  tool.wavelength_um). Used when no band name matches.
- `dn_nodata`: the DN nodata values of the preprocessor constants (-9999 for HLS, 0 for
  Sentinel-2 and the supplied GeoTIFFs; burnmap.train.export.envi_constants).
- `dn_nodata_out`: DN of a grid pixel without a valid source pixel (configs/envi_v1.yaml
  tool.dn_nodata_out).
- `qa_fill`: QA band value of a date without a QA raster (configs/envi_v1.yaml tool.qa_fill).
- `cloud_masks`: the values that the preprocessor accepts in cloud_mask_<date> (preprocessor
  constants: brightness, fmask, none, scl).
- `cloud_mask_no_qa`: the cloud rule of a date without a QA raster (brightness).
- `class_names`: the model classes [unburned, burned] (configs/envi_v1.yaml model.class_names).
  Class value 1 (class_names[1]) is burned.
- `revision`: the task revision (configs/envi_v1.yaml tool.revision), written into the perimeter.
  `task_name` and `display_name` (tool.task_name, tool.display_name): with `revision`, the
  software item of the output metadata.
- `default_product`: the product of a date when the user selects none (a key of `products`).
- `perimeter_decimals`: decimals of the longitude and latitude in the perimeter file.
- `output`: `class_nodata` (classification value without observation, not a class value),
  `probability_nodata` (probability value without observation, outside [0, 1]), `band_names`
  (the band name of the classification and of the probability), `probability_color_table` (the
  256 [red, green, blue] entries, 0 to 255, of the ENVI colour table of the probability, which
  burnmap.envi.deploy computes with matplotlib from output.probability_colormap),
  `probability_stretch` ([low, high] of the linear ENVI default stretch of the probability, p
  unitless) and `producer` (the producer item of the output metadata).
- `utm`: `epsg_min`, `epsg_max` (the WGS 84 / UTM north EPSG codes) and `zones`: per EPSG code
  (a string), `central_meridian_deg`, `scale_factor`, `false_easting_m`, `false_northing_m`,
  `conversion_code` (the EPSG code of the map projection of the zone, for example 16017 for UTM
  zone 17N; the value of the GeoTIFF ProjectionGeoKey) and `wkt`, the OGC WKT 1 definition of
  the code (read with pyproj from the EPSG definitions by burnmap.envi.deploy).
- `wgs84_wkt`: the OGC WKT 1 definition of EPSG:4326 (pyproj). The GeoPackage needs its row.
- `ellipsoid`: `name`, `semi_major_m`, `inverse_flattening` (WGS 84, from pyproj).
- `models`: configs/envi_v1.yaml tool.models, the installed models in the order of the MODEL
  drop-down list. Per model key, `label` (the text in the list) and `file` (a file name in the
  task folder). `default_model`: the model when MODEL is not set (a key of `models`).
- `gpkg`: the layout of the perimeter GeoPackage (burnmap.envi.deploy.gpkg_layout). `layer`:
  the name of the feature table (the name of the perimeter layers of the pipeline,
  burnmap.data.examples.PERIMETER_LAYER); `fid_column` and `geometry_column` (the names that
  GDAL writes); `geometry_type` (POLYGON: one polygon for each feature); `fields`: a list of
  {"name", "type"} objects in table order (an object {name: type} is also accepted). The names
  are the perimeter properties `class_name` (TEXT), `area_m2` (REAL or DOUBLE) and `pixels`
  (INTEGER or INT); each must be there once.
- `cog`: the COG settings of the IDL routine (`compress`, `blocksize`, `overview_resampling` with
  `classification` and `probability`). This file only checks that they are there.
- `classify` (`cuda_device_id`, `enhance_display`, `visual_rgb`; configs/envi_v1.yaml classify)
  and `class_colors` (configs/envi_v1.yaml model.class_colors): read only by the IDL routine.
  This file only checks that they are there.
- `tile_px`: the model tile T in pixels (configs/train_v1.yaml export.input_shape[2], equal to
  selection.tile_px). `tile_overlap_px`: the tile overlap m in pixels (selection.margin_px).
  These are the IMAGE_WIDTH and TILE_OVERLAP that burnmap.envi.run gives ConfigureOnnxModel.
  Integers, with tile_px >= 3 * tile_overlap_px (the tile pad needs it). Used by `tile_pad`.
- `tile_blend`: `method` ("none" or "c2e") and `shift_px` (configs/inference_v1.yaml tile_blend,
  checked by burnmap.envi.deploy with burnmap.train.tiling.check_blend; `tile_blend`).

Tile pad (`tile_pad`, `build_stack` with `pad`, `pad_stack`). ENVI's
DeepLearningPixelClassification starts the last patch of an axis of N px at N - S, with the
stride S = T - 2m (the kept centre of a tile). The pipeline (burnmap.train.tiling: the gates and
the OOF scores) starts it at (K - 1) * S, K = ceil(N / S), with reflect padding. The tool
therefore pads the 14-band int32 stack before ENVI tiles it, per axis: Q = 0 px when
N % S == 0, else Q = K * S - N + S px, at the bottom (rows) and the right (columns) only, with
numpy "reflect" over all 14 bands (DN and QA) in one step, in DN space, and with no data ignore
value. The padded axis has (K + 1) * S px: ENVI's patches that write original pixels then start
at k * S with the same tile inputs as the pipeline's, and ENVI's last patch writes only pad
pixels. The top and the left get no pad, so the tie point and the pixel size do not change and
every output keeps the input grid. The IDL routine crops the class activations to the input rows
and columns BEFORE `classification` and `probability`: pad pixels never enter the clean-up or
the perimeter. The tile pad needs S >= m (tile_px >= 3 * tile_overlap_px), and the model's tile and
overlap must equal tile_px and tile_overlap_px. Emulated (burnmap.envi.tiles with ONNX Runtime
CPU): bit-equal to the pipeline on every original pixel. Run in ENVI 6.3 on CPU: the probability
is bit-equal to that emulation on every observed pixel (First Point, also with one axis of 384 px;
ROSE and OWYHEE). With an SCL QA band ENVI can dilate the clouds per chip; the pad does not
change that (not tested in ENVI: the SCL rasters of these runs mask nothing).

Tile blend c2e (`tile_blend`, `tile_shifts`, `build_stack` with `shift`, `blend_passes`;
configs/inference_v1.yaml tile_blend; the same rule as
burnmap.train.tiling.predict_whole_fire_c2e). One pass of the tile rule has hard seams every
S px. With method c2e the tool runs the model twice (method none: once, the first pass only): on
the stack with the tile pad (L_now) and on the stack with a numpy "reflect" pad of
h = shift_px = S / 2 px at the top and the left, then the tile pad of that size (L_shift,
cropped to rows and columns [h, h + H) x [h, h + W)). The tile pad makes each pass equal to
burnmap.train.tiling.predict_whole_fire of its input, so L_shift is
predict_whole_fire(np.pad(x, ((0, 0), (h, 0), (h, 0)), "reflect"))[h:h + H, h:h + W]. ENVI
gives only the postprocessor's class bands, so each pass's logit is rebuilt as log(burned) -
log(unburned) in float64 (`class_logit`). The blend, per row i and column j with a(k) =
sin(pi * ((k % S) + 0.5) / S) ** 2: w = a(i) a(j) / (a(i) a(j) + (1 - a(i)) (1 - a(j)))
(`blend_weights`), L = w * L_now + (1 - w) * L_shift in float64, then float32, then the
postprocessor formula (half = tanh(0.5 * L), unburned = 0.5 (1 - half), burned = 0.5 (1 + half),
float32). A pixel has no observation only when both passes give exactly (1, 0). For c2e the
tool needs an even S (`tile_blend`). The pipeline uses the same rule on the raw logits; the
rebuilt logits differ from them by float32 rounding of the class bands (about 1 float32 ulp in
p; measured 5.96e-08 and no class change on First Point, ROSE and OWYHEE).

Area average: `average_to_grid` gives, bit for bit, the result of GDAL's warper with resampling
"average" (rasterio.warp.reproject, GDAL 3.12.2), the resampling of the training pipeline
(burnmap.imagery.local.read_dn_on_grid). That is not a plain area average. GDAL's rules (from
gdalwarpkernel.cpp and gdalwarpoperation.cpp, each one checked against rasterio):
1. The source coordinates of the target pixel edges use GDAL's arithmetic: the target
   geotransform, then the inverse source geotransform.
2. The source pixels of a target pixel run from floor(lo + 1e-10) to ceil(hi - 1e-10), clamped
   to the source, at least one pixel. Per axis, the first and the last pixel have the weight of
   their fractional overlap and the others 1; the weight of a pixel is the product of its row
   and column weights. The clamp keeps the overhang: when a target pixel extends past the first
   or the last source row or column, that row or column gets the weight 1 + overhang (in
   source pixels). A target pixel that only touches the west or north edge of the source gets
   the value of the edge pixel.
3. The mean is GDAL's running weighted mean, mean += w / sum_w * (value - mean), row by row
   and column by column.
4. A target pixel stays nodata when one of its edges is more than 2 * max(1, ceil(1 / scale))
   source pixels outside the source window (scale: target pixels per source pixel; window and
   scale as GDAL computes them for the whole grid in one chunk). A target_grid grid extends
   less than one pixel past the source, so the rule applies only to grids of a few pixels.
5. The mean is rounded half up (floor(mean + 0.5)). A valid mean that rounds to `nodata_out`
   moves one step away from it (GDAL's AvoidNoData for the output type of the pipeline, the
   input dtype): +1 when nodata_out is the lowest value of that dtype (0 for uint16), else -1
   (0 becomes -1 for int16). With one band this applies per pixel; with several bands only
   where every band rounds to nodata_out, and then to every band.
Not reproduced: GDAL's refined scale for grids with a pixel aspect above 100 (dfYScale /
dfXScale > 100).

Input detection. The user picks the product per date (the labels of cfg["products"]: Sentinel-2
HLS, Sentinel-2 Level-2A, Landsat HLS); the rest is found:
- Kind (`detect_kind`). Positive evidence first: Landsat Collection 2 Level-2 (product IDs,
  SR_B files, an MTL open) and Landsat 4 to 7 always stop (use HLS v2.0 L30, product
  hls_l30); Sentinel-2 Level-1C (MTD_MSIL1C.xml, also next to the raster with its tile and
  time, a MSIL1C product name, a band file name without the resolution suffix) always stops
  (top-of-atmosphere reflectance). Then the evidence of a kind: HLS.S30 or HLS.L30 file names
  (`hls_s30`, `hls_l30`); a Sentinel-2 L2A product (`s2l2a`: a SAFE opened by MTD_MSIL2A.xml, a
  MSIL2A product name in the file or folder names, the band files of a product with the
  resolution suffix, ENVI's SCL raster of a SAFE, the GeoTIFF item BOA_OFFSET of the field-test
  stacks); the GeoChallenge layout (`geochallenge`: the ten bands B2 ... B12, uint16, no product
  items); the L30 bands B02 to B07 at 30 m and no B08, B8, B8A or B12 (`hls_l30`). Evidence of a
  kind that the chosen product does not take stops the run and names the product to set.
  Without evidence the choice is trusted (the data rule is the veto, below): product s2l2a
  gives `s2_reflectance` for floating bands (for example ENVI's Radiometric Calibration), else
  `s2l2a`; product hls_s30 gives `hls_s30`;
  product hls_l30 needs evidence (a positive match) and stops without it. The products take the
  kinds: s2l2a -> s2l2a, geochallenge, s2_reflectance; hls_s30 -> hls_s30; hls_l30 -> hls_l30.
  The two dates must have one product family (`check_pair`: cfg["products"][key]["family"]).
- BOA offset of a product with a fixed boa_offset (HLS: 0): that value, no metadata chain; the
  data state and the data rule (below) are a veto: a value that differs stops the run (the data
  look like Sentinel-2 Level-2A with the -1000 DN offset). An Advanced offset wins, with the
  warning rule below.
- BOA offset of a product with boa_offset "auto" per date (`offset_evidence`, `decide_date`).
  The data state first: a valid DN
  below 0 or reflectance means that the offset is already applied (0); a metadata rule that
  says -1000 then stops. Then the metadata, in this order: (1) ENVI's reflectance offset and gain
  of the bands, (2) the GeoTIFF items BOA_OFFSET or PROCESSING_BASELINE (TIFF tag 42112), (3) a
  MTD_MSIL2A.xml next to the raster whose tile and time match the raster name, (4) the
  processing baseline Nxxyy of a Sentinel-2 product name, (5) HLS names and the GeoChallenge
  layout (0). Metadata rules that disagree stop. (6) The data rule: p1, the 1st percentile of
  the blue DN on the valid and QA-clear grid pixels: p1 <= no_offset_max_dn gives 0, p1 in
  offset_range_dn gives -1000, else no decision. When (6) decides another value than the
  metadata or the data state, the run stops. When only (6) decides, the acquisition date can
  stop the run (before date_check 0 is expected, from it -1000), never decide. Nothing decides:
  stop, with p1 and the Advanced option to set. An Advanced offset skips the chain; when the
  data rule or the data state gives the other value, a warning is recorded.
- Scene of a raster (`_scene`): the tile and the sensing time of its file name (Sentinel-2 or
  HLS); a part that the name does not have comes from the nearest folder above it with a
  Sentinel-2 L2A product name. ENVI opens every raster of a SAFE by its MTD_MSIL2A.xml, so the
  scene of such a raster is only in the name of its .SAFE folder.
- QA raster per date (`find_qa`): a raster that the user gives wins (recorded as found when the
  search finds the same raster and band, as after the dialog filled the field; a given raster of
  another scene than the bands of the date stops the run); else the first rule that finds one,
  among the rasters of the scene of the bands: (1) a band named SCL or Fmask in an input raster
  (not a band of a role), (2) an ENVI product raster SLC_Classification or with the SC_* class
  names, (3) a file next to the raster with the same tile and time (<tile>_<time>_SCL_20m.tif or
  .jp2 in the folder, ../R20m or a product folder; <granule>.Fmask.tif). Several candidates of
  that rule stop the run. A QA raster of another scene in the input is not used (warning). No
  QA raster: the bright-pixel rule. The QA type comes from the QA raster itself (SCL: the name
  or the SC_* class names, values 0 to 11; Fmask: the name); a type that is not the `qa` of the
  product stops the run. A grid pixel outside the QA raster gets a QA value that the cloud rule
  masks (`qa_outside`): it is never clear.
- Band groups (`select_bands`): among the name matches of a role, the finest pixel (in ground
  metres, `_ground_pixel`) wins, then the better name match, then the first raster; the same
  order for the wavelength fallback. Byte rasters (TCI, SCL, Fmask) give no band of a role.
  One scene per date (`plan_date`, `_date_scene`): the bands of a date come only from the scene
  of its first raster with a tile or a time (byte rasters excepted); rasters without tile and
  time fit every scene. No mosaic: a raster of another tile or time with bands of the product is
  not used and gives a warning, and so do two dates of different tiles (`crs_plan`). When the
  scene of the first raster does not have all six bands, the run stops.
- Data state of one date: all its bands are DN or all reflectance (`decide_date`); the nodata
  values of a raster are cfg["dn_nodata"] and its ENVI data ignore value (`raster_nodata`).
- CRS (`crs_plan`): the grid zone is the Advanced target zone, else the zone of the UTM inputs
  when they have one zone, else the zone of the centre of the common footprint
  (burnmap.data.grids.utm_epsg). A converted raster: its footprint, densified, goes through
  ENVI's ConvertMapToMap to the grid CRS (`densify_footprint`, `footprint_from_points`); its
  values go by nearest neighbour onto a sub-grid of res_m / subgrid_k aligned to the grid, in row
  strips, and then by area average to the grid (`regrid_strip`; nodata left out). On a raster in
  the grid CRS whose pixel edges fall on the sub-grid, this equals `average_to_grid` (GDAL's
  average) bit for bit wherever the grid pixel lies inside the raster. QA layers: nearest
  neighbour at the grid pixel centres (`sample_nearest`). Never bilinear or cubic.
- Every detection result and every Advanced option goes into the output metadata.

Output metadata (ENVI 6.3).
`output_metadata` makes the provenance items of a run once: producer, software, model (label and
file name) and model date, per date the base names of the rasters (never a folder), the QA
raster, the product label and the acquisition date with its source (`acquisition_date`), the
processing runtime and the UTC time of the run. The same items go into all four outputs:
- Each raster gets an ENVI header <stem>.hdr (`write_raster_sidecars`), because ENVI 6.3 ignores
  TIFF tags and GDAL metadata and reads a header next to a TIFF, and the header wins over the
  TIFF. The header has the layout of the TIFF and no map info (the TIFF keeps the georeference),
  the band name, the data ignore value, the classes, class names and class lookup
  (classification) or the colour table and the default stretch (probability), the acquisition
  time (the post-fire date; ENVI sets the raster TIME from it) and the items as custom fields:
  first the items of the raster (`raster_items`: grid CRS, pixel size in metres, value meaning),
  then those of the run. ENVI drops "description" for a TIFF with a header, so there is none.
  The header is ASCII (`_hdr_text`). `read_hdr` reads it back; `check_envi_metadata` compares the
  raster as ENVI opens it with the header.
- Each raster gets the same items (raster, then run) as GDAL dataset metadata in <name>.aux.xml,
  merged into the file that ExportRasterToCOG writes for the classification (its class names
  stay), and the band name as the band description.
- The GeoPackage gets them as GDAL metadata of the layer (gpkg_metadata and
  gpkg_metadata_reference, scope table, with the two gpkg_extensions rows of the metadata
  extension). No dataset scope: GDAL would then write <name>.gpkg.aux.xml next to the file when
  it reads the features. The GeoJSON gets them in its "agniline" member, and a
  top-level "description" sentence (GDAL: the layer DESCRIPTION).

Coordinate system of a raster without an EPSG code (`epsg_from_file`): ENVI gives COORD_SYS_CODE
0 for some WGS 84 / UTM GeoTIFFs (a user-defined CRS: "UTM_Zone_17_Northern_Hemisphere" on
"GCS_Unknown_datum_based_upon_the_WGS_84_ellipsoid", as HLS writes it). The WKT that ENVI gives
(OGC WKT 1 or ESRI WKT) gives the code when it is exactly WGS 84 / UTM north (326zz) or south
(327zz: the false northing + 10,000,000 m) (`epsg_from_wkt`): the values are compared with
`ellipsoid`, the zone values and the zone `wkt`. But ENVI 6.3 can give such a file the
hemisphere of another GeoTIFF without an EPSG code of the same zone number that the session
opened before (seen headless). So the GeoTIFF keys of the file itself must give the
same code (`epsg_from_geotiff`: read with struct, TIFF and BigTIFF). The code then goes through
`crs_plan` as any other code (UTM south is relabelled). A file that is not a GeoTIFF, and a
GeoTIFF without an EPSG code in another coordinate system, are refused: ENVI's WKT of such a
file is not trusted.

Perimeter (`write_perimeter`): the boundary of each connected region of burned pixels
(evaluator connectivity), on the pixel corners in the grid CRS. The polygons are those of
rasterio.features.shapes (GDAL 3.12 polygonizer) with the same connectivity: the same polygon
order, ring order, first vertex and direction, with vertices only where the boundary turns.
The rings are then simplified in the grid CRS (metres) with evaluator.simplify_m as GEOS 3.14
TopologyPreservingSimplifier does it (Douglas-Peucker with topology tests: no ring crosses or
touches another ring or itself, no ring jumps over another ring, each ring keeps 4 points or
more). The result equals shapely.MultiPolygon(<the GDAL polygons in their order>)
.simplify(simplify_m, preserve_topology=True) coordinate for coordinate when the grid corners
are whole metres (target_grid grids): the distances use GEOS's operations in GEOS's order, and
the tests of position are exact on the pixel corners. The gate evaluator simplifies after
unary_union, which can change the first vertex of a ring, so its result can differ slightly.
Longitude and latitude come from the inverse transverse Mercator projection of Karney (2011),
Krueger series to order n^6. The area of each polygon is the area on the ellipsoid with
geodesic edges between the vertices, as pyproj.Geod.geometry_area_perimeter gives it: Karney
(2013), equation 58, with the integrals of equations 8 and 59 by Gauss-Legendre quadrature
instead of the series.
The same trace and simplification also go into a GeoPackage 1.4 (`gpkg`): one feature per
polygon, in the same order, with the coordinates in metres in the grid CRS (not rounded).
- D. H. Douglas, T. K. Peucker (1973), Algorithms for the reduction of the number of points
  required to represent a digitized line or its caricature. Cartographica 10, 112-122.
- GEOS 3.14 (libgeos.org), src/simplify: TopologyPreservingSimplifier, TaggedLineString,
  TaggedLineStringSimplifier, ComponentJumpChecker; src/algorithm: Distance,
  RayCrossingCounter, LineIntersector. A port of JTS (M. Davis).
- C. F. F. Karney (2011), Transverse Mercator with an accuracy of a few nanometers. J. Geodesy
  85, 475-485. doi:10.1007/s00190-011-0445-3
- C. F. F. Karney (2013), Algorithms for geodesics. J. Geodesy 87, 43-55.
  doi:10.1007/s00190-012-0578-z
- OGC 12-128r19, GeoPackage Encoding Standard 1.4.0 (2024): clauses 1.1 (SQLite container),
  2.1 (features, geometry encoding), Annex C (table definition SQL).
- OGC 01-009, Coordinate Transformation Services 1.00, clause 7 (WKT 1).
- OGC 19-008r4, GeoTIFF Standard 1.1 (2019): GeoKey directory, GeoKey IDs and codes. TIFF 6.0
  (Adobe, 1992) and BigTIFF (libtiff.org): file header and image file directory.
"""

import datetime
import json
import math
import os
import re
import sqlite3
import struct
import unicodedata
import xml.etree.ElementTree as ET

import numpy as np

# GDAL's warp kernel tolerance (gdalwarpkernel.cpp, constexpr EPSILON = 1e-10): a source
# coordinate within 1e-10 pixel of a pixel edge counts as on the edge. The next three are also
# constants of GDAL 3.12 (gdalwarpoperation.cpp and gdalwarpkernel.cpp), not parameters:
# roundIfCloseEnough (1e-6 pixel), the full source width when the window covers more than 90 %
# of it, and the snap of the scale to 1 / n when 1 / scale is within 0.05 of an integer n.
_GDAL_EPSILON = 1e-10
_GDAL_ROUND_CLOSE = 1e-6
_GDAL_FULL_WINDOW = 0.9
_GDAL_SCALE_SNAP = 0.05
# Wavelength values above this are nanometres (no band of interest is above 100 micrometres).
_NANOMETRE_ABOVE = 100.0
_NM_PER_UM = 1000.0
# Target pixels per block of the area average: bounds the memory to about 100 MB.
_BLOCK_PIXELS = 1 << 20
_OFFSET_KEY = "boa_offset_"  # INPUT_METADATA key prefix (envi/burnmap_preprocessor.py)
_CLOUD_KEY = "cloud_mask_"
_TOKEN = re.compile(r"[A-Za-z0-9]+")

_REQUIRED = (
    "res_m",
    "threshold",
    "evaluator",
    "roles",
    "dates",
    "products",
    "wavelength_um",
    "dn_nodata",
    "dn_nodata_out",
    "qa_fill",
    "cloud_masks",
    "cloud_mask_no_qa",
    "class_names",
    "revision",
    "default_product",
    "perimeter_decimals",
    "output",
    "utm",
    "ellipsoid",
    "cog",
    "classify",
    "class_colors",
    "models",
    "default_model",
    "wgs84_wkt",
    "gpkg",
    "tile_px",
    "tile_overlap_px",
    "task_name",
    "display_name",
    "tile_blend",
    "offset_rule",
    "s2l2a_offset",
    "reflectance_p99_max",
    "reflectance_scale",
    "qa_rules",
    "reproject",
    "advanced",
)
_EVALUATOR = (
    "majority_window_px",
    "majority_min",
    "min_component_px",
    "connectivity",
    "simplify_m",
)
_OFFSET_RULE = ("no_offset_max_dn", "offset_range_dn", "date_check")
_S2L2A_OFFSET = ("offset_dn", "baseline")
_QA_RULES = (
    "scl_invalid",
    "fmask_fill",
    "fmask_bits",
    "fmask_invalid_bits",
    "fmask_invalid_aerosol_level",
)
_FMASK_AEROSOL_BITS = ("aerosol_low", "aerosol_high")  # the two bits of the Fmask aerosol level
_REPROJECT = ("subgrid_k", "densify_points")
_ADVANCED = ("boa_offsets", "cloud_masks", "tile_blends", "save_model_input")
_OUTPUT = ("class_nodata", "probability_nodata")
_UTM = ("epsg_min", "epsg_max", "zones")
_ZONE = (
    "central_meridian_deg",
    "scale_factor",
    "false_easting_m",
    "false_northing_m",
    "conversion_code",
    "wkt",
)
_ELLIPSOID = ("name", "semi_major_m", "inverse_flattening")
_COG = ("compress", "blocksize", "overview_resampling")
_COG_RESAMPLING = ("classification", "probability")
_CLASSIFY = ("cuda_device_id", "enhance_display", "visual_rgb")
_MODEL = ("label", "file")
_GPKG = ("layer", "fid_column", "geometry_column", "geometry_type", "fields")
# The most decimal places of perimeter_decimals, as burnmap.envi.deploy allows (a float64 holds
# about 15 significant digits).
_MAX_DECIMALS = 15
_CLASS_NODATA_DTYPE = np.uint8  # the classification raster
# Output metadata (output_metadata, write_raster_sidecars): names of file formats and of the
# item schema of the tool, not parameters. The raster outputs are the keys of
# output.band_names. An item without a value is "none".
_RASTER_KINDS = ("classification", "probability")
_PRE, _POST = "pre fire", "post fire"  # the item names of the dates start with these
_NONE = "none"
_NO_OBSERVATION = "no observation"  # the meaning of the nodata value of an output raster
_SOURCE_TIME = "ENVI metadata"  # a date from the ENVI TIME (ACQUISITION) of the rasters
_SOURCE_NAME = "file name"  # a date from the yyyymmdd of the file names
_NAME_DATE = re.compile(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)")  # 8 digits, no longer digit run
_TIME_DATE = re.compile(r"\s*(\d{4})-(\d{2})-(\d{2})(?!\d)")  # the date of an ISO 8601 time
_CREATED = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
_CREATED_FORMAT = "%Y-%m-%dT%H:%M:%SZ"  # UTC, ISO 8601 to the second
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_LIST_FORBIDDEN = re.compile(r"[,{}\x00-\x1f\x7f]")  # not in an ENVI header list item
# The ENVI header of a TIFF (observed in ENVI 6.3): data type codes 1 (byte) and 4
# (float32); a colour table of 256 RGB entries; a linear default stretch "low high linear";
# "acquisition time" sets the raster TIME. A comma splits a value and a brace starts or ends
# one, so they are replaced in a value item (_hdr_text).
_HDR_SIGNATURE = "ENVI"
_HDR_SUFFIX = ".hdr"
_AUX_SUFFIX = ".aux.xml"  # the GDAL PAM file
_HDR_FILE_TYPE = "TIFF"
_HDR_INTERLEAVE = "bsq"
_HDR_DATA_TYPES = {"classification": 1, "probability": 4}
_HDR_COLOR_ENTRIES = 256
_HDR_STRETCH = "linear"
_HDR_STRETCH_FIELD = "default stretch"
_HDR_TIME = "acquisition time"
_HDR_LAYOUT = ("samples", "lines", "bands", "data type", "interleave", "file type")
_HDR_NUMBERS = ("data ignore value", "classes", "class lookup", "color table")
_HDR_REPLACE = {",": ";", "{": "(", "}": ")"}
_OUTPUT_KEYS = ("band_names", "probability_color_table", "probability_stretch", "producer")
# The tile blend (configs/inference_v1.yaml tile_blend; burnmap.train.tiling BLEND_METHODS).
_BLEND = ("method", "shift_px")
_BLEND_NONE, _BLEND_C2E = "none", "c2e"
_BLEND_METHODS = (_BLEND_NONE, _BLEND_C2E)
# The largest |logit| that float64 tanh tells from 1 (about 37.43): 2 atanh(1 - 2**-53). The
# logit that the tool rebuilds from the class bands of a pass is clipped to it (class_logit).
_LOGIT_SATURATION = 2.0 * math.atanh(math.nextafter(1.0, 0.0))
# Input detection (module docstring, Input detection). The products are the keys of
# cfg["products"]; the kinds are names of the tool. Neither is a parameter.
_S2L2A, _GEOCHALLENGE, _HLS_S30 = "s2l2a", "geochallenge", "hls_s30"
_HLS_L30, _S2_REFLECTANCE = "hls_l30", "s2_reflectance"
_KIND_LABELS = {
    _S2L2A: "Sentinel-2 L2A",
    _GEOCHALLENGE: "GeoChallenge GeoTIFF",
    _HLS_S30: "HLS v2.0 S30",
    _S2_REFLECTANCE: "Sentinel-2 L2A reflectance",
    _HLS_L30: "HLS v2.0 L30",
}
_PRODUCT_KINDS = {  # product key -> the kinds that it takes (facts of the products)
    _HLS_S30: (_HLS_S30,),
    _S2L2A: (_S2L2A, _GEOCHALLENGE, _S2_REFLECTANCE),
    _HLS_L30: (_HLS_L30,),
}
_KIND_PRODUCT = {kind: key for key, kinds in _PRODUCT_KINDS.items() for kind in kinds}
_PRODUCT = ("label", "family", "band_names", "boa_offset", "qa")
_OFFSET_AUTO = "auto"  # products.<key>.boa_offset: the tool finds the offset
_CHOICE_SOURCE = "the product choice (no product marker found)"  # a kind without evidence
# The QA types (preprocessor cloud masks): products.<key>.qa is one of them.
_QA_SCL, _QA_FMASK = "scl", "fmask"
_QA_TYPES = (_QA_SCL, _QA_FMASK)
_QA_NAMES = {"SCL": _QA_SCL, "FMASK": _QA_FMASK}  # QA band names and file-name tokens
_SCL_RASTER = "SLC_CLASSIFICATION"  # ENVI 6.3's name of the SCL raster of a SAFE (its spelling)
_SCL_CLASS_PREFIX = "SC_"  # the class names of that raster: SC_NODATA ... SC_SNOW_ICE
_SCL_MAX = 11  # the SCL classes are 0 to 11 (ESA Sentinel-2 L2A product format)
_SCL_NO_DATA = 0  # SCL class 0 is NO_DATA (ESA Sentinel-2 L2A product format)
# Facts of the product formats (file names, layouts, metadata items), not parameters.
_S2_PRODUCT_NAME = re.compile(  # S2B_MSIL2A_<sensing time>_N<baseline>_R<orbit>_T<tile>_...
    r"(?<![A-Za-z0-9])S2[A-D]_MSIL2A_(\d{8}T\d{6})_N(\d{2})(\d{2})_R\d{3}_T(\d{2}[A-Z]{3})_",
    re.IGNORECASE,
)
# A band file of a Level-2A product always has the resolution suffix (T17RNK_20260206T160339_B02_
# 10m.tif); the band file of a Level-1C product never has it (ESA SAFE: T17RNK_20200101T160339_
# B02.jp2). A .tif without the suffix is no evidence either way (it can be a renamed file).
_S2_TILE_FILE = re.compile(
    r"^T(\d{2}[A-Z]{3})_(\d{8}T\d{6})_(B\d{2}|B8A|SCL|AOT|WVP|TCI)_(10|20|60)m\.(tif|tiff|jp2)$",
    re.IGNORECASE,
)
_S2_L1C_TILE_FILE = re.compile(
    r"^T(\d{2}[A-Z]{3})_(\d{8}T\d{6})_(B\d{2}|B8A|TCI)\.jp2$", re.IGNORECASE
)
_S2_MTD = "MTD_MSIL2A.xml"  # the product metadata of Sentinel-2 L2A (ENVI opens a SAFE by it)
_S2_MTD_L1C = "MTD_MSIL1C.xml"  # the product metadata of Sentinel-2 L1C (refused)
_S2_L1C_PRODUCT_NAME = re.compile(  # S2B_MSIL1C_<sensing time>_N<baseline>_R<orbit>_T<tile>_...
    r"(?<![A-Za-z0-9])S2[A-D]_MSIL1C_(\d{8}T\d{6})_N\d{4}_R\d{3}_T(\d{2}[A-Z]{3})_\d{8}T\d{6}",
    re.IGNORECASE,
)
_S2_L1C_TOKEN = re.compile(r"(?<![A-Za-z0-9])S2[A-D]_MSIL1C(?![A-Za-z0-9])", re.IGNORECASE)
_MTD_BLUE_BAND_ID = "1"  # band_id of B02 in BOA_ADD_OFFSET (B01 is 0)
_MTD_PARENTS = 4  # folders above a raster that may hold its MTD_MSIL2A.xml (SAFE: IMG_DATA/R10m)
_NAME_PARENTS = 5  # folders above a raster whose names may hold the product name (SAFE)
_TILE_TOKEN = re.compile(r"(?<![A-Za-z0-9])T(\d{2}[A-Z]{3})(?![A-Za-z0-9])", re.IGNORECASE)
_TIME_TOKEN = re.compile(r"(?<![0-9])(\d{8}T\d{6})(?![0-9])")
_HLS_NAME = re.compile(  # HLS.L30.T17RNK.2026034T155803.v2.0.B02.tif
    r"(?<![A-Za-z0-9])HLS\.(L30|S30)\.T(\d{2}[A-Z]{3})\.(\d{7}T\d{6})\.v(\d+\.\d+)\.",
    re.IGNORECASE,
)
_HLS_FMASK = "{granule}.Fmask.tif"  # the Fmask file of an HLS granule
_HLS_PIXEL_M = 30.0  # the pixel size of HLS v2.0 (metres)
# The pixel sizes of the products (metres): Sentinel-2 10, 20 and 60 m; HLS v2.0 30 m (facts of
# the product formats). _hls_pixel takes the nearest for a raster in degrees or Web Mercator.
_PRODUCT_PIXELS_M = (10.0, 20.0, _HLS_PIXEL_M, 60.0)
_HLS_TIME = re.compile(r"^(\d{4})(\d{3})T\d{6}$")  # the HLS time yyyydddThhmmss (day of the year)
_LANDSAT_NAME = re.compile(  # LC09_L2SP_016041_20260203_20260204_02_T1
    r"(?<![A-Za-z0-9])L([COTEM])0(\d)_L[12][A-Z0-9]{2}_\d{6}_\d{8}_\d{8}_\d{2}_(T1|T2|RT)",
    re.IGNORECASE,
)
_LANDSAT_SR = re.compile(r"(?<![A-Za-z0-9])SR_B\d(?![0-9])", re.IGNORECASE)  # SR_B2 file names
_LANDSAT_MTL = re.compile(r"_MTL\.(txt|xml)$", re.IGNORECASE)
_LANDSAT_MTL_BAND = re.compile(r"^SRB\d$", re.IGNORECASE)  # ENVI's band names of an MTL open
_LANDSAT_OLI = ("8", "9")  # Landsat 8 and 9 (OLI); 4 to 7 are TM and ETM+
# The supplied GeoChallenge GeoTIFFs: ten bands with these names, uint16, no product items.
_GEOCHALLENGE_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
_GEOCHALLENGE_DTYPE = np.dtype(np.uint16)
_B8A = "B8A"  # a Sentinel-2 band that Landsat and HLS L30 do not have
# Sentinel-2 bands that HLS L30 does not have (L30: B01 to B07, B09, B10, B11; HLS v2.0 user
# guide). B11 is a thermal band of L30, so it is no evidence against L30.
_NOT_L30_BANDS = ("B08", "B8", _B8A, "B12")
# Web Mercator (EPSG:3857 and its older codes; the WKT 1 projection names): pixel sizes are
# metres on the sphere, ground metres x cos(latitude).
_WEB_MERCATOR_CODES = (3857, 3785, 900913, 102100, 102113)
_WEB_MERCATOR_NAMES = ("mercator_auxiliary_sphere", "popular_visualisation_pseudo_mercator")
# The CUDA driver library (CUDA driver API: cuInit, cuDeviceGetCount) for the CUDA_DEVICE_ID check.
_CUDA_LIBRARY = "nvcuda.dll" if os.name == "nt" else "libcuda.so.1"
# GDAL_METADATA (TIFF tag 42112, ASCII XML) and the items of the field-test stacks
# (burnmap.data.field_test).
_GDAL_METADATA = 42112
_TAG_BOA_OFFSET, _TAG_BASELINE = "BOA_OFFSET", "PROCESSING_BASELINE"
_TIFF_SUFFIXES = (".tif", ".tiff")
# ENVIRaster DATA_TYPE names (IDL) -> numpy dtypes. numpy names are also accepted.
_IDL_TYPES = {
    "byte": "uint8",
    "int": "int16",
    "uint": "uint16",
    "long": "int32",
    "ulong": "uint32",
    "long64": "int64",
    "ulong64": "uint64",
    "float": "float32",
    "double": "float64",
}
# UTM south (EPSG 327zz) = UTM north + 100 with a false northing of 10,000,000 m (EPSG
# registry, UTM): relabelling is exact.
_UTM_SOUTH_CODE_OFFSET = 100
_UTM_SOUTH_FALSE_NORTHING_M = 10_000_000.0
_UTM_ZONE_DEG = 6.0  # the width of a UTM zone (degrees of longitude)
_TARGET_AUTOMATIC = 0  # TARGET_EPSG 0: the zone rule
# Sub-grid pixels per strip of regrid_strip: bounds its memory (about 150 MB with 6 bands).
_STRIP_PIXELS = 1 << 21
_CRS_NORTH, _CRS_SOUTH, _CRS_OTHER = "north", "south", "other"
_MODE_NATIVE, _MODE_RELABEL, _MODE_CONVERT = "native", "relabel", "convert"
_STATE_DN, _STATE_REFLECTANCE = "dn", "reflectance"
_MODEL_INPUT_SUFFIX = "_input.tif"  # SAVE_MODEL_INPUT: <classification stem>_input.tif


# Configuration -------------------------------------------------------------------------------


def load_config(path):
    """Read and check `burnmap_envi.json` (keys in the module docstring). Returns a dict."""
    with open(path, encoding="utf-8") as handle:
        cfg = json.load(handle)
    check_config(cfg)
    return cfg


def check_config(cfg):
    """Raise ValueError when a key of the configuration is missing or not consistent."""
    if not isinstance(cfg, dict):
        raise ValueError("The configuration is not a JSON object.")
    missing = [key for key in _REQUIRED if key not in cfg]
    if missing:
        raise ValueError(f"The configuration has no key {missing}.")
    missing = [key for key in _EVALUATOR if key not in cfg["evaluator"]]
    if missing:
        raise ValueError(f"The configuration evaluator has no key {missing}.")
    if int(cfg["evaluator"]["connectivity"]) not in (4, 8):
        raise ValueError("evaluator.connectivity must be 4 or 8.")
    if int(cfg["evaluator"]["majority_window_px"]) < 1:
        raise ValueError("evaluator.majority_window_px must be 1 or more.")
    simplify = cfg["evaluator"]["simplify_m"]
    if isinstance(simplify, bool) or not isinstance(simplify, (int, float)):
        raise ValueError(f"evaluator.simplify_m must be a number of metres, got {simplify!r}.")
    if not (math.isfinite(simplify) and simplify >= 0.0):
        raise ValueError(f"evaluator.simplify_m must be 0 or more metres, got {simplify}.")
    if float(cfg["res_m"]) <= 0:
        raise ValueError("res_m must be positive (metres).")
    roles = list(cfg["roles"])
    if len(cfg["dates"]) != 2:
        raise ValueError(f"dates must name two dates (pre, post), got {cfg['dates']}.")
    missing = [role for role in roles if role not in cfg["wavelength_um"]]
    if missing:
        raise ValueError(f"wavelength_um has no range for {missing}.")
    if cfg["cloud_mask_no_qa"] not in cfg["cloud_masks"]:
        raise ValueError(f"cloud_mask_no_qa {cfg['cloud_mask_no_qa']!r} is not in cloud_masks.")
    _check_detection(cfg)
    _check_products(cfg)
    if len(cfg["class_names"]) < 2:
        raise ValueError("class_names must name the classes [unburned, burned].")
    decimals = cfg["perimeter_decimals"]
    if isinstance(decimals, bool) or not isinstance(decimals, int):
        raise ValueError(f"perimeter_decimals must be an integer, got {decimals!r}.")
    if not 0 <= decimals <= _MAX_DECIMALS:
        raise ValueError(f"perimeter_decimals must be 0 to {_MAX_DECIMALS}, got {decimals}.")
    _check_output(cfg["output"], len(cfg["class_names"]))
    _check_utm(cfg["utm"])
    _check_keys(cfg["ellipsoid"], _ELLIPSOID, "ellipsoid")
    if not (float(cfg["ellipsoid"]["semi_major_m"]) > 0 and _inverse_flattening(cfg) > 1):
        raise ValueError(f"ellipsoid {cfg['ellipsoid']} is not an oblate ellipsoid.")
    _check_keys(cfg["cog"], _COG, "cog")
    _check_keys(cfg["cog"]["overview_resampling"], _COG_RESAMPLING, "cog.overview_resampling")
    _check_keys(cfg["classify"], _CLASSIFY, "classify")
    if len(cfg["class_colors"]) < len(cfg["class_names"]):
        raise ValueError("class_colors needs one [red, green, blue] for each class name.")
    _check_models(cfg)
    _check_wkt(cfg)
    _gpkg_layout(cfg)
    _tile_settings(cfg)
    tile_blend(cfg)


def _whole_pixels(value, what, minimum):
    """A Python int from an integer (Python, numpy or IDL; also an array of one value).

    Raises ValueError for a bool, a float, a text or a value below `minimum` (pixels).
    """
    data = np.asarray(value)
    if data.size != 1 or not np.issubdtype(data.dtype, np.integer):
        raise ValueError(f"{what} must be a whole number of pixels, got {value!r}.")
    number = int(data.reshape(()))
    if number < minimum:
        raise ValueError(f"{what} must be {minimum} px or more, got {number} px.")
    return number


def _tile_settings(cfg):
    """(tile T, overlap m, stride S = T - 2m) in pixels from cfg["tile_px"] and
    cfg["tile_overlap_px"]. Raises ValueError unless T >= 1, m >= 0 and T >= 3m (S >= m)."""
    tile = _whole_pixels(cfg["tile_px"], "tile_px", 1)
    overlap = _whole_pixels(cfg["tile_overlap_px"], "tile_overlap_px", 0)
    if tile < 3 * overlap:
        raise ValueError(
            f"tile_px ({tile} px) must be at least 3 * tile_overlap_px ({overlap} px): the tile "
            "pad needs the stride tile_px - 2 * tile_overlap_px to be tile_overlap_px or more."
        )
    return tile, overlap, tile - 2 * overlap


def _check_keys(section, keys, name):
    if not isinstance(section, dict):
        raise ValueError(f"The configuration {name} is not a JSON object.")
    missing = [key for key in keys if key not in section]
    if missing:
        raise ValueError(f"The configuration {name} has no key {missing}.")


def _check_output(output, n_classes):
    _check_keys(output, _OUTPUT, "output")
    nodata = output["class_nodata"]
    info = np.iinfo(_CLASS_NODATA_DTYPE)
    if (
        isinstance(nodata, bool)
        or not isinstance(nodata, int)
        or not info.min <= nodata <= info.max
    ):
        raise ValueError(f"output.class_nodata must be an integer {info.min} to {info.max}.")
    if nodata < n_classes:
        raise ValueError(f"output.class_nodata {nodata} is a class value (0 to {n_classes - 1}).")
    p_nodata = float(output["probability_nodata"])
    if not math.isfinite(p_nodata) or 0.0 <= p_nodata <= 1.0:
        raise ValueError(f"output.probability_nodata {p_nodata} must be finite, outside [0, 1].")
    _check_output_metadata(output)


def _check_output_metadata(output):
    """The output metadata values: band_names (one ENVI header list item for each raster: a
    text without a comma, a brace or a control character), probability_color_table (256
    [red, green, blue] integers 0 to 255), probability_stretch ([low, high], low < high) and
    producer (a text). Raises ValueError."""
    _check_keys(output, _OUTPUT_KEYS, "output")
    names = output["band_names"]
    _check_keys(names, _RASTER_KINDS, "output.band_names")
    for kind in _RASTER_KINDS:
        name = names[kind]
        if not isinstance(name, str) or not name.strip() or _LIST_FORBIDDEN.search(name):
            raise ValueError(
                f"output.band_names.{kind} must be a text without a comma, a brace or a control "
                f"character (an ENVI header list item), got {name!r}."
            )
    table = output["probability_color_table"]
    if not (
        isinstance(table, list)
        and len(table) == _HDR_COLOR_ENTRIES
        and all(
            isinstance(rgb, list)
            and len(rgb) == 3
            and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255 for v in rgb)
            for rgb in table
        )
    ):
        raise ValueError(
            f"output.probability_color_table must be {_HDR_COLOR_ENTRIES} [red, green, blue] "
            "integers 0 to 255."
        )
    stretch = output["probability_stretch"]
    if not (
        isinstance(stretch, list)
        and len(stretch) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in stretch)
        and all(math.isfinite(v) for v in stretch)
        and stretch[0] < stretch[1]
    ):
        raise ValueError(f"output.probability_stretch must be [low, high], low < high: {stretch}.")
    producer = output["producer"]
    if not isinstance(producer, str) or not producer.strip():
        raise ValueError(f"output.producer must be a text, got {producer!r}.")


def _check_utm(utm):
    _check_keys(utm, _UTM, "utm")
    low, high = int(utm["epsg_min"]), int(utm["epsg_max"])
    if not 0 < low <= high:
        raise ValueError(f"utm.epsg_min {low} and utm.epsg_max {high} are not a range.")
    missing = [code for code in range(low, high + 1) if str(code) not in utm["zones"]]
    if missing:
        raise ValueError(f"utm.zones has no entry for EPSG {missing}.")
    conversions = {}
    for code in range(low, high + 1):
        zone = utm["zones"][str(code)]
        _check_keys(zone, _ZONE, f"utm.zones.{code}")
        if not float(zone["scale_factor"]) > 0:
            raise ValueError(f"utm.zones.{code}.scale_factor must be positive.")
        conversion = zone["conversion_code"]
        if isinstance(conversion, bool) or not isinstance(conversion, int) or conversion <= 0:
            raise ValueError(f"utm.zones.{code}.conversion_code must be an EPSG code.")
        if conversion in conversions:
            raise ValueError(
                f"utm.zones: the conversion_code {conversion} is that of EPSG:"
                f"{conversions[conversion]} and EPSG:{code}."
            )
        conversions[conversion] = code


def _inverse_flattening(cfg):
    return float(cfg["ellipsoid"]["inverse_flattening"])


def _check_products(cfg):
    """cfg["products"] and cfg["default_product"] (module docstring, `products`): exactly the
    products of the tool (_PRODUCT_KINDS), each with a label (a text, unique with the keys, case
    ignored), a family (a text), band names for each role, boa_offset ("auto" or 0 or
    s2l2a_offset.offset_dn) and qa ("scl" or "fmask", a value of cloud_masks). Raises
    ValueError."""
    products = cfg["products"]
    roles = list(cfg["roles"])
    if not isinstance(products, dict) or sorted(products) != sorted(_PRODUCT_KINDS):
        found = list(products) if isinstance(products, dict) else products
        raise ValueError(
            f"products must have one entry for each product of the tool {list(_PRODUCT_KINDS)}, "
            f"got {found}."
        )
    names = {}
    allowed = _allowed_offsets(cfg)
    for key, product in products.items():
        missing = [item for item in _PRODUCT if item not in product]
        if missing:
            raise ValueError(f"Product {key!r} has no key {missing}.")
        label, family = product["label"], product["family"]
        if not (isinstance(label, str) and label.strip()):
            raise ValueError(f"Product {key!r}: the label must be a text, got {label!r}.")
        if not (isinstance(family, str) and family.strip()):
            raise ValueError(f"Product {key!r}: the family must be a text, got {family!r}.")
        for name in {key.strip().lower(), label.strip().lower()}:
            if names.setdefault(name, key) != key:
                raise ValueError(f"products: {name!r} names the products {names[name]!r}, {key!r}.")
        if len(product["band_names"]) != len(roles) or not all(product["band_names"]):
            raise ValueError(f"Product {key!r} needs band names for the roles {roles}.")
        offset = product["boa_offset"]
        if offset != _OFFSET_AUTO and (
            isinstance(offset, bool) or not isinstance(offset, int) or offset not in allowed
        ):
            raise ValueError(
                f"Product {key!r}: boa_offset must be {_OFFSET_AUTO!r} or a DN offset of "
                f"{sorted(allowed)}, got {offset!r}."
            )
        if product["qa"] not in _QA_TYPES or product["qa"] not in cfg["cloud_masks"]:
            raise ValueError(
                f"Product {key!r}: qa must be one of {list(_QA_TYPES)}, got {product['qa']!r}."
            )
    if cfg["default_product"] not in products:
        raise ValueError(f"default_product {cfg['default_product']!r} is not a product key.")


def _product(product, cfg):
    """The configuration entry of a product, from its key or its label (case-insensitive)."""
    return cfg["products"][product_key(product, cfg)]


def product_key(product, cfg):
    """The key of cfg["products"] that `product` names: a key or a label (case-insensitive; an
    IDL string is accepted). None or an empty text: cfg["default_product"]. An unknown name (for
    example "Sentinel-2" or "Landsat") raises ValueError with the choices."""
    products = cfg["products"]
    name = (_text(product) or "").strip() or str(cfg["default_product"])
    for key, entry in products.items():
        if name.lower() in (key.lower(), str(entry["label"]).strip().lower()):
            return key
    choices = "; ".join(f"{entry['label']} ({key})" for key, entry in products.items())
    raise ValueError(
        f"Unknown product {name!r}. Use one of: {choices}. The tool finds the input kind, the DN "
        "offset and the QA raster itself: select only the product."
    )


def _product_offset(entry):
    """The fixed DN offset of a product entry (int), or None for "auto" (the tool finds it)."""
    offset = entry["boa_offset"]
    return None if offset == _OFFSET_AUTO else int(offset)


def _check_models(cfg):
    """`models` and `default_model`: each key and label names one model (case-insensitive)."""
    models = cfg["models"]
    if not isinstance(models, dict) or not models:
        raise ValueError("The configuration models must name one model or more.")
    names = {}
    for key, entry in models.items():
        _check_keys(entry, _MODEL, f"models.{key}")
        label, file = entry["label"], entry["file"]
        if not (isinstance(label, str) and label.strip()):
            raise ValueError(f"models.{key}.label must be a text, got {label!r}.")
        if not isinstance(file, str) or _file_name(file) != file or file.strip() in ("", ".", ".."):
            raise ValueError(f"models.{key}.file must be a file name without a folder: {file!r}.")
        for name in {key.strip().lower(), label.strip().lower()}:
            if name in names:
                raise ValueError(f"models: {name!r} names the models {names[name]!r} and {key!r}.")
            names[name] = key
    if cfg["default_model"] not in models:
        raise ValueError(f"default_model {cfg['default_model']!r} is not a key of models.")


def _number(value, what):
    """A finite float from a JSON number (not a bool). Raises ValueError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number, got {value!r}.")
    return float(value)


def _check_detection(cfg):
    """The keys of the input detection (module docstring): offset_rule, s2l2a_offset,
    reflectance_p99_max, reflectance_scale, qa_rules, reproject and advanced. Raises ValueError.
    """
    rule = cfg["offset_rule"]
    _check_keys(rule, _OFFSET_RULE, "offset_rule")
    low_max = _number(rule["no_offset_max_dn"], "offset_rule.no_offset_max_dn")
    band = rule["offset_range_dn"]
    if not isinstance(band, list) or len(band) != 2:
        raise ValueError(f"offset_rule.offset_range_dn must be [low, high] DN, got {band!r}.")
    low, high = (_number(v, "offset_rule.offset_range_dn") for v in band)
    if not low_max < low <= high:
        raise ValueError(
            f"offset_rule needs no_offset_max_dn < offset_range_dn low <= high, got {low_max}, "
            f"{band}."
        )
    if _iso_date(rule["date_check"]) is None:
        raise ValueError(
            f"offset_rule.date_check must be a date yyyy-mm-dd: {rule['date_check']!r}."
        )
    offset = cfg["s2l2a_offset"]
    _check_keys(offset, _S2L2A_OFFSET, "s2l2a_offset")
    dn = offset["offset_dn"]
    if isinstance(dn, bool) or not isinstance(dn, int) or dn == 0:
        raise ValueError(f"s2l2a_offset.offset_dn must be a DN offset other than 0, got {dn!r}.")
    if not _number(offset["baseline"], "s2l2a_offset.baseline") > 0:
        raise ValueError("s2l2a_offset.baseline must be positive.")
    for key in ("reflectance_p99_max", "reflectance_scale"):
        if not _number(cfg[key], key) > 0:
            raise ValueError(f"{key} must be positive, got {cfg[key]!r}.")
    for mask in (_QA_SCL, _QA_FMASK):
        if mask not in cfg["cloud_masks"]:
            raise ValueError(f"cloud_masks has no {mask!r}.")
    qa = cfg["qa_rules"]
    _check_keys(qa, _QA_RULES, "qa_rules")
    bits = qa["fmask_bits"]
    _check_keys(bits, (*qa["fmask_invalid_bits"], *_FMASK_AEROSOL_BITS), "qa_rules.fmask_bits")
    reproject = cfg["reproject"]
    _check_keys(reproject, _REPROJECT, "reproject")
    _whole_pixels(reproject["subgrid_k"], "reproject.subgrid_k", 1)
    _whole_pixels(reproject["densify_points"], "reproject.densify_points", 2)
    _check_advanced(cfg)


def _check_advanced(cfg):
    """cfg["advanced"]: boa_offsets (the first label is Automatic, the others are DN offsets of
    0 or s2l2a_offset.offset_dn), cloud_masks ({label: null for Automatic, first, or a
    preprocessor rule}), tile_blends ({label: tile blend method}, with a label for the method of
    tile_blend) and save_model_input (true or false). Labels are texts, unique in each list
    (case ignored). Raises ValueError."""
    advanced = cfg["advanced"]
    _check_keys(advanced, _ADVANCED, "advanced")
    offsets = advanced["boa_offsets"]
    allowed = {0, int(cfg["s2l2a_offset"]["offset_dn"])}
    if not isinstance(offsets, list) or len(offsets) < 2:
        raise ValueError(f"advanced.boa_offsets must list Automatic and the offsets: {offsets!r}.")
    if sorted(_offset_label(label) for label in offsets[1:]) != sorted(allowed):
        raise ValueError(f"advanced.boa_offsets after Automatic must be {sorted(allowed)}.")
    masks = advanced["cloud_masks"]
    if not isinstance(masks, dict) or not masks or next(iter(masks.values())) is not None:
        raise ValueError("advanced.cloud_masks must map Automatic (first, null) and rule labels.")
    for label, value in list(masks.items())[1:]:
        if value not in cfg["cloud_masks"]:
            raise ValueError(f"advanced.cloud_masks {label!r}: {value!r} is not in cloud_masks.")
    blends = advanced["tile_blends"]
    if not isinstance(blends, dict) or any(v not in _BLEND_METHODS for v in blends.values()):
        raise ValueError(f"advanced.tile_blends must map labels to {list(_BLEND_METHODS)}.")
    configured = tile_blend(cfg)["method"]
    if configured not in blends.values():
        raise ValueError(f"advanced.tile_blends has no label for the tile blend {configured!r}.")
    if not isinstance(advanced["save_model_input"], bool):
        raise ValueError("advanced.save_model_input must be true or false.")
    for name, labels in (("boa_offsets", offsets), ("cloud_masks", masks), ("tile_blends", blends)):
        texts = [str(label).strip().lower() for label in labels]
        if not all(isinstance(label, str) and label.strip() for label in labels):
            raise ValueError(f"advanced.{name}: each label must be a text.")
        if len(set(texts)) != len(texts):
            raise ValueError(f"advanced.{name}: a label is there twice.")


def _offset_label(label):
    """The DN offset of an Advanced offset label ("0", "-1000"), or None."""
    try:
        return int(str(label).strip())
    except ValueError:
        return None


def _iso_date(value):
    """ "yyyy-mm-dd" of a valid date text, else None."""
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", _text(value) or "")
    return _calendar_date(*match.groups()) if match else None


def _text(value):
    """A Python str from an IDL or numpy string (a scalar or an array of one), or None."""
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(f"One text is needed, got {value.size} values.")
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return None if value is None else str(value)


def model_entry(name, cfg):
    """The installed model that MODEL selects: {"key", "label", "file"} (new dict).

    `name`: a key or a label of cfg["models"] (case-insensitive; ENVI passes the key, a script
    can give the label). None or an empty text: cfg["default_model"]. `file` is a file name in
    the task folder; the IDL routine opens it there. An unknown name raises ValueError with the
    labels of the installed models.
    """
    text = (_text(name) or "").strip() or str(cfg["default_model"])
    for key, entry in cfg["models"].items():
        if text.lower() in (key.strip().lower(), str(entry["label"]).strip().lower()):
            return {"key": key, "label": str(entry["label"]), "file": str(entry["file"])}
    labels = ", ".join(f'"{entry["label"]}"' for entry in cfg["models"].values())
    raise ValueError(f"No installed model {text!r}. Installed models: {labels}.")


# Output paths --------------------------------------------------------------------------------


def check_output_uri(uri, extension=None):
    """An output path that the user gave (an OUTPUT_*_URI of the task), checked before the work
    starts. Returns the path (str).

    `extension`: the file extension that the file must have, without the dot (for example
    "gpkg"; case ignored), or None or an empty text for no rule. ENVI selects the vector format
    by the extension (ENVI::OpenVector), and ENVI does not add the auto_extension of the task to
    a path that the user gave. Raises ValueError when the path has another extension, or when a
    file or folder exists at the path (the tool never replaces a file).
    """
    path = _text(uri) or ""
    if not path.strip():
        raise ValueError("No output file given.")
    wanted = (_text(extension) or "").strip().lstrip(".").lower()
    name = _file_name(path)
    if wanted and not name.lower().endswith("." + wanted):
        raise ValueError(
            f"the file name {path} does not end in .{wanted}. ENVI reads this file by its "
            f"extension. Give a file name that ends in .{wanted}."
        )
    if os.path.exists(path):
        raise ValueError(f"the file {path} exists. Give a new file name.")
    return path


def raster_sidecars(uri):
    """The metadata files of an output raster at `uri` (list of str, distinct, case ignored):
    the ENVI headers <stem>.hdr (the one that write_raster_sidecars writes) and <name>.hdr,
    then the GDAL file <name>.aux.xml. ENVI 6.3 reads either header next to a TIFF, and the
    header wins over the TIFF; GDAL reads the .aux.xml file with the TIFF.
    For a name without an extension, <stem>.hdr is <name>.hdr."""
    path = _path(uri)
    if path is None:
        raise ValueError("No output raster given.")
    name = _file_name(path)
    dot = name.rfind(".")
    stem = path[: len(path) - len(name) + dot] if dot > 0 else path
    files = []
    for file in (stem + _HDR_SUFFIX, path + _HDR_SUFFIX, path + _AUX_SUFFIX):
        if file.lower() not in (f.lower() for f in files):
            files.append(file)
    return files


def check_raster_sidecars(uri):
    """The metadata files of an output raster (raster_sidecars), checked before the work
    starts. Raises ValueError when one exists (an old ENVI header would replace the band names,
    the nodata value and the classes of the new file in ENVI, and an old .aux.xml file its
    metadata in GDAL) or when the raster itself has the name of one (a raster path that ends
    in .hdr). Returns the list."""
    path = _path(uri)
    files = raster_sidecars(path)
    if path.lower() in (file.lower() for file in files):
        raise ValueError(
            f"the output raster {path} has the name of its own ENVI header. Give a file name "
            "that ends in .tif."
        )
    for file in files:
        if os.path.exists(file):
            raise ValueError(
                f"the file {file} exists next to the output raster {path}. ENVI reads an ENVI "
                "header (.hdr) next to a TIFF in place of the values of the TIFF, and GDAL reads "
                "the .aux.xml file, so the old file would change the new output. Move or delete "
                "it, or give another file name."
            )
    return files


def vector_sidecars(uri):
    """The metadata file of an output vector file (the perimeter GeoPackage or GeoJSON file) at
    `uri` (list of str): the GDAL PAM file <name>.aux.xml. GDAL (also in ENVI::OpenVector) reads
    it with the vector file and can write it (seen for a GeoPackage with dataset-scope
    metadata)."""
    path = _path(uri)
    if path is None:
        raise ValueError("No output vector file given.")
    return [path + _AUX_SUFFIX]


def check_vector_sidecars(uri):
    """The metadata file of an output vector file (vector_sidecars), checked before the work
    starts. Raises ValueError when it exists (GDAL would read its old metadata with the new
    file). Returns the list."""
    path = _path(uri)
    files = vector_sidecars(path)
    for file in files:
        if os.path.exists(file):
            raise ValueError(
                f"the file {file} exists next to the output file {path}. GDAL reads the .aux.xml "
                "file with the vector file, so the old file would change the metadata of the new "
                "output. Move or delete it, or give another file name."
            )
    return files


# Output metadata -----------------------------------------------------------------------------


def acquisition_date(times, uris):
    """The acquisition date of one date of the run: [date, source] (str "yyyy-mm-dd" and
    "ENVI metadata" or "file name"), or [None, None].

    `times`: the ENVI TIME ACQUISITION of each raster of the date (ISO 8601; None or an empty text
    where ENVI has none). `uris`: the files of the rasters. The rule: when a raster has an ENVI
    TIME, its calendar date (the first 10 characters); the TIMEs of all rasters must give one
    date, else there is no date (the rasters were taken on different days). Without an ENVI
    TIME: exactly one valid calendar date written as 8 digits yyyymmdd in the base names of the
    rasters, not part of a longer run of digits (a letter, for example the "T" of a Sentinel-2
    time, can follow), or the yyyyddd (year and day of the year) of an HLS v2.0 file name
    (HLS.S30.T17RNK.2026037T160339.v2.0.B02.tif). No such date,
    or two dates (also a Sentinel-2 product name with another processing date): no date.
    """
    found = set()
    for time in _as_list(times):
        match = _TIME_DATE.match(_text(time) or "")
        date = _calendar_date(*match.groups()) if match else None
        if date is not None:
            found.add(date)
    if found:
        return [found.pop(), _SOURCE_TIME] if len(found) == 1 else [None, None]
    for uri in _as_list(uris):
        name = _file_name(_text(uri))
        for match in _NAME_DATE.finditer(name):
            date = _calendar_date(*match.groups())
            if date is not None:
                found.add(date)
        hls = _HLS_NAME.search(name)
        if hls is not None:
            date = _julian_date(hls.group(3))
            if date is not None:
                found.add(date)
    return [found.pop(), _SOURCE_NAME] if len(found) == 1 else [None, None]


def _used_times(times, uris, plan):
    """(times, uris) of the rasters of the roles of a date (plan_date "used"), for
    acquisition_date: a raster of another scene that the tool does not use gives no date. All
    rasters when `plan` is None, has no "used", or the lists do not have one item per raster."""
    times, uris = _as_list(times), _as_list(uris)
    used = [] if plan is None else [int(r) for r in _as_list(plan.get("used"))]
    if not used or len(times) != len(uris) or any(not 0 <= r < len(uris) for r in used):
        return times, uris
    return [times[r] for r in used], [uris[r] for r in used]


def _julian_date(text):
    """ "yyyy-mm-dd" of an HLS time yyyydddThhmmss (ddd: the day of the year, 001 to 365 or 366),
    else None."""
    match = _HLS_TIME.match(text or "")
    if match is None:
        return None
    year, day = int(match.group(1)), int(match.group(2))
    try:
        start = datetime.date(year, 1, 1)
    except ValueError:
        return None
    date = start + datetime.timedelta(days=day - 1)
    return date.isoformat() if day >= 1 and date.year == year else None


def _calendar_date(year, month, day):
    """ "yyyy-mm-dd" of a valid calendar date, else None."""
    try:
        return datetime.date(int(year), int(month), int(day)).isoformat()
    except ValueError:
        return None


def output_metadata(cfg, model, pre, post, runtime, created=None, run=None):
    """The provenance items of the four outputs of one run (the same items in each output).

    `model`: {"label", "uri", "date"}: the label of the installed model (empty for
    INPUT_MODEL), its file and the MODEL_DATE of its ENVI metadata (empty when ENVI gives none).
    `pre`, `post`: {"rasters", "times", "qa", "product"} of each date: the files of the rasters
    (in input order), their ENVI TIME ACQUISITION (acquisition_date), the file of the QA raster
    (empty: none) and the product (a key or a label). `runtime`: the RUNTIME of the
    classification (CPU or CUDA). `created`: UTC time "yyyy-mm-ddThh:mm:ssZ"; None: now. The
    item "tiling" names the tile rule of the run (_tiling_text).

    `run`: None, or the detection record of the run: {"options": run_options, "crs": crs_plan,
    "plans": [plan_date of each date], "decisions": [decide_date of each date]} (each may be
    None). It adds the items of each date: kind, scene (the tile and time of the bands), bands
    (the raster and band of each role and how the tool chose it: plan_date "bands"), band values
    (DN or reflectance: _band_values_text), BOA offset and its source, QA source, cloud mask, CRS
    (the item "<date> product" is the label of the product that the user chose; the item
    "<date> kind" is the detected kind and its evidence); and of the run: target CRS and its
    rule, Advanced options, warnings; and the QA raster that the tool found.

    Returns {"items": {name: text or list of texts}, "acquisition_time": the post-fire date
    or None}. Only the base names of files go into the items, never a folder (privacy and
    portability). An item without a value is "none". The names are lower case with spaces (ENVI
    header fields); GDAL keys are upper case with "_", GeoJSON keys lower case with "_".
    """
    run = {} if run is None else dict(run)
    options = run.get("options")
    method = None if options is None else options.get("tile_blend")
    output = cfg["output"]
    if created is None:
        created = datetime.datetime.now(datetime.UTC).strftime(_CREATED_FORMAT)
    created = _text(created)
    if not _CREATED.fullmatch(created or ""):
        raise ValueError(f"created must be UTC time yyyy-mm-ddThh:mm:ssZ, got {created!r}.")
    label = (_text(model.get("label")) or "").strip()
    file = _file_name(_text(model.get("uri")) or "").strip() or _NONE
    items = {
        "producer": str(output["producer"]),
        "software": f"{cfg['display_name']} {cfg['revision']} (ENVI task {cfg['task_name']})",
        "model": f"{label} ({file})" if label else file,
        "model date": (_text(model.get("date")) or "").strip() or _NONE,
        "tiling": _tiling_text(cfg, method),
    }
    plans = list(_as_list(run.get("plans"))) or [None, None]
    decisions = list(_as_list(run.get("decisions"))) or [None, None]
    crs = run.get("crs")
    warnings = []
    dates = {}
    for index, (prefix, date) in enumerate(((_PRE, pre), (_POST, post))):
        uris = [_text(uri) or "" for uri in _as_list(date.get("rasters"))]
        if not uris:
            raise ValueError(f"No {prefix} raster given.")
        qa = (_text(date.get("qa")) or "").strip()
        plan = plans[index] if index < len(plans) else None
        decision = decisions[index] if index < len(decisions) else None
        if not qa and plan is not None and plan["qa"]["uri"]:
            qa = _text(plan["qa"]["uri"]) or ""
        product = (_text(date.get("product")) or "").strip() or cfg["default_product"]
        day, source = acquisition_date(*_used_times(date.get("times"), uris, plan))
        # One name per file: the rasters of a SAFE opened by its MTD_MSIL2A.xml share the file.
        files = {}
        for uri in uris:
            files.setdefault(os.path.normcase(uri.strip()), _file_name(uri).strip() or _NONE)
        items[f"{prefix} rasters"] = list(files.values())
        items[f"{prefix} qa raster"] = _file_name(qa).strip() or _NONE if qa else _NONE
        items[f"{prefix} product"] = str(_product(product, cfg)["label"])
        items[f"{prefix} date"] = day or _NONE
        items[f"{prefix} date source"] = source or _NONE
        if plan is not None:
            source = _text(plan.get("kind_source"))
            kind = str(plan["kind_label"])
            items[f"{prefix} kind"] = f"{kind} ({source})" if source else kind
            if "scene" in plan:
                items[f"{prefix} scene"] = str(plan["scene"])
            if "bands" in plan:
                items[f"{prefix} bands"] = [str(text) for text in _as_list(plan["bands"])]
            qa_text = str(plan["qa"]["text"])
            if decision is not None and not decision["qa_used"] and plan["qa"]["rule"] != "none":
                qa_text += "; not used"
            items[f"{prefix} qa source"] = qa_text
            warnings += [str(text) for text in _as_list(plan.get("warnings"))]
        if decision is not None:
            items[f"{prefix} band values"] = _band_values_text(decision, plan, cfg)
            items[f"{prefix} boa offset"] = (
                f"{int(decision['boa_offset'])} DN ({decision['offset_source']})"
            )
            items[f"{prefix} cloud mask"] = str(decision["cloud_mask"])
            warnings += [str(text) for text in _as_list(decision.get("warnings"))]
        if crs is not None:
            items[f"{prefix} crs"] = str(crs["dates"].get(cfg["dates"][index], _NONE))
        dates[prefix] = day
    if crs is not None:
        items["target crs"] = f"EPSG:{int(crs['epsg'])} ({crs['rule']})"
        warnings += [str(text) for text in _as_list(crs.get("warnings"))]
    if options is not None:
        items["advanced options"] = [str(text) for text in _as_list(options["items"])] or _NONE
    if run:
        items["warnings"] = warnings or _NONE
    items["processing runtime"] = (_text(runtime) or "").strip() or _NONE
    items["created"] = created
    return {"items": items, "acquisition_time": dates[_POST]}


def _band_values_text(decision, plan, cfg):
    """What the tool found in the band values of one date (decide_date "data_state" and
    "negative"; prepare_dn), for the item "<date> band values": DN, DN with valid values below 0,
    or reflectance that the tool converted to DN. A DN below 0 means that the BOA offset is
    already applied only for a product whose offset the tool finds (plan "product_offset" None:
    Sentinel-2 Level-2A); HLS has valid values below 0. No comma (an ENVI header item)."""
    if _text(decision.get("data_state")) == _STATE_REFLECTANCE:
        scale = float(cfg["reflectance_scale"])
        limit = float(cfg["reflectance_p99_max"])
        return (
            f"reflectance (the 99th percentile of the valid values is {limit:g} or less); the "
            f"tool converted them to DN = round(reflectance / {scale:g})"
        )
    if decision.get("negative"):
        if plan is not None and plan.get("product_offset") is None:
            return "DN; a valid DN is below 0 (the BOA offset is already applied)"
        return "DN; a valid DN is below 0"
    return "DN"


def _tiling_text(cfg, method=None):
    """The tiling item: the grids of the tile blend, the tile and the overlap (pixels). No comma,
    so that ENVI shows it as written. `method`: the tile blend of the run (tile_shifts)."""
    tile, overlap, _ = _tile_settings(cfg)
    shifts = tile_shifts(cfg, method)
    tiles = f"tiles {tile} px with {overlap} px overlap"
    shipped = tile_blend(cfg)["method"]
    note = "" if tile_blend(cfg, method)["method"] == shipped else " (Advanced option)"
    if len(shifts) == 1:
        return f"1 grid{note}; {tiles}"
    return f"2 grids (offsets 0 and {shifts[1]} px) with a Hann-ratio blend{note}; {tiles}"


def _gdal_items(metadata):
    """The items as GDAL metadata: {KEY: text}. A list is JSON text (["a.tif", "b.tif"])."""
    items = {}
    for name, value in metadata["items"].items():
        text = json.dumps(value, ensure_ascii=False) if isinstance(value, list) else str(value)
        items[name.upper().replace(" ", "_")] = _CONTROL.sub(" ", text)
    return items


def _geojson_items(metadata):
    """The items as GeoJSON members: {key: text or list of texts}."""
    return {name.replace(" ", "_"): value for name, value in metadata["items"].items()}


def _perimeter_description(metadata):
    """One sentence on the perimeter for the GeoJSON "description" (GDAL: layer DESCRIPTION)."""
    items = metadata["items"]
    return (
        f"Burn perimeter (the burned regions of the burn classification) made by "
        f"{items['software']} with the model {items['model']}; pre-fire date "
        f"{items[_PRE + ' date']}, post-fire date {items[_POST + ' date']}; producer "
        f"{items['producer']}; created {items['created']}."
    )


def _hdr_text(value):
    """One ENVI header value item: ASCII, because ENVI 6.3 reads the header bytes as Latin-1
    (probe: UTF-8 "é" showed as "Ã©"); a letter with an accent as the letter (NFKD without the
    combining marks), any other character outside ASCII as "?"; a comma as ";" and a brace as a
    parenthesis, because ENVI splits a value at a comma and a brace starts or ends a value; a
    control character as a space. GDAL, the GeoPackage and the GeoJSON get the text as it is."""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = _CONTROL.sub(" ", text.encode("ascii", "replace").decode("ascii"))
    for old, new in _HDR_REPLACE.items():
        text = text.replace(old, new)
    return text.strip() or _NONE


def _hdr_list(values):
    return "{" + ", ".join(_hdr_text(value) for value in values) + "}"


def _hdr_numbers(values):
    return "{" + ", ".join(str(value) for value in values) + "}"


def raster_items(kind, grid, cfg):
    """The items of the output raster `kind` (not of the run): {name: text}, ASCII with no
    comma. "grid crs": EPSG:<grid epsg>; "grid pixel size": the pixel size in metres; "value
    meaning": the values of the raster, from class_names and the output nodata values, for
    example "0 Unburned; 1 Burned; 255 no observation" and "p(burned); unitless; 0 to 1; -1 no
    observation". "pixel size" is a field of the ENVI header format (for a raster without map
    info), so the item has the name "grid pixel size"."""
    output, names = cfg["output"], [str(name) for name in cfg["class_names"]]
    if kind == _RASTER_KINDS[0]:
        classes = [f"{value} {name}" for value, name in enumerate(names)]
        meaning = "; ".join([*classes, f"{int(output['class_nodata'])} {_NO_OBSERVATION}"])
    else:
        nodata = float(output["probability_nodata"])
        meaning = (
            f"p({names[_BURNED_CLASS].lower()}); unitless; 0 to 1; {nodata:g} {_NO_OBSERVATION}"
        )
    return {
        "grid crs": f"EPSG:{int(grid['epsg'])}",
        "grid pixel size": f"{float(grid['res']):g} m",
        "value meaning": meaning,
    }


def _hdr_fields(kind, grid, metadata, cfg):
    """The ENVI header of the output raster `kind`: {field: value text}, in file order.

    The layout of the TIFF (samples, lines, bands, data type, interleave, file type TIFF) and
    no map info: ENVI takes the georeference from the TIFF, so the header
    cannot change the grid. Then the band name (output.band_names), the data ignore value
    (output nodata); for the classification classes, class names and class lookup
    (class_names, class_colors); for the probability the colour table (256 RGB entries) and the
    default stretch (output.probability_stretch, linear); the items of the raster
    (raster_items: grid CRS, pixel size, value meaning); the acquisition time (the post-fire
    date, when there is one; ENVI sets the raster TIME from it) and the provenance items.
    """
    output = cfg["output"]
    fields = {
        "samples": str(int(grid["width"])),
        "lines": str(int(grid["height"])),
        "bands": "1",
        "data type": str(_HDR_DATA_TYPES[kind]),
        "interleave": _HDR_INTERLEAVE,
        "file type": _HDR_FILE_TYPE,
        "band names": _hdr_list([output["band_names"][kind]]),
    }
    if kind == _RASTER_KINDS[0]:
        names = [str(name) for name in cfg["class_names"]]
        fields["data ignore value"] = str(int(output["class_nodata"]))
        fields["classes"] = str(len(names))
        fields["class names"] = _hdr_list(names)
        colors = cfg["class_colors"][: len(names)]
        fields["class lookup"] = _hdr_numbers(int(v) for rgb in colors for v in rgb)
    else:
        fields["data ignore value"] = repr(float(output["probability_nodata"]))
        table = output["probability_color_table"]
        fields["color table"] = _hdr_numbers(int(v) for rgb in table for v in rgb)
        low, high = (float(v) for v in output["probability_stretch"])
        fields["default stretch"] = f"{low!r} {high!r} {_HDR_STRETCH}"
    for name, value in raster_items(kind, grid, cfg).items():
        fields[name] = _hdr_text(value)
    if metadata["acquisition_time"]:
        fields[_HDR_TIME] = str(metadata["acquisition_time"])
    for name, value in metadata["items"].items():
        fields[name] = _hdr_list(value) if isinstance(value, list) else _hdr_text(value)
    return fields


def read_hdr(path):
    """An ENVI header: {field (lower case): value text}. A value in braces can span lines (the
    lines are joined with one space). Raises OSError when the first line is not "ENVI", a line
    has no "=", a brace is not closed, or a byte is not ASCII."""
    try:
        with open(path, encoding="ascii") as handle:
            lines = handle.read().splitlines()
    except UnicodeDecodeError as error:
        raise OSError(f"The ENVI header {path} is not ASCII text: {error}.") from error
    if not lines or lines[0].strip() != _HDR_SIGNATURE:
        raise OSError(f"The file {path} is not an ENVI header (no {_HDR_SIGNATURE} line).")
    fields, name, parts = {}, None, []
    for line in lines[1:]:
        if name is not None:
            parts.append(line.strip())
            if "}" in line:
                fields[name], name = " ".join(parts), None
            continue
        if not line.strip():
            continue
        key, equal, value = line.partition("=")
        if not equal:
            raise OSError(f"The ENVI header {path} has a line without '=': {line!r}.")
        key, value = key.strip().lower(), value.strip()
        if value.startswith("{") and "}" not in value:
            name, parts = key, [value]
        else:
            fields[key] = value
    if name is not None:
        raise OSError(f"The ENVI header {path} has no closing brace for {name!r}.")
    return fields


def _hdr_items(value):
    """The items of a header value: the parts of {a, b} (stripped), or [value]."""
    value = value.strip()
    if value.startswith("{") and value.endswith("}"):
        return [item.strip() for item in value[1:-1].split(",")]
    return [value]


def _write_replace(path, data):
    """Write `data` (bytes) to <path>.partial and rename it to `path`."""
    partial = f"{path}{_PARTIAL}"
    _remove(partial)
    try:
        with open(partial, "wb") as handle:
            handle.write(data)
        os.replace(partial, path)
    except BaseException:
        _remove(partial)
        raise


def write_raster_sidecars(uri, kind, grid, metadata, cfg):
    """Write the ENVI header <stem>.hdr and the GDAL <name>.aux.xml of an output raster and
    read both back. Returns {"header", "aux_xml", "fields", "acquisition_time"} for
    check_envi_metadata (the paths, the header fields of _hdr_fields and the post-fire date).

    `uri`: the Cloud Optimized GeoTIFF that ExportRasterToCOG wrote (the TIFF does not change).
    `kind`: "classification" or "probability". `grid`: the grid of the raster (its size goes
    into the header). `metadata`: output_metadata. The header is written with LF line ends as
    ASCII (_hdr_text). Raises OSError when an ENVI header is already there (check_raster_sidecars
    refused it before the work; the tool never replaces a file that it did not write), when the
    header does not read back as written (read_hdr; the header is then removed), or when the
    .aux.xml file does not (_write_aux_xml).
    """
    path = _path(uri)
    kind = (_text(kind) or "").strip()
    if kind not in _RASTER_KINDS:
        raise ValueError(f"The raster kind must be one of {list(_RASTER_KINDS)}, got {kind!r}.")
    if path is None or not os.path.isfile(path):
        raise OSError(f"The output raster {path} is not there.")
    files = raster_sidecars(path)
    for file in files[:-1]:
        if os.path.exists(file):
            raise OSError(f"The ENVI header {file} is already there; the tool does not replace it.")
    header = files[0]
    fields = _hdr_fields(kind, grid, metadata, cfg)
    text = _HDR_SIGNATURE + "\n" + "".join(f"{key} = {value}\n" for key, value in fields.items())
    _write_replace(header, text.encode("ascii"))
    try:
        found = read_hdr(header)
    except OSError:
        _remove(header)
        raise
    if found != fields:
        _remove(header)
        differ = sorted(key for key in {*found, *fields} if found.get(key) != fields.get(key))
        raise OSError(f"The ENVI header {header} does not read back as written: {differ}.")
    aux = path + _AUX_SUFFIX
    items = {**raster_items(kind, grid, cfg), **metadata["items"]}
    _write_aux_xml(aux, str(cfg["output"]["band_names"][kind]), {"items": items})
    return {
        "header": header,
        "aux_xml": aux,
        "fields": fields,
        "acquisition_time": metadata["acquisition_time"],
    }


def _xml_shape(element):
    """An element as (tag, attributes, text, children), without the white space around text."""
    children = tuple(_xml_shape(child) for child in element)
    return (
        element.tag,
        tuple(sorted(element.attrib.items())),
        (element.text or "").strip(),
        children,
    )


def _aux_parts(root):
    """The dataset metadata (default domain) and the band 1 Description of a PAMDataset, and
    the shape of everything else (_xml_shape)."""
    metadata = next((m for m in root.findall("Metadata") if not m.get("domain")), None)
    band = next((b for b in root.findall("PAMRasterBand") if b.get("band") == "1"), None)
    description = None if band is None else band.find("Description")
    items = (
        {} if metadata is None else {m.get("key"): m.text or "" for m in metadata.findall("MDI")}
    )
    rest = []
    for child in root:
        if child is metadata:
            continue
        if child is band:
            kept = [_xml_shape(c) for c in child if c is not description]
            rest.append((child.tag, tuple(sorted(child.attrib.items())), tuple(kept)))
        else:
            rest.append(_xml_shape(child))
    text = None if description is None else description.text or ""
    return items, text, rest


def _write_aux_xml(path, band_name, metadata):
    """Write the GDAL PAM file `path` (<name>.aux.xml) of an output raster: the items as the
    dataset metadata (default domain, _gdal_items) and `band_name` as the Description of band 1.
    An existing file (the .aux.xml that ExportRasterToCOG writes for the classification, with
    the class names) is merged: its other elements stay as they are. The file is written to
    <path>.partial, renamed, and read back. Raises OSError."""
    items = _gdal_items(metadata)
    if os.path.exists(path):
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError as error:
            raise OSError(f"The GDAL file {path} cannot be read: {error}.") from error
        if root.tag != "PAMDataset":
            raise OSError(f"The GDAL file {path} has no PAMDataset.")
    else:
        root = ET.Element("PAMDataset")
    element = next((m for m in root.findall("Metadata") if not m.get("domain")), None)
    if element is None:
        element = ET.Element("Metadata")
        root.insert(0, element)
    for key, value in items.items():
        item = next((m for m in element.findall("MDI") if m.get("key") == key), None)
        if item is None:
            item = ET.SubElement(element, "MDI", key=key)
        item.text = value
    band = next((b for b in root.findall("PAMRasterBand") if b.get("band") == "1"), None)
    if band is None:
        band = ET.SubElement(root, "PAMRasterBand", band="1")
    description = band.find("Description")
    if description is None:
        description = ET.Element("Description")
        band.insert(0, description)
    description.text = band_name
    ET.indent(root, space="  ")
    planned = _aux_parts(root)
    if any(planned[0].get(key) != value for key, value in items.items()):
        raise OSError(f"The GDAL file {path} has two dataset metadata items with one key.")
    _write_replace(path, ET.tostring(root, encoding="unicode").encode("utf-8") + b"\n")
    try:
        found = _aux_parts(ET.parse(path).getroot())
    except ET.ParseError as error:
        raise OSError(f"The GDAL file {path} does not read back: {error}.") from error
    if found != planned:
        raise OSError(f"The GDAL file {path} does not read back as written.")


def check_envi_metadata(found, time, planned):
    """Compare the metadata of an output raster as ENVI opened it with the header that
    write_raster_sidecars wrote (`planned`). Raises ValueError with the differences.

    `found`: {tag (any case): value} of ENVIRaster METADATA (IDL values: texts, numbers, numpy
    arrays). `time`: the ENVI TIME ACQUISITION of the raster (None or empty: none). Every header
    field other than the layout must be there with the planned value: numbers (data ignore
    value, classes, class lookup, color table) as numbers, the default stretch as two numbers
    and its type, texts item by item. The raster TIME must give the planned acquisition date,
    or be empty without one.
    """
    tags = {(_text(key) or "").strip().lower(): value for key, value in dict(found).items()}
    problems = []
    for name, text in planned["fields"].items():
        if name in _HDR_LAYOUT:
            continue
        if name not in tags:
            problems.append(f"no {name}")
            continue
        want = _hdr_items(text)
        got = _as_list(tags[name])
        if name in _HDR_NUMBERS:
            try:
                same = [float(v) for v in got] == [float(v) for v in want]
            except (TypeError, ValueError):
                same = False
        elif name == _HDR_STRETCH_FIELD:
            parts = " ".join(_text(v) or "" for v in got).split()
            wanted = text.split()
            try:
                same = len(parts) == len(wanted) == 3 and (
                    [float(v) for v in parts[:2]] == [float(v) for v in wanted[:2]]
                    and parts[2].lower() == wanted[2].lower()
                )
            except ValueError:
                same = False
        else:
            same = [(_text(v) or "").strip() for v in got] == want
        if not same:
            problems.append(f"{name} {got} (need {want})")
    acquired = (_text(time) or "").strip()
    match = _TIME_DATE.match(acquired)
    date = _calendar_date(*match.groups()) if match else None
    wanted = planned.get("acquisition_time") or None
    if (wanted or acquired) and date != wanted:
        problems.append(f"TIME {acquired!r} (need {wanted or 'none'})")
    if problems:
        raise ValueError(
            "the raster does not carry the metadata of its ENVI header "
            f"{planned.get('header')}: {'; '.join(problems)}."
        )
    return True


# Band selection ------------------------------------------------------------------------------


def _tokens(text):
    return [token.upper() for token in _TOKEN.findall(str(text or ""))]


def _file_name(uri):
    """The base name of a file path or URL, without a URL query ("?...") or fragment ("#..."),
    so that a token of a signed URL (for example "sig=...") never reaches an output. A URL (with
    "://") is cut at its first "?" or "#" before the base name is taken; for a local path, only a
    "?" in the base name ends it ("#" is a valid character of a Windows file name, and the
    Windows prefix "\\?\\" is in the folder part)."""
    text = str(uri or "")
    if "://" in text:
        text = text.split("?", 1)[0].split("#", 1)[0]
    return text.replace("\\", "/").rsplit("/", 1)[-1].split("?", 1)[0]


def _as_list(value):
    """A list of the items of `value`: an ndarray, list, tuple, a scalar or None (empty list).

    IDL arrays arrive as numpy arrays, IDL !null as None. No array is tested for truth.
    """
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.ravel().tolist() if value.ndim else [value.item()]
    if isinstance(value, (str, bytes)):
        return [value]
    try:
        return list(value)
    except TypeError:
        return [value]


def _wavelength_um(value):
    """A wavelength in micrometres, or None. Values above 100 are nanometres."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number / _NM_PER_UM if number > _NANOMETRE_ABOVE else number


def _pixel_size(raster):
    """The pixel size of a raster (the larger of its width and height, in the units of its CRS;
    metres for a projected CRS) from its "pixel_size" ([dx, dy] or one number), or None."""
    values = []
    for value in _as_list(raster.get("pixel_size")):
        try:
            number = abs(float(value))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number) or number == 0:
            return None
        values.append(number)
    return max(values) if values else None


def _ground_pixel(raster, cfg):
    """The pixel size of a raster in ground metres (the larger of its width and height), to
    compare band groups whose rasters have different CRSs: the "pixel_size" as given for a
    projected CRS in metres; for a geographic CRS (degrees: "crs_wkt" starts with GEOGCS, or
    "epsg" is the code of wgs84_wkt) and for Web Mercator, the size at the latitude of the raster
    centre ("centre": [x, y] in the CRS), on a sphere with the semi-major axis of
    cfg["ellipsoid"] (an estimate for the order only). None without a pixel size; the pixel size
    as given without the CRS facts or the centre."""
    size = _pixel_size(raster)
    if size is None:
        return None
    wkt = (_text(raster.get("crs_wkt")) or "").strip()
    try:
        code = int(np.asarray(raster.get("epsg")).reshape(()))
    except (TypeError, ValueError):
        code = 0
    centre = _as_list(raster.get("centre"))
    try:
        y = float(centre[1]) if len(centre) == 2 else math.nan
    except (TypeError, ValueError):
        y = math.nan
    if not math.isfinite(y):
        return size
    a = float(cfg["ellipsoid"]["semi_major_m"])
    if wkt.upper().startswith("GEOGCS") or (code > 0 and code == _wgs84_code(cfg)):
        values = [abs(float(v)) for v in _as_list(raster.get("pixel_size"))]
        dx, dy = (values * 2)[:2] if len(values) == 1 else values[:2]
        metres = math.radians(1.0) * a  # metres per degree of latitude on the sphere
        return max(dx * metres * math.cos(math.radians(y)), dy * metres)
    if code in _WEB_MERCATOR_CODES or any(name in _normal(wkt) for name in _WEB_MERCATOR_NAMES):
        return size * math.cos(math.atan(math.sinh(y / a)))
    return size


def _wgs84_code(cfg):
    """The EPSG code of cfg["wgs84_wkt"] (4326), or None."""
    try:
        return geojson_epsg(cfg)
    except (KeyError, ValueError):
        return None


def _dtype(raster):
    """The numpy dtype of a raster from its "data_type" (an ENVIRaster DATA_TYPE name such as
    "uint", or a numpy name such as "uint16"), or None when it is not given or not known."""
    name = (_text(raster.get("data_type")) or "").strip().lower()
    if not name:
        return None
    try:
        return np.dtype(_IDL_TYPES.get(name, name))
    except TypeError:
        return None


def _band_names(raster):
    return [str(name).strip() for name in _as_list(raster.get("band_names"))]


def _name_match(rasters, accepted, sizes=None):
    """(raster, band) of the best band-name match, or None.

    Rank 0: the whole band name is an accepted name. Rank 1: a token of the band name (letters
    and digits) is an accepted name. Rank 2: a token of the file name is an accepted name; only
    for a single-band raster (for example HLS "...v2.0.B8A.tif"). Among the matches the finest
    pixel wins (`sizes`: the ground pixel size of each raster, _ground_pixel; None: the
    "pixel_size" of the raster; a raster without one comes after those with one), then the lowest
    rank, then the first raster and band in the order given. A byte raster (a "data_type" of 8
    bits: TCI, SCL, Fmask) gives no match: no reflectance band is a byte.
    """
    best = None
    for r, raster in enumerate(rasters):
        dtype = _dtype(raster)
        if dtype is not None and dtype.itemsize == 1:
            continue
        names = _as_list(raster.get("band_names"))
        file_tokens = _tokens(_file_name(raster.get("uri"))) if len(names) == 1 else []
        size = _pixel_size(raster) if sizes is None else sizes[r]
        size = math.inf if size is None else size
        for b, name in enumerate(names):
            if str(name).strip().upper() in accepted:
                rank = 0
            elif any(token in accepted for token in _tokens(name)):
                rank = 1
            elif any(token in accepted for token in file_tokens):
                rank = 2
            else:
                continue
            if best is None or (size, rank) < best[:2]:
                best = (size, rank, r, b)
    return None if best is None else [best[2], best[3]]


def _wavelength_match(rasters, low_um, high_um, sizes=None):
    """(raster, band) whose wavelength is in [low, high] micrometres: the finest pixel first (as
    _name_match), then the nearest to the centre of the range, then the first raster and band."""
    centre = 0.5 * (low_um + high_um)
    best = None
    for r, raster in enumerate(rasters):
        size = _pixel_size(raster) if sizes is None else sizes[r]
        size = math.inf if size is None else size
        for b, value in enumerate(_as_list(raster.get("wavelengths_um"))):
            um = _wavelength_um(value)
            if um is None or not low_um <= um <= high_um:
                continue
            key = (size, abs(um - centre))
            if best is None or key < best[0]:
                best = (key, r, b)
    return None if best is None else [best[1], best[2]]


def select_bands(rasters, product, cfg):
    """Pick the six bands of one date. Returns [[raster_index, band_index], ...], blue first.

    `rasters`: list of {"band_names": [...], "wavelengths_um": [...] or None, "uri": str} with
    the optional "pixel_size" ([dx, dy]) and "data_type" (ENVIRaster DATA_TYPE). The band names
    and wavelengths can be numpy arrays, lists, tuples, a scalar or None. `product`: a key or a
    label of cfg["products"]. For each role (cfg["roles"]), a band name or a file-name token
    that equals one of the product's names for that role (case-insensitive) selects the band
    (see _name_match): the finest pixel first (in ground metres, _ground_pixel: the 10 m group of
    Sentinel-2 before the 20 m group, in any input order and in any CRS), then the better match,
    then the first raster. Without a name
    match, the band whose wavelength lies in cfg["wavelength_um"][role] (micrometres; nanometre
    values above 100 are converted) and is nearest to the centre of that range is used. A role
    without a band raises ValueError that names the role.
    """
    entry = _product(product, cfg)
    rasters = _as_list(rasters)
    if len(rasters) == 0:
        raise ValueError("No raster given.")
    for r, raster in enumerate(rasters):
        if len(_as_list(raster.get("band_names"))) == 0:
            raise ValueError(f"Raster {r} ({raster.get('uri')}) has no band names.")
    pairs = []
    sizes = [_ground_pixel(raster, cfg) for raster in rasters]
    for role, names in zip(cfg["roles"], entry["band_names"], strict=True):
        accepted = {str(name).strip().upper() for name in names}
        pair = _name_match(rasters, accepted, sizes)
        if pair is None:
            low, high = (float(v) for v in cfg["wavelength_um"][role])
            pair = _wavelength_match(rasters, low, high, sizes)
        if pair is None:
            found = [
                f"raster {r} {_file_name(raster.get('uri'))!r}: {_as_list(raster['band_names'])}"
                for r, raster in enumerate(rasters)
            ]
            raise ValueError(
                f"No {role} band for product {entry['label']!r}: no band name or file name "
                f"has one of {sorted(accepted)}, and no band has a wavelength in "
                f"{list(cfg['wavelength_um'][role])} micrometres. Bands found: {found}."
            )
        pairs.append(pair)
    if len({tuple(pair) for pair in pairs}) != len(pairs):
        raise ValueError(f"One band was selected for two roles: {pairs} for {cfg['roles']}.")
    return pairs


def band_texts(rasters, pairs, product, cfg):
    """The band of each role (select_bands `pairs`), for the output metadata: a list of texts,
    one per role of cfg["roles"], "<role>: band <n> (<band name>) of <file>; pixel <size> m; by
    band name" (or "by file name", "by wavelength <um> um"). <file>: the base name (and the
    product name of a SAFE raster, _scene_name), never a folder; <size>: the pixel size in ground
    metres (_ground_pixel, one decimal), or "pixel size not known". No comma: ENVI shows a header
    list item as written."""
    entry = _product(product, cfg)
    infos = _infos(rasters)
    texts = []
    for role, names, pair in zip(cfg["roles"], entry["band_names"], pairs, strict=True):
        r, b = int(pair[0]), int(pair[1])
        info = infos[r]
        accepted = {str(name).strip().upper() for name in names}
        name = info["band_names"][b] if b < len(info["band_names"]) else ""
        if name.upper() in accepted or accepted & set(_tokens(name)):
            how = "by band name"
        elif accepted & set(info["file_tokens"]):
            how = "by file name"
        else:
            waves = _as_list(info["raster"].get("wavelengths_um"))
            um = _wavelength_um(waves[b]) if b < len(waves) else None
            how = "by wavelength" + ("" if um is None else f" {um:g} um")
        size = _ground_pixel(info["raster"], cfg)
        pixel = "pixel size not known" if size is None else f"pixel {round(size, 1):g} m"
        text = f"{role}: band {b + 1} ({name}) of {_scene_name(info)}; {pixel}; {how}"
        texts.append(_LIST_FORBIDDEN.sub(";", text))
    return texts


# Input detection -----------------------------------------------------------------------------
#
# A raster of the IDL routine is a dict ("raster info"): "uri" (str), "band_names" (list),
# "wavelengths_um" (list or None), "pixel_size" ([dx, dy] in the units of its CRS),
# "data_type" (ENVIRaster DATA_TYPE), "class_names" (ENVI metadata "class names" or None),
# "reflectance_offsets" and "reflectance_gains" (ENVI metadata "data reflectance offset values"
# and "data reflectance gain values", one per band, or None), "time" (ENVI TIME ACQUISITION
# or ""), "nodata" (ENVI "data ignore value" or None), "epsg" (COORD_SYS_CODE, 0 without one),
# "crs_wkt" (COORD_SYS_STR) and "centre" ([x, y] of the raster centre in its CRS; _ground_pixel).
# Only "uri" and "band_names" are required; the others make the detection surer.


def _date_name(date, cfg):
    name = (_text(date) or "").strip()
    if name not in cfg["dates"]:
        raise ValueError(f"The date must be one of {cfg['dates']}, got {date!r}.")
    return name


def _path_parts(uri):
    """(base name, the names of the folders above it, nearest first, at most _NAME_PARENTS) of a
    path or URL. A URL loses its query and fragment first (as in _file_name)."""
    text = str(uri or "")
    if "://" in text:
        text = text.split("?", 1)[0].split("#", 1)[0]
    parts = [part for part in text.replace("\\", "/").split("/") if part]
    name = parts[-1].split("?", 1)[0] if parts else ""
    return name, parts[:-1][::-1][:_NAME_PARENTS]


def _info(raster, index):
    """The facts of one raster info that the detection uses (a new dict)."""
    raster = {} if raster is None else dict(raster)
    uri = _text(raster.get("uri")) or ""
    name, parents = _path_parts(uri)
    names = _band_names(raster)
    return {
        "index": index,
        "raster": raster,
        "uri": uri,
        "name": name,
        "parents": parents,
        "band_names": names,
        "upper": [n.upper() for n in names],
        "file_tokens": _tokens(name) if len(names) == 1 else [],
        "dtype": _dtype(raster),
        "pixel": _pixel_size(raster),
        "class_names": [str(c).strip() for c in _as_list(raster.get("class_names"))],
    }


def _infos(rasters):
    return [_info(raster, i) for i, raster in enumerate(_as_list(rasters))]


def _band_ids(info, band):
    """The upper-case names of band `band` of a raster: its band name, the tokens of the band
    name and, for a single-band raster, the tokens of the file name."""
    name = info["band_names"][band] if band < len(info["band_names"]) else ""
    return {name.upper(), *_tokens(name), *info["file_tokens"]}


def _tiff_items(info):
    """The GDAL_METADATA dataset items of the raster's file (tiff_metadata), {} when the file is
    not a local TIFF file or cannot be read. Read once per raster."""
    if "tiff" not in info:
        items = {}
        path = info["uri"]
        if path and "://" not in path and path.lower().endswith(_TIFF_SUFFIXES):
            if os.path.isfile(path):
                try:
                    items = tiff_metadata(path)
                except ValueError:
                    items = {}
        info["tiff"] = items
    return info["tiff"]


def tiff_metadata(path):
    """The dataset items (no "sample" attribute) of the GDAL_METADATA tag (TIFF tag 42112) of
    the first image of a TIFF or BigTIFF file: {name: text}; {} without the tag. The field-test
    stacks carry BOA_OFFSET and PROCESSING_BASELINE there (ENVI does not show them). Read with
    struct and xml.etree. Raises ValueError when the file cannot be read, is not a TIFF file or
    the tag is not XML."""
    name = _text(path) or ""
    try:
        with open(name, "rb") as handle:
            tags = _tiff_tags(handle, (_GDAL_METADATA,))
    except OSError as error:
        raise ValueError(f"the file cannot be read ({error.strerror or error})") from None
    text = tags.get(_GDAL_METADATA)
    if not text:
        return {}
    try:
        root = ET.fromstring(text)
    except ET.ParseError as error:
        raise ValueError(f"the GDAL metadata of the file is not XML ({error})") from None
    return {
        item.get("name"): (item.text or "").strip()
        for item in root.iter("Item")
        if item.get("name") and item.get("sample") is None
    }


def _landsat_marker(info):
    """("oli", name) or ("tm", name) for a Landsat Collection product (product ID, SR_B file
    name, MTL file, ENVI's SRB band names), else None."""
    for text in (info["name"], *info["parents"]):
        match = _LANDSAT_NAME.search(text)
        if match:
            return ("oli" if match.group(2) in _LANDSAT_OLI else "tm", match.group(0))
    if (
        _LANDSAT_SR.search(info["name"])
        or _LANDSAT_MTL.search(info["name"])
        or any(_LANDSAT_MTL_BAND.match(name) for name in info["band_names"])
    ):
        return ("oli", info["name"])
    return None


def _hls_marker(info):
    match = _HLS_NAME.search(info["name"])
    return None if match is None else match.group(1).upper()


def _l1c_marker(info):
    """The name that shows a raster of a Sentinel-2 Level-1C product, else None: opened by
    MTD_MSIL1C.xml, a MSIL1C product name in its file or folder names, the name of a Level-1C
    band file of a SAFE (T17RNK_20200101T160339_B02.jp2: no resolution suffix), or a
    MTD_MSIL1C.xml next to the raster (the places of _mtd_paths) whose PRODUCT_URI has the tile
    and the time of the raster name."""
    if info["name"].lower() == _S2_MTD_L1C.lower():
        return info["name"]
    for text in (info["name"], *info["parents"]):
        match = _S2_L1C_PRODUCT_NAME.search(text) or _S2_L1C_TOKEN.search(text)
        if match:
            return match.group(0)
    if _S2_L1C_TILE_FILE.match(info["name"]):
        return f"the Level-1C band file name {info['name']}"
    uri = info["uri"]
    tile, time = _tile_time(info["name"])
    if not uri or "://" in uri or tile is None or time is None:
        return None
    for path in _mtd_paths(uri, _S2_MTD_L1C):
        if not os.path.isfile(path):
            continue
        try:
            root = ET.parse(path).getroot()
        except (ET.ParseError, OSError):
            continue
        uris = _xml_elements(root, "PRODUCT_URI")
        product = (uris[0].text or "").strip() if uris else ""
        match = _S2_L1C_PRODUCT_NAME.search(product)
        if match and (match.group(2).upper(), match.group(1).upper()) == (tile, time):
            return f"{_S2_MTD_L1C} of {match.group(0)} next to {info['name']}"
    return None


def _s2_evidence(info):
    """The evidence (a text) that a raster belongs to a Sentinel-2 L2A product, else None:
    opened by MTD_MSIL2A.xml, a product name in its file or folder names, the name of a band file
    of a product, ENVI's SCL raster of a SAFE, or the GDAL item BOA_OFFSET of the field-test
    stacks. PROCESSING_BASELINE alone is no evidence: HLS S30 files carry it too."""
    if info["name"].lower() == _S2_MTD.lower():
        return _S2_MTD
    if _S2_TILE_FILE.match(info["name"]):
        return f"the band file name {info['name']}"
    for text in (info["name"], *info["parents"]):
        match = _S2_PRODUCT_NAME.search(text)
        if match:
            return f"the product name {match.group(0).rstrip('_')}"
    if _is_scl_raster(info):
        return f"the scene classification raster of {info['name'] or '?'}"
    if _TAG_BOA_OFFSET in _tiff_items(info):
        return f"the GeoTIFF item {_TAG_BOA_OFFSET} of {info['name']}"
    return None


def _is_scl_raster(info):
    return _SCL_RASTER in info["upper"] or any(
        name.upper().startswith(_SCL_CLASS_PREFIX) for name in info["class_names"]
    )


def _has_reflectance_metadata(info):
    raster = info["raster"]
    return bool(
        _as_list(raster.get("reflectance_gains")) or _as_list(raster.get("reflectance_offsets"))
    )


def _geochallenge_marker(info):
    items = _tiff_items(info)
    return (
        tuple(info["upper"]) == _GEOCHALLENGE_BANDS
        and info["dtype"] == _GEOCHALLENGE_DTYPE
        and _TAG_BOA_OFFSET not in items
        and _TAG_BASELINE not in items
        and not _has_reflectance_metadata(info)
    )


def _has_sentinel2_band(info):
    """True when a band of the raster is named B08, B8, B8A or B12: Sentinel-2 bands that HLS L30
    does not have."""
    return any(set(_NOT_L30_BANDS) & _band_ids(info, b) for b in range(len(info["band_names"])))


def _l30_band_set(infos, cfg):
    """True when the HLS L30 band names (cfg["products"]["hls_l30"]) select a band for every
    role, each at the HLS pixel size (_hls_pixel), and no raster has a band B08, B8, B8A or B12
    (Sentinel-2 bands that L30 does not have): HLS L30 without its file names. The bands are
    matched as in select_bands (the finest pixel in ground metres first), in any CRS."""
    if any(_has_sentinel2_band(info) for info in infos):
        return False
    rasters = [info["raster"] for info in infos]
    sizes = [_ground_pixel(raster, cfg) for raster in rasters]
    for names in cfg["products"][_HLS_L30]["band_names"]:
        pair = _name_match(rasters, {str(name).strip().upper() for name in names}, sizes)
        if pair is None:
            return False
        if not _hls_pixel(infos[pair[0]]["pixel"], sizes[pair[0]]):
            return False
    return True


def _hls_pixel(size, ground):
    """True when a raster has the HLS pixel size. `size`: its pixel size in the units of its CRS
    (_pixel_size); `ground`: in ground metres (_ground_pixel). A CRS in metres (the two are
    equal): exactly _HLS_PIXEL_M. A CRS whose pixel size _ground_pixel converts (degrees, Web
    Mercator): the ground size is nearer to _HLS_PIXEL_M than to any other pixel size of the
    products (_PRODUCT_PIXELS_M), because the pixel of a raster in such a CRS is not exactly
    30 m on the ground (for example 0.000278 degrees: about 30.9 m at 27 degrees north)."""
    if size is None or ground is None:
        return False
    if math.isclose(size, ground, rel_tol=0.0, abs_tol=1e-9):
        return math.isclose(size, _HLS_PIXEL_M, rel_tol=0.0, abs_tol=1e-6)
    return min(_PRODUCT_PIXELS_M, key=lambda value: abs(value - ground)) == _HLS_PIXEL_M


def _names_text(infos):
    names = sorted({info["name"] or "?" for info in infos})
    return ", ".join(names[:4]) + (", ..." if len(names) > 4 else "")


def _label(key, cfg):
    return str(cfg["products"][key]["label"])


def _evidence(infos, cfg, when):
    """(kind, text) of the positive evidence of the rasters of one date, or (None, None)
    (module docstring, Input detection). Raises ValueError for Landsat Collection 2, Landsat 4
    to 7, Sentinel-2 Level-1C, and HLS L30 and S30 files in one date: these stop the run for
    every product."""
    l30 = _label(_HLS_L30, cfg)
    for info in infos:
        marker = _landsat_marker(info)
        if marker is None:
            continue
        sensor, name = marker
        if sensor == "tm":
            raise ValueError(
                f"The {when} rasters are Landsat 4 to 7 data ({name}). The tool takes no Landsat "
                f"TM or ETM+ data: use HLS v2.0 L30 (Landsat 8 and 9) and set the {when} product "
                f"to {l30}."
            )
        raise ValueError(
            f"The {when} rasters are Landsat Collection 2 Level-2 data ({name}), which the tool "
            "does not take (the model was trained on Sentinel-2 L2A and HLS). Use HLS v2.0 L30, "
            f"the same Landsat 8 and 9 data harmonized as in training, and set the {when} "
            f"product to {l30}."
        )
    for info in infos:
        name = _l1c_marker(info)
        if name is not None:
            raise ValueError(
                f"The {when} rasters are Sentinel-2 Level-1C ({name}). Level-1C is "
                "top-of-atmosphere reflectance; the model needs Level-2A. Use the Level-2A "
                f"product of the scene and set the {when} product to {_label(_S2L2A, cfg)}."
            )
    hls = {}
    for info in infos:
        marker = _hls_marker(info)
        if marker:
            hls.setdefault(marker, info["name"])
    if len(hls) > 1:
        raise ValueError(
            f"The {when} rasters mix HLS L30 and HLS S30 files; give the files of one HLS granule "
            "for each date."
        )
    if hls:
        marker, name = hls.popitem()
        kind = _HLS_L30 if marker == "L30" else _HLS_S30
        return kind, f"the file name {name}"
    for info in infos:
        text = _s2_evidence(info)
        if text is not None:
            return _S2L2A, text
    for info in infos:
        if _geochallenge_marker(info):
            return _GEOCHALLENGE, (
                f"the layout of {info['name']}: the bands {' '.join(_GEOCHALLENGE_BANDS)}, uint16"
            )
    if _l30_band_set(infos, cfg):
        return _HLS_L30, "the bands B02 to B07 at 30 m and no B08, B8A or B12 band"
    return None, None


def _detect(infos, product, cfg, date):
    """(kind, source) of the rasters of one date for the product key `product` (module
    docstring, Input detection). `source`: the evidence (a text), or _CHOICE_SOURCE. Raises
    ValueError for Landsat Collection 2, Landsat 4 to 7, Level-1C, HLS L30 and S30 files in one
    date, evidence of a kind that the product does not take (the message names the product to
    set), and Landsat HLS without evidence."""
    label = _label(product, cfg)
    when = f"{date}-fire"
    if not infos:
        raise ValueError(f"No {when} raster given.")
    kind, source = _evidence(infos, cfg, when)
    if kind is not None:
        if kind in _PRODUCT_KINDS[product]:
            return kind, source
        right = _label(_KIND_PRODUCT[kind], cfg)
        raise ValueError(
            f"The {when} rasters look like {right} ({_KIND_LABELS[kind]}: {source}), not "
            f"{label}. Set the {when} product to {right}."
        )
    if product == _HLS_L30:
        raise ValueError(
            f"The {when} rasters are not HLS v2.0 L30 ({_names_text(infos)}). For {label} the "
            "tool takes only HLS v2.0 L30: the files HLS.L30.<tile>.<time>.v2.0.B02.tif to "
            ".B07.tif, or rasters with the bands B02 to B07 at 30 m and no B08, B8A or B12 band."
        )
    if product == _S2L2A and any(
        info["dtype"] is not None and info["dtype"].kind == "f" for info in infos
    ):
        return _S2_REFLECTANCE, "floating bands (reflectance or DN; no product marker found)"
    return _PRODUCT_KINDS[product][0], _CHOICE_SOURCE


def detect_kind(rasters, product, cfg, date):
    """The input kind of one date: {"kind", "label", "source", "product", "product_label",
    "family"} (texts; module docstring, Input detection). `rasters`: the raster infos of the
    date (all inputs, in input order). `product`: the product of the date (a key or a label of
    cfg["products"]). Raises ValueError (see _detect)."""
    key = product_key(product, cfg)
    kind, source = _detect(_infos(rasters), key, cfg, _date_name(date, cfg))
    return {
        "kind": kind,
        "label": _KIND_LABELS[kind],
        "source": source,
        "product": key,
        "product_label": _label(key, cfg),
        "family": str(cfg["products"][key]["family"]),
    }


def _plan_product(plan):
    """The product key of a plan of plan_date or detect_kind (from its kind when it has none)."""
    return plan["product"] if "product" in plan else _KIND_PRODUCT[plan["kind"]]


def check_pair(pre, post, cfg):
    """Raise ValueError when the products of the two dates (a pre-fire and a post-fire plan of
    plan_date or detect_kind) are of two families (cfg["products"][key]["family"]): HLS S30 with
    HLS L30 is allowed (as in training), Sentinel-2 Level-2A with HLS is not. Returns True."""
    keys = [_plan_product(plan) for plan in (pre, post)]
    families = [cfg["products"][key]["family"] for key in keys]
    if families[0] != families[1]:
        groups = {}
        for entry in cfg["products"].values():
            groups.setdefault(entry["family"], []).append(str(entry["label"]))
        options = "; or ".join(
            "both " + " or ".join(labels) + (" (they can be mixed)" if len(labels) > 1 else "")
            for labels in groups.values()
        )
        raise ValueError(
            f"The pre-fire product is {_label(keys[0], cfg)} and the post-fire product is "
            f"{_label(keys[1], cfg)}. The model was never trained on these two products in one "
            f"fire. Give the two dates as {options}."
        )
    return True


# BOA offset evidence ---------------------------------------------------------------------------


def _baseline_offset(baseline, cfg):
    """The DN offset of a processing baseline (a text such as "05.12" or the digits of Nxxyy):
    s2l2a_offset.offset_dn from s2l2a_offset.baseline on, else 0. None for a text that is not a
    number."""
    try:
        value = float(baseline)
    except (TypeError, ValueError):
        return None
    limit = float(cfg["s2l2a_offset"]["baseline"])
    return int(cfg["s2l2a_offset"]["offset_dn"]) if value >= limit else 0


def _allowed_offsets(cfg):
    return {0, int(cfg["s2l2a_offset"]["offset_dn"])}


def _tile_time(name):
    """(tile such as "17RNK", sensing time such as "20260206T160339") of a file name, or None
    for a part it does not have. The first time of the name is the sensing time."""
    tile = _TILE_TOKEN.search(name)
    time = _TIME_TOKEN.search(name)
    return (tile.group(1).upper() if tile else None, time.group(1).upper() if time else None)


def _scene_tokens(name):
    """(tile, time) of the scene of a file name: _tile_time, and for an HLS v2.0 name its tile and
    its time yyyydddThhmmss. None for a part that the name does not have."""
    hls = _HLS_NAME.search(name or "")
    if hls is not None:
        return hls.group(2).upper(), hls.group(3).upper()
    return _tile_time(name or "")


def _product_folder(info):
    """The Sentinel-2 L2A product name (S2B_MSIL2A_<time>_N<baseline>_R<orbit>_T<tile>, a match of
    _S2_PRODUCT_NAME) of the nearest folder above a raster that has one, or None."""
    for text in info["parents"]:
        match = _S2_PRODUCT_NAME.search(text)
        if match:
            return match
    return None


def _scene(info):
    """(tile, time) of the scene of a raster (a raster info of _info): _scene_tokens of its file
    name; a part that the name does not have comes from the nearest folder above it with a
    Sentinel-2 L2A product name. ENVI opens every raster of a SAFE by its MTD_MSIL2A.xml, so the
    tile and the time of such a raster are only in the name of its .SAFE folder
    (S2B_MSIL2A_20260206T160339_N0512_R097_T17RNK_20260206T213114.SAFE/MTD_MSIL2A.xml). None for
    a part that neither has."""
    tile, time = _scene_tokens(info["name"])
    if tile is None or time is None:
        match = _product_folder(info)
        if match is not None:
            tile = tile or match.group(4).upper()
            time = time or match.group(1).upper()
    return tile, time


def _scene_name(info):
    """The base name of a raster for a message, with its product name when the scene comes from
    the folder ("MTD_MSIL2A.xml of S2B_MSIL2A_20260206T160339_N0512_R097_T17RNK"): the rasters of
    a SAFE all have the name MTD_MSIL2A.xml. No folder other than a product name goes into it."""
    name = info["name"] or "?"
    if _scene_tokens(info["name"]) == (None, None):
        match = _product_folder(info)
        if match is not None:
            return f"{name} of {match.group(0).rstrip('_')}"
    return name


def _same_scene(a, b):
    """True when two scenes (tile, time) can be one: each part is equal, or missing in one."""
    return all(x is None or y is None or x == y for x, y in zip(a, b, strict=True))


def _is_byte(info):
    return info["dtype"] is not None and info["dtype"].itemsize == 1


def _date_scene(infos):
    """The scene of one date and its rasters: ((tile, time), [raster indices]).

    The scene is that of the first raster in input order with a tile or a time (_scene) that is
    not a byte raster (QA, TCI), completed by the next rasters that fit it (a name with the tile
    only, then one with the time). The indices: the rasters whose scene fits it (_same_scene);
    a raster without tile and time fits every scene. (None, None) and all rasters when no raster
    has a tile or a time."""
    scene = (None, None)
    for info in infos:
        if _is_byte(info):
            continue
        own = _scene(info)
        if _same_scene(scene, own):
            scene = tuple(a if a is not None else b for a, b in zip(scene, own, strict=True))
    members = [info["index"] for info in infos if _same_scene(scene, _scene(info))]
    return scene, members


def _scene_text(scene):
    """ "tile 17RNK, time 20260206T160339" of a scene (the parts that it has)."""
    parts = [
        f"{what} {value}" for what, value in zip(("tile", "time"), scene, strict=True) if value
    ]
    return "; ".join(parts) or "no tile or time"


def _used_scene(infos, used):
    """The scene of the rasters of the roles (one scene: plan_date takes the bands from one)."""
    scene = (None, None)
    for r in used:
        own = _scene(infos[r])
        scene = tuple(a if a is not None else b for a, b in zip(scene, own, strict=True))
    return scene


class QaError(ValueError):
    """An error of the QA layer of a date (find_qa): the IDL routine names the QA raster parameter
    of the date in the message, not the rasters."""


def _xml_elements(root, tag):
    return [element for element in root.iter() if element.tag.rsplit("}", 1)[-1] == tag]


def _mtd_paths(path, name=_S2_MTD):
    """The places of the product metadata file `name` (MTD_MSIL2A.xml, or MTD_MSIL1C.xml) of a
    raster file: its folder, up to _MTD_PARENTS folders above it, and the product folders next to
    it (a folder whose name, with "_", starts the file name: the field-test stack
    S2B_..._20260206T213114_stack_20m.tif next to S2B_..._213114)."""
    folder = os.path.dirname(path)
    yield os.path.join(folder, name)
    parent = folder
    for _ in range(_MTD_PARENTS):
        above = os.path.dirname(parent)
        if not above or above == parent:
            break
        parent = above
        yield os.path.join(parent, name)
    yield from (os.path.join(folder, entry, name) for entry in _product_folders(path))


def _product_folders(path):
    """The names of the folders next to a file whose name, with "_", starts the file stem."""
    folder = os.path.dirname(path)
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    try:
        entries = sorted(os.listdir(folder or "."))
    except OSError:
        return []
    return [
        entry
        for entry in entries
        if stem.startswith(entry.lower() + "_") and os.path.isdir(os.path.join(folder, entry))
    ]


def _mtd_offset(info, cfg):
    """(DN offset, source text) of the MTD_MSIL2A.xml of a raster, or None. The raster's own file
    (a SAFE opened by the MTD) is used as it is; another MTD only when the tile and the sensing
    time of its PRODUCT_URI equal those of the raster name. The offset is BOA_ADD_OFFSET of
    band_id 1 (B02), as ENVI reads it. An MTD without BOA_ADD_OFFSET (products before processing
    baseline 04.00) gives the offset of its PROCESSING_BASELINE (_baseline_offset), or 0 without
    one; the source text says that the element is missing."""
    uri = info["uri"]
    if not uri or "://" in uri:
        return None
    own = info["name"].lower() == _S2_MTD.lower()
    tile, time = _tile_time(info["name"])
    if not own and (tile is None or time is None):
        return None
    for path in [uri] if own else _mtd_paths(uri):
        if not os.path.isfile(path):
            continue
        try:
            root = ET.parse(path).getroot()
        except (ET.ParseError, OSError):
            continue
        uris = _xml_elements(root, "PRODUCT_URI")
        product = (uris[0].text or "").strip() if uris else ""
        if not own:
            match = _S2_PRODUCT_NAME.search(product)
            if not match or (match.group(4).upper(), match.group(1).upper()) != (tile, time):
                continue
        offsets = [
            element
            for element in _xml_elements(root, "BOA_ADD_OFFSET")
            if element.get("band_id") == _MTD_BLUE_BAND_ID
        ]
        name = f"{_S2_MTD} of {product or info['name']}"
        if offsets:
            try:
                value = int(float((offsets[0].text or "").strip()))
            except ValueError:
                continue
            return value, f"{name} (BOA_ADD_OFFSET {value})"
        baselines = _xml_elements(root, "PROCESSING_BASELINE")
        baseline = (baselines[0].text or "").strip() if baselines else ""
        value = _baseline_offset(baseline, cfg)
        if value is None:
            return 0, f"{name} (no BOA_ADD_OFFSET and no processing baseline: 0)"
        return value, f"{name} (no BOA_ADD_OFFSET; processing baseline {baseline})"
    return None


def _envi_offset(info, bands, cfg):
    """(DN offset, source text) of ENVI's reflectance offset and gain of the selected `bands` of
    a raster (round(offset / gain), as ENVI's SAFE reader gives -0.1 and 1e-4), or None. Bands
    that disagree raise ValueError."""
    raster = info["raster"]
    offsets = _as_list(raster.get("reflectance_offsets"))
    gains = _as_list(raster.get("reflectance_gains"))
    values = set()
    for band in bands:
        if band >= len(offsets) or band >= len(gains):
            continue
        try:
            offset, gain = float(offsets[band]), float(gains[band])
        except (TypeError, ValueError):
            continue
        if math.isfinite(offset) and math.isfinite(gain) and gain != 0:
            values.add(int(round(offset / gain)))
    if not values:
        return None
    if len(values) > 1:
        raise ValueError(
            f"The ENVI metadata of {info['name']} gives the bands different reflectance offsets "
            f"({sorted(values)} DN)."
        )
    value = values.pop()
    return value, f"ENVI reflectance offset and gain of {info['name']} ({value} DN)"


def offset_evidence(rasters, pairs, kind, cfg):
    """The metadata rules (1) to (5) of the BOA offset of one date (module docstring, Input
    detection): a list of {"rule": 1 to 5, "value": DN offset, "source": text}, in rule order.

    `rasters`: the raster infos of the date; `pairs`: select_bands of the date (the rasters and
    bands of the roles); `kind`: detect_kind. Only the base names of files go into the texts. A
    value that is not 0 or s2l2a_offset.offset_dn raises ValueError.
    """
    infos = _infos(rasters)
    bands = {}
    for r, b in pairs:
        bands.setdefault(int(r), []).append(int(b))
    found = []
    for rule in (1, 2, 3, 4):
        for r in sorted(bands):
            info = infos[r]
            if rule == 1:
                item = _envi_offset(info, bands[r], cfg)
            elif rule == 2:
                items = _tiff_items(info)
                item = None
                if _TAG_BOA_OFFSET in items:
                    try:
                        value = int(float(items[_TAG_BOA_OFFSET]))
                    except ValueError:
                        value = None
                    if value is not None:
                        item = (value, f"GeoTIFF item BOA_OFFSET {value} of {info['name']}")
                elif _TAG_BASELINE in items:
                    value = _baseline_offset(items[_TAG_BASELINE], cfg)
                    if value is not None:
                        text = f"GeoTIFF item PROCESSING_BASELINE {items[_TAG_BASELINE]}"
                        item = (value, f"{text} of {info['name']}")
            elif rule == 3:
                item = _mtd_offset(info, cfg)
            else:
                item = None
                for text in (info["name"], *info["parents"]):
                    match = _S2_PRODUCT_NAME.search(text)
                    if match:
                        value = _baseline_offset(f"{match.group(2)}.{match.group(3)}", cfg)
                        item = (
                            value,
                            f"processing baseline N{match.group(2)}{match.group(3)} "
                            f"of the product name {match.group(0).rstrip('_')}",
                        )
                        break
            entry = (
                None if item is None else {"rule": rule, "value": int(item[0]), "source": item[1]}
            )
            if entry is not None and entry not in found:
                found.append(entry)
    if kind in (_HLS_S30, _HLS_L30):
        found.append({"rule": 5, "value": 0, "source": "HLS v2.0 file name (no offset)"})
    elif kind == _GEOCHALLENGE:
        found.append({"rule": 5, "value": 0, "source": "GeoChallenge GeoTIFF layout (no offset)"})
    allowed = _allowed_offsets(cfg)
    for item in found:
        if item["value"] not in allowed:
            raise ValueError(
                f"The {item['source']} is a DN offset of {item['value']}; the tool takes only "
                f"{sorted(allowed)}. Set the BOA offset of the date in the Advanced options."
            )
    return found


# QA raster -------------------------------------------------------------------------------------


def _qa_type(info, band):
    """The QA type ("scl" or "fmask") of a band of a raster from the raster itself (band name,
    file-name token of a single-band raster, ENVI's SCL raster or its SC_* class names, an HLS
    Fmask file name), or None."""
    ids = _band_ids(info, band)
    types = {kind for name, kind in _QA_NAMES.items() if name in ids}
    if _is_scl_raster(info):
        types.add(_QA_SCL)
    if len(types) == 1:
        return types.pop()
    return None


def _qa_band_text(info, band):
    """The QA band for the dialog label and the output metadata: "band n (name) of file" for a
    multi-band raster; the band name and the file for a raster of a SAFE opened by its
    MTD_MSIL2A.xml (all its rasters have that file); else the file."""
    name = info["band_names"][band] if band < len(info["band_names"]) else ""
    count = len(info["band_names"])
    if count > 1:
        return f"band {band + 1} ({name}) of {info['name']}"
    if name and info["name"].lower() == _S2_MTD.lower():
        return f"{name} of {info['name']}"
    return info["name"]


def _qa_candidate(info, band, rule, source, path=None):
    return {
        "rule": rule,
        "source": source,
        "raster": info["index"] if info is not None else None,
        "band": band,
        "uri": path if path is not None else info["uri"],
        "type": _qa_type(info, band) if info is not None else None,
        "text": _qa_band_text(info, band) if info is not None else _file_name(path),
    }


def _qa_files(infos, used, kind):
    """Rule 3: QA files next to the rasters of the roles with the same tile and sensing time."""
    found = {}
    for r in used:
        info = infos[r]
        path = info["uri"]
        if not path or "://" in path:
            continue
        folder = os.path.dirname(path)
        names = []
        if kind in (_HLS_S30, _HLS_L30):
            match = _HLS_NAME.search(info["name"])
            if match:
                granule = info["name"][match.start() : match.end() - 1]
                names.append((folder, _HLS_FMASK.format(granule=granule)))
        else:
            tile, time = _tile_time(info["name"])
            if tile is not None and time is not None:
                folders = [folder, os.path.join(os.path.dirname(folder), "R20m")]
                folders += [os.path.join(folder, entry) for entry in _product_folders(path)]
                for place in folders:
                    for suffix in (".tif", ".jp2"):
                        names.append((place, f"T{tile}_{time}_SCL_20m{suffix}"))
        for place, name in names:
            candidate = os.path.join(place, name)
            if os.path.isfile(candidate):
                found.setdefault(os.path.normcase(os.path.abspath(candidate)), candidate)
    return list(found.values())


def _file_qa_type(path):
    tokens = set(_tokens(_file_name(path)))
    types = {kind for name, kind in _QA_NAMES.items() if name in tokens}
    return types.pop() if len(types) == 1 else None


def find_qa(rasters, pairs, kind, cfg, date, qa_raster=None, product_rasters=None):
    """The QA raster of one date (module docstring, Input detection): {"rule", "source",
    "raster", "band", "uri", "type", "type_source", "text"}.

    "rule": "manual" (the QA raster of the task, when the search does not find it), "input band"
    (rule 1), "product raster" (rule 2), "file" (rule 3) or "none". "source": the list that
    "raster" indexes: "manual" (the one raster `qa_raster`), "input" (`rasters`), "product"
    (`product_rasters`), or None; for "file", "uri" is the file to open (ENVI::OpenRaster) and
    "raster" is None. "band": the band index (0 first) to read. "type": "scl" or "fmask" (None for
    "none"); "type_source": where the type comes from. "text": the base name (and band) for the
    dialog label and the output metadata, with how the layer was found: "(found in the input)",
    "(found in the product)", "(found next to the input)" or "(given)".

    `rasters`: the raster infos of the date; `pairs`: its select_bands; `kind`: detect_kind (the
    product that takes the kind gives the QA type that it needs: cfg["products"][key]["qa"]);
    `qa_raster`: the raster info of PRE_QA_RASTER or POST_QA_RASTER, or None; `product_rasters`:
    the raster infos of the rasters that ENVI opens from the MTD_MSIL2A.xml of the inputs
    (product_uris), or None.

    A QA raster of the task wins. When the search finds the same raster and band (the dialog
    puts what it finds into the QA field), the result records the rule of the search, so that the
    output metadata says "found", not "given"; the source stays "manual". A QA raster of the task
    whose scene (_scene: the tile and the time of its file name, or of the name of its SAFE
    folder) differs from that of the rasters of the roles stops the run (for example a QA raster
    of another date that Restore Parameter Values brought back). The search takes only the
    rasters of the scene of the roles (_qa_search). Raises QaError (a ValueError): several
    candidates of the first rule that finds one; a multi-band QA raster without one band named SCL
    or Fmask; a QA raster of the task of another scene; a QA type that is not the type of the
    product (an SCL layer for HLS, an Fmask layer for Sentinel-2 Level-2A).
    """
    date = _date_name(date, cfg)
    when = f"{date}-fire"
    infos = _infos(rasters)
    roles = {(int(r), int(b)) for r, b in pairs}
    used = sorted({r for r, _ in roles})
    product = _KIND_PRODUCT[kind]
    if qa_raster is not None:
        info = _info(qa_raster, 0)
        count = max(1, len(info["band_names"]))
        if count == 1:
            band = 0
        else:
            named = [b for b in range(count) if _qa_type(info, b) is not None]
            if len(named) != 1:
                raise QaError(
                    f"The {when} QA raster {info['name']} has {count} bands and "
                    f"{'several' if named else 'none'} named SCL or Fmask. Give one band (the "
                    "Sentinel-2 SCL or the HLS Fmask), or leave the QA raster empty: the tool "
                    "then finds it."
                )
            band = named[0]
        chosen = _qa_candidate(info, band, "manual", "manual")
        try:
            candidates = _qa_search(infos, roles, used, kind, cfg, product_rasters)
        except ValueError:
            candidates = []
        if len(candidates) == 1 and _same_qa(candidates[0], info, band):
            chosen["rule"] = candidates[0]["rule"]
            chosen["text"] = candidates[0]["text"] + _QA_FOUND[chosen["rule"]]
        else:
            chosen["text"] += " (given)"
    else:
        chosen = None
        candidates = _qa_search(infos, roles, used, kind, cfg, product_rasters)
        if len(candidates) > 1:
            texts = [candidate["text"] for candidate in candidates]
            if len(set(texts)) < len(texts):  # the same name in two folders: give the folders
                texts = [
                    f"{text} in {os.path.normpath(os.path.dirname(candidate['uri']) or '.')}"
                    for text, candidate in zip(texts, candidates, strict=True)
                ]
            raise QaError(
                f"The tool found {len(candidates)} QA layers for the {when} rasters "
                f"({'; '.join(texts)}). Give the {when} QA raster yourself."
            )
        if candidates:
            chosen = candidates[0]
            chosen["text"] += _QA_FOUND[chosen["rule"]]
    if chosen is None:
        return {
            "rule": "none",
            "source": None,
            "raster": None,
            "band": None,
            "uri": None,
            "type": None,
            "type_source": None,
            "text": "none (no QA raster found)",
        }
    expected = str(cfg["products"][product]["qa"])
    if chosen["type"] is None:
        chosen["type"] = expected
        chosen["type_source"] = "the product (the QA raster gives no type)"
    else:
        chosen["type_source"] = "the QA raster"
    if chosen["type"] != expected:
        names = {_QA_SCL: "an SCL layer (Sentinel-2 L2A)", _QA_FMASK: "an Fmask layer (HLS)"}
        raise QaError(
            f"The {when} QA raster {chosen['text']} is {names[chosen['type']]}, but the {when} "
            f"product {_label(product, cfg)} needs {names[expected]}."
        )
    if qa_raster is not None:
        _check_qa_scene(_info(qa_raster, 0), [infos[r] for r in used], when)
    return chosen


_QA_FOUND = {
    "input band": " (found in the input)",
    "product raster": " (found in the product)",
    "file": " (found next to the input)",
}


def _qa_search(infos, roles, used, kind, cfg, product_rasters):
    """The QA candidates of the first rule (1 to 3 of find_qa) that finds one: a list (empty
    when no rule finds one). Only the input and product rasters of the scene of the rasters of
    the roles (_scene, _same_scene: the same tile and time, or none) are searched: a QA raster of
    another tile or date in the input is never the QA layer of the date."""
    product = _KIND_PRODUCT[kind]
    skip = set(_ignored(infos, used, product, cfg))
    scene = _used_scene(infos, used)
    inputs = [i for i in infos if i["index"] not in skip and _same_scene(scene, _scene(i))]
    candidates = []
    for info in inputs:
        for b in range(len(info["band_names"])):
            if (info["index"], b) not in roles and _QA_NAMES.keys() & _band_ids(info, b):
                candidates.append(_qa_candidate(info, b, "input band", "input"))
    if candidates:
        return candidates
    seen = {(info["uri"], tuple(info["upper"])) for info in infos}
    for info in inputs:
        if _is_scl_raster(info) and (info["index"], 0) not in roles:
            candidates.append(_qa_candidate(info, 0, "product raster", "input"))
    for info in _infos(product_rasters):
        if (
            _is_scl_raster(info)
            and (info["uri"], tuple(info["upper"])) not in seen
            and _same_scene(scene, _scene(info))
        ):
            candidates.append(_qa_candidate(info, 0, "product raster", "product"))
    if candidates:
        return candidates
    for path in _qa_files(infos, used, kind):
        candidate = _qa_candidate(None, 0, "file", "file", path)
        candidate["type"] = _file_qa_type(path)
        candidates.append(candidate)
    return candidates


def _same_qa(candidate, info, band):
    """True when a QA candidate of the search is the raster `info` (the QA raster of the task)
    and its band `band`: the same file (case and separators ignored), band and band names."""
    if os.path.normcase(os.path.abspath(candidate["uri"] or "")) != os.path.normcase(
        os.path.abspath(info["uri"] or "")
    ):
        return False
    if int(candidate["band"]) != int(band):
        return False
    if candidate["raster"] is None:  # a file of rule 3: one band
        return len(info["band_names"]) <= 1
    return True


def _check_qa_scene(info, used, when):
    """Raise QaError when the scene of the QA raster `info` (_scene: the tile and the time of
    its file name, or of the name of its SAFE folder) has a tile or a time that differs from
    those of the rasters of the roles `used` (raster infos that have them). A raster without
    tile or time is not compared."""
    tile, time = _scene(info)
    scenes = [_scene(item) for item in used]
    tiles = {t for t, _ in scenes if t}
    times = {s for _, s in scenes if s}
    wrong = []
    if tile and tiles and tile not in tiles:
        wrong.append(f"tile {tile}, not {', '.join(sorted(tiles))}")
    if time and times and time not in times:
        wrong.append(f"time {time}, not {', '.join(sorted(times))}")
    if wrong:
        raise QaError(
            f"The {when} QA raster {_scene_name(info)} is of another scene than the {when} "
            f"rasters ({'; '.join(wrong)}). Give the QA raster of the same scene, or leave the "
            f"{when} QA raster empty: the tool then finds it."
        )


def product_uris(rasters):
    """The distinct files of the input rasters that are a Sentinel-2 product opened by its
    MTD_MSIL2A.xml (case ignored), in input order: the IDL routine opens each with
    ENVI::OpenRaster and gives the rasters to find_qa as `product_rasters` (rule 2)."""
    found = {}
    for info in _infos(rasters):
        if info["name"].lower() == _S2_MTD.lower():
            found.setdefault(os.path.normcase(info["uri"]), info["uri"])
    return list(found.values())


def check_qa(qa, qa_type, cfg, date):
    """Raise ValueError when the QA band of one date (the source band or the band on the grid)
    does not fit its type: integer values, and for "scl" the classes 0 to 11. Returns True."""
    data = np.asarray(qa)
    when = f"{_date_name(date, cfg)}-fire"
    if not (np.issubdtype(data.dtype, np.integer) or data.dtype == bool):
        if data.size and not np.array_equal(data, np.rint(data)):
            raise ValueError(f"The {when} QA band holds values that are not integers.")
    if (
        (_text(qa_type) or "") == _QA_SCL
        and data.size
        and (data.min() < 0 or data.max() > _SCL_MAX)
    ):
        raise ValueError(
            f"The {when} QA band has values {data.min():g} to {data.max():g}, so it is not a "
            f"Sentinel-2 SCL layer (classes 0 to {_SCL_MAX}). Give the right QA raster, or set the "
            "cloud mask in the Advanced options."
        )
    return True


def _ignored(infos, used, product, cfg):
    """The rasters of a date that give no band of a role, hold a band of a role of the product key
    `product` by name, and are of another scene than the rasters of the roles: their scene
    (_scene: the file name, or the name of its SAFE folder) has a tile or a time that the rasters
    of the roles do not have (another tile or date: the tool makes no mosaic yet). A band group of
    the same scene (for example the 20 m bands next to the 10 m bands of one product) is not
    counted. Byte rasters (QA, TCI) are not counted (_other_scene_qa)."""
    entry = cfg["products"][product]
    names = {str(n).strip().upper() for role in entry["band_names"] for n in role}
    scenes = [_scene(infos[r]) for r in used]
    tiles = {tile for tile, _ in scenes if tile}
    times = {time for _, time in scenes if time}
    ignored = []
    for info in infos:
        if info["index"] in used:
            continue
        if _is_byte(info):
            continue
        if not any(names & _band_ids(info, b) for b in range(len(info["band_names"]))):
            continue
        tile, time = _scene(info)
        if (tile and tiles and tile not in tiles) or (time and times and time not in times):
            ignored.append(info["index"])
    return ignored


def _other_scene_qa(infos, used):
    """The input rasters of a date with a QA layer (a band named SCL or Fmask, or ENVI's SCL
    raster of a SAFE) whose scene is not the scene of the rasters of the roles: the QA search
    does not take them (_qa_search)."""
    scene = _used_scene(infos, used)
    return [
        info["index"]
        for info in infos
        if info["index"] not in used
        and not _same_scene(scene, _scene(info))
        and (
            _is_scl_raster(info)
            or any(_QA_NAMES.keys() & _band_ids(info, b) for b in range(len(info["band_names"])))
        )
    ]


def plan_date(rasters, product, cfg, date, qa_raster=None, product_rasters=None, options=None):
    """Everything that the tool finds about one date before it reads pixels: a dict

    {"date", "product" (the key of cfg["products"]), "product_label", "family", "kind",
    "kind_label", "kind_source" (the evidence of the kind, or the product choice),
    "product_offset" (the DN offset of the product, or None for "auto"), "pairs"
    (select_bands on the rasters of one scene, indices of `rasters`), "used" (the raster indices
    of the roles), "bands" (band_texts: the band of each role, for the output metadata),
    "scene" (the tile and time of the bands, a text), "ignored" (raster indices that hold role
    bands but give none: no mosaic yet), "uris" (the files of the rasters, in input order),
    "evidence" (offset_evidence; empty for a product with a fixed offset: no metadata chain),
    "qa" (find_qa), "warnings" (texts)}.

    The bands come from one scene (_date_scene: the scene of the first raster with a tile or a
    time, byte rasters excepted; rasters without tile and time fit every scene), so that one date
    never mixes the bands of two acquisitions or tiles. When that scene does not have a band of a
    role but other rasters do, the run stops and names them.

    `rasters`: the raster infos of the date in input order (module section Input detection).
    `product`: PRE_PRODUCT or POST_PRODUCT (a key or a label; empty: default_product). `date`: a
    name of cfg["dates"]. `qa_raster`: the raster info of the QA raster of the task, or None.
    `product_rasters`: the raster infos of the products that product_uris names, or None.
    `options`: run_options (a cloud mask set there skips the QA search; a QA raster of the task is
    then not used). Raises ValueError (detect_kind, select_bands, offset_evidence, find_qa).
    """
    date = _date_name(date, cfg)
    key = product_key(product, cfg)
    entry = cfg["products"][key]
    rasters = _as_list(rasters)
    infos = _infos(rasters)
    kind, kind_source = _detect(infos, key, cfg, date)
    scene, members = _date_scene(infos)
    try:
        chosen = select_bands([rasters[r] for r in members], key, cfg)
    except ValueError as error:
        others = [info for info in infos if info["index"] not in members and not _is_byte(info)]
        if not others:
            raise
        first = next(info for info in infos if not _is_byte(info) and _scene(info) != (None, None))
        raise ValueError(
            f"{error} The tool takes all {date}-fire bands from one scene: that of the first "
            f"raster with a tile or a time, {_scene_name(first)} ({_scene_text(scene)}). It does "
            f"not use {', '.join(_scene_name(info) for info in others)}: another tile or date. "
            f"Give all {date}-fire bands of one scene."
        ) from None
    pairs = [[members[int(r)], int(b)] for r, b in chosen]
    used = sorted({int(r) for r, _ in pairs})
    fixed = _product_offset(entry)
    evidence = offset_evidence(rasters, pairs, kind, cfg) if fixed is None else []
    warnings = []
    mask = None if options is None else options.get("cloud_mask")
    if mask is None:
        qa = find_qa(rasters, pairs, kind, cfg, date, qa_raster, product_rasters)
    else:
        qa = find_qa([], [], kind, cfg, date)
        qa["text"] = "none (not searched: the cloud mask is set in the Advanced options)"
        if qa_raster is not None:
            name = _info(qa_raster, 0)["name"]
            warnings.append(
                f"{date}-fire: the QA raster {name} is not used, because the cloud mask is set "
                f"to {mask!r} in the Advanced options."
            )
    ignored = _ignored(infos, used, key, cfg)
    if ignored:
        names = ", ".join(_scene_name(infos[r]) for r in ignored)
        warnings.append(
            f"{date}-fire: the tool does not use {names}: it takes all bands of a date from one "
            f"scene ({_scene_text(_used_scene(infos, used))}) and makes no mosaic of tiles yet. "
            "The grid is the area of the rasters it uses."
        )
    other_qa = [r for r in _other_scene_qa(infos, used) if r not in ignored] if mask is None else []
    if other_qa:
        names = ", ".join(_scene_name(infos[r]) for r in other_qa)
        warnings.append(
            f"{date}-fire: the tool does not use the QA layer of {names}: it is of another scene "
            f"than the bands ({_scene_text(_used_scene(infos, used))})."
        )
    return {
        "date": date,
        "product": key,
        "product_label": str(entry["label"]),
        "family": str(entry["family"]),
        "kind": kind,
        "kind_label": _KIND_LABELS[kind],
        "kind_source": kind_source,
        "product_offset": fixed,
        "pairs": pairs,
        "used": used,
        "bands": band_texts(rasters, pairs, key, cfg),
        "scene": _scene_text(_used_scene(infos, used)),
        "ignored": ignored,
        "uris": [info["uri"] for info in infos],
        "evidence": evidence,
        "qa": qa,
        "warnings": warnings,
    }


# Grid ----------------------------------------------------------------------------------------


def utm_check(epsg, cfg):
    """The EPSG code as an int when it is a WGS 84 / UTM north code of cfg["utm"].

    Other codes (geographic CRS, Web Mercator, state planes, UTM south) raise ValueError: the
    model grid, the perimeter tracing and the inverse projection need metres in a UTM north zone.
    Input rasters in other codes are relabelled or converted (crs_plan); this check is for the
    grid and the Advanced target zone.
    """
    code = _epsg(epsg)
    utm = cfg["utm"]
    low, high = int(utm["epsg_min"]), int(utm["epsg_max"])
    if not low <= code <= high or str(code) not in utm["zones"]:
        family = f"EPSG:{low // 100}zz"  # 326zz: zz is the zone number
        raise ValueError(
            f"The model grid cannot use EPSG:{code}, which is not WGS 84 / UTM north "
            f"(EPSG:{low} to EPSG:{high}). The model grid is in a WGS 84 / UTM north zone "
            f"({family})."
        )
    return code


def _no_code_message(crs, cfg, reason=""):
    """The message for a raster in `crs` (a text) without an EPSG code in ENVI whose coordinate
    system is not WGS 84 / UTM (north or south): the tool reads such a coordinate system only
    from the GeoTIFF keys of the file, and converts only a raster with an EPSG code."""
    low, high = int(cfg["utm"]["epsg_min"]), int(cfg["utm"]["epsg_max"])
    south = low + _UTM_SOUTH_CODE_OFFSET, high + _UTM_SOUTH_CODE_OFFSET
    because = f": {reason}" if reason else ""
    return (
        f"The rasters use {crs}, which is not WGS 84 / UTM north (EPSG:{low} to EPSG:{high}) or "
        f"south (EPSG:{south[0]} to EPSG:{south[1]}){because}. For a raster without an EPSG "
        "code, the tool reads the coordinate system from the GeoTIFF keys of the file and takes "
        "only WGS 84 / UTM. Give the raster a coordinate system with an EPSG code (ENVI and GDAL "
        "can write one), then start the tool again: the tool converts a raster with an EPSG code "
        "itself."
    )


# Coordinate system from WKT ------------------------------------------------------------------

# OGC WKT 1 and ESRI WKT tokens: a quoted text ("" is a quote in it), an opening or a closing
# bracket ([ or (, ] or )), a comma, or a bare word (a keyword, a number or an enumeration).
_WKT_TOKEN = re.compile(r'\s*(?:"((?:[^"]|"")*)"|([\[(])|([\])])|(,)|([^\s,\[\]()"]+))')
# The tolerances of the WKT comparison: projection parameters absolute 1e-9
# (degrees, metres or unitless), ellipsoid and unit factors relative 1e-12.
_WKT_ABSOLUTE = 1e-9
_WKT_RELATIVE = 1e-12
# WKT 1 parameter names of the transverse Mercator projection -> keys of a utm.zones entry. The
# latitude of origin comes from the zone `wkt` (burnmap.envi.deploy checks it and drops the key).
_TM_ZONE_KEYS = {
    "central_meridian": "central_meridian_deg",
    "scale_factor": "scale_factor",
    "false_easting": "false_easting_m",
    "false_northing": "false_northing_m",
}
_TM_LATITUDE = "latitude_of_origin"
_TM_CENTRAL = "central_meridian"
_FALSE_NORTHING = "false_northing"
_TM_ANGLES = (_TM_LATITUDE, _TM_CENTRAL)  # in the angular unit of the GEOGCS (WKT 1)
_WKT_AUTHORITY = "EPSG"  # the authority of the codes in AUTHORITY nodes


def epsg_from_wkt(wkt, cfg):
    """The EPSG code (int) of a WKT that is exactly WGS 84 / UTM north (326zz) or south (327zz).

    For a raster without an EPSG code (ENVI COORD_SYS_CODE 0): give its COORD_SYS_STR.
    `wkt`: an OGC WKT 1 or ESRI WKT PROJCS. The code is that of the zone in cfg["utm"] (326zz),
    or its UTM south code (327zz) when the false northing is that of the zone + 10,000,000 m,
    only when: the projection, the linear unit (metre), the prime meridian, the parameter names
    and the latitude of origin are those of the zone `wkt`; the ellipsoid semi-major axis and
    inverse flattening equal cfg["ellipsoid"] (relative 1e-12) and the datum has no shift to
    WGS 84 (TOWGS84 all 0, when given); the central meridian (degrees), scale factor and false
    easting and northing (metres) equal the zone values (absolute 1e-9); the axes, when given,
    are those of the zone `wkt` (easting, northing). Angles are read in the angular unit of the
    WKT. The datum name is not compared (HLS: "Not_specified_based_on_WGS_84_ellipsoid"). Any
    other coordinate system (another ellipsoid, another scale factor, feet, WKT 2, a geographic
    CRS) raises ValueError (_no_code_message).
    """
    text = _text(wkt) or ""
    try:
        return _utm_code(text, cfg)
    except ValueError as error:
        found = re.search(r'"([^"]*)"', text)
        crs = f"the coordinate system {found.group(1)!r}" if found else "a coordinate system"
        raise ValueError(_no_code_message(f"{crs} (no EPSG code)", cfg, str(error))) from None


def _utm_code(text, cfg):
    """epsg_from_wkt without the message: ValueError gives the reason only."""
    found = _wkt_projected(text)
    utm = cfg["utm"]
    low, high = int(utm["epsg_min"]), int(utm["epsg_max"])
    first = _wkt_projected(utm["zones"][str(low)]["wkt"])  # the method, units, parameter names
    if found["method"] != first["method"]:
        raise ValueError(f"the projection is {found['method']}, not {first['method']}")
    if not _relative(found["linear_unit"], first["linear_unit"]):
        raise ValueError(f"the linear unit is {found['linear_unit']!r} m, not metre")
    _check_wkt_ellipsoid(found["semi_major"], found["inverse_flattening"], cfg)
    if any(not isinstance(v, float) or v != 0.0 for v in found["shifts"]):
        raise ValueError(f"the datum has a shift to WGS 84 (TOWGS84 {found['shifts']})")
    ratio = found["angular_unit"] / first["angular_unit"]  # 1.0 when both are degrees
    if not _close(found["prime_meridian"] * ratio, first["prime_meridian"]):
        raise ValueError(f"the prime meridian is {found['prime_meridian']!r}, not Greenwich")
    if set(found["parameters"]) != set(first["parameters"]):
        names = sorted(found["parameters"])
        raise ValueError(f"the parameters are {names}, not {sorted(first['parameters'])}")
    values = {
        key: value * ratio if key in _TM_ANGLES else value
        for key, value in found["parameters"].items()
    }
    central = values[_TM_CENTRAL]
    codes = [
        code
        for code in range(low, high + 1)
        if _close(central, float(utm["zones"][str(code)][_TM_ZONE_KEYS[_TM_CENTRAL]]))
    ]
    if len(codes) != 1:
        raise ValueError(f"the central meridian {central!r} is not that of a UTM zone")
    code = codes[0]
    zone = utm["zones"][str(code)]
    reference = first if code == low else _wkt_projected(zone["wkt"])
    expected = {key: float(zone[name]) for key, name in _TM_ZONE_KEYS.items()}
    expected[_TM_LATITUDE] = reference["parameters"][_TM_LATITUDE] * (
        reference["angular_unit"] / first["angular_unit"]
    )
    # UTM south of the zone: the false northing of the zone + 10,000,000 m (EPSG:327zz).
    south_northing = expected[_FALSE_NORTHING] + _UTM_SOUTH_FALSE_NORTHING_M
    south = _close(values[_FALSE_NORTHING], south_northing)
    if south:
        expected[_FALSE_NORTHING] = south_northing
    for key, value in expected.items():
        if not _close(values[key], value):
            raise ValueError(f"the {key} is {values[key]!r}, not {value!r} (EPSG:{code})")
    if found["axes"] and found["axes"] != reference["axes"]:
        raise ValueError(f"the axes are {found['axes']}, not {reference['axes']}")
    return code + _UTM_SOUTH_CODE_OFFSET if south else code


def _close(value, expected):
    return abs(value - expected) <= _WKT_ABSOLUTE


def _relative(value, expected):
    return abs(value - expected) <= _WKT_RELATIVE * abs(expected)


def _check_wkt_ellipsoid(semi_major, inverse_flattening, cfg):
    expected = float(cfg["ellipsoid"]["semi_major_m"]), _inverse_flattening(cfg)
    if not (_relative(semi_major, expected[0]) and _relative(inverse_flattening, expected[1])):
        raise ValueError(
            f"the ellipsoid has a = {semi_major!r} m and 1/f = {inverse_flattening!r}, not "
            f"{cfg['ellipsoid']['name']} ({expected[0]!r} m, {expected[1]!r})"
        )


def _check_wkt(cfg):
    """`wgs84_wkt` is a GEOGCS on cfg["ellipsoid"] that names its EPSG code; each zone `wkt`
    gives its own code; the zone `wkt` names the EPSG codes that the GeoTIFF check compares."""
    try:
        root = _wkt_tree(cfg["wgs84_wkt"])
        if root[0] != "GEOGCS":
            raise ValueError(f"it is a {root[0]} node, not GEOGCS")
        spheroid = _wkt_child(_wkt_child(root, "DATUM"), "SPHEROID")
        _check_wkt_ellipsoid(*_wkt_numbers(spheroid, 2), cfg)
        if _wkt_code(root) is None:
            raise ValueError("it names no EPSG code (AUTHORITY)")
    except ValueError as error:
        raise ValueError(f"wgs84_wkt: {error}.") from None
    utm = cfg["utm"]
    for code in range(int(utm["epsg_min"]), int(utm["epsg_max"]) + 1):
        try:
            found = _utm_code(_text(utm["zones"][str(code)]["wkt"]) or "", cfg)
        except ValueError as error:
            raise ValueError(f"utm.zones.{code}.wkt: {error}.") from None
        if found != code:
            raise ValueError(f"utm.zones.{code}.wkt is the WKT of EPSG:{found}.")
    _utm_codes(cfg)


def geojson_epsg(cfg):
    """The EPSG code (int) of the perimeter GeoJSON as ENVI opens it: RFC 7946 coordinates are
    WGS 84 longitude and latitude, the code that cfg["wgs84_wkt"] names (4326)."""
    code = _wkt_code(_wkt_tree(cfg["wgs84_wkt"]))
    if code is None:
        raise ValueError("wgs84_wkt names no EPSG code (AUTHORITY).")
    return code


def _wkt_code(node):
    """The EPSG code (int) of the AUTHORITY["EPSG", "<code>"] child of a WKT 1 node, or None."""
    for child in _wkt_children(node, "AUTHORITY"):
        items = child[1]
        if len(items) == 2 and str(items[0]).strip().upper() == _WKT_AUTHORITY:
            try:
                return int(str(items[1]).strip())
            except ValueError:
                return None
    return None


def _utm_codes(cfg):
    """The EPSG codes and unit sizes that the zone `wkt` of cfg["utm"] names (pyproj): the
    geographic CRS, datum, ellipsoid, prime meridian and angular unit of its GEOGCS, the linear
    unit, and the size of each unit (radians per angular unit, metres per linear unit). All zones
    share them; the first zone gives them. Raises ValueError when one is not named."""
    utm = cfg["utm"]
    root = _wkt_tree(_text(utm["zones"][str(int(utm["epsg_min"]))]["wkt"]) or "")
    geogcs = _wkt_child(root, "GEOGCS")
    datum = _wkt_child(geogcs, "DATUM")
    nodes = {
        "geographic": geogcs,
        "datum": datum,
        "ellipsoid": _wkt_child(datum, "SPHEROID"),
        "prime_meridian": _wkt_child(geogcs, "PRIMEM"),
        "angular_unit": _wkt_child(geogcs, "UNIT"),
        "linear_unit": _wkt_child(root, "UNIT"),
    }
    codes = {key: _wkt_code(node) for key, node in nodes.items()}
    missing = [key for key, code in codes.items() if code is None]
    if missing:
        raise ValueError(f"utm.zones.{utm['epsg_min']}.wkt names no EPSG code for {missing}.")
    codes["angular_size"] = _wkt_numbers(nodes["angular_unit"], 1)[0]
    codes["linear_size"] = _wkt_numbers(nodes["linear_unit"], 1)[0]
    return codes


def _wkt_tokens(text):
    tokens, at = [], 0
    while True:
        match = _WKT_TOKEN.match(text, at)
        if match is None:
            break
        at = match.end()
        quoted, opening, closing, comma, word = match.groups()
        if quoted is not None:
            tokens.append(("text", quoted.replace('""', '"')))
        elif opening:
            tokens.append(("open", opening))
        elif closing:
            tokens.append(("close", closing))
        elif comma:
            tokens.append(("comma", comma))
        else:
            tokens.append(("word", word))
    if text[at:].strip():
        raise ValueError(f"the WKT cannot be read at {text[at : at + 20]!r}")
    return tokens


def _wkt_value(word):
    """A bare word: a float when it is a finite number, else the word in upper case."""
    try:
        number = float(word)
    except ValueError:
        return word.upper()
    return number if math.isfinite(number) else word.upper()


def _wkt_node(tokens, at):
    """The node that starts at tokens[at]: ((KEYWORD, [items]), the index after it). Items are
    str (a quoted text or a bare word), float (a number) or a node."""
    if not (at + 1 < len(tokens) and tokens[at][0] == "word" and tokens[at + 1][0] == "open"):
        raise ValueError("the WKT has no KEYWORD[ where a node starts")
    keyword, items, at = tokens[at][1].upper(), [], at + 2
    while True:
        kind, value = tokens[at] if at < len(tokens) else (None, None)
        if kind == "text":
            items.append(value)
            at += 1
        elif kind == "word" and at + 1 < len(tokens) and tokens[at + 1][0] == "open":
            child, at = _wkt_node(tokens, at)
            items.append(child)
        elif kind == "word":
            items.append(_wkt_value(value))
            at += 1
        else:
            raise ValueError(f"the WKT node {keyword} has a missing value")
        kind = tokens[at][0] if at < len(tokens) else None
        if kind == "close":
            return (keyword, items), at + 1
        if kind != "comma":
            raise ValueError(f"the WKT node {keyword} is not closed")
        at += 1


def _wkt_tree(text):
    """The root node of a WKT 1 text (see _wkt_node). Raises ValueError."""
    tokens = _wkt_tokens(str(text))
    tree, at = _wkt_node(tokens, 0)
    if at != len(tokens):
        raise ValueError("the WKT has text after its end")
    return tree


def _wkt_children(node, keyword):
    return [item for item in node[1] if isinstance(item, tuple) and item[0] == keyword]


def _wkt_child(node, keyword):
    found = _wkt_children(node, keyword)
    if len(found) != 1:
        raise ValueError(f"the WKT node {node[0]} has {len(found)} {keyword} nodes, not 1")
    return found[0]


def _wkt_name(node):
    if not (node[1] and isinstance(node[1][0], str)):
        raise ValueError(f"the WKT node {node[0]} has no name")
    return node[1][0]


def _wkt_numbers(node, count):
    values = node[1][1 : 1 + count]
    if len(values) != count or not all(isinstance(value, float) for value in values):
        raise ValueError(f"the WKT node {node[0]} needs a name and {count} numbers")
    return values


def _normal(name):
    """A WKT name for comparison: lower case, spaces and underscores as one underscore."""
    return re.sub(r"[\s_]+", "_", name.strip().lower())


def _wkt_projected(text):
    """The values of a WKT 1 PROJCS: name, semi_major (m), inverse_flattening, shifts (the
    TOWGS84 values), prime_meridian and angular_unit (radians per unit) of the GEOGCS, method
    and parameters (normal names -> values; angles in the angular unit), linear_unit (metres
    per unit) and axes (the directions, empty when not given). Raises ValueError."""
    root = _wkt_tree(text)
    if root[0] != "PROJCS":
        raise ValueError(f"it is a {root[0]} node, not a projected coordinate system (PROJCS)")
    geogcs = _wkt_child(root, "GEOGCS")
    datum = _wkt_child(geogcs, "DATUM")
    semi_major, inverse_flattening = _wkt_numbers(_wkt_child(datum, "SPHEROID"), 2)
    parameters = {}
    for node in _wkt_children(root, "PARAMETER"):
        key = _normal(_wkt_name(node))
        if key in parameters:
            raise ValueError(f"the parameter {key} is given twice")
        parameters[key] = _wkt_numbers(node, 1)[0]
    return {
        "name": _wkt_name(root),
        "semi_major": semi_major,
        "inverse_flattening": inverse_flattening,
        "shifts": [value for node in _wkt_children(datum, "TOWGS84") for value in node[1]],
        "prime_meridian": _wkt_numbers(_wkt_child(geogcs, "PRIMEM"), 1)[0],
        "angular_unit": _wkt_numbers(_wkt_child(geogcs, "UNIT"), 1)[0],
        "method": _normal(_wkt_name(_wkt_child(root, "PROJECTION"))),
        "parameters": parameters,
        "linear_unit": _wkt_numbers(_wkt_child(root, "UNIT"), 1)[0],
        "axes": [str(node[1][-1]).upper() for node in _wkt_children(root, "AXIS")],
    }


# Coordinate system from the GeoTIFF keys of a file --------------------------------------------

# TIFF 6.0 and BigTIFF: byte order mark, version, the image file directory (IFD) entry layout and
# the field types that the GeoTIFF tags use. GeoTIFF 1.1 (OGC 19-008r4): the three GeoTIFF tags,
# the GeoKey IDs and the codes that this check compares. These are facts of the formats, not
# parameters. The EPSG codes of the CRS (zone, projection, datum, units) come from cfg["utm"].
_TIFF_ORDER = {b"II": "<", b"MM": ">"}
_TIFF_CLASSIC = 42  # version of a TIFF file: 32-bit offsets, 12-byte IFD entries
_TIFF_BIG = 43  # version of a BigTIFF file: 64-bit offsets, 20-byte IFD entries
_TIFF_BIG_OFFSET_SIZE = 8
_TIFF_LAYOUT = {  # version -> (IFD count format, IFD entry format, inline value bytes)
    _TIFF_CLASSIC: ("H", "HHI4s", 4),
    _TIFF_BIG: ("Q", "HHQ8s", 8),
}
_TIFF_TYPES = {2: "s", 3: "H", 4: "I", 12: "d", 16: "Q"}  # ASCII, SHORT, LONG, DOUBLE, LONG8
_GEOTIFF_MAX_BYTES = 1 << 20  # a guard: the GeoTIFF tags of a file are a few hundred bytes
_GEO_KEY_DIRECTORY = 34735  # GeoKeyDirectoryTag (SHORT)
_GEO_DOUBLE_PARAMS = 34736  # GeoDoubleParamsTag (DOUBLE)
_GEO_ASCII_PARAMS = 34737  # GeoAsciiParamsTag (ASCII, each text ends with "|")
_GEO_TAGS = (_GEO_KEY_DIRECTORY, _GEO_DOUBLE_PARAMS, _GEO_ASCII_PARAMS)
_GEO_DIRECTORY_VERSION = 1  # KeyDirectoryVersion
_GEO_HEADER = 4  # KeyDirectoryVersion, KeyRevision, MinorRevision, NumberOfKeys
_GEO_ENTRY = 4  # KeyID, TIFFTagLocation, Count, ValueOffset
_GEO_ASCII_END = "|"
_GEO_USER_DEFINED = 32767  # KvUserDefined: the CRS part is given by other keys
_GEO_MODEL_PROJECTED = 1  # GTModelTypeGeoKey: ModelTypeProjected
_GEO_TRANSVERSE_MERCATOR = 1  # ProjCoordTransGeoKey: CT_TransverseMercator
_GEO_ANGULAR_DEGREE = 9102  # GeogAngularUnitsGeoKey: Angular_Degree (GeoTIFF 1.0 code)
# GeoKey IDs (GeoTIFF 1.1 names in the messages).
_GEOKEY_NAMES = {
    1024: "GTModelTypeGeoKey",
    2048: "GeodeticCRSGeoKey",
    2050: "GeodeticDatumGeoKey",
    2051: "PrimeMeridianGeoKey",
    2054: "GeogAngularUnitsGeoKey",
    2055: "GeogAngularUnitSizeGeoKey",
    2056: "EllipsoidGeoKey",
    2057: "EllipsoidSemiMajorAxisGeoKey",
    2058: "EllipsoidSemiMinorAxisGeoKey",
    2059: "EllipsoidInvFlatteningGeoKey",
    2061: "PrimeMeridianLongitudeGeoKey",
    2062: "GeogTOWGS84GeoKey",
    3072: "ProjectedCRSGeoKey",
    3074: "ProjectionGeoKey",
    3075: "ProjMethodGeoKey",
    3076: "ProjLinearUnitsGeoKey",
    3077: "ProjLinearUnitSizeGeoKey",
}
_KEY_MODEL, _KEY_GEOGRAPHIC, _KEY_DATUM, _KEY_PRIME_MERIDIAN = 1024, 2048, 2050, 2051
_KEY_ANGULAR_UNITS, _KEY_ANGULAR_SIZE, _KEY_ELLIPSOID = 2054, 2055, 2056
_KEY_SEMI_MAJOR, _KEY_SEMI_MINOR, _KEY_INVERSE_FLATTENING = 2057, 2058, 2059
_KEY_PRIME_MERIDIAN_LONG, _KEY_TOWGS84 = 2061, 2062
_KEY_PROJECTED, _KEY_PROJECTION, _KEY_METHOD = 3072, 3074, 3075
_KEY_LINEAR_UNITS, _KEY_LINEAR_SIZE = 3076, 3077
# The projection parameter keys (3078 to 3096). The transverse Mercator keys -> the WKT 1
# parameter names of _TM_ZONE_KEYS and _TM_LATITUDE. ProjCenterLong and ProjCenterLat (and
# ProjScaleAtCenter) are older names of the same values for this method; any other parameter key
# is not a parameter of transverse Mercator.
_GEOKEY_TM = {
    3080: ("ProjNatOriginLongGeoKey", _TM_CENTRAL),
    3081: ("ProjNatOriginLatGeoKey", _TM_LATITUDE),
    3082: ("ProjFalseEastingGeoKey", "false_easting"),
    3083: ("ProjFalseNorthingGeoKey", "false_northing"),
    3088: ("ProjCenterLongGeoKey", _TM_CENTRAL),
    3089: ("ProjCenterLatGeoKey", _TM_LATITUDE),
    3092: ("ProjScaleAtNatOriginGeoKey", "scale_factor"),
    3093: ("ProjScaleAtCenterGeoKey", "scale_factor"),
}
_GEOKEY_PARAMETERS = range(3078, 3097)


def geotiff_keys(path):
    """The GeoKeys of the first image of the TIFF or BigTIFF file at `path`: {key ID: value}.

    A value is an int (a key with its value in the directory), a tuple of floats (from
    GeoDoubleParamsTag), a str (from GeoAsciiParamsTag, without the "|" at the end) or a tuple
    of ints (SHORT values in the directory). Raises ValueError when the file cannot be read, is
    not a TIFF file, or has no valid GeoKey directory.
    """
    name = _text(path) or ""
    try:
        with open(name, "rb") as handle:
            tags = _geotiff_tags(handle)
    except OSError as error:
        raise ValueError(f"the file cannot be read ({error.strerror or error})") from None
    return _geokey_directory(tags)


def _read_exact(handle, offset, size):
    if size > _GEOTIFF_MAX_BYTES:
        raise ValueError(f"a TIFF field of {size} bytes is too large for a GeoTIFF tag")
    handle.seek(offset)
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("the TIFF file ends inside its image file directory")
    return data


def _geotiff_tags(handle):
    """The values of the GeoTIFF tags in the first image file directory: {tag: tuple or str}."""
    return _tiff_tags(handle, _GEO_TAGS)


def _tiff_tags(handle, wanted):
    """The values of the TIFF tags `wanted` in the first image file directory: {tag: tuple or
    str}. A tag of another field type than ASCII, SHORT, LONG, DOUBLE or LONG8 raises
    ValueError."""
    head = handle.read(16)
    order = _TIFF_ORDER.get(head[:2])
    if order is None or len(head) < 8:
        raise ValueError("the file is not a TIFF file")
    (version,) = struct.unpack(order + "H", head[2:4])
    if version == _TIFF_CLASSIC:
        (offset,) = struct.unpack(order + "I", head[4:8])
    elif version == _TIFF_BIG and len(head) == 16:
        size, zero = struct.unpack(order + "HH", head[4:8])
        if size != _TIFF_BIG_OFFSET_SIZE or zero:
            raise ValueError("the file is not a BigTIFF file with 8-byte offsets")
        (offset,) = struct.unpack(order + "Q", head[8:16])
    else:
        raise ValueError(f"the file is not a TIFF file (version {version})")
    count_format, entry_format, inline = _TIFF_LAYOUT[version]
    count_size = struct.calcsize(order + count_format)
    entry_size = struct.calcsize(order + entry_format)
    (count,) = struct.unpack(order + count_format, _read_exact(handle, offset, count_size))
    table = _read_exact(handle, offset + count_size, count * entry_size)
    offset_format = order + ("I" if version == _TIFF_CLASSIC else "Q")
    tags = {}
    for k in range(count):
        tag, kind, number, raw = struct.unpack_from(order + entry_format, table, k * entry_size)
        if tag not in wanted:
            continue
        if kind not in _TIFF_TYPES:
            raise ValueError(f"the GeoTIFF tag {tag} has the TIFF type {kind}")
        item = _TIFF_TYPES[kind]
        size = struct.calcsize(order + item) * number
        if size <= inline:
            data = raw[:size]
        else:
            (at,) = struct.unpack(offset_format, raw)
            data = _read_exact(handle, at, size)
        if item == "s":
            tags[tag] = data.decode("ascii", errors="replace").rstrip("\0")
        else:
            tags[tag] = struct.unpack(order + item * number, data)
    return tags


def _geokey_directory(tags):
    """The GeoKeys of the GeoTIFF tags (see geotiff_keys)."""
    directory = tags.get(_GEO_KEY_DIRECTORY)
    if directory is None:
        raise ValueError("the file has no GeoTIFF keys (no GeoKeyDirectoryTag)")
    if isinstance(directory, str) or len(directory) < _GEO_HEADER:
        raise ValueError("the GeoKey directory is too short")
    if directory[0] != _GEO_DIRECTORY_VERSION:
        raise ValueError(f"the GeoKey directory has the version {directory[0]}, not 1")
    count = directory[_GEO_HEADER - 1]
    if len(directory) < _GEO_HEADER + _GEO_ENTRY * count:
        raise ValueError(f"the GeoKey directory is too short for {count} keys")
    keys = {}
    for k in range(count):
        start = _GEO_HEADER + _GEO_ENTRY * k
        key, location, number, value = directory[start : start + _GEO_ENTRY]
        if key in keys:
            raise ValueError(f"the GeoKey {key} is given twice")
        if location == 0:
            if number != 1:
                raise ValueError(f"the GeoKey {key} has {number} values in the directory")
            keys[key] = int(value)
            continue
        if location not in _GEO_TAGS:
            raise ValueError(f"the GeoKey {key} points to the TIFF tag {location}")
        source = tags.get(location)
        if source is None or value + number > len(source):
            raise ValueError(f"the GeoKey {key} points outside the TIFF tag {location}")
        part = source[value : value + number]
        if location == _GEO_ASCII_PARAMS:
            keys[key] = part[:-1] if part.endswith(_GEO_ASCII_END) else part
        elif location == _GEO_DOUBLE_PARAMS:
            keys[key] = tuple(float(v) for v in part)
        else:
            keys[key] = tuple(int(v) for v in part)
    return keys


def _key_name(key):
    name = _GEOKEY_NAMES.get(key) or _GEOKEY_TM.get(key, (f"GeoKey {key}",))[0]
    return f"{name} ({key})"


def _key_code(keys, key):
    """The code of a GeoKey (an int), or None when the key is not there."""
    value = keys.get(key)
    if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
        raise ValueError(f"the GeoTIFF key {_key_name(key)} is {value!r}, not a code")
    return value


def _key_number(keys, key):
    """The one double of a GeoKey, or None when the key is not there."""
    value = keys.get(key)
    if value is None:
        return None
    if not (isinstance(value, tuple) and len(value) == 1 and isinstance(value[0], float)):
        raise ValueError(f"the GeoTIFF key {_key_name(key)} is {value!r}, not one number")
    return value[0]


def epsg_from_geotiff(path, cfg):
    """The EPSG code (int) 326zz or 327zz that the GeoTIFF keys of the file at `path` give, only
    when they are exactly WGS 84 / UTM north or south. The file is read with struct (not with
    ENVI).

    The keys that are there must agree with one zone of cfg["utm"] (codes from the zone `wkt` and
    `conversion_code`; values to 1e-9 absolute, the ellipsoid to 1e-12 relative):
    GTModelTypeGeoKey projected; ProjectedCRSGeoKey the zone code (326zz, or 327zz for UTM
    south); ProjectionGeoKey the zone conversion_code (16000 + z; UTM south 16100 + z);
    ProjMethodGeoKey transverse Mercator; the transverse Mercator parameter keys (central
    meridian, latitude of origin, scale factor, false easting, false northing: the zone value, or
    + 10,000,000 m for UTM south) the zone values, and no other parameter key; all keys that give
    a hemisphere must give the same one; the
    linear unit metre and the angular unit degree; the geodetic CRS, datum, ellipsoid and prime
    meridian keys WGS 84 and Greenwich; GeogTOWGS84GeoKey all 0. At least one of
    ProjectedCRSGeoKey, ProjectionGeoKey or the central meridian must give the zone. A
    user-defined projection (neither of the first two keys) needs all five parameter keys and
    ProjMethodGeoKey. A user-defined CRS must show the WGS 84 ellipsoid: by the code of the
    geodetic CRS, the datum or the ellipsoid, or by the axis values; the datum code itself is not
    compared (as in epsg_from_wkt). Anything else raises ValueError (_no_code_message) with the
    reason.
    """
    name = _text(path) or ""
    crs = f"the coordinate system of the file {_file_name(name)!r} (no EPSG code)"
    try:
        keys = geotiff_keys(name)
    except ValueError as error:
        reason = f"{error}; without an EPSG code, the tool reads the CRS from the GeoTIFF keys"
        raise ValueError(_no_code_message(crs, cfg, reason)) from None
    try:
        return _geotiff_code(keys, cfg)
    except ValueError as error:
        raise ValueError(_no_code_message(crs, cfg, str(error))) from None


def epsg_from_file(wkt, path, cfg):
    """The EPSG code (int) 326zz or 327zz of a raster that has no EPSG code in ENVI
    (COORD_SYS_CODE 0). The routine then uses the raster as it uses one with that code: UTM north
    of the grid zone as it is, UTM south relabelled, another zone converted (crs_plan).

    `path`: the file of the raster (ENVI URI); `wkt`: the COORD_SYS_STR that ENVI gives. The code
    comes from the GeoTIFF keys of the file (epsg_from_geotiff); a file that is not a GeoTIFF,
    or not exactly WGS 84 / UTM, raises ValueError (_no_code_message). ENVI's WKT must give the same
    code (epsg_from_wkt): ENVI 6.3 can give a GeoTIFF without an EPSG code the hemisphere of
    another such GeoTIFF of the same zone number that the session opened before (seen
    headless). When ENVI's WKT does not give that code, ValueError says to restart ENVI.
    """
    code = epsg_from_geotiff(path, cfg)
    text = _text(wkt) or ""
    try:
        envi_code = epsg_from_wkt(text, cfg)
    except ValueError:
        envi_code = None
    if envi_code == code:
        return code
    found = re.search(r'"([^"]*)"', text)
    envi = f"the coordinate system {found.group(1)!r}" if found else "another coordinate system"
    envi += "" if envi_code is None else f" (EPSG:{envi_code})"
    raise ValueError(
        f"ENVI gives the raster {_file_name(path)!r} {envi}, but the GeoTIFF keys of the file "
        f"give EPSG:{code} (WGS 84 / UTM). ENVI 6.3 can give a GeoTIFF without an EPSG "
        "code the coordinate system of another such GeoTIFF of the same UTM zone number that "
        "this ENVI session opened before, also of the other hemisphere. Close ENVI, start it "
        "again, open the rasters of this fire and start the tool again."
    )


def _geotiff_code(keys, cfg):
    """epsg_from_geotiff without the message: ValueError gives the reason only."""
    utm = cfg["utm"]
    low, high = int(utm["epsg_min"]), int(utm["epsg_max"])
    zones = {code: utm["zones"][str(code)] for code in range(low, high + 1)}
    codes = _utm_codes(cfg)
    model = _key_code(keys, _KEY_MODEL)
    if model is not None and model != _GEO_MODEL_PROJECTED:
        raise ValueError(f"the GeoTIFF key {_key_name(_KEY_MODEL)} is {model}, not projected")
    _check_geokey_angles(keys, codes)
    found = {}  # the key that gives a zone -> the north code of the zone
    south = {}  # the key that gives the hemisphere -> True for UTM south
    projected = _key_code(keys, _KEY_PROJECTED)
    if projected is not None and projected != _GEO_USER_DEFINED:
        if projected in zones:
            found["ProjectedCRSGeoKey"], south["ProjectedCRSGeoKey"] = projected, False
        elif projected - _UTM_SOUTH_CODE_OFFSET in zones:
            found["ProjectedCRSGeoKey"] = projected - _UTM_SOUTH_CODE_OFFSET
            south["ProjectedCRSGeoKey"] = True
        else:
            raise ValueError(
                f"the GeoTIFF key {_key_name(_KEY_PROJECTED)} is EPSG:{projected}, not "
                f"EPSG:{low} to EPSG:{high} (UTM north) or EPSG:{low + _UTM_SOUTH_CODE_OFFSET} "
                f"to EPSG:{high + _UTM_SOUTH_CODE_OFFSET} (UTM south)"
            )
    projection = _key_code(keys, _KEY_PROJECTION)
    if projection is not None and projection != _GEO_USER_DEFINED:
        # The map projection of UTM zone z: 16000 + z north, 16100 + z south (EPSG).
        match = [code for code, zone in zones.items() if zone["conversion_code"] == projection]
        match_south = [
            code
            for code, zone in zones.items()
            if zone["conversion_code"] + _UTM_SOUTH_CODE_OFFSET == projection
        ]
        if not match and not match_south:
            first, last = zones[low]["conversion_code"], zones[high]["conversion_code"]
            raise ValueError(
                f"the GeoTIFF key {_key_name(_KEY_PROJECTION)} is {projection}, not the "
                f"projection of a UTM zone ({first} to {last} north, "
                f"{first + _UTM_SOUTH_CODE_OFFSET} to {last + _UTM_SOUTH_CODE_OFFSET} south)"
            )
        found["ProjectionGeoKey"] = (match or match_south)[0]
        south["ProjectionGeoKey"] = not match
    method = _key_code(keys, _KEY_METHOD)
    if method is not None and method != _GEO_TRANSVERSE_MERCATOR:
        raise ValueError(
            f"the GeoTIFF key {_key_name(_KEY_METHOD)} is {method}, not transverse Mercator"
        )
    other = [key for key in sorted(keys) if key in _GEOKEY_PARAMETERS and key not in _GEOKEY_TM]
    if other:
        names = ", ".join(_key_name(key) for key in other)
        raise ValueError(f"the GeoTIFF keys {names} are not transverse Mercator parameters")
    parameters = {key: _key_number(keys, key) for key in _GEOKEY_TM if key in keys}
    central = [value for key, value in parameters.items() if _GEOKEY_TM[key][1] == _TM_CENTRAL]
    for value in central:
        match = [
            code
            for code, zone in zones.items()
            if _close(value, float(zone[_TM_ZONE_KEYS[_TM_CENTRAL]]))
        ]
        if len(match) != 1:
            raise ValueError(f"the central meridian {value!r} is not that of a UTM zone")
        found.setdefault("central meridian", match[0])
    if not found:
        raise ValueError(
            "the GeoTIFF keys give no projection (no ProjectedCRSGeoKey, ProjectionGeoKey or "
            "central meridian)"
        )
    if len(set(found.values())) != 1:
        given = ", ".join(f"{key} EPSG:{code}" for key, code in found.items())
        raise ValueError(f"the GeoTIFF keys give different UTM zones ({given})")
    code = next(iter(found.values()))
    user_defined = "ProjectedCRSGeoKey" not in found and "ProjectionGeoKey" not in found
    names = {_GEOKEY_TM[key][1] for key in parameters}
    needed = {_TM_CENTRAL, _TM_LATITUDE, *_TM_ZONE_KEYS}
    if user_defined and (method is None or names != needed):
        missing = sorted(needed - names)
        raise ValueError(
            f"the GeoTIFF keys give a user-defined projection without ProjMethodGeoKey or the "
            f"parameters {missing}"
        )
    zone = zones[code]
    latitude = _wkt_projected(zone["wkt"])["parameters"][_TM_LATITUDE]
    expected = {key: float(zone[name]) for key, name in _TM_ZONE_KEYS.items()}
    expected[_TM_LATITUDE] = latitude
    northing = [value for key, value in parameters.items() if _GEOKEY_TM[key][1] == _FALSE_NORTHING]
    south_northing = expected[_FALSE_NORTHING] + _UTM_SOUTH_FALSE_NORTHING_M
    for value in northing:
        if _close(value, south_northing):
            south.setdefault("ProjFalseNorthingGeoKey", True)
        elif _close(value, expected[_FALSE_NORTHING]):
            south.setdefault("ProjFalseNorthingGeoKey", False)
    if len(set(south.values())) > 1:
        given = ", ".join(f"{key} {'south' if value else 'north'}" for key, value in south.items())
        raise ValueError(f"the GeoTIFF keys give different hemispheres ({given})")
    is_south = bool(south) and next(iter(south.values()))
    if is_south:
        expected[_FALSE_NORTHING] = south_northing
    final = code + _UTM_SOUTH_CODE_OFFSET if is_south else code
    for key, value in parameters.items():
        name, parameter = _GEOKEY_TM[key]
        if not _close(value, expected[parameter]):
            raise ValueError(
                f"the GeoTIFF key {name} ({key}) is {value!r}, not {expected[parameter]!r} "
                f"(EPSG:{final})"
            )
    _check_geokey_linear_unit(keys, codes)
    _check_geokey_geographic(keys, codes, cfg, user_defined="ProjectedCRSGeoKey" not in found)
    return final


def _check_geokey_angles(keys, codes):
    """The angular unit of the parameter keys must be the degree (the unit of the zone values)."""
    unit = _key_code(keys, _KEY_ANGULAR_UNITS)
    if unit is None or unit in (_GEO_ANGULAR_DEGREE, codes["angular_unit"]):
        return
    size = _key_number(keys, _KEY_ANGULAR_SIZE) if unit == _GEO_USER_DEFINED else None
    if size is None or not _relative(size, codes["angular_size"]):
        raise ValueError(
            f"the GeoTIFF angular unit ({_key_name(_KEY_ANGULAR_UNITS)} {unit}, size {size}) "
            "is not the degree"
        )


def _check_geokey_linear_unit(keys, codes):
    unit = _key_code(keys, _KEY_LINEAR_UNITS)
    if unit is None or unit == codes["linear_unit"]:
        return
    size = _key_number(keys, _KEY_LINEAR_SIZE) if unit == _GEO_USER_DEFINED else None
    if size is None or not _relative(size, codes["linear_size"]):
        raise ValueError(
            f"the GeoTIFF linear unit ({_key_name(_KEY_LINEAR_UNITS)} {unit}, size {size} m) "
            "is not the metre"
        )


def _check_geokey_geographic(keys, codes, cfg, user_defined):
    """The geodetic part: the WGS 84 ellipsoid, Greenwich, no shift to WGS 84.

    `user_defined`: the file has no ProjectedCRSGeoKey of a zone, so its keys must show the WGS 84
    ellipsoid: the geodetic CRS, datum or ellipsoid code of WGS 84 (codes of the zone `wkt`), or
    the axis values. Another geodetic CRS code needs the ellipsoid code or the axis values. With
    a zone ProjectedCRSGeoKey, the keys that are there must not differ from WGS 84.
    """
    geographic = _key_code(keys, _KEY_GEOGRAPHIC)
    datum = _key_code(keys, _KEY_DATUM)
    ellipsoid = _key_code(keys, _KEY_ELLIPSOID)
    meridian_code = _key_code(keys, _KEY_PRIME_MERIDIAN)
    for key, value, wgs84 in (
        (_KEY_ELLIPSOID, ellipsoid, codes["ellipsoid"]),
        (_KEY_PRIME_MERIDIAN, meridian_code, codes["prime_meridian"]),
    ):
        if value not in (None, _GEO_USER_DEFINED, wgs84):
            raise ValueError(f"the GeoTIFF key {_key_name(key)} is {value}, not {wgs84} (WGS 84)")
    meridian = _key_number(keys, _KEY_PRIME_MERIDIAN_LONG)
    if meridian is not None and not _close(meridian, 0.0):
        raise ValueError(f"the prime meridian is {meridian!r}, not Greenwich")
    shift = keys.get(_KEY_TOWGS84)
    if shift is not None and (not isinstance(shift, tuple) or any(v != 0.0 for v in shift)):
        raise ValueError(f"the datum has a shift to WGS 84 ({_key_name(_KEY_TOWGS84)} {shift})")
    semi_major = _key_number(keys, _KEY_SEMI_MAJOR)
    semi_minor = _key_number(keys, _KEY_SEMI_MINOR)
    inverse_flattening = _key_number(keys, _KEY_INVERSE_FLATTENING)
    a = float(cfg["ellipsoid"]["semi_major_m"])
    if semi_major is not None or inverse_flattening is not None:
        _check_wkt_ellipsoid(
            a if semi_major is None else semi_major,
            _inverse_flattening(cfg) if inverse_flattening is None else inverse_flattening,
            cfg,
        )
    b = a * (1.0 - 1.0 / _inverse_flattening(cfg))
    if semi_minor is not None and not _relative(semi_minor, b):
        raise ValueError(f"the ellipsoid has b = {semi_minor!r} m, not that of WGS 84")
    axes = semi_major is not None and (inverse_flattening is not None or semi_minor is not None)
    explicit = ellipsoid == codes["ellipsoid"] or axes  # the ellipsoid given by its own keys
    if geographic not in (None, _GEO_USER_DEFINED, codes["geographic"]) and (
        not user_defined or not explicit
    ):
        raise ValueError(
            f"the GeoTIFF key {_key_name(_KEY_GEOGRAPHIC)} is {geographic}, not "
            f"{codes['geographic']} (WGS 84)"
        )
    if user_defined and not (
        explicit or geographic == codes["geographic"] or datum == codes["datum"]
    ):
        raise ValueError(
            f"the GeoTIFF keys do not show the WGS 84 ellipsoid ({_key_name(_KEY_GEOGRAPHIC)} "
            f"{geographic}, {_key_name(_KEY_DATUM)} {datum}, {_key_name(_KEY_ELLIPSOID)} "
            f"{ellipsoid}, no ellipsoid axes)"
        )


def target_grid(footprints, cfg):
    """The model grid: the intersection of the footprints, snapped outward to cfg["res_m"].

    `footprints`: list of {"epsg", "west", "south", "east", "north"} (metres); all must have
    one EPSG code, a WGS 84 / UTM north code (utm_check). The edges are moved outward to
    multiples of res_m metres, as burnmap.data.grids.grid_from_bounds does (snap_outward,
    buffer 0).
    """
    footprints = _as_list(footprints)
    if len(footprints) == 0:
        raise ValueError("No footprint given.")
    epsgs = sorted({_epsg(f["epsg"]) for f in footprints})
    if len(epsgs) != 1:
        raise ValueError(f"The rasters have different coordinate systems: EPSG {epsgs}.")
    utm_check(epsgs[0], cfg)
    for f in footprints:
        if not (float(f["west"]) < float(f["east"]) and float(f["south"]) < float(f["north"])):
            raise ValueError(f"Footprint {f} is empty.")
    west = max(float(f["west"]) for f in footprints)
    south = max(float(f["south"]) for f in footprints)
    east = min(float(f["east"]) for f in footprints)
    north = min(float(f["north"]) for f in footprints)
    if not (west < east and south < north):
        raise ValueError("The pre-fire and post-fire rasters do not overlap.")
    res = float(cfg["res_m"])
    west, south = math.floor(west / res) * res, math.floor(south / res) * res
    east, north = math.ceil(east / res) * res, math.ceil(north / res) * res
    width = int(round((east - west) / res))
    height = int(round((north - south) / res))
    return {"epsg": epsgs[0], "x0": west, "y1": north, "res": res, "width": width, "height": height}


def _epsg(value):
    try:
        code = int(value)
    except (TypeError, ValueError):
        code = 0
    if code <= 0:
        raise ValueError(
            f"A raster has no EPSG code ({value!r}); the tool needs WGS 84 / UTM north."
        )
    return code


def _check_georeference(source, grid):
    if _epsg(source["epsg"]) != _epsg(grid["epsg"]):
        raise ValueError(
            f"The raster has EPSG {source['epsg']} and the grid EPSG {grid['epsg']}; "
            "both dates must have the same coordinate system."
        )
    if not (float(source["dx"]) > 0 and float(source["dy"]) > 0):
        raise ValueError(f"Pixel size dx, dy must be positive metres, got {source}.")
    if not (float(grid["res"]) > 0 and int(grid["width"]) > 0 and int(grid["height"]) > 0):
        raise ValueError(f"Grid {grid} is empty.")


def _source_coordinates(source, grid, offset):
    """Source column (x) and row (y) coordinates of target pixel positions.

    `offset` 0.0 gives the pixel edges (width + 1 and height + 1 values), 0.5 the pixel centres.
    The arithmetic is GDAL's (GDALApplyGeoTransform, then the inverse source geotransform of
    GDALInvGeoTransform), so that the values are bit-equal to the warper's.
    """
    res = float(grid["res"])
    gx0, gy1 = float(grid["x0"]), float(grid["y1"])
    dx, dy = float(source["dx"]), -float(source["dy"])
    inv0, inv1 = -float(source["x0"]) / dx, 1.0 / dx
    inv3, inv5 = -float(source["y1"]) / dy, 1.0 / dy
    count = 1 if offset == 0.0 else 0
    px = np.arange(int(grid["width"]) + count, dtype=np.float64) + offset
    py = np.arange(int(grid["height"]) + count, dtype=np.float64) + offset
    x = inv0 + (gx0 + px * res) * inv1
    y = inv3 + (gy1 + py * -res) * inv5
    return x, y


def _bands(array):
    data = np.asarray(array)
    if data.ndim == 2:
        return data[np.newaxis], True
    if data.ndim != 3:
        raise ValueError(f"The array has shape {data.shape}; need (bands, rows, columns).")
    return data, False


# Area average --------------------------------------------------------------------------------


def _round_if_close(value):
    """GDAL's roundIfCloseEnough: the nearest integer when it is closer than 1e-6."""
    nearest = math.floor(value + 0.5)
    return float(nearest) if abs(nearest - value) < _GDAL_ROUND_CLOSE else value


def _chunk_window(edges, size, count):
    """GDAL's source window of a warp of the whole grid along one axis, and its kernel margin.

    `edges`: source coordinates of the target pixel edges; `size`: source pixels on the axis;
    `count`: target pixels on the axis. GDALWarpOperation::ComputeSourceWindow (radius 0 for
    average) gives the window offset and size; GDALWarpKernel::PerformWarp the scale; the
    average kernel the margin 2 * max(1, ceil(1 / scale)). Returns (offset, size, margin);
    size 0 when the grid misses the source.
    """
    low = _round_if_close(float(edges.min()))
    high = _round_if_close(float(edges.max()))
    if low > size or high < 0:
        return 0, 0, 0
    low_clamped = int(max(0.0, low))
    high_clamped = int(min(math.ceil(high), size))
    if high_clamped - low_clamped > _GDAL_FULL_WINDOW * size:
        offset, window = 0, size
    else:
        offset = max(0, min(low_clamped, size))
        window = max(0, min(size - offset, high_clamped - offset))
    raw = max(0.0, min(float(size - low_clamped), high - low))
    extra = window - raw
    if window <= 0 or window - extra <= 0:
        return offset, 0, 0
    scale = count / (window - extra)
    if count <= window <= count + extra:
        scale = 1.0
    if scale < 1.0:
        ratio = int(1.0 / scale + 0.5)
        if abs(1.0 / scale - ratio) < _GDAL_SCALE_SNAP:
            scale = 1.0 / ratio
    return offset, window, 2 * max(1, int(math.ceil(1.0 / scale)))


def _windows(edges, size):
    """Per target pixel along one axis: first source index, count and weights (GDAL average).

    `edges`: source coordinates of the target pixel edges (n + 1 values), `size`: source
    pixels on the axis. As GWKAverageOrModeComputeSourceCoords, in the coordinates of the
    chunk's source window: a target pixel whose edges lie more than the margin outside the
    window is left out; the window of a pixel runs from floor(lo + 1e-10) to ceil(hi - 1e-10),
    clamped to the window, with at least one pixel. Weights follow GDAL's COMPUTE_WEIGHT
    macros: 1 - (lo - first) for the first source pixel, 1 - (end - hi) for the last, 1
    inside, and 1 when the window has one pixel. Returns (first, count, weights[n, K]) with
    zero weights past the count; `first` is a source index.
    """
    offset, window, margin = _chunk_window(edges, size, edges.size - 1)
    if window == 0:
        none = np.zeros(edges.size - 1, dtype=np.int64)
        return none, none, np.zeros((edges.size - 1, 1), dtype=np.float64)
    lo = np.minimum(edges[:-1], edges[1:]) - offset
    hi = np.maximum(edges[:-1], edges[1:]) - offset
    inside = (lo >= -margin) & (hi - window <= margin)
    inside &= (hi > -_GDAL_EPSILON) & (lo < window + _GDAL_EPSILON)
    first = np.maximum(np.floor(lo + _GDAL_EPSILON), 0.0)
    end = np.minimum(np.ceil(hi - _GDAL_EPSILON), float(window))
    first, end = np.minimum(first, end), np.maximum(first, end)
    end = np.where((first == end) & (end < window), end + 1.0, end)
    count = np.where(inside, end - first, 0.0).astype(np.int64)
    width = max(int(count.max()) if count.size else 0, 1)
    weights = np.zeros((lo.size, width), dtype=np.float64)
    for k in range(width):
        if k == 0:
            w = np.where(count == 1, 1.0, 1.0 - (lo - first))
        else:
            w = np.where(first + (k + 1) == end, 1.0 - (end - hi), 1.0)
        weights[:, k] = np.where(k < count, w, 0.0)
    return first.astype(np.int64) + offset, count, weights


def _excluded(data, nodata_values):
    """(rows, columns) bool: True where any band is a nodata value (or not finite)."""
    integer = np.issubdtype(data.dtype, np.integer)
    info = np.iinfo(data.dtype) if integer else None
    values = []
    for value in nodata_values:
        number = float(value)
        if not integer:
            values.append(number)
        elif number == int(number) and info.min <= number <= info.max:
            values.append(int(number))  # a value the dtype cannot hold never occurs
    bad = np.zeros(data.shape[1:], dtype=bool)
    for band in data:
        for value in values:
            bad |= band == value
        if not integer:
            bad |= ~np.isfinite(band)
    return bad


def _check_integer_dn(data, nodata_values):
    """ValueError when a floating array holds a valid value that is not an integer."""
    if not np.issubdtype(data.dtype, np.floating):
        return
    values = [float(value) for value in nodata_values]
    for band in data:
        valid = np.isfinite(band)
        for value in values:
            valid &= band != value
        sample = band[valid]
        if sample.size and not np.array_equal(sample, np.rint(sample)):
            raise ValueError(
                "The bands hold values that are not integers, for example reflectance: convert "
                "them to DN with prepare_dn before the average."
            )


def _avoid_nodata(values, valid, nodata_out, dtype):
    """GDAL's AvoidNoData on (bands, rows, columns): a valid value equal to nodata_out moves one
    step away from it: +1 when nodata_out is the lowest value of `dtype`, else -1. One band: per
    pixel. Several bands (GDAL with UNIFIED_SRC_NODATA, as rasterio warps): only a pixel where
    every band equals nodata_out, and then every band moves."""
    lowest = np.iinfo(dtype).min if np.issubdtype(dtype, np.integer) else None
    step = 1 if lowest is not None and nodata_out == lowest else -1
    hit = valid & (values == nodata_out)
    if values.shape[0] > 1:
        hit = np.broadcast_to(hit.all(axis=0, keepdims=True), values.shape)
    return np.where(hit, values + step, values)


def average_to_grid(array, source, grid, nodata_values, nodata_out):
    """Area average of `array` (bands, rows, columns) on `grid`. Returns int32 DN.

    `source`: {"epsg", "x0", "y1", "dx", "dy"} of the array (metres, same EPSG as the grid,
    north up). A source pixel whose value is in `nodata_values` in ANY band (or not finite) is
    left out of the mean of every band. A target pixel without a valid source pixel gets
    `nodata_out`. The result equals rasterio.warp.reproject with Resampling.average,
    src_nodata and dst_nodata (GDAL 3.12) on the same data; the module docstring lists how
    that differs from a plain area average. A 2-D array gives a 2-D result. A floating array
    whose valid values (finite, not in `nodata_values`) are not all integers raises ValueError:
    the routine converts reflectance to DN first (prepare_dn).
    """
    data, squeeze = _bands(array)
    _check_integer_dn(data, nodata_values)
    _check_georeference(source, grid)
    nodata_out = int(nodata_out)
    info = np.iinfo(np.int32)
    if not info.min <= nodata_out <= info.max:
        raise ValueError(f"nodata_out {nodata_out} does not fit int32.")
    bands, rows, columns = data.shape
    height, width = int(grid["height"]), int(grid["width"])
    out = np.full((bands, height, width), nodata_out, dtype=np.int32)
    bad = _excluded(data, nodata_values)
    x_edges, y_edges = _source_coordinates(source, grid, 0.0)
    x_first, x_count, x_weights = _windows(x_edges, columns)
    y_first, y_count, y_weights = _windows(y_edges, rows)
    if not (x_count.any() and y_count.any()):
        return out[0] if squeeze else out
    out_dtype = data.dtype if np.issubdtype(data.dtype, np.integer) else np.dtype(np.int32)
    block = max(1, _BLOCK_PIXELS // width)
    for start in range(0, height, block):
        stop = min(height, start + block)
        mean, total = _average_block(
            data, bad, (y_first[start:stop], y_weights[start:stop]), (x_first, x_weights)
        )
        valid = total > 0
        value = np.clip(np.floor(mean + 0.5), info.min, info.max)
        value = _avoid_nodata(value, np.broadcast_to(valid, value.shape), nodata_out, out_dtype)
        out[:, start:stop] = np.where(valid[np.newaxis], value, nodata_out).astype(np.int32)
    return out[0] if squeeze else out


def _average_block(data, bad, y_axis, x_axis):
    """GDAL's running weighted mean for a block of target rows. Returns (mean, total weight)."""
    y_first, y_weights = y_axis
    x_first, x_weights = x_axis
    rows, columns = bad.shape
    shape = (y_first.size, x_first.size)
    total = np.zeros(shape, dtype=np.float64)
    mean = np.zeros((data.shape[0], *shape), dtype=np.float64)
    for oy in range(y_weights.shape[1]):
        iy = np.clip(y_first + oy, 0, rows - 1)
        wy = y_weights[:, oy]
        if not wy.any():
            continue
        for ox in range(x_weights.shape[1]):
            ix = np.clip(x_first + ox, 0, columns - 1)
            weight = wy[:, np.newaxis] * x_weights[np.newaxis, :, ox]
            take = (weight > 0) & ~bad[np.ix_(iy, ix)]
            if not take.any():
                continue
            total = np.where(take, total + weight, total)
            ratio = np.divide(weight, total, out=np.zeros(shape), where=take)
            for b in range(data.shape[0]):
                value = data[b][np.ix_(iy, ix)].astype(np.float64)
                mean[b] = np.where(take, mean[b] + ratio * (value - mean[b]), mean[b])
    return mean, total


# Nearest neighbour ---------------------------------------------------------------------------


def nearest_to_grid(array, source, grid, fill):
    """Nearest-neighbour resampling of `array` (bands, rows, columns) or (rows, columns).

    For QA bands (SCL, Fmask). Every source value is data. A target pixel whose centre is
    outside the source gets `fill`. The source pixel is the one that holds the target pixel
    centre; a centre within 1e-10 pixel before an edge goes to the next pixel (GDAL's rule).
    Equals rasterio.warp.reproject with Resampling.nearest and no nodata. Keeps the dtype.
    """
    data, squeeze = _bands(array)
    _check_georeference(source, grid)
    rows, columns = data.shape[1:]
    x, y = _source_coordinates(source, grid, 0.5)
    ix = np.floor(x + _GDAL_EPSILON)
    iy = np.floor(y + _GDAL_EPSILON)
    x_ok = (x >= 0) & (ix < columns)
    y_ok = (y >= 0) & (iy < rows)
    ix = np.where(x_ok, ix, 0).astype(np.int64)
    iy = np.where(y_ok, iy, 0).astype(np.int64)
    out = np.full((data.shape[0], y.size, x.size), fill, dtype=data.dtype)
    inside = y_ok[:, np.newaxis] & x_ok[np.newaxis, :]
    for b in range(data.shape[0]):
        out[b] = np.where(inside, data[b][np.ix_(iy, ix)], out[b])
    return out[0] if squeeze else out


# Coordinate systems of the inputs ---------------------------------------------------------------


def crs_class(epsg, cfg):
    """ "north" for a WGS 84 / UTM north code of cfg["utm"] (EPSG:326zz), "south" for its UTM
    south code (EPSG:327zz: the north code + 100), "other" for any other EPSG code (the routine
    converts such a raster). A code of 0 or below raises ValueError (_epsg): a raster without an
    EPSG code must give one through epsg_from_file."""
    code = _epsg(epsg)
    try:
        utm_check(code, cfg)
        return _CRS_NORTH
    except ValueError:
        pass
    try:
        utm_check(code - _UTM_SOUTH_CODE_OFFSET, cfg)
        return _CRS_SOUTH
    except ValueError:
        return _CRS_OTHER


def relabel_south(geometry, cfg):
    """A georeference ({"epsg", "x0", "y1", "dx", "dy"}) or a footprint ({"epsg", "west",
    "south", "east", "north"}) in WGS 84 / UTM south (EPSG:327zz) relabelled to the UTM north code
    of the same zone: northing - 10,000,000 m, the same easting and pixel size (exact: the two
    codes differ only in the false northing). A new dict; other codes raise ValueError."""
    item = dict(geometry)
    code = _epsg(item["epsg"])
    if crs_class(code, cfg) != _CRS_SOUTH:
        raise ValueError(f"EPSG:{code} is not WGS 84 / UTM south.")
    item["epsg"] = code - _UTM_SOUTH_CODE_OFFSET
    for key in ("y1", "south", "north"):
        if key in item:
            item[key] = float(item[key]) - _UTM_SOUTH_FALSE_NORTHING_M
    return item


def densify_footprint(footprint, cfg):
    """Points along the edge of a footprint ({"west", "south", "east", "north"} in the units of
    its CRS): {"x": [...], "y": [...]} (float64), cfg["reproject"]["densify_points"] points per
    edge, the corners once each, counter-clockwise from the south-west corner. The routine
    transforms them into the grid CRS (ENVICoordSys::ConvertMapToMap) and gives them to
    footprint_from_points."""
    n = _whole_pixels(cfg["reproject"]["densify_points"], "reproject.densify_points", 2)
    west, south = float(footprint["west"]), float(footprint["south"])
    east, north = float(footprint["east"]), float(footprint["north"])
    if not (west < east and south < north):
        raise ValueError(f"Footprint {dict(footprint)} is empty.")
    t = np.arange(n - 1, dtype=np.float64) / (n - 1)
    x = np.concatenate(
        [
            west + t * (east - west),
            np.full(n - 1, east),
            east - t * (east - west),
            np.full(n - 1, west),
        ]
    )
    y = np.concatenate(
        [
            np.full(n - 1, south),
            south + t * (north - south),
            np.full(n - 1, north),
            north - t * (north - south),
        ]
    )
    return {"x": x, "y": y}


def footprint_from_points(x, y, epsg):
    """The footprint {"epsg", "west", "south", "east", "north"} of points in the CRS `epsg`: the
    smallest and largest x and y. Points that are not finite (outside the area of the CRS) raise
    ValueError."""
    xs = np.asarray(x, dtype=np.float64).ravel()
    ys = np.asarray(y, dtype=np.float64).ravel()
    if xs.size == 0 or xs.size != ys.size:
        raise ValueError(f"Need as many x as y points, got {xs.size} and {ys.size}.")
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise ValueError(f"A footprint point does not convert to EPSG:{epsg}.")
    return {
        "epsg": _epsg(epsg),
        "west": float(xs.min()),
        "south": float(ys.min()),
        "east": float(xs.max()),
        "north": float(ys.max()),
    }


def _lonlat_box(record, cls, cfg):
    """The longitude and latitude box (degrees) of a CRS record: its "lonlat", or for UTM north
    and south the inverse projection of its densified footprint."""
    given = record.get("lonlat")
    if given is not None:
        return {key: float(given[key]) for key in ("west", "south", "east", "north")}
    if cls == _CRS_OTHER:
        raise ValueError(
            f"The raster {_file_name(record.get('uri'))} (EPSG:{record['epsg']}) needs its "
            "longitude and latitude box (lonlat)."
        )
    footprint = dict(record["footprint"], epsg=record["epsg"])
    if cls == _CRS_SOUTH:
        footprint = relabel_south(footprint, cfg)
    points = densify_footprint(footprint, cfg)
    zone = cfg["utm"]["zones"][str(_epsg(footprint["epsg"]))]
    lam, phi = _inverse_utm(points["x"], points["y"], zone, cfg)
    lon, lat = np.degrees(lam), np.degrees(phi)
    return {"west": lon.min(), "south": lat.min(), "east": lon.max(), "north": lat.max()}


def _zone_of(lon, cfg):
    """The WGS 84 / UTM north code of a longitude (degrees): burnmap.data.grids.utm_epsg, with
    the base cfg["utm"]["epsg_min"] - 1 and the zone kept in 1 to 60."""
    low, high = int(cfg["utm"]["epsg_min"]), int(cfg["utm"]["epsg_max"])
    zone = int(math.floor((float(lon) + 180.0) / _UTM_ZONE_DEG)) + 1
    return min(max(low - 1 + zone, low), high)


def crs_plan(records, cfg, options=None):
    """The grid CRS of the run and how each input raster gets there (module docstring, Input
    detection): {"epsg", "rule", "modes", "texts", "dates", "warnings"}.

    `records`: one dict per raster of the run (the rasters of the roles and the QA rasters of
    both dates): {"date" (a name of cfg["dates"]), "role" ("bands" or "qa"), "uri", "epsg" (the
    EPSG code of the raster; epsg_from_file for a raster without one), "footprint" ({"west",
    "south", "east", "north"} in the units of its CRS) and, for a CRS other than UTM, "lonlat"
    (its box in longitude and latitude, degrees, from ENVICoordSys::ConvertMapToMap)}.
    `options`: run_options or None.

    The grid EPSG code: the Advanced target zone; else the UTM zone of the inputs when the UTM
    inputs (north or south) have one zone; else the zone of the centre of the common longitude
    and latitude box of the role rasters. "modes" (one per record): "native" (the grid CRS),
    "relabel" (UTM south of the grid zone: relabel_south) or "convert"
    (densify_footprint, footprint_from_points, regrid_strip and sample_nearest). "texts": the
    CRS text of each record, "dates": the text of each date (its role rasters), for the output
    metadata. Raises ValueError when the role rasters have no common box.
    """
    records = [dict(record) for record in _as_list(records)]
    if not records:
        raise ValueError("No raster given.")
    classes = [crs_class(record["epsg"], cfg) for record in records]
    roles = [(_text(record.get("role")) or "bands") for record in records]
    target = None if options is None else options.get("target_epsg")
    if target is not None:
        epsg, rule = utm_check(target, cfg), "Advanced target zone"
    else:
        # The zone vote uses the rasters of the roles only: a QA raster of another zone does not
        # turn a pair in one UTM zone into a conversion.
        zones = set()
        for record, cls, role in zip(records, classes, roles, strict=True):
            if role != "bands":
                continue
            code = _epsg(record["epsg"])
            if cls == _CRS_NORTH:
                zones.add(code)
            elif cls == _CRS_SOUTH:
                zones.add(code - _UTM_SOUTH_CODE_OFFSET)
        if len(zones) == 1:
            epsg, rule = zones.pop(), "the UTM zone of the inputs"
        else:
            boxes = [
                _lonlat_box(record, cls, cfg)
                for record, cls in zip(records, classes, strict=True)
                if (_text(record.get("role")) or "bands") == "bands"
            ]
            west = max(box["west"] for box in boxes)
            east = min(box["east"] for box in boxes)
            south = max(box["south"] for box in boxes)
            north = min(box["north"] for box in boxes)
            if not (west < east and south < north):
                raise ValueError("The pre-fire and post-fire rasters do not overlap.")
            epsg = _zone_of(0.5 * (west + east), cfg)
            why = "two UTM zones" if zones else "no UTM input"
            rule = f"the zone of the centre of the common footprint ({why})"
    modes, texts, dates = [], [], {}
    k = int(cfg["reproject"]["subgrid_k"])
    sub = float(cfg["res_m"]) / k
    for record, cls, role in zip(records, classes, roles, strict=True):
        code = _epsg(record["epsg"])
        # "no reprojection": the bands are still averaged to the grid (average_to_grid).
        if code == epsg:
            mode, text = _MODE_NATIVE, f"EPSG:{code} (no reprojection)"
        elif cls == _CRS_SOUTH and code - _UTM_SOUTH_CODE_OFFSET == epsg:
            mode = _MODE_RELABEL
            text = (
                f"EPSG:{code} relabelled to EPSG:{epsg} (northing - "
                f"{_UTM_SOUTH_FALSE_NORTHING_M:.0f} m; no reprojection)"
            )
        else:
            mode = _MODE_CONVERT
            how = (
                "nearest neighbour at the grid pixel centres"
                if role == "qa"
                else f"nearest neighbour on a {sub:g} m sub-grid, then the area average"
            )
            text = f"EPSG:{code} converted to EPSG:{epsg} ({how})"
        modes.append(mode)
        texts.append(text)
        date = _date_name(record.get("date"), cfg)
        # The QA raster of a date goes into the text of its date when it is not native.
        part = text if role == "bands" else (f"QA raster {text}" if mode != _MODE_NATIVE else "")
        if part and part not in dates.setdefault(date, []):
            dates[date].append(part)
    return {
        "epsg": epsg,
        "rule": rule,
        "modes": modes,
        "texts": texts,
        "dates": {date: "; ".join(parts) for date, parts in dates.items() if parts},
        "warnings": _tile_warnings(records, roles, cfg),
    }


def _tile_warnings(records, roles, cfg):
    """A warning when the rasters of the roles of the two dates are of different tiles (_scene:
    their file names, or the names of their SAFE folders): each date takes each band from one
    scene, and the grid is the area of both dates, so it is then the overlap of the two tiles."""
    tiles = {}
    for record, role in zip(records, roles, strict=True):
        if role != "bands":
            continue
        tile, _ = _scene(_info({"uri": _text(record.get("uri"))}, 0))
        if tile:
            tiles.setdefault(_date_name(record.get("date"), cfg), set()).add(tile)
    if len(tiles) < 2 or set.intersection(*tiles.values()):
        return []
    found = "; ".join(f"{date}-fire {', '.join(sorted(value))}" for date, value in tiles.items())
    return [
        f"The two dates use rasters of different tiles ({found}). The grid is the area of both "
        "dates, so it is only the overlap of these tiles. Give each date the rasters of the "
        "same tile."
    ]


def subgrid_strips(grid, cfg):
    """The row strips of `grid` for regrid_strip: a list of {"row0", "rows", "grid", "subgrid"}.

    "row0" and "rows": the first grid row and the row count of the strip; "grid": the strip of
    the grid (the same CRS, west edge, pixel size and width); "subgrid": the strip at res / k
    pixels (k = cfg["reproject"]["subgrid_k"]), aligned to the grid: k x k sub-pixels per grid
    pixel. A strip holds at most about 2 million sub-pixels (the memory of regrid_strip)."""
    k = _whole_pixels(cfg["reproject"]["subgrid_k"], "reproject.subgrid_k", 1)
    width, height = int(grid["width"]), int(grid["height"])
    res = float(grid["res"])
    step = max(1, _STRIP_PIXELS // (width * k * k))
    strips = []
    for row0 in range(0, height, step):
        rows = min(step, height - row0)
        strip = {
            "epsg": _epsg(grid["epsg"]),
            "x0": float(grid["x0"]),
            "y1": float(grid["y1"]) - row0 * res,
            "res": res,
            "width": width,
            "height": rows,
        }
        subgrid = dict(strip, res=res / k, width=width * k, height=rows * k)
        strips.append({"row0": row0, "rows": rows, "grid": strip, "subgrid": subgrid})
    return strips


def grid_points(grid):
    """The pixel centres of a grid in its CRS: {"x", "y"}, float64 (rows, columns). The routine
    transforms them into the CRS of a converted raster (ENVICoordSys::ConvertMapToMap) for
    source_window, regrid_strip (a sub-grid) and sample_nearest (the grid)."""
    res = float(grid["res"])
    columns = np.arange(int(grid["width"]), dtype=np.float64) + 0.5
    rows = np.arange(int(grid["height"]), dtype=np.float64) + 0.5
    x = float(grid["x0"]) + columns * res
    y = float(grid["y1"]) - rows * res
    return {
        "x": np.broadcast_to(x[np.newaxis, :], (rows.size, columns.size)).copy(),
        "y": np.broadcast_to(y[:, np.newaxis], (rows.size, columns.size)).copy(),
    }


def _source_index(source, x, y):
    """Column and row (int64) of the source pixel that holds each point (x, y in the CRS of the
    source georeference), as nearest_to_grid: a point within 1e-10 pixel before an edge goes to
    the next pixel; and the points that are finite."""
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    if xs.shape != ys.shape:
        raise ValueError(f"x has the shape {xs.shape} and y {ys.shape}.")
    dx, dy = float(source["dx"]), float(source["dy"])
    if not (dx > 0 and dy > 0):
        raise ValueError(f"Pixel size dx, dy must be positive, got {dict(source)}.")
    finite = np.isfinite(xs) & np.isfinite(ys)
    column = np.where(finite, (xs - float(source["x0"])) / dx, -1.0)
    row = np.where(finite, (float(source["y1"]) - ys) / dy, -1.0)
    ok = finite & (column >= 0) & (row >= 0)
    ix = np.where(ok, np.floor(column + _GDAL_EPSILON), -1).astype(np.int64)
    iy = np.where(ok, np.floor(row + _GDAL_EPSILON), -1).astype(np.int64)
    return ix, iy, ok


def source_window(source, x, y, columns, rows):
    """The window of a source raster that holds the points (x, y in the CRS of the source
    georeference `source`): {"sub_rect": [first column, first row, last column, last row]
    (ENVIRaster GetData SUB_RECT), "col0", "row0", "columns", "rows"}, or None when no point
    falls in the raster. `columns`, `rows`: the size of the raster in pixels."""
    ix, iy, ok = _source_index(source, x, y)
    ok &= (ix < int(columns)) & (iy < int(rows))
    if not ok.any():
        return None
    c0, c1 = int(ix[ok].min()), int(ix[ok].max())
    r0, r1 = int(iy[ok].min()), int(iy[ok].max())
    return {
        "sub_rect": [c0, r0, c1, r1],
        "col0": c0,
        "row0": r0,
        "columns": c1 - c0 + 1,
        "rows": r1 - r0 + 1,
    }


def _window_index(data, source, window, x, y):
    """Column and row of each point in the window array `data` (bands, rows, columns), and the
    points that fall in it."""
    ix, iy, ok = _source_index(source, x, y)
    col0 = 0 if window is None else int(window["col0"])
    row0 = 0 if window is None else int(window["row0"])
    ix, iy = ix - col0, iy - row0
    ok &= (ix >= 0) & (iy >= 0) & (ix < data.shape[2]) & (iy < data.shape[1])
    return np.where(ok, ix, 0), np.where(ok, iy, 0), ok


def sample_nearest(data, source, window, x, y, fill):
    """Nearest neighbour of a raster at points: (bands, rows, columns) or (rows, columns) of the
    points' shape, the dtype of `data`. For the QA band of a converted raster at the grid pixel
    centres (grid_points, transformed into the raster's CRS).

    `data`: the window of the raster that GetData gave (source_window "sub_rect"), (bands, rows,
    columns) or (rows, columns); `source`: the georeference of the whole raster ({"x0", "y1",
    "dx", "dy"} in its CRS, metres or degrees); `window`: source_window, or None when `data` is
    the whole raster. Every source value is data; a point outside the raster gets `fill`."""
    values, squeeze = _bands(data)
    ix, iy, ok = _window_index(values, source, window, x, y)
    out = np.full((values.shape[0], *ix.shape), fill, dtype=values.dtype)
    for b in range(values.shape[0]):
        out[b] = np.where(ok, values[b][iy, ix], out[b])
    return out[0] if squeeze else out


def regrid_strip(data, source, window, x, y, strip, cfg, state=None, nodata=None):
    """The bands of a converted raster on one strip of the grid (subgrid_strips): {"data" (int32
    DN, (bands, strip rows, grid width)), "state", "negative"} (prepare_dn of the window).

    `data`: the window of the raster's selected bands (bands, rows, columns) as GetData gave it
    (DN or reflectance: prepare_dn); `source`, `window`: as in sample_nearest; `x`, `y`: the
    centres of the strip's sub-grid pixels (grid_points(strip["subgrid"]), transformed into the
    raster's CRS), (rows * k, width * k); `strip`: one item of subgrid_strips; `state`: the
    "state" of the earlier strips of the raster (None for the first); `nodata`: the nodata values
    of the raster (raster_nodata; None: cfg["dn_nodata"]).

    Each sub-pixel takes the source pixel that holds its centre (nearest neighbour). A grid pixel
    is then the weighted mean of its k x k sub-pixels: each source pixel weighs its count of
    sub-pixels, a source pixel that is nodata in any band (cfg["dn_nodata"]) or a sub-pixel
    outside the raster is left out, and the mean is GDAL's running mean over the source pixels
    in row-major order, rounded half up, with GDAL's AvoidNoData (as average_to_grid). So on a
    raster in the grid CRS whose pixel edges fall on the sub-grid, the result equals
    average_to_grid bit for bit wherever the grid pixel lies inside the raster. A grid pixel
    without a valid sub-pixel gets cfg["dn_nodata_out"].
    """
    prepared = prepare_dn(data, cfg, state, nodata)
    values, _ = _bands(prepared["data"])
    k = _whole_pixels(cfg["reproject"]["subgrid_k"], "reproject.subgrid_k", 1)
    grid = strip["grid"]
    height, width = int(grid["height"]), int(grid["width"])
    if np.shape(x) != (height * k, width * k):
        raise ValueError(
            f"The sub-grid points have the shape {np.shape(x)}; the strip needs "
            f"({height * k}, {width * k})."
        )
    ix, iy, ok = _window_index(values, source, window, x, y)
    excluded = list(cfg["dn_nodata"])
    if np.issubdtype(np.asarray(data).dtype, np.integer):  # DN as read: the raster's own values
        excluded += [v for v in _as_list(nodata) if v not in excluded]
    bad = _excluded(values, excluded)
    columns = values.shape[2]
    key = np.where(ok & ~bad[iy, ix], iy * columns + ix, -1)
    out = _subgrid_mean(values, key, k, height, width, int(cfg["dn_nodata_out"]))
    return {"data": out, "state": prepared["state"], "negative": prepared["negative"]}


def _subgrid_mean(values, key, k, height, width, nodata_out):
    """GDAL's running mean of the source pixels of each k x k block of sub-pixels (regrid_strip).
    `key`: (height * k, width * k) flat source index of each sub-pixel, -1 when left out."""
    kk = k * k
    blocks = key.reshape(height, k, width, k).transpose(0, 2, 1, 3).reshape(height, width, kk)
    big = np.iinfo(np.int64).max
    order = np.argsort(np.where(blocks < 0, big, blocks), axis=2, kind="stable")
    keys = np.take_along_axis(blocks, order, axis=2)
    run = np.ones(keys.shape, dtype=np.float64)
    for s in range(kk - 2, -1, -1):
        same = keys[..., s] == keys[..., s + 1]
        run[..., s] = np.where(same, run[..., s + 1] + 1.0, 1.0)
    start = keys >= 0
    start[..., 1:] &= keys[..., 1:] != keys[..., :-1]
    flat = values.reshape(values.shape[0], -1)
    safe = np.maximum(keys, 0)
    total = np.zeros((height, width), dtype=np.float64)
    mean = np.zeros((values.shape[0], height, width), dtype=np.float64)
    for s in range(kk):
        take = start[..., s]
        if not take.any():
            continue
        weight = run[..., s]
        total = np.where(take, total + weight, total)
        ratio = np.divide(weight, total, out=np.zeros_like(total), where=take)
        index = safe[..., s]
        for b in range(values.shape[0]):
            value = flat[b][index].astype(np.float64)
            mean[b] = np.where(take, mean[b] + ratio * (value - mean[b]), mean[b])
    info = np.iinfo(np.int32)
    valid = total > 0
    rounded = np.clip(np.floor(mean + 0.5), info.min, info.max)
    rounded = _avoid_nodata(
        rounded, np.broadcast_to(valid, rounded.shape), nodata_out, values.dtype
    )
    return np.where(valid[np.newaxis], rounded, nodata_out).astype(np.int32)


def subgrid_source(subgrid):
    """The georeference {"epsg", "x0", "y1", "dx", "dy"} of a sub-grid (subgrid_strips)."""
    res = float(subgrid["res"])
    return {
        "epsg": _epsg(subgrid["epsg"]),
        "x0": float(subgrid["x0"]),
        "y1": float(subgrid["y1"]),
        "dx": res,
        "dy": res,
    }


# Stack and metadata --------------------------------------------------------------------------


def _as_int32(array, what):
    data = np.asarray(array)
    if np.issubdtype(data.dtype, np.floating):
        if not np.all(np.isfinite(data)) or not np.array_equal(data, np.rint(data)):
            raise ValueError(f"{what} holds values that are not integers.")
    elif not np.issubdtype(data.dtype, np.integer) and data.dtype != bool:
        raise ValueError(f"{what} has dtype {data.dtype}; need integers.")
    info = np.iinfo(np.int32)
    if data.size and (data.min() < info.min or data.max() > info.max):
        raise ValueError(f"{what} has values outside int32.")
    return data.astype(np.int32, copy=False)  # read only by the callers: no copy of int32 data


def tile_pad(height, width, cfg):
    """The bottom and right pad of the model stack in pixels: {"rows": Qr, "cols": Qc} (ints).

    `height`, `width`: the grid size in pixels (rows, columns). Per axis of N px, with the
    stride S = cfg["tile_px"] - 2 * cfg["tile_overlap_px"] px and K = ceil(N / S): Q = 0 when
    N % S == 0, else Q = K * S - N + S (module docstring, Tile pad). The same rule as
    burnmap.envi.tiles.tool_pad. Give the result to `build_stack` (or `pad_stack`).
    """
    _, _, stride = _tile_settings(cfg)
    sizes = {
        "rows": _whole_pixels(height, "The grid height", 1),
        "cols": _whole_pixels(width, "The grid width", 1),
    }
    pad = {}
    for axis, n in sizes.items():
        count = -(-n // stride)
        pad[axis] = 0 if n % stride == 0 else count * stride - n + stride
    return pad


def _pad_sizes(pad):
    """(rows, cols) in pixels from a pad {"rows", "cols"} of `tile_pad`; (0, 0) for None."""
    if pad is None:
        return 0, 0
    try:
        rows, cols = pad["rows"], pad["cols"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(
            f"pad must be {{'rows': px, 'cols': px}} (tile_pad), got {pad!r}."
        ) from error
    return _whole_pixels(rows, "pad rows", 0), _whole_pixels(cols, "pad cols", 0)


def tile_blend(cfg, method=None):
    """cfg["tile_blend"], checked: {"method", "shift_px"} (configs/inference_v1.yaml, written by
    burnmap.envi.deploy after burnmap.train.tiling.check_blend). method "none": one model pass
    (the rule of the pipeline's `selection`); "c2e": two passes, the second shifted by shift_px,
    which must be S // 2 with the stride S = cfg["tile_px"] - 2 * cfg["tile_overlap_px"]; the
    tool also needs an even S (then the weights a(k) stay strictly between 0 and 1). Raises
    ValueError.

    `method`: None or empty (the configured method), or the method of the Advanced option Tile
    Blend (run_options "tile_blend"). "c2e" when the configuration has "none" gives shift_px
    S // 2."""
    blend = cfg["tile_blend"]
    _check_keys(blend, _BLEND, "tile_blend")
    configured = blend["method"]
    if configured not in _BLEND_METHODS:
        raise ValueError(
            f"tile_blend.method must be one of {list(_BLEND_METHODS)}, got {configured!r}."
        )
    shift = _whole_pixels(blend["shift_px"], "tile_blend.shift_px", 0)
    _, _, stride = _tile_settings(cfg)
    if configured == _BLEND_C2E and (stride % 2 or shift != stride // 2):
        raise ValueError(
            f"tile_blend c2e needs an even stride tile_px - 2 * tile_overlap_px ({stride} px) and "
            f"shift_px = stride // 2 ({stride // 2} px), got shift_px {shift} px."
        )
    chosen = (_text(method) or "").strip() or configured
    if chosen not in _BLEND_METHODS:
        raise ValueError(f"The tile blend must be one of {list(_BLEND_METHODS)}, got {chosen!r}.")
    if chosen == _BLEND_C2E and configured != _BLEND_C2E:
        if stride % 2:
            raise ValueError(f"tile blend c2e needs an even stride, got {stride} px.")
        shift = stride // 2
    return {"method": chosen, "shift_px": shift}


def tile_shifts(cfg, method=None):
    """The top and left pad of the stack of each model pass in pixels (list of int): [0] for the
    tile blend method none, [0, shift_px] for c2e (`tile_blend`). The second pass runs on the
    stack with a reflect pad of shift_px at the top and the left (`build_stack` with `shift`), so
    its tile seams fall in the middle of the tiles of the first pass. `method`: the Advanced
    option (run_options "tile_blend"), or None for the configured method."""
    blend = tile_blend(cfg, method)
    return [0] if blend["method"] == _BLEND_NONE else [0, blend["shift_px"]]


def _reflect_index(n, before, total):
    """The source pixel (0 to n - 1) of each of `total` pixels of an axis of `n` pixels that is
    padded by `before` pixels first and then by total - before - n pixels at the end, both with
    numpy "reflect": np.pad(np.pad(arange(n), (before, 0)), (0, after)). The indices come from
    np.pad itself, so pads wider than the axis and n = 1 follow numpy exactly."""
    first = np.pad(np.arange(n), (before, 0), mode="reflect")
    return first[np.pad(np.arange(before + n), (0, total - before - n), mode="reflect")]


def _reflect_in_place(out, height, width, top=0, left=0):
    """Fill the pad of `out` (C, top + H + Qr, left + W + Qc) around the block
    out[:, top:top + H, left:left + W], as np.pad(np.pad(block, ((0, 0), (top, 0), (left, 0))),
    ((0, 0), (0, Qr), (0, Qc))) with mode "reflect" in both steps.

    The pixel indices come from np.pad itself (_reflect_index; also pads wider than the axis, and
    N = 1), and the reflect pad is separable: rows first (block columns), then columns (all
    rows), as np.pad does it. Every pad pixel is copied from the block, which does not change.
    Band by band, so the temporary arrays hold the pad of one band only.
    """
    total_rows, total_cols = out.shape[1], out.shape[2]
    rows = _reflect_index(height, top, total_rows)
    cols = _reflect_index(width, left, total_cols)
    pad_rows = np.r_[np.arange(top), np.arange(top + height, total_rows)]
    pad_cols = np.r_[np.arange(left), np.arange(left + width, total_cols)]
    block_cols = slice(left, left + width)
    for band in out:
        if pad_rows.size:
            band[pad_rows, block_cols] = band[top + rows[pad_rows], block_cols]
        if pad_cols.size:
            band[:, pad_cols] = band[:, left + cols[pad_cols]]


def build_stack(pre, post, pre_qa, post_qa, cfg, pad=None, shift=None):
    """The 14-band model raster, int32 (14, rows, columns): pre 6, post 6, pre QA, post QA.

    `pre`, `post`: (6, rows, columns) DN on the grid (average_to_grid). `pre_qa`, `post_qa`:
    (rows, columns) QA on the grid (nearest_to_grid), or None: then the band holds
    cfg["qa_fill"]. The raster that ENVI writes from it must have no data ignore value.

    `pad`: None, or {"rows": Qr, "cols": Qc} in pixels from `tile_pad`: the bottom and right
    pad. `shift`: None, or {"rows": h, "cols": h} in pixels (`tile_shifts`): a pad at the top and
    the left first (the second pass of the tile blend; then `pad` is the tile_pad of the shifted
    size, rows + h by columns + h). The result is (14, h + rows + Qr, h + columns + Qc), equal to
    pad_stack(build_stack(...), pad, shift): the grid block is [:, h:h + rows, h:h + columns]
    and the pads are numpy "reflect" of all 14 bands, the top and left pad first. Without a
    shift the grid block is [:, :rows, :columns] (the tie point of the grid). The padded raster is
    made in place, so the peak memory is the padded raster only (about 1 GB for a 3660 x 3660 px
    Sentinel-2 tile at 30 m: 14 x 4224 x 4224 int32), not the stack plus the padded copy. The
    IDL routine calls this form (with the 6th argument `pad` and the 7th `shift`).
    """
    count = len(cfg["roles"])
    rows_pad, cols_pad = _pad_sizes(pad)
    top, left = _pad_sizes(shift)
    images = [_as_int32(pre, "The pre-fire image"), _as_int32(post, "The post-fire image")]
    shape = images[0].shape
    if len(shape) != 3 or shape[0] != count or images[1].shape != shape:
        raise ValueError(
            f"Pre-fire {images[0].shape} and post-fire {images[1].shape} images need the shape "
            f"({count}, rows, columns)."
        )
    height, width = shape[1:]
    stack = np.empty(
        (2 * count + 2, top + height + rows_pad, left + width + cols_pad), dtype=np.int32
    )
    block = stack[:, top : top + height, left : left + width]  # a view: the grid
    block[:count] = images[0]
    block[count : 2 * count] = images[1]
    for index, qa in enumerate((pre_qa, post_qa)):
        if qa is None:
            block[2 * count + index] = int(cfg["qa_fill"])
            continue
        band = _as_int32(qa, f"The QA band of date {cfg['dates'][index]}")
        if band.ndim == 3 and band.shape[0] == 1:
            band = band[0]
        if band.shape != shape[1:]:
            raise ValueError(f"QA band shape {band.shape} differs from the grid {shape[1:]}.")
        block[2 * count + index] = band
    if rows_pad or cols_pad or top or left:
        _reflect_in_place(stack, height, width, top, left)
    return stack


def pad_stack(stack, pad, shift=None):
    """np.pad(np.pad(stack, ((0, 0), (h, 0), (h, 0))), ((0, 0), (0, Qr), (0, Qc))), both with
    mode "reflect", int32 (C, h + H + Qr, h + W + Qc).

    `stack`: (C, H, W) integers (the model raster of `build_stack`). `pad`: {"rows": Qr,
    "cols": Qc} in pixels from `tile_pad`; `shift`: None (no top and left pad) or {"rows": h,
    "cols": h}. Without a shift the block [:, :H, :W] is `stack`, so the tie point does not
    move. This makes new arrays next to `stack`; on a large raster use build_stack(..., pad,
    shift), which pads in place.
    """
    data = _as_int32(stack, "The model stack")
    if data.ndim != 3:
        raise ValueError(f"The model stack has shape {data.shape}; need (bands, rows, columns).")
    rows, cols = _pad_sizes(pad)
    top, left = _pad_sizes(shift)
    if top or left:
        data = np.pad(data, ((0, 0), (top, 0), (left, 0)), mode="reflect")
    return np.pad(data, ((0, 0), (0, rows), (0, cols)), mode="reflect")


def run_options(cfg, values=None):
    """The Advanced options of a run, checked: a dict

    {"boa_offset": {date: DN offset or None (Automatic)}, "cloud_mask": a preprocessor rule or
    None (Automatic), "cloud_mask_label", "target_epsg": an EPSG code 326zz or None (automatic),
    "tile_blend": "c2e" or "none", "tile_blend_label", "save_model_input": bool,
    "cuda_device_id": int, "items": the texts of the options that differ from the defaults (for
    the output metadata)}.

    `values`: {name: value} with the names (case ignored) <date>_BOA_OFFSET (for example
    PRE_BOA_OFFSET), CLOUD_MASK, TARGET_EPSG, TILE_BLEND, SAVE_MODEL_INPUT and CUDA_DEVICE_ID,
    the task keywords; a name that is missing, None or empty takes the default. A BOA offset is a
    label of advanced.boa_offsets or a DN offset; a cloud mask a label of advanced.cloud_masks
    or its rule; TARGET_EPSG 0 (automatic) or a WGS 84 / UTM north code; a tile blend a label of
    advanced.tile_blends or its method. Raises ValueError for any other value.
    """
    given = {str(key).strip().lower(): value for key, value in dict(values or {}).items()}
    advanced = cfg["advanced"]
    items = []
    offsets = {}
    automatic = str(advanced["boa_offsets"][0])
    allowed = _allowed_offsets(cfg)
    for date in cfg["dates"]:
        value = given.get(f"{date}_boa_offset")
        text = "" if value is None else (_text(value) or "").strip()
        if not text or text.lower() == automatic.strip().lower():
            offsets[date] = None
            continue
        number = _offset_label(text)
        if number is None:
            try:
                number = int(float(text))
            except ValueError:
                number = None
        if number not in allowed:
            labels = ", ".join(str(label) for label in advanced["boa_offsets"])
            raise ValueError(f"The {date}-fire BOA offset must be one of {labels}, got {text!r}.")
        offsets[date] = number
        items.append(f"{date}-fire BOA offset {number} DN")
    mask_label, mask = _choice(given.get("cloud_mask"), advanced["cloud_masks"], "cloud mask")
    if mask is not None:
        # The label alone when it names the rule ("None (already masked)" for none).
        named = str(mask).lower() in str(mask_label).lower()
        items.append(f"cloud mask {mask_label}" if named else f"cloud mask {mask_label} ({mask})")
    target = given.get("target_epsg")
    code = None
    target_text = "" if target is None else (_text(target) or "").strip()
    if target_text not in ("", str(_TARGET_AUTOMATIC)):
        try:
            code = utm_check(int(float(target_text)), cfg)
        except ValueError:
            low, high = int(cfg["utm"]["epsg_min"]), int(cfg["utm"]["epsg_max"])
            raise ValueError(
                f"The target UTM zone must be {_TARGET_AUTOMATIC} (automatic) or a WGS 84 / UTM "
                f"north code EPSG:{low} to EPSG:{high}, got {target_text}."
            ) from None
        items.append(f"target UTM zone EPSG:{code}")
    blends = advanced["tile_blends"]
    shipped = tile_blend(cfg)["method"]
    blend_label, blend = _choice(given.get("tile_blend"), blends, "tile blend", shipped)
    if blend != shipped:
        items.append(f"tile blend {blend_label}")
    save = given.get("save_model_input")
    save = bool(advanced["save_model_input"]) if save is None else bool(np.asarray(save).item())
    if save != bool(advanced["save_model_input"]):
        items.append(f"save model input {'yes' if save else 'no'}")
    device = given.get("cuda_device_id")
    default_device = int(cfg["classify"]["cuda_device_id"])
    device = default_device if device is None else _whole_pixels(device, "CUDA_DEVICE_ID", 0)
    if device != default_device:
        items.append(f"CUDA device {device}")
    return {
        "boa_offset": offsets,
        "cloud_mask": mask,
        "cloud_mask_label": mask_label,
        "target_epsg": code,
        "tile_blend": blend,
        "tile_blend_label": blend_label,
        "save_model_input": save,
        "cuda_device_id": device,
        "items": items,
    }


def cuda_device_count():
    """The number of CUDA devices that the CUDA driver gives (cuInit, cuDeviceGetCount of the CUDA
    driver API, through ctypes), or None when the driver cannot be loaded or gives an error. It
    honours CUDA_VISIBLE_DEVICES, as the CUDA runtime of ENVI's Deep Learning engine does."""
    import ctypes  # standard library; loaded only for this check

    try:
        library = ctypes.CDLL(_CUDA_LIBRARY)
        if library.cuInit(0) != 0:
            return None
        count = ctypes.c_int(0)
        if library.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return None
    except (OSError, AttributeError):
        return None
    return int(count.value)


def check_cuda_device(device, count=None):
    """Raise ValueError when the CUDA device ID `device` is not a device of this computer: ENVI
    6.3 runs the model on device 0 for a device ID that does not exist, with no message.
    `count`: the number of CUDA devices (None: cuda_device_count). Returns
    a text for the output metadata: "CUDA device <id> of <count>", or "CUDA device <id> (not
    checked: ...)" when the driver gives no count (ENVI then decides)."""
    device = _whole_pixels(device, "CUDA_DEVICE_ID", 0)
    count = cuda_device_count() if count is None else int(count)
    if count is None:
        return f"CUDA device {device} (not checked: the CUDA driver gives no device count)"
    if device >= count:
        ids = {0: "no CUDA device", 1: "device ID 0"}.get(count, f"device IDs 0 to {count - 1}")
        raise ValueError(
            f"CUDA device {device} does not exist: this computer has {count} CUDA "
            f"device{'s' if count != 1 else ''} ({ids}). Set Advanced > CUDA Device ID to a "
            "device of this computer, or set Advanced > Processing Runtime to CPU."
        )
    return f"CUDA device {device} of {count}"


def _choice(value, choices, what, default=None):
    """(label, value) of a choice of an Advanced mapping {label: value}: by its label or by its
    value (case ignored); None or empty: the entry whose value is `default` (the first entry
    when `default` is None)."""
    text = "" if value is None else (_text(value) or "").strip()
    entries = list(choices.items())
    if not text:
        return next(((label, v) for label, v in entries if v == default), entries[0])
    for label, choice in entries:
        names = {str(label).strip().lower()}
        if choice is not None:
            names.add(str(choice).strip().lower())
        if text.lower() in names:
            return label, choice
    labels = ", ".join(str(label) for label, _ in entries)
    raise ValueError(f"The {what} must be one of {labels}, got {text!r}.")


def raster_nodata(ignore, cfg):
    """The nodata values of one input raster: cfg["dn_nodata"] and, when ENVI gives the raster a
    "data ignore value" (`ignore`, None when it has none), that value too when it is finite and
    not one of them (in the units of the raster: DN, or reflectance for a floating raster). For
    prepare_dn, average_to_grid and regrid_strip of that raster."""
    values = [float(value) for value in cfg["dn_nodata"]]
    extra = None
    if ignore is not None:
        data = np.asarray(ignore, dtype=np.float64).ravel()
        if data.size == 1 and math.isfinite(float(data[0])):
            extra = float(data[0])
    if extra is not None and extra not in values:
        values.append(extra)
    return [int(v) if float(v).is_integer() else v for v in values]


def prepare_dn(data, cfg, state=None, nodata=None):
    """The bands of one raster (or of one window of it) as DN for average_to_grid: {"data",
    "state", "negative"}.

    `data`: (bands, rows, columns) or (rows, columns). An integer array is DN and comes back as
    it is (the same array). A floating array is reflectance when the 99th percentile of its
    valid values (finite, not a cfg["dn_nodata"] value) is at most cfg["reflectance_p99_max"]:
    then DN = round(rho / cfg["reflectance_scale"]) (int32; exact for reflectance stored as DN x
    scale in float32), else it must hold integers (DN in a floating type), else ValueError. Each
    value that is not valid becomes cfg["dn_nodata_out"] (the other bands of the pixel keep their
    values; average_to_grid and regrid_strip then leave the pixel out). A reflectance of exactly
    0 becomes DN 0, which is nodata.

    "state": "dn", "reflectance", or None for a floating array without a valid value (no
    decision yet). `state` (the "state" of an earlier window of the same raster): the decision
    that the windows of one raster must share; a window that does not fit it raises ValueError.
    "negative": True when a valid DN is below 0 (the BOA offset is then already applied).
    `nodata`: the nodata values of the raster (raster_nodata, in the units of the raster); None:
    cfg["dn_nodata"].
    """
    values = np.asarray(data)
    bands, squeeze = _bands(values)
    state = (_text(state) or "").strip() or None if state is not None else None
    nodata = cfg["dn_nodata"] if nodata is None else _as_list(nodata)
    if np.issubdtype(values.dtype, np.integer):
        if state == _STATE_REFLECTANCE:
            raise ValueError("The raster holds reflectance in one part and DN in another.")
        negative = False
        if values.dtype.kind == "i":
            bad = _excluded(bands, nodata)
            negative = bool((bands[:, ~bad] < 0).any())
        return {"data": values, "state": _STATE_DN, "negative": negative}
    if not np.issubdtype(values.dtype, np.floating):
        raise ValueError(f"The bands have the data type {values.dtype}; need numbers.")
    numbers = [float(value) for value in nodata]
    bad = ~np.isfinite(bands)
    for value in numbers:
        bad |= bands == value
    sample = bands[~bad]
    out_nodata = int(cfg["dn_nodata_out"])
    if sample.size == 0:
        out = np.full(bands.shape, out_nodata, dtype=np.int32)
        return {"data": out[0] if squeeze else out, "state": state, "negative": False}
    p99 = float(np.percentile(sample, 99))
    limit = float(cfg["reflectance_p99_max"])
    integral = bool(np.array_equal(sample, np.rint(sample)))
    if state is None:
        if p99 <= limit:
            state = _STATE_REFLECTANCE
        elif integral:
            state = _STATE_DN
        else:
            raise ValueError(
                f"The bands hold values that are not integers (DN) and not reflectance: their "
                f"99th percentile is {p99:g}, and reflectance has at most {limit:g}."
            )
    elif state == _STATE_REFLECTANCE and p99 > limit:
        raise ValueError(
            f"The raster holds reflectance in one part and values up to {p99:g} in another."
        )
    elif state == _STATE_DN and not integral:
        raise ValueError(
            "The raster holds DN in one part and values that are not integers in another."
        )
    if state == _STATE_REFLECTANCE:
        factor = 1.0 / float(cfg["reflectance_scale"])
        nearest = round(factor)
        factor = float(nearest) if abs(factor - nearest) < 1e-9 * factor else factor
        converted = np.rint(np.where(bad, 0.0, bands.astype(np.float64)) * factor)
    else:
        converted = np.rint(np.where(bad, 0.0, bands.astype(np.float64)))
    info = np.iinfo(np.int32)
    converted[bad] = out_nodata
    if converted.min() < info.min or converted.max() > info.max:
        raise ValueError("The bands hold values outside the int32 range of DN.")
    out = converted.astype(np.int32)
    pixel_bad = bad.any(axis=0)
    negative = bool((out[:, ~pixel_bad] < 0).any())
    return {"data": out[0] if squeeze else out, "state": state, "negative": negative}


def qa_outside(qa_type, cfg):
    """The QA value of a grid pixel outside the QA raster (the fill of nearest_to_grid and
    sample_nearest for a QA band): a value that the cloud rule of the QA type masks, so that a
    pixel without a QA observation is never clear. "scl": class 0 (NO_DATA); "fmask":
    cfg["qa_rules"]["fmask_fill"] (the fill of HLS v2.0). cfg["qa_fill"] is the QA band of a date
    without a QA raster, which the cloud rule does not read: 0 is clear in Fmask, so it is not
    used here (a given Fmask that does not cover the grid would else make clouds clear). Raises
    ValueError for another type."""
    kind = (_text(qa_type) or "").strip()
    if kind == _QA_SCL:
        return _SCL_NO_DATA
    if kind == _QA_FMASK:
        return int(cfg["qa_rules"]["fmask_fill"])
    raise ValueError(f"The QA type must be one of {list(_QA_TYPES)}, got {qa_type!r}.")


def _qa_clear(qa, qa_type, cfg):
    """(rows, columns) bool: True where the QA band does not mark the pixel invalid (SCL: not in
    scl_invalid; Fmask: no fill, no cloud, adjacent or snow bit, aerosol level not the invalid
    one; the rules of burnmap.imagery.masks without the dilation)."""
    data = np.asarray(qa).astype(np.int64)
    rules = cfg["qa_rules"]
    if qa_type == _QA_SCL:
        return ~np.isin(data, [int(v) for v in rules["scl_invalid"]])
    bits = rules["fmask_bits"]
    bad = data == int(rules["fmask_fill"])
    for name in rules["fmask_invalid_bits"]:
        bad |= (data >> int(bits[name])) & 1 == 1
    low, high = (int(bits[name]) for name in _FMASK_AEROSOL_BITS)
    level = (((data >> high) & 1) << 1) | ((data >> low) & 1)
    bad |= level == int(rules["fmask_invalid_aerosol_level"])
    return ~bad


def data_rule(image, cfg, qa=None, qa_type=None):
    """The data rule (6) of the BOA offset of one date: [p1, offset]. p1: the 1st percentile
    (numpy linear) of the blue DN on the grid pixels that are valid in every role band (not a
    cfg["dn_nodata"] value, not cfg["dn_nodata_out"]) and clear in the QA band (when `qa_type`
    is "scl" or "fmask"); None without such a pixel. offset: 0 when p1 <= no_offset_max_dn,
    s2l2a_offset.offset_dn when p1 is in offset_range_dn, else None (no decision).

    `image`: (roles, rows, columns) DN on the grid in role order (blue first). `qa`: the QA band
    on the grid (rows, columns) or None.
    """
    data = np.asarray(image)
    roles = len(cfg["roles"])
    if data.ndim != 3 or data.shape[0] != roles:
        raise ValueError(f"The image has shape {data.shape}; need ({roles}, rows, columns).")
    valid = np.ones(data.shape[1:], dtype=bool)
    for band in data:
        for value in [*cfg["dn_nodata"], cfg["dn_nodata_out"]]:
            valid &= band != int(value)
    if qa is not None and qa_type in (_QA_SCL, _QA_FMASK):
        mask = np.asarray(qa)
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask[0]
        if mask.shape != valid.shape:
            raise ValueError(f"The QA band has shape {mask.shape}, the image {valid.shape}.")
        valid &= _qa_clear(mask, qa_type, cfg)
    if not valid.any():
        return [None, None]
    p1 = float(np.percentile(data[0][valid], 1))
    rule = cfg["offset_rule"]
    low, high = (float(v) for v in rule["offset_range_dn"])
    if p1 <= float(rule["no_offset_max_dn"]):
        return [p1, 0]
    if low <= p1 <= high:
        return [p1, int(cfg["s2l2a_offset"]["offset_dn"])]
    return [p1, None]


def _rule_agrees(rule_text, rule6, value, p1_text):
    """The data rule part of an offset source: "the data rule agrees (p1)" when it gives
    `value`, else `rule_text` (it gives another value, or it does not decide)."""
    return f"the data rule agrees ({p1_text})" if rule6 == value else rule_text


def _advanced_offset_text(date):
    return f"Advanced > {date[:1].upper()}{date[1:]}-fire BOA Offset"


def decide_date(plan, image, qa, states, times, options, cfg):
    """The BOA offset and the cloud mask of one date (module docstring, Input detection): a dict

    {"date", "boa_offset" (DN), "offset_source" (text), "p1" (DN or None), "data_rule" (DN or
    None), "data_state" ("dn" or "reflectance"), "negative" (bool), "acquisition_date"
    ("yyyy-mm-dd" or None), "cloud_mask" (preprocessor rule), "qa_used" (bool), "warnings"}.

    `plan`: plan_date of the date. `image`: (roles, rows, columns) DN on the grid. `qa`: the QA
    band of plan["qa"] on the grid, or None when plan["qa"]["rule"] is "none" or the cloud mask
    is set in the options. `states`: the {"state", "negative"} of prepare_dn of every raster
    (and window) of the date. `times`: the ENVI TIME ACQUISITION of each input raster (for
    acquisition_date with plan["uris"]). `options`: run_options or None.

    The order: an Advanced offset; else the fixed offset of the product (plan["product_offset"],
    HLS: 0), which the data state and the data rule can only veto; else (product offset "auto")
    the data state (reflectance or a valid DN below 0: 0); else the metadata (plan["evidence"],
    rules 1 to 5); else the data rule, with the date check. Raises ValueError (the run stops): a
    data state or a data rule that disagrees with the fixed offset of the product; metadata that
    disagree; a data state or a data rule that disagrees with the metadata; a data rule that
    disagrees with the acquisition date; nothing that decides. Each message names the Advanced
    option to set.
    """
    date = _date_name(plan["date"], cfg)
    when = f"{date}-fire"
    option = _advanced_offset_text(date)
    override = None if options is None else options["boa_offset"].get(date)
    mask_override = None if options is None else options.get("cloud_mask")
    found = plan["qa"]
    qa_type = found["type"] if found["rule"] != "none" and mask_override is None else None
    if qa_type is not None and qa is None:
        raise ValueError(f"The {when} QA band ({found['text']}) is missing.")
    states = [dict(item) for item in _as_list(states)]
    kinds = {_text(item.get("state")) for item in states} - {None, ""}
    if len(kinds) > 1:
        raise ValueError(
            f"The {when} rasters mix bands of reflectance and bands of DN. One BOA offset cannot "
            "fit both: the offset of reflectance is already applied, that of DN is not known. "
            f"Give all {when} bands as product DN, or all as reflectance."
        )
    reflectance = _STATE_REFLECTANCE in kinds
    negative = any(bool(item.get("negative")) for item in states)
    p1, rule6 = data_rule(image, cfg, qa if qa_type else None, qa_type)
    acquired, acquired_source = acquisition_date(*_used_times(times, plan["uris"], plan))
    veto = "the bands are reflectance" if reflectance else None
    if veto is None and negative:
        veto = "a valid DN is below 0"
    p1_text = "no valid pixel" if p1 is None else f"blue p1 = {p1:g} DN"
    if rule6 is None:
        rule_text = f"the data rule does not decide ({p1_text})"
    else:
        rule_text = f"the data rule gives {rule6} DN ({p1_text})"
    warnings = []
    evidence = [dict(item) for item in _as_list(plan["evidence"])]
    fixed = plan.get("product_offset")
    product = _text(plan.get("product_label")) or "the product"
    if override is not None:
        value = int(override)
        source = f"Advanced option; {_rule_agrees(rule_text, rule6, value, p1_text)}"
        others = []
        if fixed is not None and int(fixed) != value:
            others.append(f"the product {product} has {int(fixed)} DN")
        if veto is not None and value != 0:
            others.append(f"the data give 0 ({veto})")
        if rule6 is not None and rule6 != value:
            others.append(f"the data rule gives {rule6} DN ({p1_text})")
        if others:
            warnings.append(
                f"{when}: the BOA offset is set to {value} DN in the Advanced options, but "
                f"{'; '.join(others)}."
            )
    elif fixed is not None:
        value = int(fixed)
        if veto is not None and value != 0:
            raise ValueError(
                f"The {when} pixels already have the BOA offset applied ({veto}), so the offset "
                f"must be 0 DN, but the product {product} has {value} DN. Check the product, or "
                f"set {option}."
            )
        if rule6 is not None and rule6 != value:
            offset_dn = int(cfg["s2l2a_offset"]["offset_dn"])
            look = ""
            if rule6 == offset_dn:
                look = f": the data look like {_label(_S2L2A, cfg)} with the {offset_dn} DN offset"
            raise ValueError(
                f"The data rule gives the {when} image a BOA offset of {rule6} DN ({p1_text}), "
                f"but the product {product} has {value} DN{look}. Check the product, or set "
                f"{option}."
            )
        source = f"the product {product}; {_rule_agrees(rule_text, rule6, value, p1_text)}"
    else:
        values = sorted({int(item["value"]) for item in evidence})
        if len(values) > 1:
            first = evidence[0]
            other = next(item for item in evidence if int(item["value"]) != int(first["value"]))
            raise ValueError(
                f"The metadata of the {when} rasters disagree on the BOA offset: the "
                f"{first['source']} gives {first['value']} DN, the {other['source']} gives "
                f"{other['value']} DN. Check the input, or set {option}."
            )
        meta = evidence[0] if evidence else None
        if veto is not None:
            if meta is not None and int(meta["value"]) != 0:
                raise ValueError(
                    f"The {when} pixels already have the BOA offset applied ({veto}), so the "
                    f"offset must be 0 DN, but the {meta['source']} gives {meta['value']} DN. "
                    f"Check the input, or set {option}."
                )
            if rule6 not in (None, 0):
                raise ValueError(
                    f"The {when} pixels already have the BOA offset applied ({veto}), but the "
                    f"data rule gives {rule6} DN ({p1_text}). Check the input, or set {option}."
                )
            value = 0
            source = (
                f"the data: {veto} (the offset is already applied); "
                f"{_rule_agrees(rule_text, rule6, value, p1_text)}"
            )
        elif meta is not None:
            if rule6 is not None and rule6 != int(meta["value"]):
                raise ValueError(
                    f"The data rule gives the {when} image a BOA offset of {rule6} DN "
                    f"({p1_text}), but the {meta['source']} gives {meta['value']} DN. Check the "
                    f"input, or set {option}."
                )
            value = int(meta["value"])
            source = f"{meta['source']}; {_rule_agrees(rule_text, rule6, value, p1_text)}"
        elif rule6 is not None:
            source = f"the data rule ({p1_text})"
            if acquired is not None:
                start = _iso_date(cfg["offset_rule"]["date_check"])
                expected = int(cfg["s2l2a_offset"]["offset_dn"]) if acquired >= start else 0
                if expected != rule6:
                    raise ValueError(
                        f"The data rule gives the {when} image a BOA offset of {rule6} DN "
                        f"({p1_text}), but its acquisition date {acquired} ({acquired_source}) "
                        f"expects {expected} DN (Sentinel-2 L2A products from {start} have the "
                        f"offset). Set {option}."
                    )
                source += f"; the acquisition date {acquired} agrees"
            value = rule6
        else:
            raise ValueError(
                f"Cannot tell the BOA offset of the {when} image ({p1_text}; no metadata gives "
                f"it). Set {option}."
            )
    if mask_override is not None:
        mask = mask_override
    elif qa_type is not None:
        mask = qa_type
    else:
        mask = str(cfg["cloud_mask_no_qa"])
    return {
        "date": date,
        "boa_offset": value,
        "offset_source": source,
        "p1": p1,
        "data_rule": rule6,
        "data_state": _STATE_REFLECTANCE if reflectance else _STATE_DN,
        "negative": negative,
        "acquisition_date": acquired,
        "cloud_mask": mask,
        "qa_used": qa_type is not None,
        "warnings": warnings,
    }


def processor_metadata(pre, post, cfg):
    """INPUT_METADATA of DeepLearningPixelClassification: the four keys of the preprocessor.

    `pre`, `post`: decide_date of each date. boa_offset_<date>: its "boa_offset" (DN added before
    scaling; 0 or s2l2a_offset.offset_dn); cloud_mask_<date>: its "cloud_mask" (a value of
    cfg["cloud_masks"]). Any other value raises ValueError.
    """
    metadata = {}
    rules = {}
    allowed = _allowed_offsets(cfg)
    for date, decision in zip(cfg["dates"], (pre, post), strict=True):
        offset = int(decision["boa_offset"])
        rule = _text(decision["cloud_mask"])
        if offset not in allowed:
            raise ValueError(f"The {date}-fire BOA offset {offset} DN is not in {sorted(allowed)}.")
        if rule not in cfg["cloud_masks"]:
            raise ValueError(f"The {date}-fire cloud mask {rule!r} is not in {cfg['cloud_masks']}.")
        metadata[_OFFSET_KEY + date] = offset
        rules[_CLOUD_KEY + date] = rule
    metadata.update(rules)
    return metadata


def model_input_uri(uri):
    """The file of the model input raster that SAVE_MODEL_INPUT keeps: <stem of `uri`>_input.tif
    next to the classification `uri`. Checked as an output (check_output_uri: no file there)."""
    path = _text(uri) or ""
    if not path.strip():
        raise ValueError("No classification file given.")
    return check_output_uri(os.path.splitext(path)[0] + _MODEL_INPUT_SUFFIX, "tif")


# Clean-up ------------------------------------------------------------------------------------


def _majority(mask, size, minimum):
    """True where at least `minimum` pixels of the size x size window are True.

    Pixels outside the raster count as False. The window is that of scipy.ndimage.convolve
    (origin 0): rows i - (size - 1) // 2 to i + size // 2, and the same for columns.
    """
    before = (size - 1) // 2
    rows, columns = mask.shape
    integral = np.zeros((rows + size, columns + size), dtype=np.int64)
    integral[before + 1 : before + 1 + rows, before + 1 : before + 1 + columns] = mask
    integral = integral.cumsum(axis=0).cumsum(axis=1)
    count = (
        integral[size : size + rows, size : size + columns]
        - integral[:rows, size : size + columns]
        - integral[size : size + rows, :columns]
        + integral[:rows, :columns]
    )
    return count >= minimum


def _components(mask, connectivity):
    """Connected components of True pixels, on runs of each row.

    Returns (run_id per pixel, -1 where False; root per run; run length; runs that touch the
    raster edge). Two runs in adjacent rows join when they share a column (4-connectivity) or
    when they share a column or touch at a corner (8-connectivity). The union is a vectorized
    hook-and-compress: each root hooks to the smallest neighbouring root, then the parent
    array is compressed, until no edge joins two roots.
    """
    rows, columns = mask.shape
    start = mask.copy()
    start[:, 1:] &= ~mask[:, :-1]
    flat_ids = np.cumsum(start.ravel(), dtype=np.int64) - 1
    run_id = np.where(mask, flat_ids.reshape(rows, columns), -1)
    runs = int(start.sum())
    lengths = np.bincount(run_id[mask], minlength=runs)
    start_rows, start_cols = np.nonzero(start)
    stop_cols = start_cols + lengths - 1
    edge = (start_rows == 0) | (start_rows == rows - 1) | (start_cols == 0)
    edge |= stop_cols == columns - 1
    pairs = [_joins(mask[:-1], mask[1:], run_id[:-1], run_id[1:])]
    if connectivity == 8:
        pairs.append(_joins(mask[:-1, :-1], mask[1:, 1:], run_id[:-1, :-1], run_id[1:, 1:]))
        pairs.append(_joins(mask[:-1, 1:], mask[1:, :-1], run_id[:-1, 1:], run_id[1:, :-1]))
    u = np.concatenate([p[0] for p in pairs])
    v = np.concatenate([p[1] for p in pairs])
    parent = np.arange(runs, dtype=np.int64)
    while u.size:
        pu, pv = parent[u], parent[v]
        open_ = pu != pv
        if not open_.any():
            break
        u, v, pu, pv = u[open_], v[open_], pu[open_], pv[open_]
        np.minimum.at(parent, np.maximum(pu, pv), np.minimum(pu, pv))
        while True:
            jumped = parent[parent]
            if np.array_equal(jumped, parent):
                break
            parent = jumped
    return run_id, parent, lengths, edge


def _joins(upper, lower, upper_id, lower_id):
    """Run pairs joined by True pixel pairs (upper row, lower row); one pair per segment."""
    both = upper & lower
    first = both.copy()
    first[:, 1:] &= ~both[:, :-1]
    return upper_id[first], lower_id[first]


def _remove_small(mask, min_px, connectivity):
    """evaluate.remove_small_components: drop True components with fewer than min_px pixels."""
    if not mask.any():
        return mask.copy()
    run_id, parent, lengths, _ = _components(mask, connectivity)
    sizes = np.bincount(parent, weights=lengths, minlength=parent.size)
    keep = sizes[parent] >= min_px
    return mask & keep[np.maximum(run_id, 0)]


def _fill_holes(mask, min_px, connectivity):
    """evaluate.fill_small_holes: fill False components under min_px that miss the edge."""
    holes = ~mask
    if not holes.any():
        return mask.copy()
    run_id, parent, lengths, edge = _components(holes, connectivity)
    sizes = np.bincount(parent, weights=lengths, minlength=parent.size)
    touches = np.zeros(parent.size, dtype=bool)
    touches[parent[edge]] = True
    fill = (sizes[parent] < min_px) & ~touches[parent]
    return mask | (holes & fill[np.maximum(run_id, 0)])


def postprocess(p_burned, cfg):
    """Burned/unburned raster, uint8 (rows, columns): 1 burned, 0 unburned.

    burned = p >= cfg["threshold"] (NaN and nodata values below the threshold are unburned),
    then burnmap.train.evaluate.postprocess with cfg["evaluator"]: majority filter (window
    majority_window_px, at least majority_min True; outside the raster counts as False),
    burned components under min_component_px removed, holes (unburned components that do not
    touch the raster edge) under min_component_px filled, with 4- or 8-connectivity.
    """
    p = np.asarray(p_burned)
    if p.ndim == 3 and p.shape[0] == 1:
        p = p[0]
    if p.ndim != 2:
        raise ValueError(f"p_burned has shape {p.shape}; need (rows, columns).")
    ev = cfg["evaluator"]
    connectivity = int(ev["connectivity"])
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    min_px = int(ev["min_component_px"])
    with np.errstate(invalid="ignore"):
        burned = p >= cfg["threshold"]
    mask = _majority(burned, int(ev["majority_window_px"]), int(ev["majority_min"]))
    mask = _fill_holes(_remove_small(mask, min_px, connectivity), min_px, connectivity)
    return mask.astype(np.uint8)


# Outputs -------------------------------------------------------------------------------------


def _plane(array, what):
    data = np.asarray(array)
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    if data.ndim != 2:
        raise ValueError(f"{what} has shape {data.shape}; need (rows, columns).")
    return data


def _activations(unburned, burned):
    u = _plane(unburned, "The unburned class activation")
    b = _plane(burned, "The burned class activation")
    if u.shape != b.shape:
        raise ValueError(f"The class activations have the shapes {u.shape} and {b.shape}.")
    return u, b


def observed(unburned, burned):
    """bool (rows, columns): False where the model had no observation of the ground.

    `unburned`, `burned`: the class activation bands of class_names[0] and class_names[1]
    (probabilities). The burnmap postprocessor writes (1, 0) at every pixel that is nodata on a
    date or cloud, so the result is False exactly where unburned == 1.0 and burned == 0.0.

    Very low logits: a valid pixel with a burn logit at or below -37.980682373046875 (float32;
    about -37.98) also gets exactly (1, 0), because the float64 np.tanh of the postprocessor then
    returns exactly -1. Such a pixel counts as not observed. ENVI 6.3 gives the same limit. The
    limit is a property of numpy's tanh: -37.98 is the value of its AVX2/FMA path (X86_V3); its
    baseline path gives -38.123096 (measured with NPY_DISABLE_CPU_FEATURES="X86_V3 X86_V4"). A
    correctly rounded tanh gives -55 ln 2 = -38.12; -1 is within 1 ulp of the exact value only
    below -54 ln 2 = -37.43. A logit study (ONNX Runtime CPU, ENVI's tile rule, 16 scenes, among
    them First Point and Pine Gulch) found 0 of 7,554,127 observed px at or below the limit; the
    lowest logit was -15.84. If it occurs, only the labels change: class_nodata and
    probability_nodata in place of 0 and a burned value below 1e-16. The burned mask, the
    perimeter and the areas do not change. Both values must be tested: the float32 unburned value
    alone is 1.0 already at a logit of -17.33 or lower.
    """
    u, b = _activations(unburned, burned)
    return ~((u == 1.0) & (b == 0.0))


def _one_pass_seen(u, b):
    """`observed` of the class bands of one model pass, after `check_class_bands`."""
    check_class_bands(u, b, "The model pass")
    return observed(u, b)


def _seen(seen, shape):
    """A bool (rows, columns) observation mask of `shape` (an IDL array arrives as numpy)."""
    mask = _plane(seen, "The observation mask").astype(bool)
    if mask.shape != shape:
        raise ValueError(f"The observation mask has shape {mask.shape}; need {shape}.")
    return mask


def classification(unburned, burned, cfg, seen=None):
    """The classification, uint8 (rows, columns): 1 burned, 0 unburned, or class_nodata.

    The rule of the gate evaluator: burned where p >= threshold and observed, then the clean-up
    of `postprocess` (majority filter, small components and small holes). A pixel without an
    observation that is 0 after the clean-up gets cfg["output"]["class_nodata"]. A small cloud
    hole that the clean-up fills stays burned. `seen`: the observation mask; None: `observed` of
    the two bands (one model pass; a pixel without a class value stops the run,
    `check_class_bands`). The tile blend gives its own mask (`blend_passes`).
    """
    u, b = _activations(unburned, burned)
    seen = _one_pass_seen(u, b) if seen is None else _seen(seen, u.shape)
    cleaned = postprocess(np.where(seen, b, np.zeros((), dtype=b.dtype)), cfg)
    out = cleaned.copy()
    out[~seen & (cleaned == 0)] = int(cfg["output"]["class_nodata"])
    return out


def probability(unburned, burned, cfg, seen=None):
    """The burn probability, float32 (rows, columns): `burned`, and
    cfg["output"]["probability_nodata"] where the model had no observation. `seen` as in
    `classification`."""
    u, b = _activations(unburned, burned)
    seen = _one_pass_seen(u, b) if seen is None else _seen(seen, u.shape)
    nodata = np.float32(cfg["output"]["probability_nodata"])
    return np.where(seen, b.astype(np.float32), nodata).astype(np.float32)


# Tile blend (c2e) ----------------------------------------------------------------------------


def blend_weights(height, width, cfg):
    """The weight of the first pass (offset 0) of the tile blend, float64 (rows, columns).

    With the stride S (`_tile_settings`), per row i and column j: a(k) = sin(pi * ((k % S) + 0.5)
    / S) ** 2, and w = a(i) a(j) / (a(i) a(j) + (1 - a(i)) (1 - a(j))). a is small next to the
    seams of the first grid (k % S near 0 or S - 1) and near 1 in the middle of its tiles, where
    the second grid (offset S / 2) has its seams. For an even S, 0 < a < 1, so 0 < w < 1. Pixel
    (i, j) is pixel (i, j) of the grid: the first grid starts at the grid origin.
    """
    _, _, stride = _tile_settings(cfg)
    a_rows = _hann(_whole_pixels(height, "The grid height", 1), stride)
    a_cols = _hann(_whole_pixels(width, "The grid width", 1), stride)
    first = np.outer(a_rows, a_cols)
    second = np.outer(1.0 - a_rows, 1.0 - a_cols)
    return first / (first + second)


def _hann(n, stride):
    """a(k) of `blend_weights` for k = 0 to n - 1, float64."""
    u = np.arange(n) % stride
    return np.sin(np.pi * (u + 0.5) / stride) ** 2


def class_logit(unburned, burned):
    """The burn logit of the postprocessor's class bands, float64: log(burned) - log(unburned)
    (the inverse of sigmoid), clipped to [-_LOGIT_SATURATION, +_LOGIT_SATURATION] (about
    +-37.43; a band of exactly 0 gives the limit, not an infinity). ENVI gives only the class
    bands, so the tool rebuilds the logit of each pass from them. The float32 bands keep the
    rebuilt logit within about 1e-7 of the model's logit for |logit| up to about 25; above, the
    float64 0.5 (1 -+ tanh(L / 2)) of the postprocessor loses digits (error about 0.04 at 36 and
    0.4 at 37), and the clip bounds the pass's pull on the blend."""
    u, b = _activations(unburned, burned)
    with np.errstate(divide="ignore"):
        logit = np.log(b.astype(np.float64)) - np.log(u.astype(np.float64))
    return np.clip(logit, -_LOGIT_SATURATION, _LOGIT_SATURATION)


def check_class_bands(unburned, burned, what):
    """Raise ValueError when a pixel of the class bands has no class value: both bands 0 (ENVI
    writes (0, 0) where a band of the model input equals its data ignore value, or where it did
    not classify) or a NaN. The message gives the number of such pixels. `what` names the pass."""
    u, b = _activations(unburned, burned)
    bad = np.isnan(u) | np.isnan(b) | ((u == 0) & (b == 0))
    count = int(bad.sum())
    if count:
        raise ValueError(
            f"{what}: {count} px of the class activation have no class value (both class bands "
            "0, or NaN). ENVI did not classify them; the model input must have no data ignore "
            "value."
        )


def blend_passes(unburned_now, burned_now, unburned_shift, burned_shift, cfg):
    """The tile blend c2e of two model passes: {"unburned", "burned"} float32 (rows, columns),
    the class bands of the blended logit, and "observed" bool (rows, columns).

    `*_now`: the class bands of the first pass (the stack with the tile pad); `*_shift`: those
    of the second pass (the stack with a pad of `tile_shifts` px at the top and the left, then the
    tile pad), cropped to the grid. A pixel without a class value (both bands 0, or NaN) in either
    pass stops the run (`check_class_bands`). Per pass the logit is rebuilt from the bands and
    clipped to +-_LOGIT_SATURATION (`class_logit`). The blended logit is L = w * L_now + (1 - w)
    * L_shift in float64 (`blend_weights`), then float32; the class bands are the postprocessor
    formula of L: half = tanh(0.5 * float64(L)), unburned = float32(0.5 * (1 - half)), burned =
    float32(0.5 * (1 + half)). A pixel has no observation only when both passes give exactly
    (1, 0) (nodata, cloud, or a very low logit in both passes); it gets (1, 0). A pixel with
    exactly (1, 0) in one pass only (a logit at or below -37.98 there) is observed; that pass
    counts as -_LOGIT_SATURATION, so at its own seam (w near 0) the other pass decides.
    """
    u0, b0 = _activations(unburned_now, burned_now)
    u1, b1 = _activations(unburned_shift, burned_shift)
    if u0.shape != u1.shape:
        raise ValueError(f"The two passes have the shapes {u0.shape} and {u1.shape}.")
    check_class_bands(u0, b0, "Model pass 1 (offset 0)")
    check_class_bands(u1, b1, "Model pass 2 (shifted grid)")
    seen = observed(u0, b0) | observed(u1, b1)
    weight = blend_weights(u0.shape[0], u0.shape[1], cfg)
    now, shift = class_logit(u0, b0), class_logit(u1, b1)
    logit = (weight * now + (1.0 - weight) * shift).astype(np.float32)
    half = np.tanh(0.5 * logit.astype(np.float64))
    unburned = (0.5 * (1.0 - half)).astype(np.float32)
    burned = (0.5 * (1.0 + half)).astype(np.float32)
    unburned[~seen] = 1.0
    burned[~seen] = 0.0
    return {"unburned": unburned, "burned": burned, "observed": seen}


def blend_outputs(unburned_now, burned_now, unburned_shift, burned_shift, cfg):
    """The outputs of the tile blend for the IDL routine: {"classification": uint8,
    "probability": float32} (rows, columns), `classification` and `probability` of
    `blend_passes` with its observation mask."""
    blend = blend_passes(unburned_now, burned_now, unburned_shift, burned_shift, cfg)
    parts = (blend["unburned"], blend["burned"], cfg, blend["observed"])
    return {"classification": classification(*parts), "probability": probability(*parts)}


# Perimeter -----------------------------------------------------------------------------------

# Directions of a pixel edge on the map (x east, y north), in counterclockwise order: a left
# turn adds 1, a right turn subtracts 1 (modulo 4).
_EAST, _NORTH, _WEST, _SOUTH = 0, 1, 2, 3
_TURNS = 4
_STEP_I = np.array([1, 0, -1, 0], dtype=np.int64)  # vertex column change (columns run east)
_STEP_J = np.array([0, -1, 0, 1], dtype=np.int64)  # vertex row change (rows run south)
_BURNED_CLASS = 1  # the class value of class_names[1] (postprocess: 1 is burned)
# Gauss-Legendre nodes of the geodesic integrals. An edge spans much less than 0.1 radian of the
# auxiliary sphere, where 8 nodes integrate the smooth integrands to the float64 rounding.
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(8)
_MAX_ITERATIONS = 50  # Newton and fixed-point iterations (they converge in 2 to 6)
_EPS = float(np.finfo(np.float64).eps)
_SERIES_BELOW = 1e-3  # asinh(sqrt(x)) / sqrt(x) from its series below this x (error < 1e-19)


def _lookup(keys, query):
    """The position of each query value in the sorted array `keys`, or -1."""
    if keys.size == 0:
        return np.full(query.shape, -1, dtype=np.int64)
    index = np.minimum(np.searchsorted(keys, query), keys.size - 1)
    return np.where(keys[index] == query, index, -1)


def _trace(mask, connectivity):
    """The rings of the connected regions of True pixels of `mask` (rows, columns).

    Each edge between a True pixel and a False pixel (or the raster border) is directed with
    the True pixel on its left on the map (north up), so exterior rings run counterclockwise and
    holes clockwise. At a corner where two True pixels touch diagonally, the ring turns left
    when the two pixels are in different regions and right when they are in one region; then
    each ring bounds one background area and no ring crosses itself, as in GDAL's polygonizer.
    Only the corners where the ring turns are kept.

    Returns (i, j, starts, region, pixels): the vertex column and row (int64; vertex (0, 0) is
    the north-west corner of the raster) of the rings, ring after ring; the first vertex of
    each ring; the region (0, 1, ...) of each ring; the pixel count of each region. The order is
    that of rasterio.features.shapes (GDAL 3.12): the regions in the order of _gdal_order; in a
    region the exterior ring, then the holes in the scan order (row, then column) of their
    first vertex; each ring starts at its first vertex in scan order. The topology-preserving
    simplification depends on this order.
    """
    rows, columns = mask.shape
    if not mask.any():
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty, empty, empty
    run_id, parent, lengths, _ = _components(mask, connectivity)
    sizes = np.bincount(parent, weights=lengths, minlength=parent.size)
    label = np.full((rows + 2, columns + 2), -1, dtype=np.int64)
    label[1:-1, 1:-1] = np.where(mask, parent[np.maximum(run_id, 0)], -1)
    inside = label >= 0
    # Horizontal edges on vertex row j (0 to rows), pixel column c: pixel row j - 1 is north.
    north, south = inside[:-1, 1:-1], inside[1:, 1:-1]
    hj, hc = np.nonzero(north != south)
    h_east = north[hj, hc]  # True pixel to the north: the edge runs east
    # Vertical edges on vertex column i (0 to columns), pixel row r: pixel column i - 1 is west.
    west, east = inside[1:-1, :-1], inside[1:-1, 1:]
    vr, vi = np.nonzero(west != east)
    v_north = west[vr, vi]  # True pixel to the west: the edge runs north
    n_h = hj.size
    direction = np.concatenate(
        [np.where(h_east, _EAST, _WEST), np.where(v_north, _NORTH, _SOUTH)]
    ).astype(np.int64)
    start_i = np.concatenate([np.where(h_east, hc, hc + 1), vi])
    start_j = np.concatenate([hj, np.where(v_north, vr + 1, vr)])
    region = np.concatenate(
        [
            np.where(h_east, label[hj, hc + 1], label[hj + 1, hc + 1]),
            np.where(v_north, label[vr + 1, vi], label[vr + 1, vi + 1]),
        ]
    )
    nxt = _successors(
        (direction, start_i, start_j),
        (hj * (columns + 2) + hc + 1, (vr + 1) * (columns + 1) + vi, n_h, columns),
        label,
    )
    if np.any(region[nxt] != region) or np.any(np.bincount(nxt, minlength=nxt.size) != 1):
        raise RuntimeError("Perimeter tracing failed: the pixel edges do not form closed rings.")
    order, ring = _ring_order(nxt)
    previous = np.empty(nxt.size, dtype=np.int64)
    previous[nxt] = np.arange(nxt.size)
    turn = direction != direction[previous]  # collinear vertices are left out
    order = order[turn[order]]
    i, j, ring = start_i[order], start_j[order], ring[order]
    starts = np.flatnonzero(np.r_[True, ring[1:] != ring[:-1]])
    following = _following(starts, i.size)
    area2 = -np.add.reduceat(i * j[following] - i[following] * j, starts)  # map y = -j
    roots, ring_region = np.unique(region[ring[starts]], return_inverse=True)
    pixels = sizes[roots].astype(np.int64)
    exterior = area2 > 0
    exteriors = np.bincount(ring_region, weights=exterior, minlength=roots.size)
    signed = np.bincount(ring_region, weights=area2, minlength=roots.size)
    if np.any(exteriors != 1) or np.any(signed != 2 * pixels):
        raise RuntimeError("Perimeter tracing failed: the ring areas differ from the pixels.")
    last_row, gdal_id = _gdal_order(mask, connectivity, run_id, parent)
    rank = np.empty(roots.size, dtype=np.int64)
    rank[np.lexsort((gdal_id[roots], last_row[roots]))] = np.arange(roots.size)
    # The first vertex of each ring in scan order. A vertex is on a ring only once there (see
    # GDAL: the first vertex of a hole has a True pixel to its north and to its west).
    scan = j * (columns + 1) + i
    ring_sizes = np.diff(np.r_[starts, i.size])
    first = np.minimum.reduceat(scan, starts)
    at = np.flatnonzero(scan == np.repeat(first, ring_sizes))
    _, first_at = np.unique(np.repeat(np.arange(starts.size), ring_sizes)[at], return_index=True)
    shift = at[first_at] - starts
    ring_order = np.lexsort((first, ~exterior, rank[ring_region]))
    new_sizes = ring_sizes[ring_order]
    new_starts = np.r_[0, np.cumsum(new_sizes)[:-1]].astype(np.int64)
    step = np.arange(i.size) - np.repeat(new_starts, new_sizes)
    step = (step + np.repeat(shift[ring_order], new_sizes)) % np.repeat(new_sizes, new_sizes)
    gather = np.repeat(starts[ring_order], new_sizes) + step
    region_pixels = np.empty(roots.size, dtype=np.int64)
    region_pixels[rank] = pixels
    return i[gather], j[gather], new_starts, rank[ring_region[ring_order]], region_pixels


def _gdal_order(mask, connectivity, run_id, parent):
    """The order of GDAL's polygons. Per run of _components: (last row of its region, id).

    GDAL 3.12 GDALPolygonize writes a polygon when the scan passes its last row; polygons that
    end on one row come in the order of their GDALRasterPolygonEnumerator id (a std::map). The
    enumerator gives a new id, in scan order, to a run whose first pixel has no pixel above it
    (8-connectivity: also none above-left, then above-right); other runs take the id of that run
    above. Every other run above that touches the run is merged into the set of the run:
    MergePolygon(above, this), and the merged set keeps the root of the set of the run. `id`:
    the run that made the root id of the region of each run (the ids grow in scan order).
    `run_id`, `parent`: the results of _components on `mask`.
    """
    columns = mask.shape[1]
    start = mask.copy()
    start[:, 1:] &= ~mask[:, :-1]
    run_row, run_col = np.nonzero(start)
    runs = run_row.size
    up = np.maximum(run_row - 1, 0)
    above = np.where(run_row > 0, run_id[up, run_col], -1)
    if connectivity == 8:
        ok = (run_row > 0) & (run_col > 0)
        left = np.where(ok, run_id[up, np.maximum(run_col - 1, 0)], -1)
        above = np.where(above >= 0, above, left)
        ok = (run_row > 0) & (run_col + 1 < columns)
        right = np.where(ok, run_id[up, np.minimum(run_col + 1, columns - 1)], -1)
        above = np.where(above >= 0, above, right)
    made = _jump(np.where(above >= 0, above, np.arange(runs)))  # the run that made the id
    pairs = [_touches(mask[:-1], mask[1:], run_id[:-1], run_id[1:])]
    if connectivity == 8:
        pairs.append(_touches(mask[:-1, :-1], mask[1:, 1:], run_id[:-1, :-1], run_id[1:, 1:]))
        pairs.append(_touches(mask[:-1, 1:], mask[1:, :-1], run_id[:-1, 1:], run_id[1:, :-1]))
    upper = np.concatenate([p[0] for p in pairs])
    lower = np.concatenate([p[1] for p in pairs])
    merge = upper != above[lower]
    code = np.unique(lower[merge] * runs + upper[merge])  # one per pair, in scan order of lower
    root = list(range(runs))
    for a, b in zip(made[code % runs].tolist(), made[code // runs].tolist(), strict=True):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        while root[b] != b:
            root[b] = root[root[b]]
            b = root[b]
        if a != b:
            root[a] = b
    gdal_id = _jump(np.asarray(root, dtype=np.int64))[made]
    last_row = np.zeros(runs, dtype=np.int64)
    np.maximum.at(last_row, parent, run_row)
    return last_row, gdal_id


def _jump(pointer):
    """Follow `pointer` until each value points to itself (pointer jumping)."""
    while True:
        jumped = pointer[pointer]
        if np.array_equal(jumped, pointer):
            return pointer
        pointer = jumped


def _touches(upper, lower, upper_id, lower_id):
    """Run pairs (upper row, lower row) of each True pixel pair."""
    both = upper & lower
    return upper_id[both], lower_id[both]


def _successors(edges, keys, label):
    """The next edge of each directed edge on its ring (see _trace)."""
    direction, start_i, start_j = edges
    h_key, v_key, n_h, columns = keys
    end_i = start_i + _STEP_I[direction]
    end_j = start_j + _STEP_J[direction]
    vertical = _lookup(v_key, end_j * (columns + 1) + end_i)  # the edge north of the end
    below = _lookup(v_key, (end_j + 1) * (columns + 1) + end_i)  # the edge south of the end
    out = np.stack(
        [
            _lookup(h_key, end_j * (columns + 2) + end_i + 1),  # east of the end
            np.where(vertical >= 0, vertical + n_h, -1),
            _lookup(h_key, end_j * (columns + 2) + end_i),  # west of the end
            np.where(below >= 0, below + n_h, -1),
        ]
    )
    # An edge leaves the end vertex in a direction only when it runs in that direction.
    runs = direction[np.maximum(out, 0)] == np.arange(_TURNS)[:, np.newaxis]
    out = np.where((out >= 0) & runs, out, -1)
    every = np.arange(direction.size)
    left = out[(direction + 1) % _TURNS, every]
    ahead = out[direction, every]
    right = out[(direction + _TURNS - 1) % _TURNS, every]
    nw, ne = label[end_j, end_i], label[end_j, end_i + 1]
    sw, se = label[end_j + 1, end_i], label[end_j + 1, end_i + 1]
    one_region = np.where(nw >= 0, nw == se, ne == sw)  # the two diagonal True pixels
    two_ways = (left >= 0) & (right >= 0)
    one_way = np.where(left >= 0, left, np.where(ahead >= 0, ahead, right))
    nxt = np.where(two_ways, np.where(one_region, right, left), one_way)
    if np.any(nxt < 0):
        raise RuntimeError("Perimeter tracing failed: a pixel edge has no next edge.")
    return nxt


def _ring_order(nxt):
    """The edges ring after ring, each ring in its order from its lowest edge index.

    Pointer jumping (no loop over the edges): the ring of an edge is the lowest edge index on
    its cycle; the position on the ring comes from the distance to the last edge of the ring
    (list ranking). Returns (order, ring of each edge).
    """
    ring = np.arange(nxt.size)
    jump = nxt.copy()
    while True:
        lower = np.minimum(ring, ring[jump])
        if np.array_equal(lower, ring):
            break
        ring = lower
        jump = jump[jump]
    link = np.where(nxt == ring, -1, nxt)  # the last edge of a ring links to no edge
    to_end = (link >= 0).astype(np.int64)
    while np.any(link >= 0):
        linked = link >= 0
        target = np.maximum(link, 0)
        to_end = to_end + np.where(linked, to_end[target], 0)
        link = np.where(linked, link[target], -1)
    return np.lexsort((-to_end, ring)), ring


def _following(starts, size):
    """The index of the next vertex on the same ring (the last vertex goes to the first)."""
    following = np.arange(1, size + 1)
    following[np.r_[starts[1:], size] - 1] = starts
    return following


# Simplification ------------------------------------------------------------------------------
#
# A port of GEOS 3.14 TopologyPreservingSimplifier for the closed rings of _trace. Points are
# pixel corners: (u, v) = (column, -row) as int64 for the exact tests of position (v runs
# north, as y), (x, y) in metres for the distances. The rings are simplified one after the
# other, in the order of _trace (GEOS: per polygon the exterior ring, then the holes). For each
# ring, GEOS runs Douglas-Peucker from the segment of point 0 to point n (equal points): a
# section i..j becomes the one segment i-j when all points between are within the tolerance,
# the topology tests pass and the ring keeps 4 points; else it splits at its point furthest
# from the segment. A section of one segment stays (a copy). At the end, GEOS tries to remove
# the first point of the ring (simplifyRingEndpoint).
#
# Topology tests of a new segment a-b, on the segments of that time: (1) no output segment
# (a new segment of a ring that is done or of this ring) and (2) no input segment (not yet
# replaced; the section's own segments are left out) has an invalid intersection with a-b;
# (3) no component point of another ring (point 1 of a ring that is not done yet, else the first
# point of its result) in the box of the section changes side (ray crossing parity).
#
# The plan: first, numpy finds the leaves of all rings as if every test passes, and runs all
# tests on the state of that plan, with a time for each event. Where every test passes, the plan
# is GEOS's result. Where a test fails, the ring is done again event by event on the true state
# (GEOS's recursion). Each change against the plan is in a box; an event whose box meets a
# changed box is tested again on the true state. The other events keep the plan, because their
# tests see the same segments and points as in the plan.

_RING_MIN_POINTS = 4  # GEOS: a simplified ring keeps 4 points or more (closed)
_COPY, _CHORD = 0, 1  # the kinds of a leaf: one input segment, or a new segment
# Speed settings, with no effect on the result: the cell of the spatial index (pixels), the
# cell of the index of changed boxes (pixels), and the candidate pairs per block of the join.
_CELL_PX = 4
_CHANGED_CELL_PX = 16
_PAIR_BLOCK = 1 << 21
_NEVER = np.int64(1) << np.int64(60)  # a time after every event
_PLAN, _ALIVE, _DEAD = 0, 1, 2  # the state of a segment: as planned, or set by a change


def _distance(px, py, ax, ay, bx, by):
    """GEOS Distance::pointToSegment (metres): the same operations in the same order."""
    dx = bx - ax
    dy = by - ay
    len2 = dx * dx + dy * dy
    point = len2 == 0.0
    safe = np.where(point, 1.0, len2)
    r = ((px - ax) * dx + (py - ay) * dy) / safe
    s = ((ay - py) * dx - (ax - px) * dy) / safe
    to_a = np.sqrt((px - ax) * (px - ax) + (py - ay) * (py - ay))
    to_b = np.sqrt((px - bx) * (px - bx) + (py - by) * (py - by))
    out = np.where(r >= 1.0, to_b, np.abs(s) * np.sqrt(len2))
    return np.where(point | (r <= 0.0), to_a, out)


def _side(au, av, bu, bv, pu, pv):
    """The side of p against a -> b: 1 left, -1 right, 0 on the line (exact on the corners)."""
    return np.sign((bu - au) * (pv - av) - (bv - av) * (pu - au))


def _within(pu, pv, au, av, bu, bv):
    """True where p is in the box of a and b (closed)."""
    return (
        (np.minimum(au, bu) <= pu)
        & (pu <= np.maximum(au, bu))
        & (np.minimum(av, bv) <= pv)
        & (pv <= np.maximum(av, bv))
    )


def _same(pu, pv, qu, qv):
    return (pu == qu) & (pv == qv)


def _invalid(a, b, c, d):
    """GEOS hasInvalidIntersection of the segments a-b and c-d ((u, v) pairs of arrays).

    True when the segments are equal, cross, overlap along a length, or when an end point of
    one is inside the other (LineIntersector::isInteriorIntersection). False when they only
    share an end point or do not meet.
    """
    au, av = a
    bu, bv = b
    cu, cv = c
    du, dv = d
    equal = (_same(au, av, cu, cv) & _same(bu, bv, du, dv)) | (
        _same(au, av, du, dv) & _same(bu, bv, cu, cv)
    )
    o1 = _side(au, av, bu, bv, cu, cv)
    o2 = _side(au, av, bu, bv, du, dv)
    o3 = _side(cu, cv, du, dv, au, av)
    o4 = _side(cu, cv, du, dv, bu, bv)
    collinear = (o1 == 0) & (o2 == 0)
    proper = (o1 * o2 < 0) & (o3 * o4 < 0)
    along_u = np.abs(bu - au) >= np.abs(bv - av)  # the overlap on the main axis of a-b
    pa, pb = np.where(along_u, au, av), np.where(along_u, bu, bv)
    pc, pd = np.where(along_u, cu, cv), np.where(along_u, du, dv)
    low = np.maximum(np.minimum(pa, pb), np.minimum(pc, pd))
    high = np.minimum(np.maximum(pa, pb), np.maximum(pc, pd))
    a_end = _same(au, av, cu, cv) | _same(au, av, du, dv)
    b_end = _same(bu, bv, cu, cv) | _same(bu, bv, du, dv)
    c_end = _same(cu, cv, au, av) | _same(cu, cv, bu, bv)
    d_end = _same(du, dv, au, av) | _same(du, dv, bu, bv)
    touch = (
        ((o1 == 0) & _within(cu, cv, au, av, bu, bv) & ~c_end)
        | ((o2 == 0) & _within(du, dv, au, av, bu, bv) & ~d_end)
        | ((o3 == 0) & _within(au, av, cu, cv, du, dv) & ~a_end)
        | ((o4 == 0) & _within(bu, bv, cu, cv, du, dv) & ~b_end)
    )
    return equal | proper | (collinear & (high > low)) | (~collinear & touch)


def _crossings(pu, pv, u1, v1, u2, v2):
    """GEOS RayCrossingCounter::countSegment: True where the segment 1 -> 2 adds a crossing of
    the ray from p to the east (a point on the segment adds none)."""
    left = (u1 < pu) & (u2 < pu)
    at_end = _same(u2, v2, pu, pv)
    flat = (v1 == pv) & (v2 == pv)
    spans = ((v1 > pv) & (v2 <= pv)) | ((v2 > pv) & (v1 <= pv))
    side = _side(u1, v1, u2, v2, pu, pv)
    side = np.where(v2 < v1, -side, side)
    return ~left & ~at_end & ~flat & spans & (side > 0)


def _segment_box(u, v, a, b):
    """The boxes (u0, v0, u1, v1) of the segments a[k] - b[k] (point indices)."""
    return (
        np.minimum(u[a], u[b]),
        np.minimum(v[a], v[b]),
        np.maximum(u[a], u[b]),
        np.maximum(v[a], v[b]),
    )


def _ranges(lo, hi):
    """The integers lo[k] .. hi[k] - 1 of every k, one after the other, and their k."""
    count = hi - lo
    owner = np.repeat(np.arange(lo.size), count)
    head = np.repeat(np.cumsum(count) - count, count)
    return lo[owner] + np.arange(owner.size) - head, owner


def _envelopes(u, v, lo, hi):
    """The boxes (u0, v0, u1, v1) of the points lo[k] .. hi[k] (both included) of every k."""
    if lo.size == 0:
        return tuple(np.zeros(0, dtype=np.int64) for _ in range(4))
    p, _ = _ranges(lo, hi + 1)
    head = np.r_[0, np.cumsum(hi - lo + 1)[:-1]]
    return (
        np.minimum.reduceat(u[p], head),
        np.minimum.reduceat(v[p], head),
        np.maximum.reduceat(u[p], head),
        np.maximum.reduceat(v[p], head),
    )


def _cell_keys(box, origin, width):
    """(box, key) of each cell of the spatial index that a box (closed) touches."""
    u0, v0, u1, v1 = box
    cu0 = (u0 - origin[0]) // _CELL_PX
    cv0 = (v0 - origin[1]) // _CELL_PX
    nu = (u1 - origin[0]) // _CELL_PX - cu0 + 1
    nv = (v1 - origin[1]) // _CELL_PX - cv0 + 1
    count = nu * nv
    item = np.repeat(np.arange(u0.size), count)
    k = np.arange(item.size) - np.repeat(np.cumsum(count) - count, count)
    return item, (cu0[item] + k // nv[item]) * width + cv0[item] + k % nv[item]


class _CellIndex:
    """Boxes (pixel corners, closed) in the cells of a grid: which boxes meet a given box."""

    def __init__(self, box, origin, width):
        self.box, self.origin, self.width = box, origin, width
        item, key = _cell_keys(box, origin, width)
        order = np.argsort(key, kind="stable")
        self.key, self.item = key[order], item[order]

    def pairs(self, query):
        """(query, box) index pairs of the query boxes and the boxes that meet; each pair once
        (in the cell of the lower-left corner of the common box)."""
        q_item, q_key = _cell_keys(query, self.origin, self.width)
        lo = np.searchsorted(self.key, q_key, "left")
        count = np.searchsorted(self.key, q_key, "right") - lo
        ends = np.cumsum(count)
        found_q, found_b = [], []
        first = 0
        while first < count.size:
            last = int(np.searchsorted(ends, ends[first] - count[first] + _PAIR_BLOCK, "right"))
            last = max(last, first + 1)
            n = count[first:last]
            q = np.repeat(q_item[first:last], n)
            b = self.item[
                np.repeat(lo[first:last], n) + np.arange(q.size) - np.repeat(np.cumsum(n) - n, n)
            ]
            u0 = np.maximum(query[0][q], self.box[0][b])
            v0 = np.maximum(query[1][q], self.box[1][b])
            meet = (u0 <= np.minimum(query[2][q], self.box[2][b])) & (
                v0 <= np.minimum(query[3][q], self.box[3][b])
            )
            cell = ((u0 - self.origin[0]) // _CELL_PX) * self.width
            cell += (v0 - self.origin[1]) // _CELL_PX
            meet &= cell == np.repeat(q_key[first:last], n)
            found_q.append(q[meet])
            found_b.append(b[meet])
            first = last
        if not found_q:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        return np.concatenate(found_q), np.concatenate(found_b)

    def query(self, box):
        """The boxes that meet one box (u0, v0, u1, v1)."""
        u0, v0, u1, v1 = box
        found = []
        for cu in range((u0 - self.origin[0]) // _CELL_PX, (u1 - self.origin[0]) // _CELL_PX + 1):
            base = cu * self.width
            lo = np.searchsorted(self.key, base + (v0 - self.origin[1]) // _CELL_PX, "left")
            hi = np.searchsorted(self.key, base + (v1 - self.origin[1]) // _CELL_PX, "right")
            if hi > lo:
                found.append(self.item[lo:hi])
        if not found:
            return np.zeros(0, dtype=np.int64)
        items = np.unique(np.concatenate(found))
        b = self.box
        meet = (b[0][items] <= u1) & (b[2][items] >= u0) & (b[1][items] <= v1)
        return items[meet & (b[3][items] >= v0)]


def _furthest(x, y, gi, gj):
    """GEOS findFurthestPoint of the sections gi[k]..gj[k] (gj > gi + 1): the first point at the
    largest distance (metres) from the segment gi-gj, and that distance."""
    count = gj - gi - 1
    head = np.cumsum(count) - count
    sec = np.repeat(np.arange(gi.size), count)
    p = gi[sec] + 1 + np.arange(sec.size) - head[sec]
    dist = _distance(x[p], y[p], x[gi][sec], y[gi][sec], x[gj][sec], y[gj][sec])
    dmax = np.maximum.reduceat(dist, head)
    far = np.minimum.reduceat(np.where(dist == dmax[sec], p, np.iinfo(np.int64).max), head)
    return far, dmax


def _leaves(x, y, sections, ring_start, tolerance):
    """The leaves of the GEOS recursion of `sections` (gi, gj, depth) when no topology test fails.

    `depth` is GEOS's depth inside the section (1 for a ring). The root (depth 1) and the left
    child of the root (depth 2, from point 0) always split: the result has less than 4 points
    there. The right child of the root (depth 2) is a leaf here when it is within the tolerance;
    Simplifier splits it when the left subtree gives less than 3 segments. Returns the leaves
    (gi, gj, kind, far, depth) and the right children of the roots (gi, gj, dmax).
    """
    gi, gj, depth = sections
    leaves, right = [], []
    while gi.size:
        copy = gj - gi == 1
        leaves.append((gi[copy], gj[copy], np.full(int(copy.sum()), _COPY), gj[copy], depth[copy]))
        gi, gj, depth = gi[~copy], gj[~copy], depth[~copy]
        if not gi.size:
            break
        far, dmax = _furthest(x, y, gi, gj)
        is_right = (depth == 2) & (gi != ring_start[gi])
        right.append((gi[is_right], gj[is_right], dmax[is_right]))
        forced = (depth == 1) | ((depth == 2) & ~is_right)
        leaf = ~forced & (dmax <= tolerance)
        kind = np.full(int(leaf.sum()), _CHORD)
        leaves.append((gi[leaf], gj[leaf], kind, far[leaf], depth[leaf]))
        s = ~leaf
        gi, gj = np.r_[gi[s], far[s]], np.r_[far[s], gj[s]]
        depth = np.r_[depth[s], depth[s]] + 1
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0))
    right = right or [empty]
    return (
        tuple(np.concatenate([leaf[k] for leaf in leaves]).astype(np.int64) for k in range(5)),
        tuple(np.concatenate([r[k] for r in right]) for k in range(3)),
    )


class _Simplifier:
    """GEOS 3.14 TopologyPreservingSimplifier of closed rings (see the notes above).

    `u`, `v`: int64 pixel corners (column, -row); `x`, `y`: metres. Ring r has the points
    off[r] .. off[r] + sizes[r]; its last point equals its first point. `tolerance`: metres.
    """

    def __init__(self, points, off, sizes, tolerance):
        self.u, self.v, self.x, self.y = points
        self.tol = float(tolerance)
        self.off = off
        self.end = off + sizes
        self.n_rings = off.size
        self.ring_of = np.repeat(np.arange(self.n_rings), sizes + 1)
        ring_start = off[self.ring_of]
        roots = (off.copy(), self.end.copy(), np.ones(self.n_rings, dtype=np.int64))
        leaves, right = _leaves(self.x, self.y, roots, ring_start, self.tol)
        # The right child of a root: GEOS splits it when the left subtree gave less than 3
        # segments (result size below 4 at depth 2), also when it is within the tolerance.
        rgi, rgj, rdmax = right
        r_ring = self.ring_of[rgi]
        sorted_gi = np.sort(leaves[0])
        left = np.searchsorted(sorted_gi, rgi) - np.searchsorted(sorted_gi, off[r_ring])
        forced = left + 1 < _RING_MIN_POINTS
        self.rc_start = np.full(self.n_rings, -1, dtype=np.int64)
        self.rc_start[r_ring] = rgi
        self.rc_leaf = np.zeros(self.n_rings, dtype=bool)  # within the tolerance
        self.rc_leaf[r_ring] = rdmax <= self.tol
        self.rc_forced = np.zeros(self.n_rings, dtype=bool)
        self.rc_forced[r_ring] = forced
        redo = (rdmax <= self.tol) & forced
        if redo.any():
            gi, gj = rgi[redo], rgj[redo]
            drop = np.isin(leaves[0], gi) & (leaves[2] == _CHORD) & (leaves[4] == 2)
            far, _ = _furthest(self.x, self.y, gi, gj)
            depth = np.full(2 * gi.size, 3, dtype=np.int64)
            sections = (np.r_[gi, far], np.r_[far, gj], depth)
            more, _ = _leaves(self.x, self.y, sections, ring_start, self.tol)
            leaves = tuple(np.r_[a[~drop], b] for a, b in zip(leaves, more, strict=True))
        order = np.argsort(leaves[0], kind="stable")
        self.lgi, self.lgj, self.kind, self.far, self.depth = (a[order] for a in leaves)
        self.kf = np.searchsorted(self.lgi, off)  # the first and the last leaf of each ring
        self.kl = np.searchsorted(self.lgi, self.end) - 1
        # Times: leaf k at 2k, the endpoint of ring r at 2 kl[r] + 1.
        self.ep_time = 2 * self.kl + 1
        self._plan()

    def _plan(self):
        """The state when every new segment and every endpoint removal passes, and the tests of
        every event on that state."""
        u, v, x, y = self.u, self.v, self.x, self.y
        lgi, lgj, kind, kf, kl, off = self.lgi, self.lgj, self.kind, self.kf, self.kl, self.off
        n_rings = self.n_rings
        # Endpoint (GEOS simplifyRingEndpoint): the segment last.p0 -> first.p1 removes point 0
        # when the ring has more than 4 points and point 0 is within the tolerance.
        a, b = lgi[kl], lgj[kf]
        dist = _distance(x[off], y[off], x[a], y[a], x[b], y[b])
        self.ep_plan = (kl - kf + 2 > _RING_MIN_POINTS) & (dist <= self.tol)
        self.ep_flat = _side(u[a], v[a], u[b], v[b], u[off], v[off]) == 0  # no tests (GEOS)
        quad = np.stack([lgi[kf], lgj[kf], lgi[kl], lgj[kl]])
        self.ep_env = np.stack([u[quad].min(0), v[quad].min(0), u[quad].max(0), v[quad].max(0)])
        # Segments: input, new (chords) and endpoint segments; alive while born < time < death.
        g = np.flatnonzero(np.arange(u.size) != self.end[self.ring_of])  # index g - ring
        k_of = np.searchsorted(lgi, g, "right") - 1
        replaced = np.where(kind[k_of] == _CHORD, 2 * k_of, _NEVER)
        kc = np.flatnonzero(kind == _CHORD)
        rc = self.ring_of[lgi[kc]]
        removed = self.ep_plan[rc] & ((kc == kf[rc]) | (kc == kl[rc]))
        re = np.flatnonzero(self.ep_plan)
        self.n_input = g.size
        self.chord_seg = np.full(lgi.size, -1, dtype=np.int64)
        self.chord_seg[kc] = g.size + np.arange(kc.size)
        self.ep_seg = np.full(n_rings, -1, dtype=np.int64)
        self.ep_seg[re] = g.size + kc.size + np.arange(re.size)
        self.s0 = np.r_[g, lgi[kc], a[re]]
        self.s1 = np.r_[g + 1, lgj[kc], b[re]]
        self.born = np.r_[np.full(g.size, -1), 2 * kc, self.ep_time[re]].astype(np.int64)
        death = np.where(removed, self.ep_time[rc] + 1, _NEVER)
        self.death = np.r_[replaced, death, np.full(re.size, _NEVER)].astype(np.int64)
        self.state = np.zeros(self.s0.size, dtype=np.int8)
        self.origin = (int(u.min()) - 1, int(v.min()) - 1)
        self.width = (int(v.max()) - self.origin[1]) // _CELL_PX + 2
        box = _segment_box(u, v, self.s0, self.s1)
        self.seg_index = _CellIndex(box, self.origin, self.width)
        # Component points: [point 1 of each ring, the first result point of each ring].
        self.cp = np.r_[off + 1, np.where(self.ep_plan, a, off)]
        cp = self.cp
        self.cp_index = _CellIndex((u[cp], v[cp], u[cp], v[cp]), self.origin, self.width)
        # Events with tests: every chord, and every planned endpoint that is not flat.
        rq = np.flatnonzero(self.ep_plan & ~self.ep_flat)
        q0, q1 = np.r_[lgi[kc], a[rq]], np.r_[lgj[kc], b[rq]]
        time = np.r_[2 * kc, self.ep_time[rq]]
        ring = np.r_[self.ring_of[lgi[kc]], rq]
        env_c = _envelopes(u, v, lgi[kc], lgj[kc])
        self.leaf_env = np.zeros((4, lgi.size), dtype=np.int64)
        self.leaf_env[:, kc] = np.stack(env_c)
        env = tuple(np.r_[c, e[rq]] for c, e in zip(env_c, self.ep_env, strict=True))
        # The segments that each event replaces: chord gi .. gj - 1; endpoint: first, last.
        sg, _ = _ranges(lgi[kc], lgj[kc])
        count = np.r_[lgj[kc] - lgi[kc], np.full(rq.size, 2)]
        head = np.cumsum(count) - count
        p0 = np.r_[sg, np.stack([lgi[kf[rq]], lgi[kl[rq]]], axis=1).ravel()]
        p1 = np.r_[sg + 1, np.stack([lgj[kf[rq]], lgj[kl[rq]]], axis=1).ravel()]
        fail = np.zeros(q0.size, dtype=bool)
        # Tests 1 and 2: an alive segment with an invalid intersection.
        qi, si = self.seg_index.pairs(_segment_box(u, v, q0, q1))
        live = (self.born[si] < time[qi]) & (time[qi] < self.death[si])
        qi, si = qi[live], si[live]
        c0, c1, d0, d1 = q0[qi], q1[qi], self.s0[si], self.s1[si]
        bad = _invalid((u[c0], v[c0]), (u[c1], v[c1]), (u[d0], v[d0]), (u[d1], v[d1]))
        fail[qi[bad]] = True
        # Test 3: a component point of another ring in the box that changes side.
        qi, pi = self.cp_index.pairs(env)
        m = pi % n_rings
        seen = np.where(pi < n_rings, ring[qi] < m, ring[qi] > m)
        qi, pi = qi[seen], pi[seen]
        pu, pv = u[cp[pi]], v[cp[pi]]
        s, pair = _ranges(head[qi], head[qi] + count[qi])
        cross = _crossings(pu[pair], pv[pair], u[p0[s]], v[p0[s]], u[p1[s]], v[p1[s]])
        old = np.bincount(pair, weights=cross, minlength=qi.size).astype(np.int64)
        c0, c1 = q0[qi], q1[qi]
        new = _crossings(pu, pv, u[c0], v[c0], u[c1], v[c1]).astype(np.int64)
        fail[qi[old % 2 != new]] = True
        self.leaf_fail = np.zeros(lgi.size, dtype=bool)
        self.leaf_fail[kc] = fail[: kc.size]
        self.ep_fail = np.zeros(n_rings, dtype=bool)
        self.ep_fail[rq] = fail[kc.size :]

    # The true state, for the events that the plan cannot give.

    def _alive(self, s, now):
        plan = (self.born[s] < now) & (now < self.death[s])
        state = self.state[s]
        return np.where(state == _PLAN, plan, state == _ALIVE)

    def _keys(self, box):
        u0, v0, u1, v1 = box
        (ou, ov), c = self.origin, _CELL_PX
        return [
            cu * self.width + cv
            for cu in range((u0 - ou) // c, (u1 - ou) // c + 1)
            for cv in range((v0 - ov) // c, (v1 - ov) // c + 1)
        ]

    def _box(self, points):
        u, v = self.u[points], self.v[points]
        return int(u.min()), int(v.min()), int(u.max()), int(v.max())

    def _segments(self, box, now, lo, hi):
        """Point index arrays (s0, s1) of the segments alive at `now` whose box meets `box`. The
        input segments lo .. hi - 1 (the section) are left out."""
        s = self.seg_index.query(box)
        s = s[self._alive(s, now)]
        s = s[~((s < self.n_input) & (self.s0[s] >= lo) & (self.s0[s] < hi))]
        s0, s1 = self.s0[s].tolist(), self.s1[s].tolist()
        u0, v0, u1, v1 = box
        for key in self._keys(box):
            for n in self.new_cells.get(key, ()):
                a, b = self.new[n]
                if self.new_alive[n]:
                    nu0, nv0, nu1, nv1 = self._box([a, b])
                    if nu0 <= u1 and u0 <= nu1 and nv0 <= v1 and v0 <= nv1:
                        s0.append(a)
                        s1.append(b)
        return np.asarray(s0, dtype=np.int64), np.asarray(s1, dtype=np.int64)

    def _add(self, a, b):
        """A new output segment a-b on the true state. Returns its number."""
        n = len(self.new)
        self.new.append((a, b))
        self.new_alive.append(True)
        for key in self._keys(self._box([a, b])):
            self.new_cells.setdefault(key, []).append(n)
        return n

    def _component_points(self, box, ring):
        """The component points of the other rings in `box`, as `ring` sees them."""
        u0, v0, u1, v1 = box
        p = self.cp_index.query(box)
        m = p % self.n_rings
        seen = np.where(p < self.n_rings, ring < m, (ring > m) & ~self.cp_moved[m])
        points = self.cp[p[seen]].tolist()
        for m, q in self.cp_new.items():
            if m < ring and u0 <= self.u[q] <= u1 and v0 <= self.v[q] <= v1:
                points.append(q)
        return np.asarray(points, dtype=np.int64)

    def _valid(self, a, b, now, ring, replaced, exclude):
        """GEOS isTopologyValid of the new segment a-b at `now` on the true state.

        `replaced`: (p0, p1) point index arrays of the segments that a-b replaces (their box is
        the box of the jump test). `exclude`: (lo, hi), the input segments lo .. hi - 1 that the
        input test leaves out.
        """
        u, v = self.u, self.v
        s0, s1 = self._segments(self._box([a, b]), now, *exclude)
        if s0.size and _invalid((u[a], v[a]), (u[b], v[b]), (u[s0], v[s0]), (u[s1], v[s1])).any():
            return False
        p0, p1 = replaced
        points = self._component_points(self._box(np.r_[p0, p1]), ring)
        if points.size:
            pu, pv = u[points][:, np.newaxis], v[points][:, np.newaxis]
            old = _crossings(pu, pv, u[p0], v[p0], u[p1], v[p1]).sum(axis=1)
            new = _crossings(pu[:, 0], pv[:, 0], u[a], v[a], u[b], v[b])
            if np.any(old % 2 != new):
                return False
        return True

    def _section_valid(self, i, j, now, ring):
        g = np.arange(i, j)
        return self._valid(i, j, now, ring, (g, g + 1), (i, j))

    def _recurse(self, ring, section, result, now):
        """GEOS simplifySection(i, j, depth) on the true state; adds to `result`."""
        stack = [section]
        while stack:
            i, j, depth = stack.pop()
            depth += 1
            if i + 1 == j:
                result.append((i, j, None))
                continue
            size = len(result) + 1 if result else 0
            valid = not (size < _RING_MIN_POINTS and depth + 1 < _RING_MIN_POINTS)
            far, dmax = _furthest(self.x, self.y, np.array([i]), np.array([j]))
            if float(dmax[0]) > self.tol:
                valid = False
            if valid and self._section_valid(i, j, now, ring):
                self.state[np.arange(i, j) - ring] = _DEAD
                result.append((i, j, ("new", self._add(i, j))))
                continue
            far = int(far[0])
            stack.append((far, j, depth))
            stack.append((i, far, depth))

    def _remove(self, ref):
        """Remove an output segment of a result from the true state (GEOS: a copy is in no
        index)."""
        if ref is None:
            return
        if ref[0] == "chord":
            self.state[self.chord_seg[ref[1]]] = _DEAD
        else:
            self.new_alive[ref[1]] = False

    def _change(self, box):
        """Record a box where the true state differs from the plan."""
        n = len(self.changed)
        self.changed.append(box)
        for key in self._change_keys(box):
            self.changed_cells.setdefault(key, []).append(n)

    @staticmethod
    def _change_keys(box):
        u0, v0, u1, v1 = box
        c = _CHANGED_CELL_PX
        return [
            (cu, cv) for cu in range(u0 // c, u1 // c + 1) for cv in range(v0 // c, v1 // c + 1)
        ]

    def _changed(self, box):
        """True when `box` meets a changed box (closed)."""
        if not self.changed:
            return False
        u0, v0, u1, v1 = box
        c = _CHANGED_CELL_PX
        if (u1 // c - u0 // c + 1) * (v1 // c - v0 // c + 1) > len(self.changed):
            numbers = range(len(self.changed))
        else:
            keys = self._change_keys(box)
            numbers = {n for key in keys for n in self.changed_cells.get(key, ())}
        for n in numbers:
            a0, b0, a1, b1 = self.changed[n]
            if a0 <= u1 and u0 <= a1 and b0 <= v1 and v0 <= b1:
                return True
        return False

    def run(self):
        """The simplified rings: (ring, point) of each vertex, ring after ring, each ring from
        its first point (the closing point is not repeated)."""
        self.new, self.new_alive, self.new_cells = [], [], {}
        self.cp_moved = np.zeros(self.n_rings, dtype=bool)
        self.cp_new = {}
        self.changed, self.changed_cells = [], {}
        fails = np.zeros(self.n_rings, dtype=bool)
        fails[self.ring_of[self.lgi[self.leaf_fail]]] = True
        fails |= self.ep_fail
        boxes = np.stack(_envelopes(self.u, self.v, self.off, self.end), axis=1).tolist()
        done = {}
        for ring, (fail, box) in enumerate(zip(fails.tolist(), boxes, strict=True)):
            if fail or self._changed(tuple(box)):
                done[ring] = self._walk(ring)
        # The rings of the plan: the start points of their leaves; after an endpoint removal,
        # the start of the last leaf comes first and the first leaf goes.
        k = np.arange(self.lgi.size)
        ring_k = self.ring_of[self.lgi]
        position = k - self.kf[ring_k]
        endpoint = self.ep_plan[ring_k]
        position = np.where(endpoint & (k == self.kl[ring_k]), -1, position)
        keep = ~(endpoint & (k == self.kf[ring_k]))
        planned = np.ones(self.n_rings, dtype=bool)
        planned[list(done)] = False
        keep &= planned[ring_k]
        rings, positions, points = [ring_k[keep]], [position[keep]], [self.lgi[keep]]
        for ring, result in done.items():
            rings.append(np.full(len(result), ring))
            positions.append(np.arange(len(result)))
            points.append(np.array([seg[0] for seg in result], dtype=np.int64))
        rings = np.concatenate(rings)
        order = np.lexsort((np.concatenate(positions), rings))
        return rings[order], np.concatenate(points)[order]

    def _walk(self, ring):
        """The events of one ring on the true state. Returns its result segments."""
        result = []
        changed = False
        end = int(self.end[ring])
        k, kl = int(self.kf[ring]), int(self.kl[ring])
        while k <= kl:
            i, j = int(self.lgi[k]), int(self.lgj[k])
            if i == self.rc_start[ring] and self.rc_leaf[ring]:
                forced = len(result) + 1 < _RING_MIN_POINTS
                if forced != self.rc_forced[ring]:  # the right subtree differs from the plan
                    rest = np.arange(k, kl + 1)
                    self.state[self.chord_seg[rest[self.kind[rest] == _CHORD]]] = _DEAD
                    self.state[np.arange(i, end) - ring] = _ALIVE
                    self._recurse(ring, (i, end, 1), result, 2 * k)
                    self._change(self._box(np.arange(i, end + 1)))
                    changed = True
                    break
            if self.kind[k] == _COPY:
                result.append((i, j, None))
            elif not self.leaf_fail[k] and not self._changed(tuple(self.leaf_env[:, k].tolist())):
                result.append((i, j, ("chord", k)))  # as planned
            elif self._section_valid(i, j, 2 * k, ring):
                result.append((i, j, ("chord", k)))
            else:  # GEOS splits the section at its furthest point
                self.state[self.chord_seg[k]] = _DEAD
                self.state[np.arange(i, j) - ring] = _ALIVE
                self._change(tuple(self.leaf_env[:, k].tolist()))
                changed = True
                far, depth = int(self.far[k]), int(self.depth[k])
                self._recurse(ring, (i, far, depth), result, 2 * k)
                self._recurse(ring, (far, j, depth), result, 2 * k)
            k += 1
        self._endpoint(ring, result, changed)
        return result

    def _endpoint(self, ring, result, changed):
        """GEOS simplifyRingEndpoint of one ring on the true state."""
        u, v, x, y = self.u, self.v, self.x, self.y
        plan = bool(self.ep_plan[ring])
        box = tuple(self.ep_env[:, ring].tolist())
        if not changed and not self.ep_fail[ring] and not (plan and self._changed(box)):
            if plan:  # as planned
                first, last = result[0], result.pop()
                result[0] = (last[0], first[1], ("endpoint", ring))
            return
        if plan:  # take back the plan
            self.state[self.ep_seg[ring]] = _DEAD
            for s in self.chord_seg[[self.kf[ring], self.kl[ring]]]:
                if s >= 0 and self.state[s] == _PLAN:
                    self.state[s] = _ALIVE
            self._change(box)
        if len(result) + 1 > _RING_MIN_POINTS:
            first, last = result[0], result[-1]
            a, b, e = last[0], first[1], first[0]
            if float(_distance(x[e], y[e], x[a], y[a], x[b], y[b])) <= self.tol:
                replaced = (np.array([first[0], last[0]]), np.array([first[1], last[1]]))
                flat = _side(u[a], v[a], u[b], v[b], u[e], v[e]) == 0
                if flat or self._valid(a, b, int(self.ep_time[ring]), ring, replaced, (0, 0)):
                    self._remove(first[2])
                    self._remove(last[2])
                    result.pop()
                    result[0] = (a, b, ("new", self._add(a, b)))
                    self._change(self._box(np.r_[replaced[0], replaced[1]]))
        point = result[0][0]
        if point != self.cp[self.n_rings + ring]:
            self.cp_moved[ring] = True
            self.cp_new[ring] = point


def _closed_rings(rings, grid):
    """The rings of _trace as closed rings for _Simplifier: (points, off, sizes).

    points: (u, v, x, y) of each point (u = column, v = -row; x, y in metres in the grid CRS,
    as GDAL computes them: x0 + column * res, y1 - row * res). Ring r has the points off[r] ..
    off[r] + sizes[r]; the last point is the first point again.
    """
    i, j, starts = rings[:3]
    sizes = np.diff(np.r_[starts, i.size])
    count = sizes + 1
    off = np.r_[0, np.cumsum(count)[:-1]].astype(np.int64)
    local = np.arange(int(count.sum())) - np.repeat(off, count)
    source = np.repeat(starts, count) + np.where(local == np.repeat(sizes, count), 0, local)
    res = float(grid["res"])
    column, row = i[source].astype(np.int64), j[source].astype(np.int64)
    points = (column, -row, float(grid["x0"]) + column * res, float(grid["y1"]) - row * res)
    return points, off, sizes


def _simplify(rings, grid, tolerance):
    """The rings of _trace simplified with `tolerance` (metres) in the grid CRS (see the notes
    above). Returns rings in the form of _trace (vertices are pixel corners of `grid`)."""
    points, off, sizes = _closed_rings(rings, grid)
    ring, point = _Simplifier(points, off, sizes, tolerance).run()
    new_starts = np.flatnonzero(np.r_[True, ring[1:] != ring[:-1]])
    return points[0][point], -points[1][point], new_starts, rings[3], rings[4]


def _ellipsoid_constants(cfg):
    """Semi-major axis (metres) and flattening of cfg["ellipsoid"]."""
    return float(cfg["ellipsoid"]["semi_major_m"]), 1.0 / _inverse_flattening(cfg)


def _krueger_beta(n):
    """beta_1 to beta_6 of the inverse Krueger series (Karney 2011, equation 36)."""
    return (
        n / 2
        - 2 * n**2 / 3
        + 37 * n**3 / 96
        - n**4 / 360
        - 81 * n**5 / 512
        + 96199 * n**6 / 604800,
        n**2 / 48 + n**3 / 15 - 437 * n**4 / 1440 + 46 * n**5 / 105 - 1118711 * n**6 / 3870720,
        17 * n**3 / 480 - 37 * n**4 / 840 - 209 * n**5 / 4480 + 5569 * n**6 / 90720,
        4397 * n**4 / 161280 - 11 * n**5 / 504 - 830251 * n**6 / 7257600,
        4583 * n**5 / 161280 - 108847 * n**6 / 3991680,
        20648693 * n**6 / 638668800,
    )


def _tau_from_conformal(tau_prime, e2):
    """tan(latitude) from tan(conformal latitude), Newton's method (Karney 2011, eqs. 19-21)."""
    e = math.sqrt(e2)
    e2m = 1.0 - e2
    tau = tau_prime / e2m
    tolerance = math.sqrt(_EPS) / 10.0 * np.maximum(1.0, np.abs(tau_prime))
    for _ in range(_MAX_ITERATIONS):
        root = np.hypot(1.0, tau)
        sigma = np.sinh(e * np.arctanh(e * tau / root))
        tau_p = np.hypot(1.0, sigma) * tau - sigma * root
        step = (tau_prime - tau_p) * (1.0 + e2m * tau**2) / (e2m * root * np.hypot(1.0, tau_p))
        tau = tau + step
        if np.all(np.abs(step) < tolerance):  # quadratic: the error is now below 1e-17
            return tau
    raise RuntimeError("The latitude of the inverse projection did not converge.")


def _inverse_utm(x, y, zone, cfg):
    """Longitude and latitude in radians of easting `x` and northing `y` (metres) in a zone.

    `zone`: an entry of cfg["utm"]["zones"]. Inverse transverse Mercator, Krueger series to
    order n^6 (Karney 2011, equations 7, 11, 15 to 21, 35 and 36). The longitude is continuous
    around the central meridian (not wrapped to [-pi, pi]).
    """
    a, f = _ellipsoid_constants(cfg)
    n = f / (2.0 - f)
    rectifying = a / (1.0 + n) * (1.0 + n**2 / 4 + n**4 / 64 + n**6 / 256)
    scale = float(zone["scale_factor"]) * rectifying
    xi = (np.asarray(y, dtype=np.float64) - float(zone["false_northing_m"])) / scale
    eta = (np.asarray(x, dtype=np.float64) - float(zone["false_easting_m"])) / scale
    xi_p, eta_p = xi.copy(), eta.copy()
    for order, beta in enumerate(_krueger_beta(n), start=1):
        xi_p -= beta * np.sin(2 * order * xi) * np.cosh(2 * order * eta)
        eta_p -= beta * np.cos(2 * order * xi) * np.sinh(2 * order * eta)
    tau_prime = np.sin(xi_p) / np.hypot(np.sinh(eta_p), np.cos(xi_p))
    lam = math.radians(float(zone["central_meridian_deg"])) + np.arctan2(
        np.sinh(eta_p), np.cos(xi_p)
    )
    return lam, np.arctan(_tau_from_conformal(tau_prime, f * (2.0 - f)))


def _reduced(phi, f):
    """sin and cos of the reduced (parametric) latitude of latitude `phi` (radians)."""
    s, c = (1.0 - f) * np.sin(phi), np.cos(phi)
    h = np.hypot(s, c)
    return s / h, c / h


def _gauss(function, start, length, *args):
    """The integral of function(s, *args) from `start` to `start + length` (Gauss-Legendre)."""
    total = 0.0
    for node, weight in zip(_GAUSS_X, _GAUSS_W, strict=True):
        total = total + weight * function(start + 0.5 * length * (node + 1.0), *args)
    return 0.5 * length * total


def _t(x):
    """t(x) = x + sqrt(1 / x + 1) asinh(sqrt(x)) for x >= 0 (Karney 2013, equation 60)."""
    small = x < _SERIES_BELOW
    xs = np.where(small, x, 0.0)
    series = 1 - xs / 6 + 3 * xs**2 / 40 - 5 * xs**3 / 112 + 35 * xs**4 / 1152 - 63 * xs**5 / 2816
    root = np.sqrt(np.where(small, 1.0, x))
    return x + np.sqrt(1.0 + x) * np.where(small, series, np.arcsinh(root) / root)


def _longitude_integrand(s, k2, f):
    """The integrand of (omega - lambda) / (f sin(alpha0)), Karney (2013), equation 8."""
    return (2.0 - f) / (1.0 + (1.0 - f) * np.sqrt(1.0 + k2 * np.sin(s) ** 2))


def _area_integrand(s, k2, ep2, t_ep2):
    """The integrand of -I4, Karney (2013), equation 59."""
    x = k2 * np.sin(s) ** 2
    return (t_ep2 - _t(x)) / (ep2 - x) * np.sin(s) / 2.0


def _aux_sphere(omg12, bet1, bet2):
    """The great circle on the auxiliary sphere from (beta1, 0) to (beta2, omega12).

    Returns sin and cos of omega12, sin and cos of the azimuth at the equator (alpha0), and
    sigma1 and sigma12 (arc from the equator crossing to point 1, and from point 1 to point 2).
    The form of cos(alpha1) is that of Karney (2013) for short lines (no cancellation).
    """
    sbet1, cbet1, sbet2, cbet2, sbet12 = bet1 + bet2
    somg, comg = np.sin(omg12), np.cos(omg12)
    salp1 = cbet2 * somg
    calp1 = sbet12 + cbet2 * sbet1 * somg**2 / (1.0 + comg)
    norm = np.hypot(salp1, calp1)
    positive = norm > 0
    safe = np.where(positive, norm, 1.0)
    salp1 = np.where(positive, salp1 / safe, 0.0)
    calp1 = np.where(positive, calp1 / safe, 1.0)
    sig12 = np.arctan2(norm, sbet1 * sbet2 + cbet1 * cbet2 * comg)
    salp0 = salp1 * cbet1
    calp0 = np.hypot(calp1, salp1 * sbet1)
    sig1 = np.arctan2(sbet1, calp1 * cbet1)
    return somg, comg, salp0, calp0, sig1, sig12


def _edge_areas(phi1, phi2, lam12, cfg):
    """S12 (m2) of each geodesic edge: the area between the edge and the equator, counted
    counterclockwise (Karney 2013, equation 58).

    `phi1`, `phi2`: latitudes, `lam12`: longitude differences (radians; short edges, |lam12|
    well below pi / 2). omega12, the longitude difference on the auxiliary sphere, comes from a
    fixed-point iteration of equation 8 (Vincenty's scheme, with the integral by quadrature).
    The azimuth difference alpha2 - alpha1 is the spherical excess form of Karney (2013) for
    short lines, so a short edge has no cancellation.
    """
    a, f = _ellipsoid_constants(cfg)
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    e = math.sqrt(e2)
    c2 = (a * a + (a * (1.0 - f)) ** 2 * math.atanh(e) / e) / 2.0  # authalic radius squared
    sbet1, cbet1 = _reduced(phi1, f)
    sbet2, cbet2 = _reduced(phi2, f)
    bet1 = (sbet1, cbet1)
    bet2 = (sbet2, cbet2, sbet2 * cbet1 - cbet2 * sbet1)
    omg12 = lam12 / np.sqrt(1.0 - e2 * (0.5 * (cbet1 + cbet2)) ** 2)
    for _ in range(_MAX_ITERATIONS):
        _, _, salp0, calp0, sig1, sig12 = _aux_sphere(omg12, bet1, bet2)
        integral = _gauss(_longitude_integrand, sig1, sig12, ep2 * calp0**2, f)
        updated = lam12 + f * salp0 * integral
        done = np.all(np.abs(updated - omg12) <= 8.0 * _EPS * np.abs(updated))
        omg12 = updated
        if done:
            break
    else:
        raise RuntimeError("The geodesic area of the perimeter did not converge.")
    somg, comg, salp0, calp0, sig1, sig12 = _aux_sphere(omg12, bet1, bet2)
    alp12 = 2.0 * np.arctan2(
        somg * (sbet1 * (1.0 + cbet2) + sbet2 * (1.0 + cbet1)),
        (1.0 + comg) * (sbet1 * sbet2 + (1.0 + cbet1) * (1.0 + cbet2)),
    )
    t_ep2 = _t(np.float64(ep2))
    i4 = -_gauss(_area_integrand, sig1, sig12, ep2 * calp0**2, ep2, t_ep2)
    return c2 * alp12 + e2 * a * a * calp0 * salp0 * i4


def write_perimeter(path, classification, grid, cfg, gpkg_path=None, provenance=None):
    """Write the burned regions of `classification` as a GeoJSON file at `path` and, with
    `gpkg_path`, as a GeoPackage too. Returns the feature count (the same in both files).

    `gpkg_path`: None or an empty text: no GeoPackage. Else the GeoPackage of _write_gpkg: the
    same polygons in the same order, in the grid CRS (metres, not rounded), layer and fields of
    cfg["gpkg"]. Its gpkg_contents description is JSON text that describes the GeoPackage (grid
    CRS, pixel size, coordinates in metres, the relation to the GeoJSON, area unit,
    simplification, revision). The trace and the simplification run once for both files.
    `classification`: (rows, columns) of `grid` (the result of `classification`); burned is
    the value 1 (class_names[1]). Each connected region of burned pixels (evaluator
    connectivity) is one Feature with a Polygon, in the order of rasterio.features.shapes. Its
    rings are the pixel edges in the grid CRS (see _trace; equal to rasterio.features.shapes),
    simplified in the grid CRS with cfg["evaluator"]["simplify_m"] metres as shapely
    simplify(preserve_topology=True) does it (see _simplify), then given in WGS 84 longitude
    and latitude (degrees, RFC 7946: exterior ring counterclockwise, holes clockwise) rounded
    to cfg["perimeter_decimals"]. A polygon that does not cross the 180 degree meridian has
    longitudes in [-180, 180); one that crosses it keeps continuous longitudes. Properties:
    `class_name`, `area_m2` (the area on the ellipsoid of the simplified polygon with geodesic
    edges, exterior minus holes, from the unrounded coordinates; m2) and `pixels` (burned
    pixels of the region). The FeatureCollection has the foreign member "agniline" (grid CRS,
    pixel size, units, simplification, revision). No burned pixel: "features" is empty. The
    file is UTF-8 JSON, read back and compared after the write.
    `provenance`: None, or the output_metadata of the run. With it, the "agniline" member also
    has the items (keys with "_"), the FeatureCollection has a "description" sentence
    (_perimeter_description; GDAL shows it as the layer DESCRIPTION), and the GeoPackage has the
    items as GDAL metadata of the layer (_write_gpkg).
    """
    path = _path(path)
    if path is None:
        raise ValueError("No perimeter file (GeoJSON) given.")
    return _write_perimeters(path, _path(gpkg_path), classification, grid, cfg, provenance)


def write_perimeter_gpkg(path, classification, grid, cfg, geojson_path=None, provenance=None):
    """write_perimeter with the GeoPackage first: the GeoPackage at `path` and, with
    `geojson_path` (None or an empty text: none), the GeoJSON file from the same trace and
    simplification; `provenance` as in write_perimeter. Returns the feature count."""
    path = _path(path)
    if path is None:
        raise ValueError("No perimeter file (GeoPackage) given.")
    return _write_perimeters(_path(geojson_path), path, classification, grid, cfg, provenance)


def _path(value):
    """A file path as a str, or None for None and an empty text."""
    text = _text(value)
    return text if text and text.strip() else None


def _write_perimeters(geojson_path, gpkg_path, classification, grid, cfg, provenance=None):
    """write_perimeter: the GeoJSON file and the GeoPackage (each when its path is not None)."""
    epsg = utm_check(grid["epsg"], cfg)
    if gpkg_path is not None:
        _gpkg_layout(cfg)  # a bad layout stops the tool before the trace
    labels = _plane(classification, "The classification")
    height, width = int(grid["height"]), int(grid["width"])
    if labels.shape != (height, width):
        raise ValueError(f"The classification has shape {labels.shape}; the grid {height, width}.")
    connectivity = int(cfg["evaluator"]["connectivity"])
    tolerance = float(cfg["evaluator"]["simplify_m"])
    rings = _trace(labels == _BURNED_CLASS, connectivity)
    if rings[0].size:
        rings = _simplify(rings, grid, tolerance)
    features = _features(rings, grid, cfg) if rings[0].size else []
    name = str(cfg["ellipsoid"]["name"])
    decimals = int(cfg["perimeter_decimals"])
    simplification = f"Douglas-Peucker {tolerance:g} m, topology preserved, in EPSG:{epsg}"
    member = {
        "grid_crs": f"EPSG:{epsg}",
        "res_m": float(grid["res"]),
        "coordinates": f"{name} longitude, latitude in degrees (RFC 7946)",
        "decimals": decimals,
        "area_unit": f"m2, geodesic on {name}",
        "simplification": simplification,
        "revision": str(cfg["revision"]),
    }
    collection = {"type": "FeatureCollection"}
    if provenance is not None:
        collection["description"] = _perimeter_description(provenance)
        member.update(_geojson_items(provenance))
    collection["agniline"] = member
    collection["features"] = features
    if geojson_path is not None:
        text = json.dumps(collection, ensure_ascii=False, allow_nan=False)
        with open(geojson_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
        with open(geojson_path, encoding="utf-8") as handle:
            if json.load(handle) != collection:
                raise OSError(f"The perimeter file {geojson_path} does not read back as written.")
    if gpkg_path is not None:
        polygons = _polygons_m(rings, grid) if rings[0].size else []
        metadata = {  # true for the GeoPackage; the GeoJSON "agniline" member describes it
            "grid_crs": f"EPSG:{epsg}",
            "res_m": float(grid["res"]),
            "coordinates": f"EPSG:{epsg} easting, northing in metres (float64, not rounded)",
            "polygons": (
                "the polygons of the GeoJSON perimeter in the same order (fid 1, 2, ...); the "
                f"GeoJSON gives them in {name} longitude, latitude in degrees (RFC 7946), "
                f"rounded to {decimals} decimals"
            ),
            "area_unit": (
                f"m2, geodesic on {name}: the polygon on the ellipsoid with geodesic edges, not "
                f"the plane area in EPSG:{epsg}"
            ),
            "simplification": simplification,
            "revision": str(cfg["revision"]),
        }
        _write_gpkg(gpkg_path, polygons, features, metadata, grid, cfg, provenance)
    return len(features)


def _polygons_m(rings, grid):
    """The rings of _trace (at least one ring) as polygons in metres in the grid CRS: per
    region (in the order of _features), a list of closed rings, exterior first, each an
    (n + 1, 2) float64 array of x, y. The arithmetic of _features: x0 + column * res and
    y1 - row * res."""
    i, j, starts, ring_region, pixels = rings
    res = float(grid["res"])
    x = float(grid["x0"]) + i * res
    y = float(grid["y1"]) - j * res
    polygons = [[] for _ in range(len(pixels))]
    ring_ends = np.r_[starts[1:], i.size]
    for r in range(starts.size):
        s, e = int(starts[r]), int(ring_ends[r])
        ring = np.column_stack([x[s:e], y[s:e]])
        polygons[int(ring_region[r])].append(np.vstack([ring, ring[:1]]))
    return polygons


def _features(rings, grid, cfg):
    """The GeoJSON Features of the rings of _trace (at least one ring) on `grid`."""
    i, j, starts, ring_region, pixels = rings
    zone = cfg["utm"]["zones"][str(int(grid["epsg"]))]
    res = float(grid["res"])
    lam, phi = _inverse_utm(float(grid["x0"]) + i * res, float(grid["y1"]) - j * res, zone, cfg)
    following = _following(starts, i.size)
    s12 = _edge_areas(phi, phi[following], lam[following] - lam, cfg)
    first_vertex = starts[np.flatnonzero(np.r_[True, ring_region[1:] != ring_region[:-1]])]
    region_ends = np.r_[first_vertex[1:], i.size]
    areas = [-math.fsum(s12[s:e].tolist()) for s, e in zip(first_vertex, region_ends, strict=True)]
    lon, lat = _output_degrees(lam, phi, first_vertex, int(cfg["perimeter_decimals"]))
    if np.any((lon[following] == lon) & (lat[following] == lat)):
        raise ValueError(
            f"perimeter_decimals {cfg['perimeter_decimals']} is too coarse for pixels of "
            f"{res:g} m: two vertices of a ring get the same coordinates."
        )
    class_name = str(cfg["class_names"][_BURNED_CLASS])
    features = [
        {
            "type": "Feature",
            "properties": {"class_name": class_name, "area_m2": area, "pixels": int(count)},
            "geometry": {"type": "Polygon", "coordinates": []},
        }
        for area, count in zip(areas, pixels, strict=True)
    ]
    ring_ends = np.r_[starts[1:], i.size]
    for r in range(starts.size):
        s, e = int(starts[r]), int(ring_ends[r])
        points = np.column_stack([lon[s:e], lat[s:e]]).tolist()
        points.append(list(points[0]))
        features[int(ring_region[r])]["geometry"]["coordinates"].append(points)
    return features


def _output_degrees(lam, phi, first_vertex, decimals):
    """Rounded longitude and latitude in degrees. Per polygon (vertices from first_vertex),
    longitudes go to [-180, 180) unless the polygon then spans more than 180 degrees (it
    crosses the 180 degree meridian: the continuous longitudes stay)."""
    lon = np.degrees(lam)
    lat = np.degrees(phi)
    if lon.size:
        wrapped = np.where(lon >= 180.0, lon - 360.0, np.where(lon < -180.0, lon + 360.0, lon))
        span = np.maximum.reduceat(wrapped, first_vertex) - np.minimum.reduceat(
            wrapped, first_vertex
        )
        counts = np.diff(np.r_[first_vertex, lon.size])
        lon = np.where(np.repeat(span <= 180.0, counts), wrapped, lon)
    return np.round(lon, decimals) + 0.0, np.round(lat, decimals) + 0.0


# GeoPackage ----------------------------------------------------------------------------------

# GeoPackage 1.4.0 (OGC 12-128r19). These are facts of the format, not parameters.
_GPKG_APPLICATION_ID = 0x47504B47  # "GPKG" in the SQLite header (requirement 2)
_GPKG_USER_VERSION = 10400  # GeoPackage 1.4.0 (requirement 2)
_GPKG_GEOMETRY_TYPE = "POLYGON"  # the writer writes one polygon per feature (as the GeoJSON)
_GPKG_FID_TYPE = "INTEGER"  # the primary key: INTEGER PRIMARY KEY AUTOINCREMENT
_GPKG_DATA_TYPE = "features"
_GPKG_NO_ZM = 0  # gpkg_geometry_columns z and m: 0, prohibited
_GPKG_ORGANIZATION = "EPSG"
_GPKG_WGS84_ID = 4326  # the WGS 84 row that every GeoPackage has (requirement 11)
# The other two rows that every GeoPackage has (requirement 11), and the srs_name and
# description of the WGS 84 row, as GDAL writes them. The WGS 84 definition is cfg["wgs84_wkt"].
_GPKG_UNDEFINED = (
    (
        "Undefined Cartesian SRS",
        -1,
        "NONE",
        -1,
        "undefined",
        "undefined Cartesian coordinate reference system",
    ),
    (
        "Undefined geographic SRS",
        0,
        "NONE",
        0,
        "undefined",
        "undefined geographic coordinate reference system",
    ),
)
_GPKG_WGS84 = (
    "WGS 84 geodetic",
    "longitude/latitude coordinates in decimal degrees on the WGS 84 spheroid",
)
# The table definitions of Annex C (GeoPackage 1.4), as GDAL writes them.
_GPKG_TABLES = (
    "CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER NOT NULL PRIMARY "
    "KEY, organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL, definition TEXT "
    "NOT NULL, description TEXT)",
    "CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL, "
    "identifier TEXT UNIQUE, description TEXT DEFAULT '', last_change DATETIME NOT NULL DEFAULT "
    "(strftime('%Y-%m-%dT%H:%M:%fZ','now')), min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y "
    "DOUBLE, srs_id INTEGER, CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id) REFERENCES "
    "gpkg_spatial_ref_sys(srs_id))",
    "CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL, "
    "geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT "
    "NOT NULL, CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name), CONSTRAINT "
    "uk_gc_table_name UNIQUE (table_name), CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) "
    "REFERENCES gpkg_contents(table_name), CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES "
    "gpkg_spatial_ref_sys (srs_id))",
)
_GPKG_SYSTEM_TABLES = ("gpkg_spatial_ref_sys", "gpkg_contents", "gpkg_geometry_columns")
# The metadata extension (GeoPackage 1.4, Annex F.8, as GDAL writes it):
# GDAL reads a gpkg_metadata row with md_standard_uri "http://gdal.org", mime type text/xml and
# a GDALMultiDomainMetadata document as metadata of a layer (reference scope "table"), with the
# two gpkg_extensions rows of the extension. The tool writes no dataset scope (_gpkg_metadata_rows).
_GPKG_METADATA_TABLES = (
    "CREATE TABLE gpkg_extensions (table_name TEXT, column_name TEXT, extension_name TEXT NOT "
    "NULL, definition TEXT NOT NULL, scope TEXT NOT NULL, CONSTRAINT ge_tce UNIQUE (table_name, "
    "column_name, extension_name))",
    "CREATE TABLE gpkg_metadata (id INTEGER CONSTRAINT m_pk PRIMARY KEY ASC NOT NULL, md_scope "
    "TEXT NOT NULL DEFAULT 'dataset', md_standard_uri TEXT NOT NULL, mime_type TEXT NOT NULL "
    "DEFAULT 'text/xml', metadata TEXT NOT NULL DEFAULT '')",
    "CREATE TABLE gpkg_metadata_reference (reference_scope TEXT NOT NULL, table_name TEXT, "
    "column_name TEXT, row_id_value INTEGER, timestamp DATETIME NOT NULL DEFAULT "
    "(strftime('%Y-%m-%dT%H:%M:%fZ','now')), md_file_id INTEGER NOT NULL, md_parent_id INTEGER, "
    "CONSTRAINT crmr_mfi_fk FOREIGN KEY (md_file_id) REFERENCES gpkg_metadata(id), CONSTRAINT "
    "crmr_mpi_fk FOREIGN KEY (md_parent_id) REFERENCES gpkg_metadata(id))",
)
_GPKG_METADATA_TABLE_NAMES = ("gpkg_extensions", "gpkg_metadata", "gpkg_metadata_reference")
_GPKG_METADATA_EXTENSION = "gpkg_metadata"
_GPKG_METADATA_DEFINITION = "http://www.geopackage.org/spec120/#extension_metadata"
_GPKG_METADATA_EXTENSION_SCOPE = "read-write"
_GPKG_METADATA_SCOPE = "dataset"
_GPKG_METADATA_STANDARD = "http://gdal.org"
_GPKG_METADATA_MIME = "text/xml"
_GPKG_REFERENCE_TABLE = "table"


def _gdal_metadata_xml(items):
    """A GDALMultiDomainMetadata document with `items` ({KEY: text}) in the default domain."""
    root = ET.Element("GDALMultiDomainMetadata")
    element = ET.SubElement(root, "Metadata")
    for key, value in items.items():
        ET.SubElement(element, "MDI", key=key).text = value
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def _gpkg_metadata_rows(provenance, layer):
    """The rows of the metadata extension: {"extensions", "metadata", "references"}: the GDAL
    items as the metadata of the layer only (id 1, reference scope "table"). No dataset scope
    ("geopackage"): with it, GDAL 3.12 writes <name>.gpkg.aux.xml next to the file when it reads
    the features (measured with pyogrio read_dataframe and list_layers, and ENVI::OpenVector),
    and QGIS would do the same. The timestamp is the created time of the items with
    milliseconds (GeoPackage DATETIME form)."""
    document = _gdal_metadata_xml(_gdal_items(provenance))
    created = str(provenance["items"]["created"])
    timestamp = created[:-1] + ".000Z"
    extension = (_GPKG_METADATA_EXTENSION, _GPKG_METADATA_DEFINITION)
    scope = _GPKG_METADATA_EXTENSION_SCOPE
    return {
        "extensions": [
            (_GPKG_METADATA_TABLE_NAMES[1], None, *extension, scope),
            (_GPKG_METADATA_TABLE_NAMES[2], None, *extension, scope),
        ],
        "metadata": [
            (1, _GPKG_METADATA_SCOPE, _GPKG_METADATA_STANDARD, _GPKG_METADATA_MIME, document),
        ],
        "references": [(_GPKG_REFERENCE_TABLE, layer, None, None, timestamp, 1, None)],
    }


# GeoPackage binary (clause 2.1.3): "GP", version 0, flags, srs_id, envelope [minx, maxx, miny,
# maxy]. Flags 0b00000011: little-endian (bit 0) and envelope type 1 (bits 1 to 3); the geometry
# is not empty (bit 4 = 0) and standard (bit 5 = 0). Then ISO WKB, little-endian.
_GPKG_HEADER = struct.Struct("<2sBBi4d")
_GPKG_MAGIC = b"GP"
_GPKG_VERSION = 0
_GPKG_FLAGS = 0b0000_0011
_WKB_POLYGON = struct.Struct("<BII")  # byte order, geometry type, ring count
_WKB_LITTLE_ENDIAN = 1
_WKB_POLYGON_TYPE = 3
_WKB_COUNT = struct.Struct("<I")  # the point count of a ring
_WKB_DOUBLE = np.dtype("<f8")
# The perimeter properties (the GeoJSON properties) and the GeoPackage types that hold their
# values exactly (TEXT; REAL and DOUBLE are 8-byte floats; INTEGER and INT 8-byte integers).
_GPKG_FIELDS = {
    "class_name": ("TEXT",),
    "area_m2": ("REAL", "DOUBLE"),
    "pixels": ("INTEGER", "INT"),
}
_GPKG_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_GPKG_RESERVED = ("gpkg_", "rtree_", "sqlite_")  # table name prefixes of GeoPackage and SQLite
_PARTIAL = ".partial"  # the GeoPackage is written to <path>.partial, then renamed


def _gpkg_layout(cfg):
    """cfg["gpkg"], checked: {"layer", "fid", "geometry", "fields": [(name, type), ...]}.

    `fields` in the configuration: a list of {"name", "type"} objects (as burnmap.envi.deploy
    writes it) or an object {name: type}, in table order. Raises ValueError.
    """
    gpkg = cfg["gpkg"]
    _check_keys(gpkg, _GPKG, "gpkg")
    names = {key: gpkg[key] for key in ("layer", "fid_column", "geometry_column")}
    for key, name in names.items():
        if not (isinstance(name, str) and _GPKG_NAME.fullmatch(name)) or name.lower().startswith(
            _GPKG_RESERVED
        ):
            raise ValueError(
                f"gpkg.{key} must be a name (a letter, then letters, digits or _; not gpkg_, "
                f"rtree_ or sqlite_ at the start), got {name!r}."
            )
    if str(gpkg["geometry_type"]).upper() != _GPKG_GEOMETRY_TYPE:
        raise ValueError(f"gpkg.geometry_type must be {_GPKG_GEOMETRY_TYPE} (one polygon each).")
    fields = gpkg["fields"]
    if isinstance(fields, dict):
        pairs = [(name, kind) for name, kind in fields.items()]
    else:
        items = _as_list(fields)
        if not all(isinstance(item, dict) and {"name", "type"} <= set(item) for item in items):
            raise ValueError('gpkg.fields must be [{"name", "type"}, ...] or {name: type}.')
        pairs = [(item["name"], item["type"]) for item in items]
    columns = [str(name) for name, _ in pairs]
    if sorted(columns) != sorted(_GPKG_FIELDS):
        raise ValueError(f"gpkg.fields must name each of {list(_GPKG_FIELDS)} once, got {columns}.")
    layout = []
    for name, kind in zip(columns, (str(kind).strip().upper() for _, kind in pairs), strict=True):
        if kind not in _GPKG_FIELDS[name]:
            raise ValueError(f"gpkg.fields {name} must be one of {list(_GPKG_FIELDS[name])}.")
        layout.append((name, kind))
    all_columns = [names["fid_column"], names["geometry_column"], *columns]
    if len({name.lower() for name in all_columns}) != len(all_columns):
        raise ValueError(f"gpkg: the columns {all_columns} must have different names.")
    return {
        "layer": names["layer"],
        "fid": names["fid_column"],
        "geometry": names["geometry_column"],
        "fields": layout,
    }


def _gpkg_polygon(rings, srs_id):
    """GeoPackage binary of one polygon: closed rings of x, y (float64, exterior first)."""
    points = np.concatenate(rings)
    low, high = points.min(axis=0), points.max(axis=0)
    parts = [
        _GPKG_HEADER.pack(
            _GPKG_MAGIC, _GPKG_VERSION, _GPKG_FLAGS, srs_id, low[0], high[0], low[1], high[1]
        ),
        _WKB_POLYGON.pack(_WKB_LITTLE_ENDIAN, _WKB_POLYGON_TYPE, len(rings)),
    ]
    for ring in rings:
        parts.append(_WKB_COUNT.pack(len(ring)))
        parts.append(np.ascontiguousarray(ring, dtype=_WKB_DOUBLE).tobytes())
    return b"".join(parts)


def _quoted(names):
    return ", ".join(f'"{name}"' for name in names)


def _remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _write_gpkg(path, polygons, features, metadata, grid, cfg, provenance=None):
    """Write the perimeter GeoPackage (GeoPackage 1.4) and read it back.

    `polygons`: per feature, the closed rings in metres in the grid CRS (_polygons_m);
    `features`: the GeoJSON Features of the same polygons (their properties become the fields);
    `metadata`: a dict that describes the GeoPackage (_write_perimeters), written as JSON text
    to gpkg_contents description. The file: application_id "GPKG", user_version 10400;
    gpkg_spatial_ref_sys with the rows -1, 0, 4326 (cfg["wgs84_wkt"]) and the grid EPSG (the
    zone `wkt`, organization EPSG); gpkg_contents (data type features, identifier = layer,
    bounding box of the features in the grid CRS, or the grid extent when there is no feature)
    and gpkg_geometry_columns (POLYGON, no z, no m); the feature table cfg["gpkg"]["layer"]
    with the fid column (1, 2, ... in the order of `features`), the geometry column and the
    fields of cfg["gpkg"]. With `provenance` (output_metadata), the metadata extension:
    gpkg_extensions, gpkg_metadata and gpkg_metadata_reference with the items as GDAL metadata of
    the layer (_gpkg_metadata_rows). The file is written to <path>.partial,
    renamed to `path` and read back (integrity_check, foreign keys, header, every table row and
    every geometry byte); an error removes it (OSError).
    """
    epsg = int(grid["epsg"])
    layout = _gpkg_layout(cfg)
    layer, fid, geometry, fields = (layout[k] for k in ("layer", "fid", "geometry", "fields"))
    zone_wkt = str(cfg["utm"]["zones"][str(epsg)]["wkt"])
    srs = [
        *_GPKG_UNDEFINED,
        (
            _GPKG_WGS84[0],
            _GPKG_WGS84_ID,
            _GPKG_ORGANIZATION,
            _GPKG_WGS84_ID,
            str(cfg["wgs84_wkt"]),
            _GPKG_WGS84[1],
        ),
        (_wkt_name(_wkt_tree(zone_wkt)), epsg, _GPKG_ORGANIZATION, epsg, zone_wkt, None),
    ]
    rows = [
        (
            fid,
            _gpkg_polygon(rings, epsg),
            *(feature["properties"][name] for name, _ in fields),
        )
        for fid, (rings, feature) in enumerate(zip(polygons, features, strict=True), start=1)
    ]
    if polygons:
        points = np.concatenate([ring for rings in polygons for ring in rings])
        low, high = points.min(axis=0), points.max(axis=0)
        bounds = (float(low[0]), float(low[1]), float(high[0]), float(high[1]))
    else:  # no feature: the grid extent (an informative bounding box, clause 1.1.3.1.1)
        res, west, north = float(grid["res"]), float(grid["x0"]), float(grid["y1"])
        bounds = (west, north - int(grid["height"]) * res, west + int(grid["width"]) * res, north)
    description = json.dumps(metadata, ensure_ascii=False, allow_nan=False)
    contents = (layer, _GPKG_DATA_TYPE, layer, description, *bounds, epsg)
    geometry_column = (layer, geometry, _GPKG_GEOMETRY_TYPE, epsg, _GPKG_NO_ZM, _GPKG_NO_ZM)
    columns = [fid, geometry, *(name for name, _ in fields)]
    table = (
        f'CREATE TABLE "{layer}" ("{fid}" {_GPKG_FID_TYPE} PRIMARY KEY AUTOINCREMENT NOT NULL, '
        f'"{geometry}" {_GPKG_GEOMETRY_TYPE}, '
        + ", ".join(f'"{name}" {kind}' for name, kind in fields)
        + ")"
    )
    extension = None if provenance is None else _gpkg_metadata_rows(provenance, layer)
    partial = f"{path}{_PARTIAL}"
    _remove(partial)
    try:
        connection = sqlite3.connect(partial, isolation_level=None)
        try:
            connection.execute(f"PRAGMA application_id = {_GPKG_APPLICATION_ID}")
            connection.execute(f"PRAGMA user_version = {_GPKG_USER_VERSION}")
            connection.execute("BEGIN")
            for statement in (*_GPKG_TABLES, table):
                connection.execute(statement)
            connection.executemany(
                "INSERT INTO gpkg_spatial_ref_sys (srs_name, srs_id, organization, "
                "organization_coordsys_id, definition, description) VALUES (?, ?, ?, ?, ?, ?)",
                srs,
            )
            connection.execute(
                "INSERT INTO gpkg_contents (table_name, data_type, identifier, description, "
                "min_x, min_y, max_x, max_y, srs_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                contents,
            )
            connection.execute(
                "INSERT INTO gpkg_geometry_columns (table_name, column_name, geometry_type_name, "
                "srs_id, z, m) VALUES (?, ?, ?, ?, ?, ?)",
                geometry_column,
            )
            connection.executemany(
                f'INSERT INTO "{layer}" ({_quoted(columns)}) '
                f"VALUES ({', '.join('?' * len(columns))})",
                rows,
            )
            if extension is not None:
                for statement in _GPKG_METADATA_TABLES:
                    connection.execute(statement)
                connection.executemany(
                    "INSERT INTO gpkg_extensions (table_name, column_name, extension_name, "
                    "definition, scope) VALUES (?, ?, ?, ?, ?)",
                    extension["extensions"],
                )
                connection.executemany(
                    "INSERT INTO gpkg_metadata (id, md_scope, md_standard_uri, mime_type, "
                    "metadata) VALUES (?, ?, ?, ?, ?)",
                    extension["metadata"],
                )
                connection.executemany(
                    "INSERT INTO gpkg_metadata_reference (reference_scope, table_name, "
                    "column_name, row_id_value, timestamp, md_file_id, md_parent_id) VALUES "
                    "(?, ?, ?, ?, ?, ?, ?)",
                    extension["references"],
                )
            connection.execute("COMMIT")
        finally:
            connection.close()
        os.replace(partial, path)
    except sqlite3.Error as error:
        _remove(partial)
        raise OSError(f"The GeoPackage {path} cannot be written: {error}.") from error
    except BaseException:
        _remove(partial)
        raise
    expected = {
        "srs": sorted(srs, key=lambda row: row[1]),
        "contents": [contents],
        "geometry_columns": [geometry_column],
        "columns": [(fid, _GPKG_FID_TYPE), (geometry, _GPKG_GEOMETRY_TYPE), *fields],
        "rows": rows,
    }
    if extension is not None:
        expected.update(extension)
    try:
        _check_gpkg(path, layer, columns, expected)
    except BaseException:
        _remove(path)
        raise


def _check_gpkg(path, layer, columns, expected):
    """Read the GeoPackage back (only SELECT and PRAGMA queries) and compare it with
    `expected`. `columns`: the feature table columns, fid first. Raises OSError."""
    if not os.path.isfile(path):  # sqlite3.connect would make a new, empty file
        raise OSError(f"The GeoPackage {path} is not there after the write.")
    found = {}
    try:
        connection = sqlite3.connect(path)
        try:
            found["integrity"] = connection.execute("PRAGMA integrity_check").fetchall()
            found["foreign_keys"] = connection.execute("PRAGMA foreign_key_check").fetchall()
            found["header"] = (
                connection.execute("PRAGMA application_id").fetchone()[0],
                connection.execute("PRAGMA user_version").fetchone()[0],
            )
            tables = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            found["tables"] = {name for (name,) in tables}
            found["srs"] = connection.execute(
                "SELECT srs_name, srs_id, organization, organization_coordsys_id, definition, "
                "description FROM gpkg_spatial_ref_sys ORDER BY srs_id"
            ).fetchall()
            found["contents"] = connection.execute(
                "SELECT table_name, data_type, identifier, description, min_x, min_y, max_x, "
                "max_y, srs_id FROM gpkg_contents"
            ).fetchall()
            found["geometry_columns"] = connection.execute(
                "SELECT table_name, column_name, geometry_type_name, srs_id, z, m FROM "
                "gpkg_geometry_columns"
            ).fetchall()
            info = connection.execute(f'PRAGMA table_info("{layer}")').fetchall()
            found["columns"] = [(row[1], row[2]) for row in info]
            found["rows"] = connection.execute(
                f'SELECT {_quoted(columns)} FROM "{layer}" ORDER BY "{columns[0]}"'
            ).fetchall()
            if "metadata" in expected:  # the metadata extension (_gpkg_metadata_rows)
                found["extensions"] = connection.execute(
                    "SELECT table_name, column_name, extension_name, definition, scope FROM "
                    "gpkg_extensions ORDER BY table_name"
                ).fetchall()
                found["metadata"] = connection.execute(
                    "SELECT id, md_scope, md_standard_uri, mime_type, metadata FROM "
                    "gpkg_metadata ORDER BY id"
                ).fetchall()
                found["references"] = connection.execute(
                    "SELECT reference_scope, table_name, column_name, row_id_value, timestamp, "
                    "md_file_id, md_parent_id FROM gpkg_metadata_reference ORDER BY md_file_id"
                ).fetchall()
        finally:
            connection.close()
    except sqlite3.Error as error:
        raise OSError(f"The GeoPackage {path} does not read back: {error}.") from error
    problems = []
    if found["integrity"] != [("ok",)] or found["foreign_keys"]:
        problems.append(f"integrity {found['integrity']}, foreign keys {found['foreign_keys']}")
    if found["header"] != (_GPKG_APPLICATION_ID, _GPKG_USER_VERSION):
        problems.append(f"application_id and user_version {found['header']}")
    missing = sorted({*_GPKG_SYSTEM_TABLES, layer} - found["tables"])
    if missing:
        problems.append(f"no table {missing}")
    for key, value in expected.items():
        if [tuple(row) for row in found[key]] != [tuple(row) for row in value]:
            problems.append(key if key != "rows" else f"{len(found[key])} of {len(value)} rows")
    if problems:
        raise OSError(f"The GeoPackage {path} does not read back as written: {problems}.")

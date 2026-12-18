;+
; AgniLinePerimeter: the IDL routine of the ENVI task "AgniLine Burn Perimeter"
; (docs/ENVI_TOOL.md). burnmap_perimeter.task defines the parameters. The keyword names are the
; parameter names. The three output objects use the keywords OUTPUT_CLASSIFICATION_OBJ,
; OUTPUT_PROBABILITY_OBJ and OUTPUT_PERIMETER_OBJ, because IDL accepts a keyword abbreviation
; and OUTPUT_CLASSIFICATION is the start of OUTPUT_CLASSIFICATION_URI. For the same reason, no
; other keyword starts with MODEL.
;
;
; This routine is a thin shell. The logic is in the Python helper burnmap_envi.py: model choice,
; the Advanced options, the input kind, the band choice, the DN offset, the QA layer, the CRS
; plan, the area average to the model grid, the 14-band stack, the INPUT_METADATA values, the
; clean-up, the nodata marking and the perimeter files. IDL runs the helper with its embedded
; Python through the IDL-Python bridge. All values come from burnmap_envi.json, which
; burnmap.envi.deploy writes from configs/. The helper, the JSON file and the model files are in
; the folder of this routine: the folder of burnmap_perimeter.sav (installed) or of
; burnmap_perimeter.pro (deploy --source). ROUTINE_FILEPATH gives that folder for both.
;
; Units and CRS: the model grid is WGS 84 / UTM north (EPSG:326zz), north up, res_m metres. A
; raster in the grid CRS is used as it is (no reprojection, only the area average to res_m). A
; raster in UTM south of the grid zone gets the north code (northing - 10,000,000 m, no
; reprojection). The routine converts a raster in any other map projection that ENVI reads (for
; example EPSG:4326 or EPSG:3857, or another UTM zone): the centres of a sub-grid of res_m /
; subgrid_k metres, converted to the CRS of the raster with ENVICoordSys::ConvertMapToMap, take
; the source pixel that holds them (nearest neighbour), and each grid pixel is the area average of
; its sub-pixels (nodata left out). A QA band takes the source pixel at each grid pixel centre.
; Never bilinear or cubic. Some GeoTIFFs have no EPSG code in ENVI (COORD_SYS_CODE 0, a
; user-defined CRS). The helper then reads the code from the GeoTIFF keys of the file, only when
; they are exactly WGS 84 / UTM north or south (326zz or 327zz), and the WKT of ENVI
; (COORD_SYS_STR) must give the same code (epsg_from_file); such a raster then goes as a raster
; with that code. Image bands are product DN (or reflectance, which the helper turns into DN); the
; model preprocessor applies the DN offset and the scale. The probability is unitless (0 to 1).
; The perimeter GeoPackage is in the grid CRS (EPSG:326zz, metres). The perimeter GeoJSON is WGS 84
; longitude, latitude in degrees (RFC 7946). Both files have the same polygons. Their areas are
; geodesic, in m2.
;
; Steps:
;   0. Check the Advanced options (helper run_options). Find and load the model before the work
;      starts: INPUT_MODEL when it is set (scripts and taskengine), else the installed model that
;      MODEL selects (model_entry; the file is in the folder of this routine). The progress
;      dialog says "Loading the model" while ENVI reads the model file (about 8 s for the 489 MB
;      AgniLine CNN v1.0.0 file). Check that the model has the tile and the tile overlap of the pad
;      (step 6; burnmap_perimeter_check_model). Check the output paths: no existing file, and
;      the perimeter files must end in .gpkg and .geojson (ENVI opens a vector file by its
;      extension); with Save Model Input, also <classification stem>_input.tif.
;   1. Check every input raster and every QA raster of the task: refuse a raster without a
;      standard map projection and a rotated raster (burnmap_perimeter_spatial_ref). Without an
;      EPSG code, the helper refuses a file that is not a GeoTIFF, GeoTIFF keys that are not
;      exactly WGS 84 / UTM north or south, and a WKT of ENVI that does not give the code of the
;      keys (epsg_from_file).
;   2. Plan each date (helper plan_date): the input kind within the product (detect_kind;
;      rasters that look like another product, Landsat Collection 2, Landsat 4 to 7 or
;      Sentinel-2 Level-1C stop the run; the message names the product to set), the six bands
;      (select_bands: the finest pixel first, in any input order), the offset metadata
;      (offset_evidence, rules 1 to 5) and the QA layer (find_qa: a band named SCL or Fmask, the
;      SCL raster of a SAFE, a file next to the inputs; the QA raster of the task wins). Both
;      dates must have one product family (check_pair: Sentinel-2 HLS with Landsat HLS is
;      accepted, Sentinel-2 Level-2A with an HLS product is not). The DN offset of an HLS product
;      is the fixed offset of the product (0 DN); the data rule can only stop the run (step 5).
;   3. The grid CRS and the mode of each raster (crs_plan: native, relabel or convert), the
;      footprints in the grid CRS, then the model grid: the intersection of both dates, snapped
;      outward to res_m (target_grid).
;   4. Average the selected bands of each raster to the grid (average_to_grid, or for a converted
;      raster regrid_strip in row strips), and resample the QA band by nearest neighbour
;      (nearest_to_grid, or sample_nearest).
;   5. The DN offset and the cloud rule of each date (decide_date: an Advanced offset; else the
;      data state, reflectance or a DN below 0; else the metadata; else the data rule, which the
;      acquisition date can only stop). A conflict, or no decision, stops the run with a message
;      that names the Advanced option. INPUT_METADATA (processor_metadata). The 14-band stack as
;      int32 (build_stack).
;   6. Tile pad. ENVI's DeepLearningPixelClassification starts the last patch of an
;      axis of N px at N - S (S = tile - 2 x overlap); the pipeline (burnmap.train.tiling, the
;      gates and the OOF scores) starts it at (K - 1) x S with reflect padding. The helper pads
;      the stack at the bottom and the right (tile_pad, and build_stack with the pad: numpy
;      reflect over all 14 bands, in DN space), so that ENVI cuts the tiles of the original pixels
;      as the pipeline does: each pass gives burnmap.train.tiling.predict_whole_fire of its input.
;      Tile blend (Advanced option Tile Blend; default tile_blend of burnmap_envi.json,
;      configs/inference_v1.yaml; helper tile_shifts): method none runs pass 1 only; method c2e
;      (the pipeline's burnmap.train.tiling.predict_whole_fire_c2e) runs two passes with the same
;      loaded model, one stack at a time (burnmap_perimeter_model_pass). Pass 1: the stack
;      with the tile pad; the tie point stays at pixel (0, 0) of the grid. Pass 2: the stack
;      with a numpy reflect pad of h = shift_px = S / 2 px at the top and the left (build_stack
;      with the shift), then the tile pad of that size; grid pixel (i, j) is pixel (i + h,
;      j + h) of that stack, so its tile seams fall in the middle of the tiles of pass 1. Each
;      pass writes its stack as an ENVI raster with NO data ignore value, reads it back, checks it
;      against the padded size and runs DeepLearningPixelClassification.
;   7. Per pass, check that the class activation has the padded size, read both bands
;      (Unburned and Burned) cropped to the grid (columns and rows from the shift: 0 or h) and
;      then close and delete the rasters of the pass. The crop comes BEFORE the blend and the
;      clean-up: mirrored burned pixels in a pad must not close a hole at the edge or enter the
;      perimeter. One pass: the helper makes the classification (threshold, clean-up, nodata
;      where a date has no data or cloud) and the probability (with nodata) of its class bands
;      (classification, probability). Two passes: the helper (blend_outputs) rebuilds the logit
;      of each pass from its class bands (log(burned) - log(unburned)), blends them with the
;      Hann-ratio weights (blend_weights), applies the postprocessor formula, and makes the
;      classification (nodata where both passes have no observation) and the probability.
;   8. Write the classification and the probability as Cloud Optimized GeoTIFF (ExportRasterToCOG)
;      with a nodata tag and the band name. The output metadata: the helper makes the provenance
;      items of the run once
;      (output_metadata: producer, software, model, the base names of the input files, the
;      products, the acquisition dates, the runtime, the UTC time). ENVI 6.3 ignores TIFF tags,
;      so the helper writes an ENVI header <stem>.hdr next to each raster (ENVI reads it, and it
;      wins over the TIFF): band name, data ignore value, classes, class names and class lookup
;      (classification) or the colour table and the default stretch (probability), the
;      acquisition time (the post-fire date) and the items. It also writes the items into the
;      GDAL <name>.aux.xml file (write_raster_sidecars). The routine then closes the raster of
;      the export and opens the file again, so the output object is ENVI's reading of the file
;      with its header, and checks that it carries the header values (check_envi_metadata).
;      Read each file back and check it. Write the burned regions as the
;      perimeter, from one trace and one simplification (write_perimeter_gpkg): a GeoPackage
;      (OUTPUT_PERIMETER_URI) and a GeoJSON file (OUTPUT_PERIMETER_GEOJSON_URI). The polygons
;      are the pixel edges, simplified with Douglas-Peucker at evaluator.simplify_m metres in
;      the grid CRS with the topology kept, as the gate evaluator does it. ENVI reads both
;      files back (EPSG code and feature count). OUTPUT_PERIMETER is the GeoJSON file as ENVI
;      opens it, because ENVI opens a GeoPackage only through a temporary shapefile of its
;      session (burnmap_perimeter_vectors). Without burned pixels, OUTPUT_PERIMETER is not set
;      (!null): ENVI cannot open a GeoJSON file without features. OUTPUT_PERIMETER has no
;      uri_param in the task, so ENVI does not open a file for it itself (see
;      burnmap_perimeter_vectors).
;   9. End of the run: close the intermediate ENVI objects of the run (the model input, the
;      model outputs, the rasters before the export, the GeoPackage read-back) and delete their
;      temporary files (burnmap_perimeter_cleanup). Then ENVI's Data Manager gets only the task
;      outputs, and no temporary file of the run stays, also in a run in another ENVI process
;      (Run Task in the Background), whose temporary folder ENVI does not clean. The temporary
;      files that ENVI itself makes (the files of the Deep Learning runtime, the temporary
;      shapefile of the GeoPackage read-back) belong to ENVI and stay. A perimeter file without
;      a path is a temporary file of the run when no output points to it: the GeoPackage always
;      (it is a file only), the GeoJSON file when no pixel is burned (OUTPUT_PERIMETER not set).
;      No parameter gives the name of such a file, so the routine deletes it too.
;
; Progress and Cancel: the task class is ENVIAbortableTaskFromProcedure. ENVI gives the routine
; an ENVIAbortable object in the keyword ABORTABLE. The routine sends a start message, one
; progress message for each step and a finish message on the broadcast channel of ENVI. The
; ENVI user interface shows them in a progress dialog with a Cancel button. Without the user
; interface (headless, taskengine), ENVI ignores the messages. The nested ENVI tasks (Deep
; Learning Pixel Classification, ExportRasterToCOG) send their own messages; the classification
; has its own ENVIAbortable. The message handler burnmap_perimeter_abort connects them: a Cancel
; of the run also cancels the nested task, and a Cancel of the nested task also cancels the run.
; After Cancel, the routine stops at the start of the next step. It closes and deletes the files
; of this run (the outputs and the temporary files), sends the finish message and returns
; without an error and without outputs (ENVI help, "Messaging"). A Cancel in the classification
; ends it at once (checked headless); its incomplete outputs are not used: the
; routine stops right after the classification of each pass when a Cancel came.
;
; An error stops the task with the parameter or step and the cause, for example
; "PRE_RASTERS: No nir band for product ...". The routine closes the ENVI objects of the run, so
; that they do not stay in the Data Manager. The files of the run stay, for diagnosis, except the
; ENVI headers and the GDAL .aux.xml files of the outputs: a header would give an unchecked
; file the metadata of a checked output in ENVI.
;-

;+
; The text of an error. A Python exception comes to IDL as "PYTHON_CALLMETHOD: " followed by
; the Python error text. The task routine sets sys.tracebacklimit to 0, so the text has no
; traceback lines. The result starts at the last line "<class>Error: ..." (or Exception,
; Warning); the lines after it are notes of the exception and stay. The IDL routine name and the
; class name are removed. An IDL error stays as it is.
;
; :Returns: String
; :Params:
;   msg: in, required, String
;-
function burnmap_perimeter_message, msg
  compile_opt idl2, hidden

  lines = strsplit(msg, string([13b, 10b]), /EXTRACT)
  lines = strtrim(lines, 2)
  lines = lines[where(lines ne '', /NULL)]
  if (n_elements(lines) eq 0) then return, strtrim(msg, 2)
  ; The name of the IDL routine that gave the Python error, for example "PYTHON_CALLMETHOD: ".
  pos = stregex(lines[0], '^PYTHON_[A-Z_]+: ', LENGTH=len)
  if (pos eq 0) then lines[0] = strmid(lines[0], len)
  pattern = '^([A-Za-z_][A-Za-z0-9_]*\.)*[A-Za-z_][A-Za-z0-9_]*(Error|Exception|Warning): '
  first = -1
  foreach line, lines, i do if (stregex(line, pattern) eq 0) then first = i
  if (first lt 0) then return, strjoin(lines, ' ')
  pos = stregex(lines[first], pattern, LENGTH=len)
  lines[first] = strmid(lines[first], len)
  return, strjoin(lines[first:*], ' ')
end

;+
; Sets back sys.tracebacklimit of IDL's Python to the value it had before the task.
;
; :Params:
;   pySys: in, optional, Python
;     The Python module sys. Not set: nothing to do.
;   hadLimit: in, required, Boolean
;   oldLimit: in, optional, Long
;-
pro burnmap_perimeter_restore_limit, pySys, hadLimit, oldLimit
  compile_opt idl2, hidden

  if (n_elements(pySys) eq 0 || n_elements(hadLimit) eq 0) then return
  if hadLimit then begin
    pySys.tracebacklimit = oldLimit
  endif else begin
    builtins = Python.Import('builtins')
    if builtins.hasattr(pySys, 'tracebacklimit') then $
      void = builtins.delattr(pySys, 'tracebacklimit')
  endelse
end

;+
; A path with forward slashes, in lower case and without a slash at the end (to compare paths).
;
; :Returns: String
; :Params:
;   path: in, required, String
;-
function burnmap_perimeter_path_key, path
  compile_opt idl2, hidden

  key = strlowcase(strjoin(strsplit(path, '\', /EXTRACT, /PRESERVE_NULL), '/'))
  while (strlen(key) gt 1 && strmid(key, 0, /REVERSE_OFFSET) eq '/') do $
    key = strmid(key, 0, strlen(key) - 1)
  return, key
end

;+
; The message handler of the Cancel button (class burnmap_perimeter_abort). The routine makes
; one for each run. It receives every message on the broadcast channel of ENVI. While Watch is
; on (during a nested ENVI task), it records each ENVIAbortable that sends a start message
; (for example the one of DeepLearningPixelClassification) as a child of the run. Watch is off
; at other times, so the messages of other tools do not go into the run. On each
; message of a child: a Cancel of the run (ABORT_REQUESTED of the parent) goes to the child, so
; the nested task stops; a Cancel of the child goes to the run. ENVI help: ENVIMessageHandler,
; ENVIMessage (SOURCE), ENVIAbortable (ABORT_REQUESTED, Get and Set).
;
; :Returns: 1 (success) or 0
; :Params:
;   parent: in, required, ENVIAbortable
;     The ENVIAbortable of the run (keyword ABORTABLE of the task routine).
;-
function burnmap_perimeter_abort::Init, parent
  compile_opt idl2, hidden

  if ~self.ENVIMessageHandler::Init() then return, 0
  self.parent = parent
  self.children = List()
  self.watch = 0b
  e = ENVI(/CURRENT)
  channel = e.GetBroadcastChannel()
  channel.Subscribe, self
  return, 1
end

;+
; Unsubscribes the handler from the broadcast channel. The ENVIAbortable objects stay.
;-
pro burnmap_perimeter_abort::Cleanup
  compile_opt idl2, hidden

  e = ENVI(/CURRENT)
  if obj_valid(e) then begin
    channel = e.GetBroadcastChannel()
    if obj_valid(channel) then channel.Unsubscribe, self
  endif
  if obj_valid(self.children) then begin
    self.children.Remove, /ALL
    obj_destroy, self.children
  endif
  self.ENVIMessageHandler::Cleanup
end

;+
; Called by the broadcast channel for each message. An error here would stop the task that sent
; the message, so this method stops at an error without a message.
;
; :Params:
;   msg: in, required, ENVIMessage
;-
pro burnmap_perimeter_abort::OnMessage, msg
  compile_opt idl2, hidden

  catch, err
  if (err ne 0) then begin
    catch, /CANCEL
    message, /RESET
    return
  endif
  if ~self.watch then return
  source = msg.SOURCE
  if ~obj_valid(source) then return
  if ~obj_isa(source, 'ENVIAbortable') then return
  parent = self.parent
  if (source eq parent) then return
  known = 0b
  foreach child, self.children do if (child eq source) then known = 1b
  if ~known then begin
    if ~isa(msg, 'ENVIStartMessage') then return
    self.children.Add, source
  endif
  if parent.ABORT_REQUESTED then source.ABORT_REQUESTED = 1
  if source.ABORT_REQUESTED then parent.ABORT_REQUESTED = 1
end

;+
; Turns the recording of nested tasks on (1) or off (0).
;
; :Params:
;   on: in, required, Boolean
;-
pro burnmap_perimeter_abort::Watch, on
  compile_opt idl2, hidden

  self.watch = keyword_set(on)
end

;+
; True when the user clicked Cancel: on the run or on a nested task.
;
; :Returns: Byte
;-
function burnmap_perimeter_abort::Requested
  compile_opt idl2, hidden

  parent = self.parent
  if obj_valid(parent) then begin
    if parent.ABORT_REQUESTED then return, 1b
  endif
  foreach child, self.children do begin
    if obj_valid(child) then begin
      if child.ABORT_REQUESTED then return, 1b
    endif
  endforeach
  return, 0b
end

;+
; The class burnmap_perimeter_abort (see burnmap_perimeter_abort::Init).
;-
pro burnmap_perimeter_abort__define
  compile_opt idl2, hidden

  !null = {burnmap_perimeter_abort, inherits ENVIMessageHandler, $
    parent: obj_new(), children: obj_new(), watch: 0b}
end

;+
; True when the user clicked Cancel. `run` is the Hash of the task routine (keys abortable and
; handler); without it, the result is false.
;
; :Returns: Byte
; :Params:
;   run: in, optional, Hash
;-
function burnmap_perimeter_cancelled, run
  compile_opt idl2, hidden

  if ~isa(run, 'Hash') then return, 0b
  abortable = run['abortable']
  if isa(abortable, 'ENVIAbortable') then begin
    if abortable.ABORT_REQUESTED then return, 1b
  endif
  handler = run['handler']
  if obj_valid(handler) then begin
    if handler.Requested() then return, 1b
  endif
  return, 0b
end

;+
; Sends the progress message of a step. ENVI sets ABORT_REQUESTED while it processes the
; message, so the Cancel check comes after it (ENVI help, ENVIAbortable). After Cancel, this
; procedure stops the task routine with an error; the error handler of the task routine sees
; the Cancel and ends the run without an error (burnmap_perimeter_cancelled).
;
; :Params:
;   run: in, required, Hash
;   text: in, required, String
;     The step, for example 'Selecting the bands'.
;   percent: in, required, Long
;     The part of the run that is done, 0 to 100.
;-
pro burnmap_perimeter_progress, run, text, percent
  compile_opt idl2, hidden

  channel = run['channel']
  channel.Broadcast, ENVIProgressMessage(text, percent, run['abortable'])
  if burnmap_perimeter_cancelled(run) then message, 'Cancelled.', /NONAME
end

;+
; Ends the messages of a run: removes the message handler and sends the finish message (only
; when the start message was sent). Called at the end of the run, after Cancel and after an
; error. An error here does not hide the first error.
;
; :Params:
;   run: in, optional, Hash
;-
pro burnmap_perimeter_finish, run
  compile_opt idl2, hidden

  if ~isa(run, 'Hash') then return
  catch, err
  if (err ne 0) then begin
    catch, /CANCEL
    message, /RESET
    return
  endif
  handler = run['handler']
  run['handler'] = obj_new()
  if obj_valid(handler) then obj_destroy, handler
  if run['started'] then begin
    run['started'] = 0b
    channel = run['channel']
    channel.Broadcast, ENVIFinishMessage(run['abortable'])
  endif
end

;+
; The files that a run can make at `uri`: the file and its side files (GDAL .aux.xml and .ovr,
; ENVI .hdr and .enp, both as <stem>.hdr and <name>.hdr, SQLite journals).
;
; :Returns: Array<String>
; :Params:
;   uri: in, required, String
;-
function burnmap_perimeter_side_files, uri
  compile_opt idl2, hidden

  dot = strpos(uri, '.', /REVERSE_SEARCH)
  slash = max([strpos(uri, '/', /REVERSE_SEARCH), strpos(uri, '\', /REVERSE_SEARCH)])
  stem = (dot gt slash) ? strmid(uri, 0, dot) : uri
  return, [uri, uri + ['.aux.xml', '.ovr', '.enp', '.hdr', '-journal', '-wal', '-shm'], $
    stem + ['.hdr', '.enp']]
end

;+
; Records the files that a run can make at `uri` (burnmap_perimeter_side_files). Only the files
; that do not exist now are recorded, so that the routine deletes only the files of this run.
;
; :Params:
;   run: in, required, Hash
;   uri: in, required, String
; :Keywords:
;   TEMPORARY: in, optional, Boolean
;     Set it for a temporary file of the run (not an output). A Cancel deletes all recorded
;     files; the end of a run without an error deletes the temporary files
;     (burnmap_perimeter_cleanup).
;-
pro burnmap_perimeter_track, run, uri, TEMPORARY=temporary
  compile_opt idl2, hidden

  files = run['files']
  temporaryFiles = run['temporary']
  foreach file, burnmap_perimeter_side_files(uri) do begin
    if file_test(file, /NOEXPAND_PATH) then continue
    files.Add, file
    if keyword_set(temporary) then temporaryFiles.Add, file
  endforeach
end

;+
; Makes the recorded files of `uri` (burnmap_perimeter_track) temporary files of the run, so that
; the end of a run without an error deletes them (burnmap_perimeter_cleanup). For an output file
; that turns out to have no output object (the GeoJSON file without a path when no pixel is
; burned). A file that was not recorded (it existed before the run) stays.
;
; :Params:
;   run: in, required, Hash
;   uri: in, required, String
;-
pro burnmap_perimeter_mark_temporary, run, uri
  compile_opt idl2, hidden

  files = run['files']
  temporaryFiles = run['temporary']
  foreach file, burnmap_perimeter_side_files(uri) do $
    if (n_elements(files.Where(file)) gt 0) then temporaryFiles.Add, file
end

;+
; Closes ENVI objects of the run (ENVIRaster, ENVIVector) and empties the list. ENVI removes a
; closed object from the Data Manager and from the display and frees its file. An object that is
; not valid is skipped. An error does not stop the loop (that object stays open).
;
; :Params:
;   objects: in, optional, List
;-
pro burnmap_perimeter_close, objects
  compile_opt idl2, hidden

  if ~isa(objects, 'List') then return
  foreach object, objects do begin
    catch, err
    if (err ne 0) then begin
      catch, /CANCEL
      message, /RESET
      continue
    endif
    if obj_valid(object) then object.Close
    catch, /CANCEL
  endforeach
  if (objects.Count() gt 0) then objects.Remove, /ALL
end

;+
; Deletes files. A file that does not exist or cannot be deleted is skipped.
;
; :Params:
;   files: in, optional, List
;-
pro burnmap_perimeter_delete, files
  compile_opt idl2, hidden

  if ~isa(files, 'List') then return
  foreach file, files do file_delete, file, /ALLOW_NONEXISTENT, /NOEXPAND_PATH, /QUIET
end

;+
; After Cancel: closes the ENVI objects of the run (intermediate objects and outputs) and deletes
; the files of the run (outputs and temporary files, burnmap_perimeter_track).
;
; :Params:
;   run: in, optional, Hash
;-
pro burnmap_perimeter_discard, run
  compile_opt idl2, hidden

  if ~isa(run, 'Hash') then return
  burnmap_perimeter_close, run['objects']
  burnmap_perimeter_close, run['outputs']
  burnmap_perimeter_delete, run['files']
end

;+
; After an error: closes the ENVI objects of the run (intermediate objects and outputs), so that
; they do not stay in the Data Manager. The files stay, for diagnosis, except the metadata files
; that the run made (run['sidecars']: the ENVI headers and the GDAL .aux.xml files of the output
; rasters, and the .aux.xml files of the perimeter files).
; ENVI reads a header in place of the values of the TIFF, so a header must not stay next to a
; file that the run did not check.
;
; :Params:
;   run: in, optional, Hash
;-
pro burnmap_perimeter_release, run
  compile_opt idl2, hidden

  if ~isa(run, 'Hash') then return
  burnmap_perimeter_close, run['objects']
  burnmap_perimeter_close, run['outputs']
  if run.HasKey('sidecars') then burnmap_perimeter_delete, run['sidecars']
end

;+
; Records metadata files of the outputs (the ENVI headers and the GDAL .aux.xml file of a raster,
; helper raster_sidecars; the .aux.xml file of a perimeter file) that do not exist now, so that
; the end of a run after an error deletes them (burnmap_perimeter_release). Cancel deletes them
; with the other files of the run.
;
; :Params:
;   run: in, required, Hash
;   files: in, required, List or Array<String>
;-
pro burnmap_perimeter_track_sidecars, run, files
  compile_opt idl2, hidden

  sidecars = run['sidecars']
  foreach file, files do $
    if ~file_test(string(file), /NOEXPAND_PATH) then sidecars.Add, string(file)
end

;+
; The ENVI acquisition time of a raster (ENVIRaster TIME, ACQUISITION, ISO 8601), or '' when
; ENVI has none.
;
; :Returns: String
; :Params:
;   raster: in, required, ENVIRaster
;-
function burnmap_perimeter_time, raster
  compile_opt idl2, hidden

  catch, err
  if (err ne 0) then begin
    catch, /CANCEL
    message, /RESET
    return, ''
  endif
  time = raster.TIME
  if ~obj_valid(time) then return, ''
  acquisition = time.ACQUISITION
  if (n_elements(acquisition) eq 0) then return, ''
  return, strtrim(string(acquisition[0]), 2)
end

;+
; The metadata of a raster as ENVI reads it: a Hash of each tag (lower case) and its value
; (ENVIRaster METADATA), for the helper function check_envi_metadata. A value that is an object
; or a pointer is left out (the bridge to Python takes numbers and texts).
;
; :Returns: Hash
; :Params:
;   raster: in, required, ENVIRaster
;-
function burnmap_perimeter_metadata, raster
  compile_opt idl2, hidden

  found = Hash()
  metadata = raster.METADATA
  foreach tag, metadata.TAGS do begin
    value = metadata[tag]
    type = size(value, /TYPE)
    if (type ne 10 && type ne 11) then found[strlowcase(tag)] = value
  endforeach
  return, found
end

;+
; One date of the run for the helper function output_metadata: the files of the rasters (in
; input order), their ENVI acquisition times (burnmap_perimeter_time), the file of the QA
; raster ('' without one) and the product.
;
; :Returns: Hash
; :Params:
;   rasters: in, required, Array<ENVIRaster>
;   qaRaster: in, optional, ENVIRaster
;   product: in, required, String
;-
function burnmap_perimeter_date_info, rasters, qaRaster, product
  compile_opt idl2, hidden

  uris = List()
  times = List()
  foreach raster, rasters do begin
    uri = raster.URI
    uris.Add, (n_elements(uri) gt 0) ? string(uri) : ''
    times.Add, burnmap_perimeter_time(raster)
  endforeach
  qa = ''
  if isa(qaRaster, 'ENVIRaster') then begin
    uri = qaRaster.URI
    if (n_elements(uri) gt 0) then qa = string(uri)
  endif
  return, Hash('rasters', uris, 'times', times, 'qa', qa, 'product', product)
end

;+
; The MODEL_DATE of the ENVI metadata of a model (ENVIDeepLearningOnnxModel, ENVI 6.3 headless),
; or '' when ENVI gives none.
;
; :Returns: String
; :Params:
;   onnxModel: in, required, ENVIDeepLearningOnnxModel
;-
function burnmap_perimeter_model_date, onnxModel
  compile_opt idl2, hidden

  catch, err
  if (err ne 0) then begin
    catch, /CANCEL
    message, /RESET
    return, ''
  endif
  date = onnxModel.MODEL_DATE
  if (n_elements(date) eq 0) then return, ''
  return, strtrim(string(date[0]), 2)
end

;+
; At the end of a run without an error: closes the intermediate ENVI objects of the run (the
; model input, the model outputs, the rasters before the export, the GeoPackage read-back) and
; deletes the temporary files of the run (burnmap_perimeter_track, /TEMPORARY). The outputs stay
; open: ENVI adds them to the Data Manager. ENVI deletes a temporary file with CLEANUP_ON_EXIT
; only when its session ends, and a run in another ENVI process (Run Task in the Background)
; leaves it in its temporary folder (GUI test), so the routine deletes the files itself.
;
; :Params:
;   run: in, required, Hash
;-
pro burnmap_perimeter_cleanup, run
  compile_opt idl2, hidden

  burnmap_perimeter_close, run['objects']
  burnmap_perimeter_delete, run['temporary']
end

;+
; The spatial reference of a raster, after the checks that IDL can do: a standard map projection
; (not an RPC or pseudo projection) and not rotated. Any CRS that ENVI reads is accepted here: the
; helper sorts it (crs_class: WGS 84 / UTM north, UTM south or another CRS, which the routine
; converts). A raster without an EPSG code must give one through its GeoTIFF
; keys (burnmap_perimeter_epsg).
;
; :Returns: ENVIStandardRasterSpatialRef
; :Params:
;   raster: in, required, ENVIRaster
;-
function burnmap_perimeter_spatial_ref, raster
  compile_opt idl2, hidden

  spatialRef = raster.SPATIALREF
  if ~isa(spatialRef, 'ENVIStandardRasterSpatialRef') then $
    message, 'the raster ' + raster.URI + ' has no standard map projection (no map ' + $
    'information, or an RPC or pseudo projection). The tool needs a map projection that ENVI ' + $
    'can convert, for example WGS 84 / UTM.', /NONAME
  if (spatialRef.ROTATION ne 0) then $
    message, 'the raster ' + raster.URI + ' is rotated. The tool needs a north-up raster.', $
    /NONAME
  return, spatialRef
end
;+
; The EPSG code of a spatial reference or coordinate system: COORD_SYS_CODE, or, when ENVI gives
; no code (0), the code that the helper reads.
; - A raster (URI set): the helper reads the code from the GeoTIFF keys of the file itself and
;   checks that the WKT of ENVI (COORD_SYS_STR) gives the same code (epsg_from_file). ENVI 6.3
;   can give a GeoTIFF without an EPSG code the hemisphere of another such GeoTIFF of the same
;   zone number that the session opened before (seen headless), so the WKT of ENVI alone
;   is not the record. A file that is not a GeoTIFF is refused.
; - A vector (URI not set): the code from the WKT (epsg_from_wkt).
; Without a code, the helper gives one only when the CRS is exactly WGS 84 / UTM north or south
; (326zz or 327zz; crs_plan then uses it, or relabels UTM south); else it stops with a message
; (or, when only ENVI's WKT differs, the message to restart ENVI): ENVI's WKT of such a file can
; be stale, so another CRS without a code is not converted.
;
; :Returns: Long
; :Params:
;   spatialRef: in, required, ENVIStandardRasterSpatialRef or ENVICoordSys
;   helper: in, required, Python
;   cfgPy: in, required, Python
; :Keywords:
;   URI: in, optional, String
;     The file of the raster (ENVIRaster URI).
;-
function burnmap_perimeter_epsg, spatialRef, helper, cfgPy, URI=uri
  compile_opt idl2, hidden

  code = long(spatialRef.COORD_SYS_CODE)
  if (code gt 0) then return, code
  if (n_elements(uri) eq 0) then $
    return, long(helper.epsg_from_wkt(spatialRef.COORD_SYS_STR, cfgPy))
  return, long(helper.epsg_from_file(spatialRef.COORD_SYS_STR, uri, cfgPy))
end

;+
; The CRS guard: checks every raster before the work starts (burnmap_perimeter_spatial_ref,
; burnmap_perimeter_epsg and the helper function crs_class). Stops with an error that names the
; raster. A geographic CRS, Web Mercator, UTM south or another zone is accepted: the routine
; relabels or converts such a raster (crs_plan).
;
; :Params:
;   rasters: in, required, Array<ENVIRaster>
;   cfgPy: in, required, Python
;     The configuration (Python dict).
;   helper: in, required, Python
;-
pro burnmap_perimeter_check_crs, rasters, cfgPy, helper
  compile_opt idl2, hidden

  foreach raster, rasters do begin
    spatialRef = burnmap_perimeter_spatial_ref(raster)
    catch, err
    if (err ne 0) then begin
      catch, /CANCEL
      message, 'the raster ' + raster.URI + ': ' + burnmap_perimeter_message(!error_state.msg), $
        /NONAME
    endif
    void = helper.crs_class(burnmap_perimeter_epsg(spatialRef, helper, cfgPy, URI=raster.URI), $
      cfgPy)
    catch, /CANCEL
  endforeach
end
;+
; The georeference of a raster in the form of the helper: a Hash with epsg (burnmap_perimeter_epsg),
; x0 and y1 (the west and the north edge in metres) and dx and dy (the pixel width and height in
; metres, positive).
;
; :Returns: Hash
; :Params:
;   raster: in, required, ENVIRaster
;   helper: in, required, Python
;   cfgPy: in, required, Python
;-
function burnmap_perimeter_georef, raster, helper, cfgPy
  compile_opt idl2, hidden

  spatialRef = burnmap_perimeter_spatial_ref(raster)
  pixelSize = double(spatialRef.PIXEL_SIZE)
  tieMap = double(spatialRef.TIE_POINT_MAP)
  tiePixel = double(spatialRef.TIE_POINT_PIXEL)
  return, Hash('epsg', burnmap_perimeter_epsg(spatialRef, helper, cfgPy, URI=raster.URI), $
    'x0', tieMap[0] - tiePixel[0] * pixelSize[0], $
    'y1', tieMap[1] + tiePixel[1] * pixelSize[1], $
    'dx', pixelSize[0], 'dy', pixelSize[1])
end

;+
; The facts of one raster for the helper (the raster info of plan_date, find_qa and
; select_bands): the file, the band names, the wavelengths, the pixel size ([dx, dy] in the units
; of the CRS), the ENVI data type, the class names, ENVI's reflectance offset and gain of each band,
; the ENVI acquisition time, the data ignore value (or !null), and the EPSG code (0 without one),
; the WKT and the centre ([x, y] in the CRS) of a standard map projection: the helper compares the
; pixel sizes of rasters in different CRSs in ground metres (_ground_pixel).
;
; :Returns: Hash
; :Params:
;   raster: in, required, ENVIRaster
;-
function burnmap_perimeter_raster_info, raster
  compile_opt idl2, hidden

  metadata = raster.METADATA
  names = metadata.HasTag('band names') ? [metadata['band names']] : !null
  ; Wavelength values in micrometres or nanometres: the helper reads values above 100 as nm.
  wavelengths = metadata.HasTag('wavelength') ? double([metadata['wavelength']]) : !null
  classes = metadata.HasTag('class names') ? [metadata['class names']] : !null
  ; ENVI's SAFE reader gives -0.1 and 1e-4 for a product with the BOA offset (offset rule 1).
  offsets = metadata.HasTag('data reflectance offset values') ? $
    double([metadata['data reflectance offset values']]) : !null
  gains = metadata.HasTag('data reflectance gain values') ? $
    double([metadata['data reflectance gain values']]) : !null
  ignore = metadata.HasTag('data ignore value') ? double(metadata['data ignore value']) : !null
  pixelSize = !null
  epsg = 0L
  wkt = ''
  centre = !null
  spatialRef = raster.SPATIALREF
  if isa(spatialRef, 'ENVIStandardRasterSpatialRef') then begin
    pixelSize = double(spatialRef.PIXEL_SIZE)
    epsg = long(spatialRef.COORD_SYS_CODE)
    wkt = string(spatialRef.COORD_SYS_STR)
    tieMap = double(spatialRef.TIE_POINT_MAP)
    tiePixel = double(spatialRef.TIE_POINT_PIXEL)
    centre = [tieMap[0] + (0.5d * raster.NCOLUMNS - tiePixel[0]) * pixelSize[0], $
      tieMap[1] - (0.5d * raster.NROWS - tiePixel[1]) * pixelSize[1]]
  endif
  return, Hash('uri', raster.URI, 'band_names', names, 'wavelengths_um', wavelengths, $
    'pixel_size', pixelSize, 'data_type', strlowcase(strtrim(string(raster.DATA_TYPE), 2)), $
    'class_names', classes, 'reflectance_offsets', offsets, 'reflectance_gains', gains, $
    'time', burnmap_perimeter_time(raster), 'nodata', ignore, 'epsg', epsg, 'crs_wkt', wkt, $
    'centre', centre)
end

;+
; The raster info of each raster (burnmap_perimeter_raster_info), in input order: the indices of
; the helper results refer to this order.
;
; :Returns: List of Hash
; :Params:
;   rasters: in, required, Array<ENVIRaster> or List
;-
function burnmap_perimeter_raster_infos, rasters
  compile_opt idl2, hidden

  info = List()
  foreach raster, rasters do info.Add, burnmap_perimeter_raster_info(raster)
  return, info
end

;+
; The ENVI acquisition time of each raster (burnmap_perimeter_time), in input order, for the
; helper function decide_date.
;
; :Returns: List of String
; :Params:
;   rasters: in, required, Array<ENVIRaster>
;-
function burnmap_perimeter_times, rasters
  compile_opt idl2, hidden

  times = List()
  foreach raster, rasters do times.Add, burnmap_perimeter_time(raster)
  return, times
end

;+
; A keyword value for a Hash: the value, or !null when the keyword is not set.
;
; :Returns: the value or !null
; :Params:
;   value: in, optional
;-
function burnmap_perimeter_value, value
  compile_opt idl2, hidden

  return, (n_elements(value) gt 0) ? value : !null
end
;+
; The raster index and the band index of each role, from the result of select_bands.
;
; :Params:
;   pairs: in, required, List
;     [[raster index, band index], ...] in role order.
;   rasterIndex: out, required, Array<Long>
;   bandIndex: out, required, Array<Long>
;-
pro burnmap_perimeter_split_pairs, pairs, rasterIndex, bandIndex
  compile_opt idl2, hidden

  rasterIndex = lonarr(n_elements(pairs))
  bandIndex = lonarr(n_elements(pairs))
  foreach pair, pairs, i do begin
    rasterIndex[i] = pair[0]
    bandIndex[i] = pair[1]
  endforeach
end

;+
; The footprint of a raster in its own CRS: west, south, east and north edge, in the units of the
; CRS (metres, or degrees for a geographic CRS).
;
; :Returns: Hash
; :Params:
;   source: in, required, Hash
;     The georeference of the raster (burnmap_perimeter_georef).
;   raster: in, required, ENVIRaster
;-
function burnmap_perimeter_footprint, source, raster
  compile_opt idl2, hidden

  return, Hash('west', source['x0'], 'north', source['y1'], $
    'east', source['x0'] + raster.NCOLUMNS * source['dx'], $
    'south', source['y1'] - raster.NROWS * source['dy'])
end

;+
; Converts map coordinates from one coordinate system to another (ENVICoordSys::ConvertMapToMap,
; ENVI 6.3: the result has the dimensions of the input). A geographic CRS has x = longitude and
; y = latitude in degrees. A point outside the area of a CRS gives a value that is not finite; the
; helper leaves it out.
;
; :Params:
;   x: in, required, Array<Double>
;   y: in, required, Array<Double>
;   source: in, required, ENVICoordSys
;   target: in, required, ENVICoordSys
;   outX: out, Array<Double>
;   outY: out, Array<Double>
;-
pro burnmap_perimeter_convert, x, y, source, target, outX, outY
  compile_opt idl2, hidden

  source.ConvertMapToMap, x, y, outX, outY, target
  if (size(x, /N_DIMENSIONS) gt 0) then begin
    dims = size(x, /DIMENSIONS)
    outX = reform(double(outX), dims)
    outY = reform(double(outY), dims)
  endif
end

;+
; The longitude and latitude box (degrees) of a footprint, for the helper function crs_plan: the
; edge points of the footprint (helper densify_footprint) converted to WGS 84 longitude and
; latitude (the EPSG code of geojson_epsg), then their box (footprint_from_points).
;
; :Returns: Hash
; :Params:
;   footprint: in, required, Hash
;   epsg: in, required, Long
;     The EPSG code of the CRS of the footprint.
;   helper: in, required, Python
;   cfgPy: in, required, Python
;-
function burnmap_perimeter_lonlat, footprint, epsg, helper, cfgPy
  compile_opt idl2, hidden

  lonlatEpsg = long(helper.geojson_epsg(cfgPy))
  points = helper.densify_footprint(footprint, cfgPy)
  burnmap_perimeter_convert, points['x'], points['y'], ENVICoordSys(COORD_SYS_CODE=epsg), $
    ENVICoordSys(COORD_SYS_CODE=lonlatEpsg), x, y
  return, helper.footprint_from_points(x, y, lonlatEpsg)
end

;+
; The footprint of a raster in the grid CRS, for target_grid: native (the grid CRS: the
; footprint), relabel (UTM south of the grid zone: northing - 10,000,000 m, helper relabel_south)
; or convert (the edge points converted to the grid CRS, then their box).
;
; :Returns: Hash
; :Params:
;   footprint: in, required, Hash
;     In the CRS of the raster.
;   epsg: in, required, Long
;     The EPSG code of the raster.
;   mode: in, required, String
;     'native', 'relabel' or 'convert' (helper crs_plan).
;   gridEpsg: in, required, Long
;   helper: in, required, Python
;   cfgPy: in, required, Python
;-
function burnmap_perimeter_grid_footprint, footprint, epsg, mode, gridEpsg, helper, cfgPy
  compile_opt idl2, hidden

  case mode of
    'native': return, Hash('epsg', epsg) + footprint
    'relabel': return, helper.relabel_south(Hash('epsg', epsg) + footprint, cfgPy)
    'convert': begin
      points = helper.densify_footprint(footprint, cfgPy)
      burnmap_perimeter_convert, points['x'], points['y'], ENVICoordSys(COORD_SYS_CODE=epsg), $
        ENVICoordSys(COORD_SYS_CODE=gridEpsg), x, y
      return, helper.footprint_from_points(x, y, gridEpsg)
    end
    else: message, 'the helper gave the unknown CRS mode "' + mode + '".', /NONAME
  endcase
end

;+
; One CRS record of the helper function crs_plan for a raster (EPSG code, footprint in its own
; CRS and, for a CRS that is not UTM, its longitude and latitude box), and the facts of the
; raster that the routine needs after crs_plan. Stops with an error that names the raster.
;
; :Params:
;   records: in, required, List
;     The record goes here.
;   entries: in, required, List
;     Hash('date', 'role', 'index', 'epsg', 'footprint') goes here, in the order of records.
;   raster: in, required, ENVIRaster
;   date: in, required, String
;   role: in, required, String
;     'bands' or 'qa'.
;   index: in, required, Long
;     The raster index in the input rasters of the date (-1 for the QA raster).
;   helper: in, required, Python
;   cfgPy: in, required, Python
;-
pro burnmap_perimeter_add_record, records, entries, raster, date, role, index, helper, cfgPy
  compile_opt idl2, hidden

  catch, err
  if (err ne 0) then begin
    catch, /CANCEL
    message, 'the raster ' + raster.URI + ': ' + burnmap_perimeter_message(!error_state.msg), $
      /NONAME
  endif
  source = burnmap_perimeter_georef(raster, helper, cfgPy)
  footprint = burnmap_perimeter_footprint(source, raster)
  record = Hash('date', date, 'role', role, 'uri', raster.URI, 'epsg', source['epsg'], $
    'footprint', footprint)
  if (helper.crs_class(source['epsg'], cfgPy) eq 'other') then $
    record['lonlat'] = burnmap_perimeter_lonlat(footprint, source['epsg'], helper, cfgPy)
  catch, /CANCEL
  records.Add, record
  entries.Add, Hash('date', date, 'role', role, 'index', index, 'epsg', source['epsg'], $
    'footprint', footprint)
end
;+
; True for an array of an integer type (byte, int, uint, long, ulong, long64, ulong64).
;
; :Returns: Byte
; :Params:
;   data: in, required, Array
;-
function burnmap_perimeter_is_integer, data
  compile_opt idl2, hidden

  return, total(size(data, /TYPE) eq [1, 2, 3, 12, 13, 14, 15]) gt 0
end

;+
; The selected bands of one date on the model grid: Long [columns, rows, roles] in role order
; (DN). The selected bands of one raster are read and averaged together, so a source pixel that
; is nodata in one of them is left out of the mean of all of them. The nodata values of a raster
; are dn_nodata and its ENVI data ignore value (helper raster_nodata).
;
; Each raster goes by its CRS mode (helper crs_plan):
; - native and relabel: the bands as read (prepare_dn: integer bands are used as read; floating
;   reflectance becomes DN), then the area average (average_to_grid). relabel uses the
;   georeference relabelled to UTM north.
; - convert: row strips of the grid (subgrid_strips, about 2 million sub-pixels each, so the
;   memory stays bounded). For each strip: the centres of its sub-grid pixels (res_m / subgrid_k)
;   converted to the CRS of the raster (ENVICoordSys::ConvertMapToMap), the window of the raster
;   that holds them (source_window, GetData SUB_RECT), then nearest neighbour on the sub-grid and
;   the area average of the sub-pixels (regrid_strip; nodata left out). Never bilinear or cubic.
;   Each strip sends a progress message, so that a Cancel stops the conversion within one strip.
;
; Memory: a Python dict of numpy arrays that comes back to IDL as a Hash keeps its arrays in
; IDL's Python for the rest of the session (measured: about 32 MB for each strip of grid_points).
; So every helper call here that returns a dict of arrays uses /WRAP and reads the items one by
; one (no growth measured), and plain arrays come back as they are.
;
; :Returns: Array<Long>
; :Params:
;   rasters: in, required, Array<ENVIRaster>
;   plan: in, required, Hash
;     The plan of the date (helper plan_date) as IDL values.
;   modes: in, required, Hash
;     Raster index -> CRS mode ('native', 'relabel' or 'convert').
;   grid: in, required, Hash
;     The grid as IDL values.
;   gridPy: in, required, Python
;     The same grid as the Python dict of target_grid, for the helper.
;   cfg: in, required, Hash
;   cfgPy: in, required, Python
;   helper: in, required, Python
; :Keywords:
;   STATES: out, optional, List
;     Hash('state', 'negative') of each prepare_dn and regrid_strip of the date (decide_date).
;   RUN: in, optional, Hash
;     The run of the task routine (progress messages and Cancel). Not set: no messages.
;   PROGRESS: in, optional, List
;     [text, first percent, last percent] of the progress messages of the strips.
;-
function burnmap_perimeter_date_image, rasters, plan, modes, grid, gridPy, cfg, cfgPy, helper, $
  STATES=states, RUN=run, PROGRESS=progress
  compile_opt idl2, hidden

  burnmap_perimeter_split_pairs, plan['pairs'], rasterIndex, bandIndex
  ; A grid pixel that no strip fills (a converted raster that does not cover it) is dn_nodata_out.
  image = make_array(grid['width'], grid['height'], n_elements(rasterIndex), /LONG, $
    VALUE=cfg['dn_nodata_out'])
  states = List()
  strips = !null
  used = rasterIndex[uniq(rasterIndex, sort(rasterIndex))]
  nConvert = 0L
  foreach r, used do if (modes[long(r)] eq 'convert') then nConvert++
  done = 0L
  foreach r, used do begin
    roles = where(rasterIndex eq r)
    roles = roles[sort(bandIndex[roles])]
    bands = bandIndex[roles]
    raster = rasters[r]
    source = burnmap_perimeter_georef(raster, helper, cfgPy)
    metadata = raster.METADATA
    ignore = metadata.HasTag('data ignore value') ? double(metadata['data ignore value']) : !null
    nodata = helper.raster_nodata(ignore, cfgPy)
    mode = modes[long(r)]
    if (mode ne 'convert') then begin
      if (mode eq 'relabel') then source = helper.relabel_south(source, cfgPy)
      data = raster.GetData(BANDS=bands, INTERLEAVE='bsq')
      prepPy = helper.prepare_dn(data, cfgPy, !null, nodata, /WRAP)
      states.Add, Hash('state', prepPy['state'], 'negative', prepPy['negative'])
      ; Integer DN as read keep the nodata values of the raster; prepare_dn gives floating
      ; bands as DN with dn_nodata_out at every nodata pixel.
      averageNodata = nodata
      if ~burnmap_perimeter_is_integer(data) then begin
        data = prepPy['data']
        averageNodata = cfg['dn_nodata']
      endif
      prepPy = !null
      averaged = helper.average_to_grid(data, source, gridPy, averageNodata, $
        cfg['dn_nodata_out'])
      data = !null
      averaged = reform(averaged, grid['width'], grid['height'], n_elements(roles))
      foreach role, roles, k do image[*, *, role] = averaged[*, *, k]
      continue
    endif
    if ~isa(strips, 'List') then strips = helper.subgrid_strips(gridPy, cfgPy)
    gridCs = ENVICoordSys(COORD_SYS_CODE=grid['epsg'])
    rasterCs = ENVICoordSys(COORD_SYS_CODE=source['epsg'])
    state = !null
    nStrips = strips.Count()
    foreach strip, strips, i do begin
      if isa(run, 'Hash') && (n_elements(progress) eq 3) then begin
        fraction = double(done * nStrips + i) / (nConvert * nStrips)
        burnmap_perimeter_progress, run, progress[0], $
          long(progress[1] + fraction * (progress[2] - progress[1]))
      endif
      pointsPy = helper.grid_points(strip['subgrid'], /WRAP)
      burnmap_perimeter_convert, pointsPy['x'], pointsPy['y'], gridCs, rasterCs, x, y
      pointsPy = !null
      window = helper.source_window(source, x, y, raster.NCOLUMNS, raster.NROWS)
      if ~isa(window, 'Hash') then continue  ; the strip stays dn_nodata_out
      data = raster.GetData(BANDS=bands, SUB_RECT=window['sub_rect'], INTERLEAVE='bsq')
      outPy = helper.regrid_strip(data, source, window, x, y, strip, cfgPy, state, nodata, /WRAP)
      data = !null
      state = outPy['state']
      states.Add, Hash('state', state, 'negative', outPy['negative'])
      block = reform(outPy['data'], grid['width'], strip['rows'], n_elements(roles))
      outPy = !null
      last = strip['row0'] + strip['rows'] - 1
      foreach role, roles, k do image[*, strip['row0']:last, role] = block[*, *, k]
      block = !null
    endforeach
    done++
  endforeach
  return, image
end
;+
; One band of a QA raster on the model grid by nearest neighbour (QA values are classes: never
; averaged, bilinear or cubic). `band` is the band that find_qa chose: the only band of a QA
; raster, or the band named SCL or Fmask of a multi-band raster (for example band 7 of a
; field-test stack). native and relabel: nearest_to_grid. convert: the grid
; pixel centres of each row strip converted to the CRS of the raster, then the source pixel that
; holds each centre (sample_nearest; grid_points with /WRAP, see burnmap_perimeter_date_image). A
; grid pixel outside the raster gets the value that the cloud rule of the QA type masks (helper
; qa_outside: SCL class 0, the Fmask fill), so that it is never clear (for example a given QA
; raster that does not cover the grid). Each strip sends a progress message (Cancel).
;
; :Returns: Array
; :Params:
;   qaRaster: in, required, ENVIRaster
;   band: in, required, Long
;   mode: in, required, String
;     'native', 'relabel' or 'convert' (helper crs_plan).
;   grid: in, required, Hash
;   gridPy: in, required, Python
;     The grid as the Python dict of target_grid.
;   cfg: in, required, Hash
;   cfgPy: in, required, Python
;   helper: in, required, Python
; :Keywords:
;   QA_TYPE: in, required, String
;     'scl' or 'fmask' (find_qa): the type of the QA layer.
;   RUN: in, optional, Hash
;     The run of the task routine (progress messages and Cancel). Not set: no messages.
;   PROGRESS: in, optional, List
;     [text, first percent, last percent] of the progress messages of the strips.
;-
function burnmap_perimeter_qa_grid, qaRaster, band, mode, grid, gridPy, cfg, cfgPy, helper, $
  QA_TYPE=qaType, RUN=run, PROGRESS=progress
  compile_opt idl2, hidden

  if (band lt 0 || band ge qaRaster.NBANDS) then $
    message, 'the QA raster ' + qaRaster.URI + ' has no band ' + strtrim(band + 1, 2) + '.', $
    /NONAME
  if (n_elements(qaType) eq 0) then message, 'the QA type of ' + qaRaster.URI + ' is not set.', $
    /NONAME
  fill = helper.qa_outside(qaType, cfgPy)
  source = burnmap_perimeter_georef(qaRaster, helper, cfgPy)
  if (mode ne 'convert') then begin
    if (mode eq 'relabel') then source = helper.relabel_south(source, cfgPy)
    data = qaRaster.GetData(BANDS=[band], INTERLEAVE='bsq')
    return, helper.nearest_to_grid(data, source, gridPy, fill)
  endif
  sample = qaRaster.GetData(BANDS=[band], SUB_RECT=[0, 0, 0, 0])
  qa = make_array(grid['width'], grid['height'], TYPE=size(sample, /TYPE), VALUE=fill)
  gridCs = ENVICoordSys(COORD_SYS_CODE=grid['epsg'])
  rasterCs = ENVICoordSys(COORD_SYS_CODE=source['epsg'])
  strips = helper.subgrid_strips(gridPy, cfgPy)
  nStrips = strips.Count()
  foreach strip, strips, i do begin
    if isa(run, 'Hash') && (n_elements(progress) eq 3) then $
      burnmap_perimeter_progress, run, progress[0], $
      long(progress[1] + (double(i) / nStrips) * (progress[2] - progress[1]))
    pointsPy = helper.grid_points(strip['grid'], /WRAP)
    burnmap_perimeter_convert, pointsPy['x'], pointsPy['y'], gridCs, rasterCs, x, y
    pointsPy = !null
    window = helper.source_window(source, x, y, qaRaster.NCOLUMNS, qaRaster.NROWS)
    if ~isa(window, 'Hash') then continue
    data = qaRaster.GetData(BANDS=[band], SUB_RECT=window['sub_rect'], INTERLEAVE='bsq')
    values = helper.sample_nearest(data, source, window, x, y, fill)
    last = strip['row0'] + strip['rows'] - 1
    qa[*, strip['row0']:last] = reform(values, grid['width'], strip['rows'])
  endforeach
  return, qa
end

;+
; Opens a file with ENVI::OpenRaster (a SAFE opened by MTD_MSIL2A.xml gives several rasters) and
; records each raster that was not open before (not in ENVI's Data Manager and not one of `keep`)
; as an intermediate object of the run, so that the end of the run closes it. A raster that the
; user had open stays open.
;
; :Returns: Array<ENVIRaster>
; :Params:
;   e: in, required, ENVI
;   uri: in, required, String
;   run: in, optional, Hash
;     Without it (the dialog), nothing is recorded.
;   keep: in, optional, Array<ENVIRaster>
;     The input rasters of the task.
;-
function burnmap_perimeter_open, e, uri, run, keep
  compile_opt idl2, hidden

  known = List()
  before = e.Data.Get(/RASTER)
  if (n_elements(before) gt 0) then known.Add, before, /EXTRACT
  if (n_elements(keep) gt 0) then known.Add, keep, /EXTRACT
  opened = e.OpenRaster(uri)
  if isa(run, 'Hash') then begin
    objects = run['objects']
    foreach raster, opened do begin
      isKnown = 0b
      foreach item, known do if (item eq raster) then isKnown = 1b
      if ~isKnown then objects.Add, raster
    endforeach
  endif
  return, opened
end

;+
; Everything that the tool finds about one date before it reads pixels (helper plan_date): the
; product kind, the bands, the offset metadata and the QA layer. The input rasters of a
; Sentinel-2 product opened by MTD_MSIL2A.xml (helper product_uris) are opened again, so that
; find_qa sees the scene classification raster of the product (rule 2).
;
; :Returns: Python
;   The plan (Python dict).
; :Params:
;   e: in, required, ENVI
;   rasters: in, required, Array<ENVIRaster>
;   qaRaster: in, optional, ENVIRaster
;     The QA raster of the task.
;   product: in, required, String
;   date: in, required, String
;   helper: in, required, Python
;   cfgPy: in, required, Python
;   optionsPy: in, optional, Python
;     The Advanced options (run_options).
;   run: in, optional, Hash
; :Keywords:
;   PRODUCTS: out, optional, List
;     The rasters of the products (the list that find_qa "product" indexes).
;   SEARCH_QA: in, optional, Boolean
;     Set it to open the products (the QA search runs; not when the cloud mask is set).
;-
function burnmap_perimeter_plan, e, rasters, qaRaster, product, date, helper, cfgPy, optionsPy, $
  run, PRODUCTS=products, SEARCH_QA=searchQa
  compile_opt idl2, hidden

  infos = burnmap_perimeter_raster_infos(rasters)
  qaInfo = isa(qaRaster, 'ENVIRaster') ? burnmap_perimeter_raster_info(qaRaster) : !null
  products = List()
  if keyword_set(searchQa) then begin
    foreach uri, helper.product_uris(infos) do $
      products.Add, burnmap_perimeter_open(e, uri, run, rasters), /EXTRACT
  endif
  productInfos = (products.Count() gt 0) ? burnmap_perimeter_raster_infos(products) : !null
  return, helper.plan_date(infos, product, cfgPy, date, qaInfo, productInfos, optionsPy, /WRAP)
end

;+
; The QA raster that the plan of a date names (find_qa): the QA raster of the task ("manual"), an
; input raster ("input": for example the field-test stack, band SCL), a raster of the product
; ("product": ENVI's SCL raster of a SAFE) or a file next to the inputs ("file": opened here and
; recorded as an object of the run). !null when the plan has none.
;
; :Returns: ENVIRaster or !null
; :Params:
;   plan: in, required, Hash
;   rasters: in, required, Array<ENVIRaster>
;   qaRaster: in, optional, ENVIRaster
;   products: in, required, List
;   e: in, required, ENVI
;   run: in, optional, Hash
; :Keywords:
;   BAND: out, optional, Long
;     The band to read (0 first).
;-
function burnmap_perimeter_qa_raster, plan, rasters, qaRaster, products, e, run, BAND=band
  compile_opt idl2, hidden

  band = 0L
  qa = plan['qa']
  if (qa['rule'] eq 'none') then return, !null
  band = long(qa['band'])
  case qa['source'] of
    'manual': return, qaRaster
    'input': return, rasters[qa['raster']]
    'product': return, products[qa['raster']]
    'file': return, (burnmap_perimeter_open(e, qa['uri'], run, rasters))[0]
    else: message, 'the helper gave the unknown QA source "' + string(qa['source']) + '".', $
      /NONAME
  endcase
end

;+
; Writes warnings of the helper (plan_date, decide_date) to the IDL output and to the ENVI log
; (ENVI::LogMessage: the LOG_FILE of the session, when one is set). The output metadata records
; them too (item "warnings").
;
; :Params:
;   e: in, required, ENVI
;   texts: in, required, List
;-
pro burnmap_perimeter_warn, e, texts
  compile_opt idl2, hidden

  foreach text, texts do begin
    line = 'Warning: ' + string(text)
    print, line
    e.LogMessage, line, ERROR=err
  endforeach
end

;+
; Loads the Python helper burnmap_envi.py of the task folder in IDL's embedded Python. The task
; folder goes first on sys.path (set as an attribute of the sys module, so the path is never
; parsed as Python code). The reload loads the installed copy also when an earlier version of the
; module is in this session. IDL keeps only about 1000 characters of a Python error, and a
; traceback can be longer: with sys.tracebacklimit 0, Python gives only the exception text. The
; old value comes back with burnmap_perimeter_restore_limit (pySys, hadLimit and oldLimit are
; set as soon as they are known, also when an error follows).
;
; :Returns: Python
;   The module burnmap_envi.
; :Params:
;   taskDir: in, required, String
;   pySys: out, Python
;   hadLimit: out, Boolean
;   oldLimit: out, Long
;-
function burnmap_perimeter_helper, taskDir, pySys, hadLimit, oldLimit
  compile_opt idl2, hidden

  pySys = Python.Import('sys')
  hadLimit = (Python.Import('builtins')).hasattr(pySys, 'tracebacklimit')
  if hadLimit then oldLimit = pySys.tracebacklimit
  pySys.tracebacklimit = 0
  searchPath = List(taskDir)
  foreach folder, pySys.path do $
    if (burnmap_perimeter_path_key(folder) ne burnmap_perimeter_path_key(taskDir)) then $
    searchPath.Add, folder
  pySys.path = searchPath
  importlib = Python.Import('importlib')
  helper = importlib.reload(Python.Import('burnmap_envi'))
  if (burnmap_perimeter_path_key(file_dirname(helper.__file__)) ne $
    burnmap_perimeter_path_key(taskDir)) then $
    message, 'Python loaded burnmap_envi from ' + helper.__file__ + ', not from ' + taskDir + $
    '.', /NONAME
  return, helper
end

;+
; The QA layer that the task finds for one date, for the dialog: the CALLBACK_FUNCTION of the
; raster and product fields (burnmap_perimeter_ui_qa_callback of the Toolbox extension) calls it
; after the user changes a field. The same search as the task routine (plan_date with no QA
; raster of the task): the product kind, the bands and find_qa. A raster of a product or a file
; that it opens stays open (ENVI adds it to the Data Manager); the QA field then holds it.
;
; :Returns: Hash
;   'raster' (ENVIRaster, or !null when there is none or an error came), 'band' (Long), 'rule'
;   (find_qa), 'text' (the base name and band, and how it was found) and 'error' ('' or the
;   message of the error that stopped the search). It never stops with an error.
; :Params:
;   rasters: in, required, Array<ENVIRaster>
;   product: in, optional, String
;     The value of the product field (a label or a key; empty: default_product). The product
;     gives the QA layer type that the search accepts (SCL or Fmask).
;   prefix: in, required, String
;     'PRE' or 'POST': the parameter names of the date.
;-
function burnmap_perimeter_dialog_qa, rasters, product, prefix
  compile_opt idl2, hidden

  catch, err
  if (err ne 0) then begin
    catch, /CANCEL
    text = burnmap_perimeter_message(!error_state.msg)
    burnmap_perimeter_restore_limit, pySys, hadLimit, oldLimit
    message, /RESET
    return, Hash('raster', !null, 'band', 0L, 'rule', '', 'text', '', 'error', text)
  endif
  e = ENVI(/CURRENT)
  taskDir = file_dirname(routine_filepath('burnmap_perimeter'))
  configFile = filepath('burnmap_envi.json', ROOT_DIR=taskDir)
  helper = burnmap_perimeter_helper(taskDir, pySys, hadLimit, oldLimit)
  ; The callback runs after each change of a field: only the items that it needs come to IDL
  ; (a whole dict that IDL converts to a Hash stays in IDL's Python).
  cfgPy = helper.load_config(configFile, /WRAP)
  dates = (cfgPy['dates']).ToArray()
  date = (strupcase(prefix) eq 'POST') ? dates[1] : dates[0]
  name = (n_elements(product) gt 0) ? strtrim(string(product[0]), 2) : ''
  if (name eq '') then name = string(cfgPy['default_product'])
  planPy = burnmap_perimeter_plan(e, rasters, !null, name, date, helper, cfgPy, !null, !null, $
    PRODUCTS=products, /SEARCH_QA)
  plan = Hash('qa', planPy['qa'])
  raster = burnmap_perimeter_qa_raster(plan, rasters, !null, products, e, !null, BAND=band)
  qa = plan['qa']
  burnmap_perimeter_restore_limit, pySys, hadLimit, oldLimit
  return, Hash('raster', raster, 'band', band, 'rule', qa['rule'], 'text', qa['text'], $
    'error', '')
end
;+
; An output path: the URI that the user gave, or a temporary file in ENVI's temporary folder when
; the URI is not set, empty or '*'. The helper checks a URI that the user gave
; (check_output_uri): an existing file is refused, and with /EXTENSION_RULE a name without the
; extension of the format. ENVI does not add the auto_extension of the task to a URI that the
; user gave, and ENVI opens a vector file (the GeoPackage, the GeoJSON) only by its extension.
;
; The task sets the raster URIs itself when they are not set (uri_param), so the temporary name
; here is for the perimeter files and for direct IDL calls. A temporary file that an output
; object points to must stay after the ENVI session: a run in another ENVI process (Run Task in
; the Background, taskengine) gives the object to the caller by its file, and that process
; deletes its session folder when it ends. A temporary file that no output points to gets
; /CLEANUP_ON_EXIT: it goes to the session folder, and ENVI deletes it when the session ends.
;
; :Returns: String
; :Params:
;   e: in, required, ENVI
;   uri: in, optional, String
;   extension: in, required, String
;     The file extension of the format, for example 'tif' or 'gpkg'.
;   helper: in, required, Python
; :Keywords:
;   EXTENSION_RULE: in, optional, Boolean
;     Set it to refuse a URI that does not end in .<extension>.
;   CLEANUP_ON_EXIT: in, optional, Boolean
;     Set it for a file that no output object points to. A temporary name is then in ENVI's
;     session folder (ENVI::GetTemporaryFilename, /CLEANUP_ON_EXIT).
;   TEMPORARY: out, optional, Boolean
;     1 when the result is a temporary name (the URI was not set, empty or '*'), else 0.
;   RASTER: in, optional, Boolean
;     Set it for an output raster: its metadata files (the ENVI headers <stem>.hdr and
;     <name>.hdr, the GDAL <name>.aux.xml) must not exist (helper check_raster_sidecars), also
;     for a temporary name. An old header would replace the values of the new file in ENVI.
;   VECTOR: in, optional, Boolean
;     Set it for an output vector file (the perimeter files): its GDAL file <name>.aux.xml must
;     not exist (helper check_vector_sidecars), also for a temporary name. GDAL would read its
;     old metadata with the new file.
;   SIDECARS: out, optional, Array<String>
;     With /RASTER or /VECTOR, the paths of these metadata files.
;-
function burnmap_perimeter_output_uri, e, uri, extension, helper, EXTENSION_RULE=rule, $
  CLEANUP_ON_EXIT=cleanup, TEMPORARY=temporary, RASTER=raster, VECTOR=vector, SIDECARS=sidecars
  compile_opt idl2, hidden

  temporary = 1b
  sidecars = !null
  given = (n_elements(uri) gt 0) ? strtrim(uri, 2) : ''
  if (given eq '' || given eq '*') then begin
    if keyword_set(cleanup) then begin
      path = e.GetTemporaryFilename(extension, /CLEANUP_ON_EXIT)
    endif else path = e.GetTemporaryFilename(extension)
  endif else begin
    temporary = 0b
    path = string(helper.check_output_uri(uri, keyword_set(rule) ? extension : ''))
  endelse
  if keyword_set(raster) || keyword_set(vector) then begin
    found = keyword_set(raster) ? helper.check_raster_sidecars(path) : $
      helper.check_vector_sidecars(path)
    sidecars = strarr(n_elements(found))
    foreach file, found, i do sidecars[i] = string(file)
  endif
  return, path
end

;+
; The installed model that MODEL selects, as an ENVIDeepLearningOnnxModel. The helper finds the
; entry (model_entry: a key or a label of models in burnmap_envi.json; not set or empty:
; default_model). The model file is in the task folder.
;
; :Returns: ENVIDeepLearningOnnxModel
; :Params:
;   model: in, optional, String
;   taskDir: in, required, String
;   helper: in, required, Python
;   cfgPy: in, required, Python
; :Keywords:
;   LABEL: out, optional, String
;     The label of the model (the text of the drop-down list), for the output metadata.
;-
function burnmap_perimeter_model, model, taskDir, helper, cfgPy, LABEL=label
  compile_opt idl2, hidden

  name = ''
  if (n_elements(model) gt 0) then name = strtrim(string(model[0]), 2)
  entry = helper.model_entry(name, cfgPy)
  label = string(entry['label'])
  file = filepath(entry['file'], ROOT_DIR=taskDir)
  if ~file_test(file, /REGULAR) then $
    message, 'the file ' + file + ' of the model "' + entry['label'] + '" is missing. ' + $
    'Install the tool again with the model (uv run python -m burnmap.envi.deploy --model ' + $
    '<file>).', /NONAME
  return, ENVIDeepLearningOnnxModel(file)
end

;+
; Checks that the model has the tile and the tile overlap of the pad: IMAGE_WIDTH and
; IMAGE_HEIGHT equal to tile_px, TILE_OVERLAP equal to tile_overlap_px of burnmap_envi.json (in
; pixels). ENVIDeepLearningOnnxModel gives these properties from the ENVI metadata of the model
; file (ENVI 6.3 headless). With other values, the pad (step 6) does not give the tile
; rule of the pipeline, and the run would still succeed. burnmap.envi.deploy makes the same check
; on the installed models; this one also covers INPUT_MODEL. Stops with an error when one differs.
;
; :Params:
;   onnxModel: in, required, ENVIDeepLearningOnnxModel
;   cfg: in, required, Hash
;     burnmap_envi.json (keys tile_px and tile_overlap_px).
;-
pro burnmap_perimeter_check_model, onnxModel, cfg
  compile_opt idl2, hidden

  tile = cfg['tile_px']
  overlap = cfg['tile_overlap_px']
  width = onnxModel.IMAGE_WIDTH
  height = onnxModel.IMAGE_HEIGHT
  modelOverlap = onnxModel.TILE_OVERLAP
  if (width ne tile || height ne tile || modelOverlap ne overlap) then $
    message, 'the model ' + onnxModel.URI + ' has a tile of ' + strtrim(width, 2) + ' x ' + $
    strtrim(height, 2) + ' px and a tile overlap of ' + strtrim(modelOverlap, 2) + ' px. ' + $
    'The tool pads the model input for a tile of ' + strtrim(tile, 2) + ' x ' + $
    strtrim(tile, 2) + ' px and an overlap of ' + strtrim(overlap, 2) + ' px ' + $
    '(burnmap_envi.json tile_px and tile_overlap_px). Use an AgniLine model with these values.', $
    /NONAME
end

;+
; The choice string of a task parameter for a value of burnmap_envi.json. The match ignores the
; case. It compares the value with the label that ENVI shows (for example "Nearest Neighbor") and
; with the value that ENVI gives to the routine (for example "NEAREST", the GDAL name). The task
; definition (Dehydrate) holds both. The result is the label, because ENVI checks the label.
;
; :Returns: String
; :Params:
;   task: in, required, ENVITask
;   name: in, required, String
;     The parameter name, for example 'RESAMPLING_TYPE'.
;   value: in, required, String
;-
function burnmap_perimeter_choice, task, name, value
  compile_opt idl2, hidden

  want = strlowcase(strtrim(string(value), 2))
  shown = List()
  foreach param, (task.Dehydrate())['parameters'] do begin
    if (strupcase(param['name']) ne strupcase(name)) then continue
    if ~param.HasKey('choice_list') then break
    choices = param['choice_list']
    if isa(choices, 'Hash') then begin
      foreach code, choices, label do begin
        shown.Add, label + ' (' + code + ')'
        if (strlowcase(label) eq want || strlowcase(code) eq want) then return, label
      endforeach
    endif else begin
      foreach label, choices do begin
        shown.Add, label
        if (strlowcase(label) eq want) then return, label
      endforeach
    endelse
  endforeach
  found = (shown.Count() gt 0) ? strjoin(shown.ToArray(), ', ') : 'none'
  message, 'the task ' + task.NAME + ' has no ' + name + ' choice "' + $
    strtrim(string(value), 2) + '" (choices: ' + found + '). Check "cog" in burnmap_envi.json.', $
    /NONAME
end

;+
; Reads a raster back and checks it against the model grid: CRS, pixel size, upper-left corner,
; size, number of bands, data type and the data ignore value (nodata). Optional: the pixel values
; and the TIFF tile size. Stops with an error when one differs.
;
; :Params:
;   raster: in, required, ENVIRaster
;     The raster as read from the file (ENVI::OpenRaster).
;   grid: in, required, Hash
;   dataType: in, required, String
;     The ENVI data type name, for example 'byte', 'float' or 'long'.
;   nBands: in, required, Long
;   helper: in, required, Python
;   cfgPy: in, required, Python
; :Keywords:
;   NODATA: in, optional, Number
;     The data ignore value that the file must have. If not set, the file must have none.
;   DATA: in, optional, Array
;     The pixel values that were written, [columns, rows] (one band).
;   BLOCKSIZE: in, optional, Long
;     The tile width and height of the TIFF file in pixels.
;-
pro burnmap_perimeter_check_output, raster, grid, dataType, nBands, helper, cfgPy, $
  NODATA=nodata, DATA=data, BLOCKSIZE=blocksize
  compile_opt idl2, hidden

  source = burnmap_perimeter_georef(raster, helper, cfgPy)
  problems = List()
  if (source['epsg'] ne grid['epsg']) then $
    problems.Add, 'EPSG ' + strtrim(source['epsg'], 2) + ' (need ' + strtrim(grid['epsg'], 2) + ')'
  if (source['dx'] ne grid['res'] || source['dy'] ne grid['res']) then $
    problems.Add, 'pixel size ' + strjoin(strtrim([source['dx'], source['dy']], 2), ' x ') + $
    ' m (need ' + strtrim(grid['res'], 2) + ' m)'
  if (source['x0'] ne grid['x0'] || source['y1'] ne grid['y1']) then $
    problems.Add, 'upper-left corner ' + $
    strjoin(string([source['x0'], source['y1']], FORMAT='(F0.3)'), ', ') + ' m (need ' + $
    strjoin(string([grid['x0'], grid['y1']], FORMAT='(F0.3)'), ', ') + ' m)'
  if (raster.NCOLUMNS ne grid['width'] || raster.NROWS ne grid['height']) then $
    problems.Add, 'size ' + strtrim(raster.NCOLUMNS, 2) + ' x ' + strtrim(raster.NROWS, 2) + $
    ' (need ' + strtrim(grid['width'], 2) + ' x ' + strtrim(grid['height'], 2) + ')'
  if (raster.NBANDS ne nBands) then $
    problems.Add, strtrim(raster.NBANDS, 2) + ' bands (need ' + strtrim(nBands, 2) + ')'
  if (strlowcase(raster.DATA_TYPE) ne dataType) then $
    problems.Add, 'data type ' + raster.DATA_TYPE + ' (need ' + dataType + ')'

  metadata = raster.METADATA
  hasNodata = metadata.HasTag('data ignore value')
  if (n_elements(nodata) eq 0) then begin
    if hasNodata then problems.Add, 'a data ignore value (' + $
      strtrim(metadata['data ignore value'], 2) + '), but it must have none'
  endif else begin
    if ~hasNodata then begin
      problems.Add, 'no data ignore value (need ' + strtrim(nodata, 2) + ')'
    endif else if (double(metadata['data ignore value']) ne double(nodata)) then begin
      problems.Add, 'data ignore value ' + strtrim(metadata['data ignore value'], 2) + $
        ' (need ' + strtrim(nodata, 2) + ')'
    endif
  endelse

  if (n_elements(data) gt 0 && problems.Count() eq 0) then begin
    back = raster.GetData(INTERLEAVE='bsq')
    if ~array_equal(size(back, /DIMENSIONS), size(data, /DIMENSIONS)) then begin
      problems.Add, 'array size ' + strjoin(strtrim(size(back, /DIMENSIONS), 2), ' x ')
    endif else begin
      ; NaN equals NaN here; every other value must be equal.
      differ = where((back ne data) and (finite(back) or finite(data)), count)
      if (count gt 0) then problems.Add, strtrim(count, 2) + ' pixel values'
    endelse
  endif

  if (n_elements(blocksize) gt 0) then begin
    if ~query_tiff(raster.URI, info) then begin
      problems.Add, 'not a TIFF file'
    endif else if (total(tag_names(info) eq 'TILE_SIZE') eq 0) then begin
      problems.Add, 'no tiles'
    endif else if ~array_equal(info.TILE_SIZE, [blocksize, blocksize]) then begin
      problems.Add, 'tile size ' + strjoin(strtrim(info.TILE_SIZE, 2), ' x ') + ' (need ' + $
        strtrim(blocksize, 2) + ', cog.blocksize)'
    endif
  endif

  if (problems.Count() gt 0) then $
    message, 'the file ' + raster.URI + ' does not read back as written: ' + $
    strjoin(problems.ToArray(), '; ') + '.', /NONAME
end

;+
; Checks a perimeter file as ENVI reads it (ENVI::OpenVector): the EPSG code of its coordinate
; system must be `epsg`, and the number of records must be the number of features that the
; helper wrote. Stops with an error when one differs.
;
; :Params:
;   vector: in, required, ENVIVector
;   uri: in, required, String
;     The file. ENVI reads a GeoPackage into a temporary shapefile, so vector.URI is another
;     file for it.
;   epsg: in, required, Long
;     The EPSG code that the file must have: the grid code (GeoPackage) or that of WGS 84
;     longitude, latitude (GeoJSON, geojson_epsg).
;   count: in, required, Long
;   helper: in, required, Python
;   cfgPy: in, required, Python
;-
pro burnmap_perimeter_check_vector, vector, uri, epsg, count, helper, cfgPy
  compile_opt idl2, hidden

  problems = List()
  code = 0L
  catch, err
  if (err eq 0) then code = burnmap_perimeter_epsg(vector.COORD_SYS, helper, cfgPy)
  catch, /CANCEL
  if (err ne 0) then message, /RESET
  if (code ne epsg) then $
    problems.Add, ((code gt 0) ? 'EPSG ' + strtrim(code, 2) : 'no EPSG code') + $
    ' (need ' + strtrim(epsg, 2) + ')'
  if (vector.NRECORDS ne count) then $
    problems.Add, strtrim(vector.NRECORDS, 2) + ' features (need ' + strtrim(count, 2) + ')'
  if (problems.Count() gt 0) then $
    message, 'the file ' + uri + ' does not read back in ENVI as written: ' + $
    strjoin(problems.ToArray(), '; ') + '.', /NONAME
end

;+
; The read-back of both perimeter files in ENVI, and the task output OUTPUT_PERIMETER.
;
; ENVI opens the GeoPackage through a temporary shapefile in the folder of its session
; (ENVI_Session_*), and ENVI deletes that folder when the session ends. A task that runs in
; another ENVI process (Run Task in the Background, an ENVI server, taskengine) would then return
; a vector whose file no longer exists, and ENVI cannot open the output again (seen headless:
; ENVIAsyncSpawnTaskJob fails in OnDone). So the GeoPackage is read back here (EPSG
; code = grid code, record count) and is an intermediate object of the run: the end of the run
; closes it (burnmap_perimeter_cleanup). OUTPUT_PERIMETER is the GeoJSON file as ENVI opens it:
; ENVI reads GeoJSON directly, and the vector keeps the path of the file. The two files have the
; same polygons.
; Without burned pixels, ENVI cannot open the GeoJSON file ("This vector file contains no
; records"), and the result is !null: OUTPUT_PERIMETER is not set. OUTPUT_PERIMETER has no
; uri_param in the task. With a uri_param, ENVI opens that file itself when the result is !null:
; the GeoPackage gave ENVI's temporary shapefile again, and the empty GeoJSON gave a modal error
; dialog (seen with taskengine, ENVIAsyncSpawnTaskJob and the task dialog).
;
; :Returns: ENVIVector or !null
; :Params:
;   e: in, required, ENVI
;   perimeterUri: in, required, String
;     The GeoPackage.
;   geojsonUri: in, required, String
;     The GeoJSON file.
;   count: in, required, Long
;     The number of features that the helper wrote into each file.
;   gridEpsg: in, required, Long
;   helper: in, required, Python
;   cfgPy: in, required, Python
;   run: in, required, Hash
;     The GeoPackage read-back goes into run['objects'] (closed at the end of the run), the
;     GeoJSON vector into run['outputs'] (closed only after Cancel or an error).
;-
function burnmap_perimeter_vectors, e, perimeterUri, geojsonUri, count, gridEpsg, helper, cfgPy, $
  run
  compile_opt idl2, hidden

  objects = run['objects']
  outputs = run['outputs']
  gpkg = e.OpenVector(perimeterUri)
  objects.Add, gpkg
  burnmap_perimeter_check_vector, gpkg, perimeterUri, gridEpsg, count, helper, cfgPy
  if (count eq 0) then return, !null
  vector = e.OpenVector(geojsonUri)
  outputs.Add, vector
  burnmap_perimeter_check_vector, vector, geojsonUri, long(helper.geojson_epsg(cfgPy)), count, $
    helper, cfgPy
  return, vector
end

;+
; Writes one band as Cloud Optimized GeoTIFF (ExportRasterToCOG), writes its metadata files and
; opens the file. The pixels equal to nodata get the data ignore value; the task writes it as the
; GDAL nodata tag, and the band name as the GDAL band description.
;
; The helper then writes the ENVI header <stem>.hdr and the GDAL <name>.aux.xml file of the
; output and reads both back (write_raster_sidecars). ENVI reads the header when it opens the
; file. The export task has the file open already (its OUTPUT_RASTER), and ENVI::OpenRaster of an
; open file gives that object again, without the header (ENVI 6.3 headless). So the
; routine closes it and opens the file again: the output object is then ENVI's reading of the
; file with its header (also what "Display result" shows). The helper checks that it carries the
; header values and the acquisition time (check_envi_metadata).
;
; :Returns: ENVIRaster
;   The raster read from the file.
; :Params:
;   e: in, required, ENVI
;   data: in, required, Array
;     [columns, rows].
;   spatialRef: in, required, ENVIStandardRasterSpatialRef
;   metadata: in, required, ENVIRasterMetadata
;     The data ignore value is added here.
;   uri: in, required, String
;   nodata: in, required, Number
;   resampling: in, required, String
;     The overview resampling of burnmap_envi.json cog (for example 'nearest').
;   cog: in, required, Hash
;     burnmap_envi.json cog.
;   run: in, required, Hash
;     The raster before the export is an intermediate object with a temporary file; the raster
;     read from the output file is an output (burnmap_perimeter_cleanup). The message handler of
;     the run watches the export.
;   kind: in, required, String
;     'classification' or 'probability' (the header of write_raster_sidecars).
;   gridPy: in, required, Python
;     The grid as the Python dict of target_grid.
;   outputMetadata: in, required, Python
;     The items of the run (helper output_metadata).
;   helper: in, required, Python
;   cfgPy: in, required, Python
;-
function burnmap_perimeter_export_cog, e, data, spatialRef, metadata, uri, nodata, resampling, $
  cog, run, kind, gridPy, outputMetadata, helper, cfgPy
  compile_opt idl2, hidden

  objects = run['objects']
  outputs = run['outputs']
  metadata.AddItem, 'data ignore value', nodata
  sourceUri = e.GetTemporaryFilename(/CLEANUP_ON_EXIT)
  burnmap_perimeter_track, run, sourceUri, /TEMPORARY
  source = ENVIRaster(data, URI=sourceUri, SPATIALREF=spatialRef, METADATA=metadata)
  objects.Add, source
  source.Save
  task = ENVITask('ExportRasterToCOG')
  task.INPUT_RASTER = source
  task.DATA_IGNORE_VALUE = double(nodata)
  task.COMPRESSION_TYPE = burnmap_perimeter_choice(task, 'COMPRESSION_TYPE', cog['compress'])
  task.RESAMPLING_TYPE = burnmap_perimeter_choice(task, 'RESAMPLING_TYPE', resampling)
  task.OUTPUT_RASTER_URI = uri
  ; The export sends its own progress messages; the handler connects its Cancel and ours.
  handler = run['handler']
  handler.Watch, 1
  task.Execute
  ; The export's own raster object holds the file: it goes into the run objects at once, so that
  ; an error before the close below (sidecars, read-back) also closes it.
  exported = task.OUTPUT_RASTER
  if obj_valid(exported) then objects.Add, exported
  handler.Watch, 0
  planned = helper.write_raster_sidecars(uri, kind, gridPy, outputMetadata, cfgPy, /WRAP)
  if obj_valid(exported) then exported.Close
  raster = e.OpenRaster(uri)
  outputs.Add, raster
  void = helper.check_envi_metadata(burnmap_perimeter_metadata(raster), $
    burnmap_perimeter_time(raster), planned)
  return, raster
end

;+
; Closes ENVI rasters of a model pass and deletes the files of the pass at once (the side files
; of each URI, burnmap_perimeter_side_files), so that the next pass does not hold them in
; memory and on disk. The files stay recorded as temporary files of the run; the end of the run
; deletes nothing more for them.
;
; :Params:
;   rasters: in, required, List
;   uris: in, required, Array<String>
;-
pro burnmap_perimeter_drop, rasters, uris
  compile_opt idl2, hidden

  burnmap_perimeter_close, rasters
  files = List()
  foreach uri, uris do files.Add, burnmap_perimeter_side_files(uri), /EXTRACT
  burnmap_perimeter_delete, files
end

;+
; One model pass of the tile blend: writes the padded stack as an ENVI raster with NO data
; ignore value, reads it back and checks it against the padded size, runs
; DeepLearningPixelClassification with the loaded model, checks the class activation against
; the padded size and reads both class bands cropped to the grid: columns and rows from `shift`
; to `shift` + width - 1 and height - 1 (GetData SUB_RECT). The crop comes BEFORE the blend and
; the clean-up. Then it closes the rasters of the pass and deletes their files.
;
; The stack has NO data ignore value: ENVI sets the output to (0, 0) wherever any band equals
; it, and the QA bands hold 0 for valid pixels (and the pads hold copies of valid and nodata
; pixels alike). A Cancel during the classification ends it early; the routine then stops before
; it reads the incomplete outputs.
;
; :Returns: Hash
;   'unburned' and 'burned': Float [columns, rows] on the grid (class_names[0] and [1]).
; :Params:
;   e: in, required, ENVI
;   stack: in, required, Long [columns, rows, 14]
;     The padded stack (helper build_stack). Set to !null after the write (memory).
;   stackGrid: in, required, Hash
;     The grid of the padded stack (EPSG, upper-left corner, pixel size, size).
;   shift: in, required, Long
;     The top and left pad of the stack in pixels (0 for pass 1).
;   grid: in, required, Hash
;   onnxModel: in, required, ENVIDeepLearningOnnxModel
;   metadata: in, required, Hash
;     INPUT_METADATA (helper processor_metadata).
;   runtime: in, optional, String
;   label: in, required, String
;     The pass in the progress messages, for example ' (2 of 2)'; '' for one pass.
;   percent: in, required, Long
;     The progress of the classification message.
;   modelStep: in, required, String
;   bandNames: in, required, Array<String>
;   cfg: in, required, Hash
;   cfgPy: in, required, Python
;   helper: in, required, Python
;   run: in, required, Hash
;   step: in, out, required, String
;     The step of the error message of the task routine (set here, by reference).
; :Keywords:
;   RUNTIME_NAME: out, optional, String
;     The RUNTIME of the classification (CPU or CUDA).
;   CUDA_DEVICE_ID: in, optional, Long
;     The GPU of the CUDA runtime (Advanced option). Not set: classify.cuda_device_id.
;   MODEL_INPUT_URI: in, optional, String
;     Save Model Input (Advanced option): the Cloud Optimized GeoTIFF that keeps the stack of
;     this pass with its band names (ExportRasterToCOG, read back and checked like the stack, and
;     its band names). Not set or '': none.
;-
function burnmap_perimeter_model_pass, e, stack, stackGrid, shift, grid, onnxModel, metadata, $
  runtime, label, percent, modelStep, bandNames, cfg, cfgPy, helper, run, step, $
  RUNTIME_NAME=runtimeName, CUDA_DEVICE_ID=cudaDevice, MODEL_INPUT_URI=modelInputUri
  compile_opt idl2, hidden

  objects = run['objects']
  handler = run['handler']
  passRef = ENVIStandardRasterSpatialRef(COORD_SYS_CODE=stackGrid['epsg'], /PROJCS, $
    PIXEL_SIZE=[stackGrid['res'], stackGrid['res']], TIE_POINT_PIXEL=[0d, 0d], $
    TIE_POINT_MAP=[stackGrid['x0'], stackGrid['y1']])
  stackMetadata = ENVIRasterMetadata()
  stackMetadata.AddItem, 'band names', bandNames
  stackUri = e.GetTemporaryFilename(/CLEANUP_ON_EXIT)
  burnmap_perimeter_track, run, stackUri, /TEMPORARY
  stackRaster = ENVIRaster(stack, URI=stackUri, INTERLEAVE='bsq', SPATIALREF=passRef, $
    METADATA=stackMetadata)
  objects.Add, stackRaster
  stackRaster.Save
  stack = !null
  stackRaster.Close
  stackRaster = e.OpenRaster(stackUri)
  objects.Add, stackRaster
  burnmap_perimeter_check_output, stackRaster, stackGrid, 'long', n_elements(bandNames), $
    helper, cfgPy
  if keyword_set(modelInputUri) then begin
    ; A Cloud Optimized GeoTIFF with the band names (ExportRasterToCOG keeps them as GDAL band
    ; descriptions) and no data ignore value (the QA bands hold 0 for valid
    ; pixels). Overviews by nearest neighbour (the classification setting): the QA bands are
    ; classes.
    cog = cfg['cog']
    export = ENVITask('ExportRasterToCOG')
    export.INPUT_RASTER = stackRaster
    export.COMPRESSION_TYPE = burnmap_perimeter_choice(export, 'COMPRESSION_TYPE', cog['compress'])
    export.RESAMPLING_TYPE = burnmap_perimeter_choice(export, 'RESAMPLING_TYPE', $
      (cog['overview_resampling'])['classification'])
    export.OUTPUT_RASTER_URI = modelInputUri
    handler.Watch, 1
    export.Execute
    handler.Watch, 0
    exported = export.OUTPUT_RASTER
    if obj_valid(exported) then begin
      objects.Add, exported
      exported.Close
    endif
    ; A Cancel during the export stops the run at the next progress message (the classification).
    saved = e.OpenRaster(modelInputUri)
    objects.Add, saved
    burnmap_perimeter_check_output, saved, stackGrid, 'long', n_elements(bandNames), helper, cfgPy
    savedMetadata = saved.METADATA
    savedNames = ''
    if savedMetadata.HasTag('band names') then $
      savedNames = strtrim([savedMetadata['band names']], 2)
    if ~array_equal(savedNames, strtrim(bandNames, 2)) then $
      message, 'the saved model input ' + modelInputUri + ' has the band names ' + $
      strjoin(savedNames, ', ') + ', not ' + strjoin(bandNames, ', ') + '.', /NONAME
    saved.Close
  endif
  step = modelStep + ' (Deep Learning Pixel Classification' + label + ')'
  burnmap_perimeter_progress, run, 'Classifying with the model' + label, percent
  classify = cfg['classify']
  task = ENVITask('DeepLearningPixelClassification')
  task.INPUT_RASTER = stackRaster
  task.INPUT_MODEL = onnxModel
  task.INPUT_METADATA = metadata
  if (n_elements(runtime) gt 0) then if (strtrim(runtime, 2) ne '') then task.RUNTIME = runtime
  if (strupcase(task.RUNTIME) eq 'CUDA') then $
    task.CUDA_DEVICE_ID = (n_elements(cudaDevice) gt 0) ? cudaDevice : classify['cuda_device_id']
  runtimeName = strtrim(string(task.RUNTIME), 2)
  task.ENHANCE_DISPLAY = classify['enhance_display']
  task.VISUAL_RGB = classify['visual_rgb']
  dlClassificationUri = e.GetTemporaryFilename(/CLEANUP_ON_EXIT)
  activationUri = e.GetTemporaryFilename(/CLEANUP_ON_EXIT)
  burnmap_perimeter_track, run, dlClassificationUri, /TEMPORARY
  burnmap_perimeter_track, run, activationUri, /TEMPORARY
  task.OUTPUT_CLASSIFICATION_RASTER_URI = dlClassificationUri
  task.OUTPUT_CLASS_ACTIVATION_RASTER_URI = activationUri
  ; A Cancel in the progress dialog of the classification ends it early, and its outputs are
  ; then incomplete. The handler records that Cancel (Watch); the run stops here.
  handler.Watch, 1
  task.Execute
  handler.Watch, 0
  passRasters = List(stackRaster, task.OUTPUT_CLASSIFICATION_RASTER, $
    task.OUTPUT_CLASS_ACTIVATION_RASTER)
  objects.Add, passRasters, /EXTRACT
  if burnmap_perimeter_cancelled(run) then message, 'Cancelled.', /NONAME
  activation = task.OUTPUT_CLASS_ACTIVATION_RASTER

  ; Both class activation bands: class value 0 is class_names[0] (Unburned), class value 1 is
  ; class_names[1] (Burned). The postprocessor writes (1, 0) where a date has no data or cloud.
  step = 'Model output' + label
  classNames = (cfg['class_names']).ToArray()
  activationNames = strtrim([activation.METADATA['band names']], 2)
  classBands = lonarr(2)
  foreach name, classNames[0:1], k do begin
    index = where(strlowcase(activationNames) eq strlowcase(name), count)
    if (count ne 1) then $
      message, 'the class activation raster has no band "' + name + '" (bands: ' + $
      strjoin(activationNames, ', ') + '). Use an AgniLine model.', /NONAME
    classBands[k] = index[0]
  endforeach
  if (activation.NCOLUMNS ne stackGrid['width'] || activation.NROWS ne stackGrid['height']) then $
    message, 'the class activation raster has ' + strtrim(activation.NCOLUMNS, 2) + ' x ' + $
    strtrim(activation.NROWS, 2) + ' pixels, not the size of the padded model input ' + $
    strtrim(stackGrid['width'], 2) + ' x ' + strtrim(stackGrid['height'], 2) + '.', /NONAME
  ; The crop to the grid. SUB_RECT is [first column, first row, last column, last row],
  ; zero-based, last pixel included (ENVI help, ENVIRaster::GetData; equal to array slicing in
  ; ENVI 6.3 headless). It reads only the grid pixels.
  gridSize = [grid['width'], grid['height']]
  crop = [shift, shift, shift + grid['width'] - 1, shift + grid['height'] - 1]
  unburned = activation.GetData(BANDS=classBands[0], INTERLEAVE='bsq', SUB_RECT=crop)
  burned = activation.GetData(BANDS=classBands[1], INTERLEAVE='bsq', SUB_RECT=crop)
  if (~array_equal(size(unburned, /DIMENSIONS), gridSize) || $
    ~array_equal(size(burned, /DIMENSIONS), gridSize)) then $
    message, 'the crop of the class activation gave ' + $
    strjoin(strtrim(size(burned, /DIMENSIONS), 2), ' x ') + ' pixels, not the grid size ' + $
    strjoin(strtrim(gridSize, 2), ' x ') + '.', /NONAME
  burnmap_perimeter_drop, passRasters, [stackUri, dlClassificationUri, activationUri]
  return, Hash('unburned', unburned, 'burned', burned)
end

;+
; The task routine. See the file header and burnmap_perimeter.task.
;
; :Keywords:
;   PRE_RASTERS: in, required, Array<ENVIRaster>
;   PRE_PRODUCT: in, optional, String
;     The product key (ENVI gives the key of the label that the user selected), or the label.
;     Not set or empty: default_product of burnmap_envi.json.
;   PRE_QA_RASTER: in, optional, ENVIRaster
;     Not set: the tool finds the QA layer (helper find_qa).
;   POST_RASTERS: in, required, Array<ENVIRaster>
;   POST_PRODUCT: in, optional, String
;     As PRE_PRODUCT.
;   POST_QA_RASTER: in, optional, ENVIRaster
;   MODEL: in, optional, String
;     The label of an installed model (the drop-down list), or its key. Not set or empty:
;     default_model of burnmap_envi.json. Not used when INPUT_MODEL is set.
;   INPUT_MODEL: in, optional, ENVIDeepLearningOnnxModel
;     A model for scripts and taskengine. When it is set, it is used in place of MODEL.
;   RUNTIME: in, optional, String
;   CUDA_DEVICE_ID: in, optional, UInt
;     The GPU of the CUDA runtime. Not set: classify.cuda_device_id of burnmap_envi.json.
;   PRE_BOA_OFFSET: in, optional, String
;     Automatic (not set or empty), or the DN offset "0" or "-1000" (advanced.boa_offsets).
;   POST_BOA_OFFSET: in, optional, String
;   CLOUD_MASK: in, optional, String
;     Automatic (not set or empty), or a label of advanced.cloud_masks.
;   TARGET_EPSG: in, optional, UInt
;     0 or not set: automatic; else a WGS 84 / UTM north code.
;   TILE_BLEND: in, optional, String
;     The tile blend method (ENVI gives the value of the label: c2e or none) or its label. Not
;     set: tile_blend.method of burnmap_envi.json.
;   SAVE_MODEL_INPUT: in, optional, Boolean
;   OUTPUT_CLASSIFICATION_URI: in, optional, String
;   OUTPUT_CLASSIFICATION_OBJ: out, ENVIRaster
;   OUTPUT_PROBABILITY_URI: in, optional, String
;   OUTPUT_PROBABILITY_OBJ: out, ENVIRaster
;   OUTPUT_PERIMETER_URI: in, optional, String
;     The perimeter GeoPackage (.gpkg). Not set: a temporary file of the run, deleted at its end.
;   OUTPUT_PERIMETER_OBJ: out, ENVIVector
;     The perimeter as ENVI opens it from the GeoJSON file (the same polygons as the
;     GeoPackage; burnmap_perimeter_vectors). Without burned pixels, !null (not set).
;   OUTPUT_PERIMETER_GEOJSON_URI: in, optional, String
;     The perimeter GeoJSON file (.geojson), the file of OUTPUT_PERIMETER_OBJ. Not set: a
;     temporary file in ENVI's temporary folder; without burned pixels, deleted at the end of
;     the run.
;   ABORTABLE: in, optional, ENVIAbortable
;     ENVI sets it (ENVIAbortableTaskFromProcedure). Not set: the routine makes one.
;-
pro burnmap_perimeter, $
  PRE_RASTERS=preRasters, $
  PRE_PRODUCT=preProduct, $
  PRE_QA_RASTER=preQaRaster, $
  POST_RASTERS=postRasters, $
  POST_PRODUCT=postProduct, $
  POST_QA_RASTER=postQaRaster, $
  MODEL=model, $
  INPUT_MODEL=inputModel, $
  RUNTIME=runtime, $
  CUDA_DEVICE_ID=cudaDeviceId, $
  PRE_BOA_OFFSET=preBoaOffset, $
  POST_BOA_OFFSET=postBoaOffset, $
  CLOUD_MASK=cloudMask, $
  TARGET_EPSG=targetEpsg, $
  TILE_BLEND=tileBlend, $
  SAVE_MODEL_INPUT=saveModelInput, $
  OUTPUT_CLASSIFICATION_URI=classificationUri, $
  OUTPUT_CLASSIFICATION_OBJ=outputClassification, $
  OUTPUT_PROBABILITY_URI=probabilityUri, $
  OUTPUT_PROBABILITY_OBJ=outputProbability, $
  OUTPUT_PERIMETER_URI=perimeterUri, $
  OUTPUT_PERIMETER_OBJ=outputPerimeter, $
  OUTPUT_PERIMETER_GEOJSON_URI=geojsonUri, $
  ABORTABLE=abortable
  compile_opt idl2

  outputClassification = !null
  outputProbability = !null
  outputPerimeter = !null
  step = 'AgniLine Burn Perimeter'
  catch, err
  if (err ne 0) then begin
    catch, /CANCEL
    text = burnmap_perimeter_message(!error_state.msg)
    ; An error of the QA layer in the plan of a date (helper QaError) names the QA raster
    ; parameter of the date, not its rasters. Read before the clean-up below resets !error_state.
    isQaError = strpos(!error_state.msg, 'QaError: ') ge 0
    cancelled = burnmap_perimeter_cancelled(run)
    if cancelled then burnmap_perimeter_discard, run else burnmap_perimeter_release, run
    burnmap_perimeter_finish, run
    burnmap_perimeter_restore_limit, pySys, hadLimit, oldLimit
    outputClassification = !null
    outputProbability = !null
    outputPerimeter = !null
    ; After Cancel the run ends without an error, as ENVI's own tasks do (ENVI help,
    ; "Messaging": the code stops and sends the finish message).
    if cancelled then begin
      message, /RESET
      return
    endif
    if isQaError then begin
      if (step eq 'PRE_RASTERS') then step = 'PRE_QA_RASTER'
      if (step eq 'POST_RASTERS') then step = 'POST_QA_RASTER'
    endif
    message, step + ': ' + text, /NONAME
  endif

  e = ENVI(/CURRENT)
  if (e eq !null) then message, 'ENVI is not running.', /NONAME

  ; The helper and its configuration are in the folder of this routine. For a routine restored
  ; from a SAVE file, ROUTINE_FILEPATH gives the path of the .sav file.
  step = 'Tool files'
  taskDir = file_dirname(routine_filepath())
  helperFile = filepath('burnmap_envi.py', ROOT_DIR=taskDir)
  configFile = filepath('burnmap_envi.json', ROOT_DIR=taskDir)
  foreach file, [helperFile, configFile] do if ~file_test(file) then $
    message, 'the file ' + file + ' is missing. Install the tool again ' + $
    '(uv run python -m burnmap.envi.deploy).', /NONAME

  ; IDL's embedded Python (burnmap_perimeter_helper). The old sys.tracebacklimit comes back at
  ; the end of the task and after an error (burnmap_perimeter_restore_limit).
  step = 'Python helper'
  helper = burnmap_perimeter_helper(taskDir, pySys, hadLimit, oldLimit)

  ; cfgPy stays a Python dict for the helper; cfg is its IDL copy for the values used here.
  step = 'burnmap_envi.json'
  cfgPy = helper.load_config(configFile, /WRAP)
  cfg = cfgPy.copy()
  dates = (cfg['dates']).ToArray()
  classNames = (cfg['class_names']).ToArray()
  output = cfg['output']
  cog = cfg['cog']
  overviewResampling = cog['overview_resampling']

  ; The progress dialog. run holds what the end of the run needs: the messages, the Cancel
  ; handler, the ENVI objects of the run (intermediate objects in 'objects', outputs in
  ; 'outputs') and its files ('files': all files of the run, for Cancel; 'temporary': the
  ; temporary files, deleted also at the end of a run without an error).
  step = 'Progress messages'
  if ~isa(abortable, 'ENVIAbortable') then abortable = ENVIAbortable()
  channel = e.GetBroadcastChannel()
  objects = List()
  run = Hash('channel', channel, 'abortable', abortable, 'handler', obj_new(), $
    'started', 0b, 'objects', objects, 'outputs', List(), 'files', List(), 'temporary', List(), $
    'sidecars', List())
  channel.Broadcast, ENVIStartMessage(cfg['display_name'], abortable)
  run['started'] = 1b
  run['handler'] = obj_new('burnmap_perimeter_abort', abortable)
  handler = run['handler']

  ; The Advanced options, checked once before the work starts (helper
  ; run_options). A keyword that is not set takes the default. optionsPy goes to the helper
  ; (plan_date, crs_plan, decide_date, output_metadata); options is its IDL copy.
  step = 'Advanced options'
  optionsPy = helper.run_options(cfgPy, Hash( $
    'PRE_BOA_OFFSET', burnmap_perimeter_value(preBoaOffset), $
    'POST_BOA_OFFSET', burnmap_perimeter_value(postBoaOffset), $
    'CLOUD_MASK', burnmap_perimeter_value(cloudMask), $
    'TARGET_EPSG', burnmap_perimeter_value(targetEpsg), $
    'TILE_BLEND', burnmap_perimeter_value(tileBlend), $
    'SAVE_MODEL_INPUT', burnmap_perimeter_value(saveModelInput), $
    'CUDA_DEVICE_ID', burnmap_perimeter_value(cudaDeviceId)), /WRAP)
  options = optionsPy.copy()

  ; 0. The model, before the work starts. INPUT_MODEL (scripts, taskengine) wins over MODEL.
  ; modelLabel is the label of the installed model for the output metadata (INPUT_MODEL: none).
  modelLabel = ''
  if (n_elements(inputModel) gt 0) then begin
    step = 'INPUT_MODEL'
    burnmap_perimeter_progress, run, 'Checking the model', 0
    if ~isa(inputModel, 'ENVIDeepLearningOnnxModel') then $
      message, 'the value is not an ENVIDeepLearningOnnxModel.', /NONAME
    onnxModel = inputModel
  endif else begin
    ; ENVIDeepLearningOnnxModel reads the whole model file: about 8 s for the 489 MB file of
    ; AgniLine CNN v1.0.0 (GUI test). The progress dialog shows this step. The load sends
    ; no message, so ENVI sees a Cancel click during the load only at the next message
    ; ('Checking the inputs'), after the load.
    step = 'MODEL'
    burnmap_perimeter_progress, run, 'Loading the model', 0
    onnxModel = burnmap_perimeter_model(model, taskDir, helper, cfgPy, LABEL=modelLabel)
  endelse
  modelStep = step
  ; The tile and the overlap of the model must be those of the pad (step 6).
  burnmap_perimeter_check_model, onnxModel, cfg
  ; CUDA_DEVICE_ID must be a GPU of this computer (helper check_cuda_device): ENVI 6.3 runs the
  ; model on device 0 for a device that does not exist, with no message. The runtime is RUNTIME,
  ; else the default of DeepLearningPixelClassification.
  effectiveRuntime = (n_elements(runtime) gt 0) ? strtrim(runtime, 2) : ''
  if (effectiveRuntime eq '') then $
    effectiveRuntime = strtrim(string((ENVITask('DeepLearningPixelClassification')).RUNTIME), 2)
  if (strupcase(effectiveRuntime) eq 'CUDA') then begin
    step = 'CUDA_DEVICE_ID'
    cudaText = string(helper.check_cuda_device(options['cuda_device_id']))
    print, 'AgniLine: ' + cudaText
  endif

  ; A date without a product gets default_product of burnmap_envi.json (a key). The task dialog
  ; shows the same default.
  defaultProduct = cfg['default_product']
  if (n_elements(preProduct) eq 0) then preProduct = defaultProduct
  if (strtrim(preProduct, 2) eq '') then preProduct = defaultProduct
  if (n_elements(postProduct) eq 0) then postProduct = defaultProduct
  if (strtrim(postProduct, 2) eq '') then postProduct = defaultProduct

  ; Output paths are checked before the work starts. The files that the run can make there are
  ; recorded for a Cancel. An output raster also must have no ENVI header and no .aux.xml file
  ; next to it: ENVI would read an old header in place of the values of the new file.
  step = 'OUTPUT_CLASSIFICATION_URI'
  classificationUri = burnmap_perimeter_output_uri(e, classificationUri, 'tif', helper, $
    /RASTER, SIDECARS=classificationSidecars)
  step = 'OUTPUT_PROBABILITY_URI'
  probabilityUri = burnmap_perimeter_output_uri(e, probabilityUri, 'tif', helper, /RASTER, $
    SIDECARS=probabilitySidecars)
  ; ENVI opens both perimeter files by their extension (the read-back and OUTPUT_PERIMETER).
  ; The GeoPackage is a file only: no output object points to it, and no parameter gives a name
  ; that the routine makes. Without a path, it is a temporary file of the run (CLEANUP_ON_EXIT,
  ; deleted at the end of the run). The GeoJSON file without a path stays, because
  ; OUTPUT_PERIMETER points to it when a pixel is burned (see the end of the run).
  ; A perimeter file must have no GDAL .aux.xml file next to it: GDAL (also ENVI::OpenVector of
  ; the read-back) reads it with the file.
  step = 'OUTPUT_PERIMETER_URI'
  perimeterUri = burnmap_perimeter_output_uri(e, perimeterUri, 'gpkg', helper, /EXTENSION_RULE, $
    /CLEANUP_ON_EXIT, TEMPORARY=perimeterTemporary, /VECTOR, SIDECARS=perimeterSidecars)
  step = 'OUTPUT_PERIMETER_GEOJSON_URI'
  geojsonUri = burnmap_perimeter_output_uri(e, geojsonUri, 'geojson', helper, /EXTENSION_RULE, $
    TEMPORARY=geojsonTemporary, /VECTOR, SIDECARS=geojsonSidecars)
  ; Save Model Input (Advanced): <classification stem>_input.tif next to the classification, a
  ; new file without an ENVI header or .aux.xml file next to it (helper model_input_uri).
  modelInputUri = ''
  modelInputSidecars = !null
  if options['save_model_input'] then begin
    step = 'SAVE_MODEL_INPUT'
    modelInputUri = string(helper.model_input_uri(classificationUri))
    found = helper.check_raster_sidecars(modelInputUri)
    modelInputSidecars = strarr(n_elements(found))
    foreach file, found, i do modelInputSidecars[i] = string(file)
  endif
  step = 'Output files'
  outputUris = [classificationUri, probabilityUri, perimeterUri, geojsonUri]
  if (modelInputUri ne '') then outputUris = [outputUris, modelInputUri]
  keys = strarr(n_elements(outputUris))
  foreach uri, outputUris, i do keys[i] = burnmap_perimeter_path_key(uri)
  if (n_elements(uniq(keys, sort(keys))) ne n_elements(keys)) then $
    message, 'two outputs have the same file (' + strjoin(outputUris, ', ') + '). Give a ' + $
    'different file for each output.', /NONAME
  ; The metadata files of the outputs must differ from each other and from the outputs (for
  ; example x.tif and x.tiff would both have the header x.hdr).
  outputFiles = [outputUris, classificationSidecars, probabilitySidecars, perimeterSidecars, $
    geojsonSidecars]
  if (n_elements(modelInputSidecars) gt 0) then outputFiles = [outputFiles, modelInputSidecars]
  keys = strarr(n_elements(outputFiles))
  foreach uri, outputFiles, i do keys[i] = burnmap_perimeter_path_key(uri)
  if (n_elements(uniq(keys, sort(keys))) ne n_elements(keys)) then $
    message, 'two outputs would use the same metadata file (ENVI header .hdr or GDAL ' + $
    '.aux.xml): ' + strjoin(outputFiles, ', ') + '. Give output files with different ' + $
    'names before the extension.', /NONAME
  burnmap_perimeter_track, run, classificationUri
  burnmap_perimeter_track, run, probabilityUri
  burnmap_perimeter_track, run, perimeterUri, TEMPORARY=perimeterTemporary
  burnmap_perimeter_track, run, geojsonUri
  if (modelInputUri ne '') then burnmap_perimeter_track, run, modelInputUri
  burnmap_perimeter_track_sidecars, run, classificationSidecars
  burnmap_perimeter_track_sidecars, run, probabilitySidecars
  ; GDAL (also in ENVI::OpenVector of the read-back) can write a PAM file <name>.aux.xml next to
  ; a vector file that it reads: for a GeoPackage with dataset-scope metadata it did (GDAL 3.12),
  ; so the helper writes layer-scope metadata only. If one is made, it is a .aux.xml
  ; file of the run too.
  burnmap_perimeter_track_sidecars, run, perimeterSidecars
  burnmap_perimeter_track_sidecars, run, geojsonSidecars
  if (n_elements(modelInputSidecars) gt 0) then $
    burnmap_perimeter_track_sidecars, run, modelInputSidecars

  ; 1. Every input raster and every QA raster of the task: a standard map projection, north up,
  ; an EPSG code. Before any work.
  hasPreQa = isa(preQaRaster, 'ENVIRaster')
  hasPostQa = isa(postQaRaster, 'ENVIRaster')
  step = 'PRE_RASTERS'
  burnmap_perimeter_progress, run, 'Checking the inputs', 2
  burnmap_perimeter_check_crs, preRasters, cfgPy, helper
  step = 'POST_RASTERS'
  burnmap_perimeter_check_crs, postRasters, cfgPy, helper
  if hasPreQa then begin
    step = 'PRE_QA_RASTER'
    burnmap_perimeter_check_crs, [preQaRaster], cfgPy, helper
  endif
  if hasPostQa then begin
    step = 'POST_QA_RASTER'
    burnmap_perimeter_check_crs, [postQaRaster], cfgPy, helper
  endif

  ; 2. Each date: the input kind, the six bands, the offset metadata and the QA layer (helper
  ; plan_date: detect_kind, select_bands, offset_evidence, find_qa), then both dates
  ; (check_pair: one product family; HLS S30 with HLS L30 is accepted). A cloud mask set in the
  ; Advanced options skips the QA search. The warnings (rasters of other tiles; a QA raster not
  ; used) go to the IDL output, the ENVI log and the output metadata.
  searchQa = n_elements(options['cloud_mask']) eq 0
  step = 'PRE_RASTERS'
  burnmap_perimeter_progress, run, 'Finding the products and the QA layers', 4
  prePlanPy = burnmap_perimeter_plan(e, preRasters, preQaRaster, preProduct, dates[0], helper, $
    cfgPy, optionsPy, run, PRODUCTS=preProducts, SEARCH_QA=searchQa)
  prePlan = prePlanPy.copy()
  burnmap_perimeter_warn, e, prePlan['warnings']
  step = 'POST_RASTERS'
  postPlanPy = burnmap_perimeter_plan(e, postRasters, postQaRaster, postProduct, dates[1], $
    helper, cfgPy, optionsPy, run, PRODUCTS=postProducts, SEARCH_QA=searchQa)
  postPlan = postPlanPy.copy()
  burnmap_perimeter_warn, e, postPlan['warnings']
  step = 'PRE_PRODUCT and POST_PRODUCT'
  void = helper.check_pair(prePlanPy, postPlanPy, cfgPy)
  ; The QA rasters of the plans (the task's, an input raster, a raster of the product or a file
  ; next to the inputs) and the band of each.
  step = 'PRE_QA_RASTER'
  preQaSource = burnmap_perimeter_qa_raster(prePlan, preRasters, preQaRaster, preProducts, e, $
    run, BAND=preQaBand)
  if (isa(preQaSource, 'ENVIRaster') && ~hasPreQa) then $
    burnmap_perimeter_check_crs, [preQaSource], cfgPy, helper
  step = 'POST_QA_RASTER'
  postQaSource = burnmap_perimeter_qa_raster(postPlan, postRasters, postQaRaster, postProducts, $
    e, run, BAND=postQaBand)
  if (isa(postQaSource, 'ENVIRaster') && ~hasPostQa) then $
    burnmap_perimeter_check_crs, [postQaSource], cfgPy, helper

  ; 3. The grid CRS and the CRS mode of each raster (helper crs_plan: native, relabel or
  ; convert), then the model grid: the area of both dates in the grid CRS, snapped outward to
  ; res_m (target_grid). The footprints come from the rasters of the roles only.
  step = 'PRE_RASTERS and POST_RASTERS'
  burnmap_perimeter_progress, run, 'Making the model grid', 6
  records = List()
  entries = List()
  foreach r, prePlan['used'] do $
    burnmap_perimeter_add_record, records, entries, preRasters[r], dates[0], 'bands', r, helper, $
    cfgPy
  if isa(preQaSource, 'ENVIRaster') then $
    burnmap_perimeter_add_record, records, entries, preQaSource, dates[0], 'qa', -1L, helper, $
    cfgPy
  foreach r, postPlan['used'] do $
    burnmap_perimeter_add_record, records, entries, postRasters[r], dates[1], 'bands', r, $
    helper, cfgPy
  if isa(postQaSource, 'ENVIRaster') then $
    burnmap_perimeter_add_record, records, entries, postQaSource, dates[1], 'qa', -1L, helper, $
    cfgPy
  crsPy = helper.crs_plan(records, cfgPy, optionsPy, /WRAP)
  crs = crsPy.copy()
  burnmap_perimeter_warn, e, crs['warnings']
  modes = crs['modes']
  preModes = Hash()
  postModes = Hash()
  preQaMode = 'native'
  postQaMode = 'native'
  footprints = List()
  foreach entry, entries, i do begin
    mode = modes[i]
    isPre = entry['date'] eq dates[0]
    if (entry['role'] eq 'qa') then begin
      if isPre then preQaMode = mode else postQaMode = mode
      continue
    endif
    if isPre then preModes[long(entry['index'])] = mode else postModes[long(entry['index'])] = mode
    footprints.Add, burnmap_perimeter_grid_footprint(entry['footprint'], entry['epsg'], mode, $
      crs['epsg'], helper, cfgPy)
  endforeach
  ; gridPy stays a Python dict for the helper (exact Python values); grid is its IDL copy.
  gridPy = helper.target_grid(footprints, cfgPy, /WRAP)
  grid = gridPy.copy()

  ; 4. The bands of each date on the grid (burnmap_perimeter_date_image: the area average, or
  ; for a converted raster nearest neighbour on the sub-grid and the area average), and the QA
  ; band of each date by nearest neighbour (burnmap_perimeter_qa_grid; check_qa: integer values,
  ; SCL classes 0 to 11).
  step = 'PRE_RASTERS'
  text = 'Averaging the pre-fire bands to the grid'
  burnmap_perimeter_progress, run, text, 8
  preImage = burnmap_perimeter_date_image(preRasters, prePlan, preModes, grid, gridPy, cfg, $
    cfgPy, helper, STATES=preStates, RUN=run, PROGRESS=List(text, 8, 25))
  step = 'POST_RASTERS'
  text = 'Averaging the post-fire bands to the grid'
  burnmap_perimeter_progress, run, text, 25
  postImage = burnmap_perimeter_date_image(postRasters, postPlan, postModes, grid, gridPy, cfg, $
    cfgPy, helper, STATES=postStates, RUN=run, PROGRESS=List(text, 25, 42))
  preQa = !null
  postQa = !null
  if isa(preQaSource, 'ENVIRaster') then begin
    step = 'PRE_QA_RASTER'
    text = 'Resampling the pre-fire QA raster'
    burnmap_perimeter_progress, run, text, 42
    preQa = burnmap_perimeter_qa_grid(preQaSource, preQaBand, preQaMode, grid, gridPy, cfg, $
      cfgPy, helper, QA_TYPE=(prePlan['qa'])['type'], RUN=run, PROGRESS=List(text, 42, 44))
    void = helper.check_qa(preQa, (prePlan['qa'])['type'], cfgPy, dates[0])
  endif
  if isa(postQaSource, 'ENVIRaster') then begin
    step = 'POST_QA_RASTER'
    text = 'Resampling the post-fire QA raster'
    burnmap_perimeter_progress, run, text, 44
    postQa = burnmap_perimeter_qa_grid(postQaSource, postQaBand, postQaMode, grid, gridPy, cfg, $
      cfgPy, helper, QA_TYPE=(postPlan['qa'])['type'], RUN=run, PROGRESS=List(text, 44, 45))
    void = helper.check_qa(postQa, (postPlan['qa'])['type'], cfgPy, dates[1])
  endif

  ; 5. The DN offset and the cloud rule of each date (helper decide_date: an Advanced offset;
  ; else the data state; else the metadata of the plan; else the data rule with the date check;
  ; a conflict or no decision stops the run and names the Advanced option), then INPUT_METADATA
  ; of the model (processor_metadata).
  step = 'PRE_BOA_OFFSET'
  burnmap_perimeter_progress, run, 'Finding the DN offsets', 45
  preDecisionPy = helper.decide_date(prePlanPy, preImage, preQa, preStates, $
    burnmap_perimeter_times(preRasters), optionsPy, cfgPy, /WRAP)
  burnmap_perimeter_warn, e, preDecisionPy['warnings']
  step = 'POST_BOA_OFFSET'
  postDecisionPy = helper.decide_date(postPlanPy, postImage, postQa, postStates, $
    burnmap_perimeter_times(postRasters), optionsPy, cfgPy, /WRAP)
  burnmap_perimeter_warn, e, postDecisionPy['warnings']
  step = 'PRE_BOA_OFFSET, POST_BOA_OFFSET and CLOUD_MASK'
  metadata = helper.processor_metadata(preDecisionPy, postDecisionPy, cfgPy)

  ; 6. The model passes of the tile blend (Advanced option Tile Blend, default tile_blend of
  ; burnmap_envi.json; helper tile_shifts): one pass for method none, two for c2e (see the file
  ; header). Pass 1 runs on the stack with the tile pad;
  ; pass 2 on the stack with a reflect pad of shift_px = S / 2 px at the top and the left, then
  ; the tile pad of that size. build_stack makes each padded stack in place (pad and shift:
  ; pad_stack(build_stack(...), pad, shift) without a second copy; about 1 GB for a full
  ; Sentinel-2 tile at 30 m). One stack at a time: the pass writes it to a file and frees it, and
  ; the images stay only until the stack of pass 2 is built. passGrid is the grid of the shifted
  ; stack before the tile pad (its upper-left corner moves by shiftPx px to the west and the
  ; north), stackGrid that of the padded stack. (Hash '+': the value of the right operand wins
  ; for a key in both, and the left operand does not change; ENVI 6.3 headless.)
  ; Save Model Input keeps the stack of pass 1.
  shiftList = helper.tile_shifts(cfgPy, options['tile_blend'])
  nPasses = n_elements(shiftList)
  shifts = lonarr(nPasses)
  foreach value, shiftList, i do shifts[i] = long(value)
  bandNames = List()
  foreach date, dates do foreach role, cfg['roles'] do bandNames.Add, date + '_' + role
  foreach date, dates do bandNames.Add, date + '_qa'
  passes = List()
  foreach shift, shifts, k do begin
    step = 'Model input'
    label = (nPasses gt 1) ? ' (' + strtrim(k + 1, 2) + ' of ' + strtrim(nPasses, 2) + ')' : ''
    burnmap_perimeter_progress, run, 'Writing the model input' + label, (k eq 0) ? 46 : 66
    passGrid = grid + Hash('x0', grid['x0'] - shift * grid['res'], $
      'y1', grid['y1'] + shift * grid['res'], 'width', grid['width'] + shift, $
      'height', grid['height'] + shift)
    pad = helper.tile_pad(passGrid['height'], passGrid['width'], cfgPy)
    stack = helper.build_stack(preImage, postImage, preQa, postQa, cfgPy, pad, $
      Hash('rows', shift, 'cols', shift))
    if (k eq nPasses - 1) then begin
      preImage = !null
      postImage = !null
      preQa = !null
      postQa = !null
    endif
    stackGrid = passGrid + Hash('width', passGrid['width'] + pad['cols'], $
      'height', passGrid['height'] + pad['rows'])
    percent = (nPasses eq 1) ? 50 : ((k eq 0) ? 48 : 68)
    passes.Add, burnmap_perimeter_model_pass(e, stack, stackGrid, shift, grid, onnxModel, $
      metadata, runtime, label, percent, modelStep, bandNames.ToArray(), cfg, cfgPy, helper, $
      run, step, RUNTIME_NAME=runtimeName, CUDA_DEVICE_ID=options['cuda_device_id'], $
      MODEL_INPUT_URI=(k eq 0) ? modelInputUri : '')
  endforeach

  ; 7. The clean-up. One pass (method none): the classification (threshold, clean-up, nodata
  ; where the pass has no observation) and the probability of its class bands (helper
  ; classification, probability). Two passes (c2e): the blend and the clean-up (helper
  ; blend_outputs): the logit of each pass from its class bands, the Hann-ratio weights, the
  ; postprocessor formula, then the classification (nodata where both passes have no
  ; observation) and the probability. From here on, every array and every output is on the grid
  ; (grid, gridPy, spatialRef), not on a padded grid. One spatial reference for the outputs: the
  ; grid.
  step = 'Model output'
  burnmap_perimeter_progress, run, 'Making the classification', 85
  spatialRef = ENVIStandardRasterSpatialRef(COORD_SYS_CODE=grid['epsg'], /PROJCS, $
    PIXEL_SIZE=[grid['res'], grid['res']], TIE_POINT_PIXEL=[0d, 0d], $
    TIE_POINT_MAP=[grid['x0'], grid['y1']])
  gridSize = [grid['width'], grid['height']]
  step = 'Clean-up'
  first = passes[0]
  if (nPasses eq 1) then begin
    classification = helper.classification(first['unburned'], first['burned'], cfgPy)
    probability = helper.probability(first['unburned'], first['burned'], cfgPy)
  endif else begin
    second = passes[1]
    ; /WRAP: a dict of arrays returned as a Hash would stay in IDL's Python (see
    ; burnmap_perimeter_date_image); the items are read one by one.
    blended = helper.blend_outputs(first['unburned'], first['burned'], second['unburned'], $
      second['burned'], cfgPy, /WRAP)
    classification = blended['classification']
    probability = blended['probability']
  endelse
  passes = !null
  first = !null
  second = !null
  blended = !null
  if (~array_equal(size(classification, /DIMENSIONS), gridSize) || $
    ~array_equal(size(probability, /DIMENSIONS), gridSize)) then $
    message, 'the helper gave a classification of ' + $
    strjoin(strtrim(size(classification, /DIMENSIONS), 2), ' x ') + ' and a probability of ' + $
    strjoin(strtrim(size(probability, /DIMENSIONS), 2), ' x ') + ' pixels, not the grid size ' + $
    strjoin(strtrim(gridSize, 2), ' x ') + '.', /NONAME

  ; 8. Outputs. The classification keeps the class names and colours of the model: the file has
  ; a colour table, and GDAL writes the class names to the .aux.xml file next to it. The output
  ; metadata: the same provenance items of the run in all four outputs (helper output_metadata;
  ; only the base names of the input files, never a folder), with what the tool found for each
  ; date (kind, BOA offset and its source, QA layer, cloud rule, CRS), the grid CRS, the
  ; Advanced options and the warnings.
  step = 'Output metadata'
  modelInfo = Hash('label', modelLabel, 'uri', onnxModel.URI, $
    'date', burnmap_perimeter_model_date(onnxModel))
  detection = Hash('options', optionsPy, 'crs', crsPy, 'plans', List(prePlanPy, postPlanPy), $
    'decisions', List(preDecisionPy, postDecisionPy))
  ; The runtime item names the GPU of a CUDA run (check_cuda_device).
  runtimeText = runtimeName
  if ((strupcase(runtimeName) eq 'CUDA') && (n_elements(cudaText) gt 0)) then $
    runtimeText = runtimeName + ' (' + cudaText + ')'
  outputMetadata = helper.output_metadata(cfgPy, modelInfo, $
    burnmap_perimeter_date_info(preRasters, preQaRaster, preProduct), $
    burnmap_perimeter_date_info(postRasters, postQaRaster, postProduct), runtimeText, !null, $
    detection, /WRAP)
  outputBandNames = output['band_names']
  step = 'OUTPUT_CLASSIFICATION_URI'
  burnmap_perimeter_progress, run, 'Writing the classification raster', 88
  colors = cfg['class_colors']
  lookup = bytarr(3, n_elements(classNames))
  foreach rgb, colors, i do lookup[*, i] = byte(rgb.ToArray())
  classMetadata = ENVIRasterMetadata()
  classMetadata.AddItem, 'band names', outputBandNames['classification']
  classMetadata.AddItem, 'classes', n_elements(classNames)
  classMetadata.AddItem, 'class names', classNames
  classMetadata.AddItem, 'class lookup', lookup
  outputClassification = burnmap_perimeter_export_cog(e, classification, spatialRef, $
    classMetadata, classificationUri, output['class_nodata'], $
    overviewResampling['classification'], cog, run, 'classification', gridPy, outputMetadata, $
    helper, cfgPy)
  burnmap_perimeter_check_output, outputClassification, grid, 'byte', 1, helper, cfgPy, $
    NODATA=output['class_nodata'], DATA=classification, BLOCKSIZE=cog['blocksize']

  step = 'OUTPUT_PROBABILITY_URI'
  burnmap_perimeter_progress, run, 'Writing the burn probability raster', 92
  probabilityMetadata = ENVIRasterMetadata()
  probabilityMetadata.AddItem, 'band names', outputBandNames['probability']
  outputProbability = burnmap_perimeter_export_cog(e, probability, spatialRef, $
    probabilityMetadata, probabilityUri, output['probability_nodata'], $
    overviewResampling['probability'], cog, run, 'probability', gridPy, outputMetadata, $
    helper, cfgPy)
  burnmap_perimeter_check_output, outputProbability, grid, 'float', 1, helper, cfgPy, $
    NODATA=output['probability_nodata'], DATA=probability, BLOCKSIZE=cog['blocksize']

  ; The perimeter, from one trace of the burned regions: the GeoPackage in the grid CRS (metres)
  ; and the GeoJSON file in WGS 84 longitude, latitude. This is the last step that a Cancel
  ; stops. ENVI reads both files back; OUTPUT_PERIMETER is the GeoJSON file as ENVI opens it, or
  ; !null without burned pixels (burnmap_perimeter_vectors).
  step = 'OUTPUT_PERIMETER_URI and OUTPUT_PERIMETER_GEOJSON_URI'
  burnmap_perimeter_progress, run, 'Writing the burn perimeter', 96
  count = long(helper.write_perimeter_gpkg(perimeterUri, classification, gridPy, cfgPy, $
    geojsonUri, outputMetadata))
  foreach file, [perimeterUri, geojsonUri] do if ~file_test(file) then $
    message, 'the helper did not write ' + file + '.', /NONAME
  outputPerimeter = burnmap_perimeter_vectors(e, perimeterUri, geojsonUri, count, grid['epsg'], $
    helper, cfgPy, run)
  ; Without burned pixels, no output points to the GeoJSON file. Without a path, it is then a
  ; temporary file of the run too: no parameter gives its name.
  if (geojsonTemporary && ~obj_valid(outputPerimeter)) then $
    burnmap_perimeter_mark_temporary, run, geojsonUri

  ; 9. Close the intermediate objects and delete the temporary files of the run.
  step = 'Temporary files'
  burnmap_perimeter_cleanup, run
  burnmap_perimeter_finish, run
  burnmap_perimeter_restore_limit, pySys, hadLimit, oldLimit
end

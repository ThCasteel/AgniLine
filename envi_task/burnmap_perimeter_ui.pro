;+
; AgniLine Burn Perimeter: the ENVI Toolbox extension (docs/ENVI_TOOL.md).
;
; This file is a template. `uv run python -m burnmap.envi.deploy` fills the values in @...@:
; the display name and the Toolbox folder from configs/envi_v1.yaml (tool), and the names of the
; task file and the style file. Then deploy compiles it with idl.exe into
; burnmap_perimeter_ui.sav and puts that file in the ENVI extensions folder (with --source,
; deploy puts the filled .pro file there). Do not edit the installed copy: deploy again.
;
; The extension works as the ENVI Deep Learning tools do: one task dialog from the task file and
; the style file, opened with ENVIUI::RunTask. The dialog is not modal. Its menu next to OK has
; Save Parameter Values, Restore Parameter Values and Run Task in the Background. After OK, ENVI
; runs the task with a progress dialog (Cancel stops the task), adds the outputs to the Data
; Manager and displays each raster output whose "Display result" box is set. The perimeter
; output (OUTPUT_PERIMETER, the GeoJSON file) has no row and no box in the dialog, because it has
; no uri_param in the task: ENVI displays it after each run with burned pixels, and there is no
; perimeter output without burned pixels. ENVI draws it in its default vector colour (red); the
; task cannot set the colour of the layer that ENVI makes (docs/ENVI_TOOL.md). The extension does
; not arrange layers. The model is a drop-down list of the installed models (task parameter
; MODEL); its default is in the task file, so this routine sets no parameter value.
;
; The task folder is found when the tool runs, not at deploy time. It is the folder of the task
; routine burnmap_perimeter (burnmap_perimeter.sav, or burnmap_perimeter.pro after a deploy
; with --source). When ENVI starts, it puts its custom code folders and their subfolders on the
; IDL path, so IDL finds the routine in the burnmap folder. The task folder also holds the task
; file, the style file, the model files, burnmap_envi.py and burnmap_envi.json.
;
; Toolbox: restart ENVI after the deploy. The tool is in the Toolbox folder of PATH. The TOOLTIP
; keyword of ENVI::AddExtension (ENVI 5.7 and later) gives the text that ENVI shows when the
; pointer is on the Toolbox item.
;
; The QA fields: the style sets the CALLBACK_FUNCTION burnmap_perimeter_ui_qa_callback on the
; raster, product and QA fields of both dates, as ENVI's own tools do (SpectralIndex,
; ConfigureOnnxModel). After the user changes a raster or product field, the callback finds the QA
; layer of the date as the task routine does and fills the QA field, with "Found: <file and band>"
; under it; after the user picks a QA raster, the label says "Given: <file>". The callback is in
; this file, so deploy compiles it into burnmap_perimeter_ui.sav, which ENVI restores when it
; starts. An empty QA field means "Automatic": the task routine searches again when it runs.
;-

;+
; Called when ENVI starts: puts the tool into the Toolbox, with a tooltip.
;-
pro burnmap_perimeter_ui_extensions_init
  compile_opt idl2, hidden

  e = ENVI(/CURRENT)
  e.AddExtension, '@DISPLAY_NAME@', 'burnmap_perimeter_ui', PATH='@TOOLBOX_PATH@', $
    TOOLTIP='Maps the burned area and its perimeter from one pre-fire and one post-fire image.'
end

;+
; The task folder: the folder of the compiled or restored routine burnmap_perimeter. When the
; routine is not loaded yet, IDL loads it from the IDL path (.pro or .sav).
;
; :Returns: String
;-
function burnmap_perimeter_ui_task_dir
  compile_opt idl2, hidden

  routine = 'burnmap_perimeter'
  if (routine_filepath(routine) eq '') then begin
    catch, err
    if (err eq 0) then resolve_routine, routine, /COMPILE_FULL_FILE, /NO_RECOMPILE
    catch, /CANCEL
  endif
  path = routine_filepath(routine)
  if (path eq '') then $
    message, 'IDL cannot find the task routine ' + routine + ' (' + routine + '.sav or ' + $
    routine + '.pro) on the IDL path. Install the tool again (uv run python -m ' + $
    'burnmap.envi.deploy) and restart ENVI.', /NONAME
  return, file_dirname(path)
end

;+
; Writes the label under a QA field and records the text in the common block of the callback
; (labels: QA field widget -> text).
;
; The style gives the QA fields a blank first label (one space: no text under the boxes at
; first). ENVI makes the label row of a field only when the style gives it a label that is not
; empty, and that row is a WIDGET_LABEL in the base BOTTOM_LABEL_BASE. The field object of the
; sheet (ENVIRaster_UI) gives that base, but its UpdateBottomLabel changes nothing: it acts on a
; base of its own that is not built (observed in ENVI 6.3 headless). So this routine sets the text
; of the label widget, with DYNAMIC_RESIZE, because the blank label is only a few pixels wide.
; Without a label row it records the text only.
;
; :Params:
;   qaUI: in, required, ENVIParameterUI
;   key: in, required, Long
;     The widget of the QA field.
;   text: in, required, String
;-
pro burnmap_perimeter_ui_qa_label, qaUI, key, text
  compile_opt idl2, hidden
  common burnmap_perimeter_ui_qa, filled, labels

  if ~isa(labels, 'Hash') then labels = Hash()
  labels[key] = text
  qaUI.GetProperty, BOTTOM_LABEL_BASE=base
  if (n_elements(base) ne 1) then return
  if ~widget_info(base, /VALID_ID) then return
  label = widget_info(base, /CHILD)
  if ~widget_info(label, /VALID_ID) then return
  if (widget_info(label, /NAME) ne 'LABEL') then return
  widget_control, label, /DYNAMIC_RESIZE, SET_VALUE=text
end

;+
; The CALLBACK_FUNCTION of the fields PRE_RASTERS, PRE_PRODUCT, PRE_QA_RASTER, POST_RASTERS,
; POST_PRODUCT and POST_QA_RASTER (style sheet). ENVI calls it with the widget of the parameter
; sheet and the field (ENVIParameterUI) after the field changes.
;
; A raster or product field: the callback finds the QA layer of the date as the task routine
; does (burnmap_perimeter_dialog_qa in burnmap_perimeter.sav: the input kind for the product of
; the date, the bands of one scene, then a band named SCL or Fmask, the SCL raster of a SAFE, or a
; file with the same tile and time next to the rasters; the type must be the QA type of the
; product: SCL for Sentinel-2 Level-2A, Fmask for the HLS products), puts it into the QA field of
; the date and writes "Found: <file and band>" under that field. Without a QA layer, the field
; stays empty and the label says that the task masks bright pixels; when the search stops with an
; error (for example a band is missing, or the rasters look like another product), the label
; gives the message. Without rasters, the label is blank again (the first label of the style). A
; QA raster that the user picked stays (a manual pick wins): the callback replaces or clears only
; a value that it set itself (the common block records it for each QA field, and the last label
; text).
;
; A QA field: a raster that the user picked gives "Given: <file>" at once.
; The value that the callback set itself keeps its "Found" label; the callback records that value
; before it sets the field, so that the event of its own SetValue changes nothing. When the user
; clears a value that the callback set, the label is blank (Automatic: the task searches when it
; runs). The QA field branch never sets a field value, so there is no loop of events.
;
; The callback never stops with an error: ENVI would show it as an error of the dialog.
;
; :Returns: 1
; :Params:
;   wid: in, required, Long
;     The widget of the parameter sheet.
;   oUI: in, required, ENVIParameterUI
;     The field that changed.
;-
function burnmap_perimeter_ui_qa_callback, wid, oUI
  compile_opt idl2, hidden
  common burnmap_perimeter_ui_qa, filled, labels

  catch, err
  if (err ne 0) then begin
    catch, /CANCEL
    message, /RESET
    return, 1
  endif
  if ~isa(filled, 'Hash') then filled = Hash()
  oUI.GetProperty, NAME=name
  prefix = (strsplit(strupcase(name), '_', /EXTRACT))[0]
  rastersUI = IDLcfCWParameterSheetGetUIParameter(wid, prefix + '_RASTERS')
  productUI = IDLcfCWParameterSheetGetUIParameter(wid, prefix + '_PRODUCT')
  qaUI = IDLcfCWParameterSheetGetUIParameter(wid, prefix + '_QA_RASTER')
  key = qaUI.GetWidgetID()
  current = qaUI.GetValue()
  auto = 0b
  if (isa(current, 'ENVIRaster') && filled.HasKey(key)) then auto = filled[key] eq current
  if (strupcase(name) eq prefix + '_QA_RASTER') then begin
    if auto then return, 1
    if isa(current, 'ENVIRaster') then begin
      if filled.HasKey(key) then filled.Remove, key
      burnmap_perimeter_ui_qa_label, qaUI, key, 'Given: ' + file_basename(string(current.URI))
    endif else if filled.HasKey(key) then begin
      filled.Remove, key
      burnmap_perimeter_ui_qa_label, qaUI, key, ' '
    endif else begin
      ; Empty, and not a value of the callback: the callback cleared it itself (its label
      ; stays), or the user cleared a raster that the user picked (blank label).
      text = (isa(labels, 'Hash') && labels.HasKey(key)) ? labels[key] : ''
      if (strpos(text, 'Given: ') eq 0) then burnmap_perimeter_ui_qa_label, qaUI, key, ' '
    endelse
    return, 1
  endif
  if (isa(current, 'ENVIRaster') && ~auto) then begin
    burnmap_perimeter_ui_qa_label, qaUI, key, 'Given: ' + file_basename(string(current.URI))
    return, 1
  endif
  rasters = rastersUI.GetValue()
  found = Hash('raster', !null, 'rule', '', 'text', '', 'error', '')
  if (n_elements(rasters) gt 0) then begin
    void = burnmap_perimeter_ui_task_dir()
    found = burnmap_perimeter_dialog_qa(rasters, productUI.GetValue(), prefix)
  endif
  raster = found['raster']
  if isa(raster, 'ENVIRaster') then begin
    filled[key] = raster
    qaUI.SetValue, raster
    burnmap_perimeter_ui_qa_label, qaUI, key, 'Found: ' + found['text']
    return, 1
  endif
  if filled.HasKey(key) then begin
    filled.Remove, key
    qaUI.SetValue, !null
  endif
  if (found['error'] ne '') then begin
    text = 'Not found: ' + found['error']
  endif else if (found['rule'] eq 'none') then begin
    text = 'Found: none. The task masks bright pixels as cloud.'
  endif else text = ' '  ; no rasters: the blank first label of the style
  burnmap_perimeter_ui_qa_label, qaUI, key, text
  return, 1
end

;+
; Opens the task dialog (ENVIUI::RunTask). ENVI runs the task after OK and shows the outputs.
; Cancel in the dialog closes it without an error. This routine ends when the dialog opens.
;
; :Params:
;   event: in, optional
;     The Toolbox event. Not used.
;-
pro burnmap_perimeter_ui, event
  compile_opt idl2, hidden

  catch, err
  if (err ne 0) then begin
    catch, /CANCEL
    if obj_valid(e) then e.ReportError, '@DISPLAY_NAME@: ' + !error_state.msg
    message, /RESET
    return
  endif

  e = ENVI(/CURRENT)
  if (e eq !null) then e = ENVI()

  taskDir = burnmap_perimeter_ui_task_dir()
  taskFile = filepath('@TASK_FILE@', ROOT_DIR=taskDir)
  styleSheet = filepath('@STYLE_FILE@', ROOT_DIR=taskDir)
  foreach file, [taskFile, styleSheet] do if ~file_test(file) then $
    message, 'the file ' + file + ' is missing. Install the tool again ' + $
    '(uv run python -m burnmap.envi.deploy).', /NONAME

  e.UI.RunTask, ENVITask(taskFile), STYLE_SHEET=styleSheet
end

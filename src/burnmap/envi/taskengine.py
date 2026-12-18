"""Run ENVI tasks headless through ENVI's task engine.

`taskengine.exe ENVI` reads one task request as JSON on stdin and writes the output parameters as
JSON on stdout; this is all that NV5's envipyengine does. A failed task exits non-zero with an
empty stdout and the error text on stderr. Observed on ENVI 6.3 + Deep Learning Runtime 4.0.1:

- A raster input is `{"url": <path>, "factory": "URLRaster"}`; an ONNX model input is
  `{"url": <path>, "factory": "DeepLearningOnnxModel"}`.
- A Hash input (INPUT_METADATA) must be an IDL "dehydrated" Hash; a plain JSON object is refused:
  `{"fold_case": false, "elements": {key: {"type": "LONG", "dehydratedForm": value}}}`.
- A failed classification still leaves full-size output files, and a later run refuses an output
  path that exists. Callers use a new output folder per run and remove the files after a failure.

The executable comes from `--taskengine`, else the environment variable ENVI_TASKENGINE, else the
standard install folders below. No key or token is involved.
"""

import glob
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TASKENGINE_ENV = "ENVI_TASKENGINE"
ENGINE = "ENVI"
# NV5 install folders (the newest version sorts last). A fact of the platform, not a setting.
INSTALL_PATTERNS = {
    "win32": "C:/Program Files/NV5/ENVI*/IDL*/bin/bin.x86_64/taskengine.exe",
    "linux": "/usr/local/nv5/envi*/idl*/bin/bin.linux.x86_64/taskengine",
}
RASTER_FACTORY = "URLRaster"
ONNX_MODEL_FACTORY = "DeepLearningOnnxModel"
KILL_WAIT_S = 30  # seconds to collect a killed process tree
# Files of the Deep Learning engine whose versions envi-run records (DL Runtime 4.0.1 layout).
ENGINE_FILES = {
    "onnxruntime": "onnxruntime/capi/onnxruntime.dll",
    "python": "python312.dll",
    "cudart": "cudart64_12.dll",
    "cudnn": "cudnn64_9.dll",
}
# IDL type names of the dehydrated Hash values (Python bool is checked before int).
IDL_TYPES = ((bool, "BOOLEAN"), (int, "LONG"), (float, "DOUBLE"), (str, "STRING"))


class TaskError(RuntimeError):
    """An ENVI task failed: non-zero exit, no JSON output, or a timeout."""


@dataclass(frozen=True)
class TaskResult:
    task: str
    output: dict[str, Any]  # the "outputParameters" of the task
    stderr: str
    wall_s: float  # wall-clock seconds of the taskengine process


def find_taskengine(path: str | Path | None = None) -> Path:
    """The taskengine executable: `path`, else $ENVI_TASKENGINE, else the newest install."""
    if path is None:
        path = os.environ.get(TASKENGINE_ENV) or None
    if path is None:
        pattern = INSTALL_PATTERNS.get(sys.platform)
        found = sorted(glob.glob(pattern)) if pattern else []
        if not found:
            raise TaskError(
                f"taskengine not found: pass --taskengine or set {TASKENGINE_ENV} "
                f"(searched {pattern!r})"
            )
        path = found[-1]
    path = Path(path)
    if not path.is_file():
        raise TaskError(f"taskengine not found at {path}")
    return path


def raster_ref(path: str | Path) -> dict[str, str]:
    """A task input that opens a raster file."""
    return {"url": Path(path).resolve().as_posix(), "factory": RASTER_FACTORY}


def onnx_model_ref(path: str | Path) -> dict[str, str]:
    """A task input that opens a configured ENVI ONNX model (.envi.onnx)."""
    return {"url": Path(path).resolve().as_posix(), "factory": ONNX_MODEL_FACTORY}


def dehydrate_hash(values: Mapping[str, Any]) -> dict[str, Any]:
    """An IDL Hash in the dehydrated form that taskengine accepts for a Hash parameter.

    Values may be bool, int, float or str. Keys keep their case (`fold_case` false).
    """
    elements = {}
    for key, value in values.items():
        for kind, name in IDL_TYPES:
            if isinstance(value, kind):
                elements[str(key)] = {"type": name, "dehydratedForm": value}
                break
        else:
            raise TypeError(f"{key}: {type(value).__name__} cannot go into an IDL Hash here")
    return {"fold_case": False, "elements": elements}


class WindowsJob:
    """A Windows job object: every process in it, also a child whose parent has exited, is
    killed by `terminate` and when the job is closed (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)."""

    KILL_ON_JOB_CLOSE = 0x2000
    EXTENDED_LIMIT_INFORMATION = 9  # JobObjectExtendedLimitInformation

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        class Basic(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class Extended(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", Basic),
                ("IoInfo", ctypes.c_ulonglong * 6),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.handle = self._kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        info = Extended()
        info.BasicLimitInformation.LimitFlags = self.KILL_ON_JOB_CLOSE
        ok = self._kernel.SetInformationJobObject(
            wintypes.HANDLE(self.handle),
            self.EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            self.close()
            raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")

    def add(self, process: subprocess.Popen) -> None:
        from ctypes import wintypes

        handle = wintypes.HANDLE(int(process._handle))  # Popen keeps the process handle here
        if not self._kernel.AssignProcessToJobObject(wintypes.HANDLE(self.handle), handle):
            raise OSError("AssignProcessToJobObject failed")

    def terminate(self) -> None:
        from ctypes import wintypes

        self._kernel.TerminateJobObject(wintypes.HANDLE(self.handle), 1)

    def close(self) -> None:
        from ctypes import wintypes

        if self.handle:
            self._kernel.CloseHandle(wintypes.HANDLE(self.handle))
            self.handle = None


def kill_tree(process: subprocess.Popen, job: "WindowsJob | None" = None) -> None:
    """Kill a process and every process it started, then collect it."""
    if job is not None:
        job.terminate()
    elif sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(process.pid)],
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    else:
        import signal

        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.communicate(timeout=KILL_WAIT_S)
    except subprocess.TimeoutExpired:
        process.kill()


def runtime_versions(taskengine_path: str | Path) -> dict[str, str | None]:
    """File versions of the Deep Learning engine next to a taskengine install (Windows).

    Reads `<ENVI root>/resource/deep_learning_runtime/engine/_internal/<dll>`; a missing file
    or another platform gives None. ONNX Runtime 1.20.2 shows as 1.20.25.x (build number).
    """
    parents = Path(taskengine_path).resolve().parents  # .../ENVI63/IDL93/bin/bin.x86_64
    if len(parents) < 4:
        return dict.fromkeys(ENGINE_FILES)
    engine = parents[3] / "resource" / "deep_learning_runtime" / "engine" / "_internal"
    return {name: _file_version(engine / rel) for name, rel in ENGINE_FILES.items()}


def _file_version(path: Path) -> str | None:
    if sys.platform != "win32" or not path.is_file():
        return None
    import ctypes
    from ctypes import wintypes

    api = ctypes.windll.version
    size = api.GetFileVersionInfoSizeW(str(path), None)
    if not size:
        return None
    buffer = ctypes.create_string_buffer(size)
    if not api.GetFileVersionInfoW(str(path), 0, size, buffer):
        return None
    pointer, length = ctypes.c_void_p(), wintypes.UINT()
    if not api.VerQueryValueW(buffer, "\\", ctypes.byref(pointer), ctypes.byref(length)):
        return None
    info = ctypes.cast(pointer, ctypes.POINTER(ctypes.c_uint32 * 13)).contents
    major, minor = info[2], info[3]  # VS_FIXEDFILEINFO dwFileVersionMS, dwFileVersionLS
    return f"{major >> 16}.{major & 0xFFFF}.{minor >> 16}.{minor & 0xFFFF}"


def run_task(
    command: Sequence[str | Path],
    task: str,
    parameters: Mapping[str, Any],
    timeout_s: float,
    cwd: str | Path | None = None,
) -> TaskResult:
    """Run one ENVI task. `command` is the taskengine executable (or an interpreter and a
    script). Raises TaskError with the engine's stderr when the task fails."""
    request = json.dumps({"taskName": task, "inputParameters": dict(parameters)}).encode("utf-8")
    args = [str(part) for part in command] + [ENGINE]
    start = time.perf_counter()
    process = subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=None if cwd is None else str(cwd),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        start_new_session=sys.platform != "win32",  # POSIX: one process group to kill
    )
    job = None
    if sys.platform == "win32":
        try:
            job = WindowsJob()
            job.add(process)
        except OSError:
            if job is not None:
                job.close()
            job = None  # fall back to taskkill /T
    try:
        out, err = process.communicate(request, timeout=timeout_s)
    except subprocess.TimeoutExpired as error:
        # taskengine starts the Deep Learning engine as a child that holds the pipes, so kill
        # every process of the run, also a child whose parent has already exited.
        kill_tree(process, job)
        raise TaskError(f"{task}: no answer within {timeout_s} s; process tree killed") from error
    finally:
        if job is not None:
            job.close()
    wall = time.perf_counter() - start
    stdout = out.decode("utf-8", "replace").strip()
    stderr = err.decode("utf-8", "replace").strip()
    if process.returncode != 0:
        raise TaskError(f"{task}: exit {process.returncode}: {stderr or stdout or 'no message'}")
    try:
        answer = json.loads(stdout) if stdout else {}
    except json.JSONDecodeError as error:
        raise TaskError(f"{task}: the output is not JSON: {stdout[:500]}") from error
    return TaskResult(task, dict(answer.get("outputParameters") or {}), stderr, wall)

"""ENVI application support: run ENVI headless, check it with ONNX Runtime.

- `taskengine`: run one ENVI task through `taskengine.exe ENVI` (JSON on stdin and stdout).
- `tiles`: the tile rule of ENVI's DeepLearningPixelClassification, emulated in numpy.
- `run`: the `envi-run` command. It configures the exported model for ENVI, classifies the dev
  fires with ENVI and compares the result with ONNX Runtime.

This package runs in the project environment, not in the ENVI sandbox. The scripts that run inside
ENVI are in the top-level `envi/` folder.
"""

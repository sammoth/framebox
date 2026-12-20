<p align="center">
  <img src="assets/icon.png" width="128" alt="Framebox icon">
</p>

<p align="center">Video frame interpolation, slow motion and VTSuperResolution ML upscaling on macOS, running <a href="https://github.com/GSeanCDAT/GIMM-VFI">GIMM-VFI</a> (NeurIPS 2024) on the GPU via <a href="https://github.com/ml-explore/mlx-swift">MLX</a>.</p>

- reads anything ffmpeg can decode, including VFR
- slowdown preview and live render view
- FlowFormer (`gimmvfi_f_arb_lpips`, ~120 MB, default) or RAFT (`gimmvfi_r_arb_lpips`, ~80 MB, ~2× faster)

<p align="center">
  <img src="assets/screenshot.png" alt="Screenshot">
</p>

## Licences

`make` downloads each model from its authors, converts it, and builds everything on your Mac.

- **Framebox code:** MIT ([LICENSE](LICENSE))
- **GIMM-VFI ports** (`Sources/GIMM/`, `python/gimm_mlx/`, marked with headers and listed in `LICENSE`): S-Lab License 1.0, non-commercial use only ([text](LICENSES/GIMM-VFI-S-Lab-1.0.txt))
- **Model weights** (`make weights`): S-Lab License 1.0, non-commercial use only
- **ffmpeg:** not bundled

Upstream projects are listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## Requirements

- Apple Silicon Mac, macOS 26+
- Xcode 26+ with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`). `swift build` can't compile MLX's Metal shaders, so `xcodebuild` is required.
- ffmpeg: `brew install ffmpeg-full` (full build needed for rubberband stretching, else uses `atempo`)
- Python 3.11 and [uv](https://github.com/astral-sh/uv) (or `venv`/`pip`) for converting the weights once; PyTorch goes into `python/.venv`

## Build

```sh
make        # fetches + converts weights on first run, builds dist/Framebox.app
make run    # build and open
make help   # other targets
```

## Layout

| Path | |
|---|---|
| `Sources/GIMM` | Swift MLX port of GIMM-VFI (F and R) plus video pipeline in `Video/` (ffmpeg decode, render, AVAssetWriter output, preview player) |
| `Sources/Framebox` | SwiftUI app |
| `Sources/gimm-cli` | CLI: `pair`, `video`, `frame`, `verify`, `bench` |
| `python/gimm_mlx` | Python MLX reference port and `convert.py` (PyTorch → MLX safetensors) |
| `python/gimm_mlx/tests` | PyTorch parity tests, fixture export, benchmark |
| `python/reference/gimm-vfi.patch` | patch to run upstream PyTorch GIMM-VFI on macOS for testing |
| `scripts/` | build and setup scripts used by the Makefile |
| `assets/` | icon (`icon.blend`, built by `scripts/icon-scene.py`), render, `AppIcon.icns`, screenshot; `make icon` re-renders |
| `tools/run-test.sh` | runs the app offscreen with scripted `FRAMEBOX_TEST_ACTIONS` |



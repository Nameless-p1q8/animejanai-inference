# VideoJaNai, mpv-AnimeJaNai & MangaJaNai AMD Optimizer

High-performance AMD RDNA3 / RDNA4 Vulkan (`cm16` FP16 + RDNA4 FP8 WMMA) inference engine, vectorized `TemporalFix`, and zero-copy Windows `av1_amf` / `hevc_amf` offline encoding pipeline for all three `libaji` apps:

- **[VideoJaNai 2.15.0](https://github.com/the-database/VideoJaNai)** (offline video upscaling & encoding)
- **[mpv-AnimeJaNai 3.13.0](https://github.com/the-database/mpv-AnimeJaNai)** (real-time video playback upscaling)
- **[MangaJaNai GUI 2.9.0 / MangaJaNaiCLI](https://github.com/the-database/MangaJaNaiGUI)** (still image / manga / illustration upscaling)

Based on **[the-database/animejanai-inference](https://github.com/the-database/animejanai-inference)**.

> **Disclosure:** The AMD Vulkan kernel optimizations, RDNA4 FP8 WMMA shaders, vectorized `TemporalFix`, zero-copy Windows AMF/VCN encoding pipeline, benchmark tooling, and compatibility test suites in this repository were **implemented with the help of AI**, and were built, profiled, and verified directly on an **AMD Radeon RX 9070 XT** (Windows 11, Adrenalin 26.12.1) against FP32 CPU references, DirectML, and a multi-format VideoJaNai compatibility test suite.

---

## Highlights — v1.2.0 (AMD Radeon RX 9070 XT, Windows 11)

All speedups below are measured against **Stock DirectML** (the default backend VideoJaNai, mpv-AnimeJaNai, and MangaJaNai ship on Windows AMD GPUs):

- **VideoJaNai 2.15.0 (1080p → 4K 10-bit `av1_amf`):** Up to **3.22× faster** (`HD V3.1 Performance`: `58.8 → 189.6 fps`, **~3.0 min** for a 24-min episode; `HD V3.1 Balanced`: `50.9 → 119.2 fps`, **2.34×**; `SD Compact`: `26.5 → 68.8 fps`, **2.60×**; `RIFE v4.26`: `80.2 → 170.9 fps`, **2.13×**), plus **AV1 `show_existing_frame` OBU bypass** for 0 ms VCN encode time on held anime frames.
- **mpv-AnimeJaNai 3.13.0 (Real-time 1080p → 4K playback):** **1.76× to 2.44× faster** across every profile (`HD V3.1 Performance`: `93.2 → 190.0 fps`; `HD V3.1 Balanced`: `53.3 → 111.4 fps`; `SD Compact`: `26.5 → 64.7 fps`; `TemporalFix s3 + HD Perf`: `22.2 → 40.1 fps`, turning stuttering playback into smooth real-time 24 fps).
- **MangaJaNai GUI 2.9.0 / IllustrationJaNai (1024×1440 page):** **1.47× to 4.55× faster** (`4x FDAT-M`: `13.73s → 3.02s`, **4.55×**; `2x FDAT-M`: `2.67s → 0.79s`, **3.37×**; `2x ESRGAN`: `1.52s → 0.86s`, **1.77×** with **76% less activation VRAM**; plus bf16 `HAT-L` / `DAT-2` support that DirectML cannot load).
- **RDNA4 FP8 Hardware WMMA (`388.6 TFLOPS`):** Pure GPU `SD Compact` (`1080p → 4K`) drops to **`11.59 ms`** (**3.14× faster than DirectML**, faster than RTX 5090 CUDA-native's `12.12 ms`), `HD V3.1 Performance` drops to **`3.81 ms`**, and `HD V3.1 Balanced` drops to **`6.71 ms`** (`45.0–47.1 dB PSNR` vs FP32; set `AJI_VK_FP8=0` at any time for exact `62–66 dB` FP16).
- **One drop-in zip for all 3 apps:** Keep **Backend = `DirectML`**; `aji.dll` automatically routes AMD RDNA3/4 hardware-WMMA GPUs to tuned Vulkan and lazily falls back to real `aji_dml.dll` for any unsupported model.

---

## Quick Install (Windows x64 — All 3 Apps)

Download **`AnimeJaNai-AMD-Optimizer-v1.2.0-win-x64.zip`** (~9 MB) from the **[Releases](../../releases)** page. It contains `aji.dll`, `aji_vk.dll`, `aji_dml.dll` (real DirectML fallback), and `aji_encode.exe`.

### 1. VideoJaNai 2.15.0
1. Close VideoJaNai and open `VideoJaNai\animejanai\inference\`.
2. **Back up** the existing `aji.dll`, `aji_vk.dll`, `aji_dml.dll`, and `aji_encode.exe`, then copy all 4 files from the zip into `VideoJaNai\animejanai\inference\`.
3. Open VideoJaNai → **App Settings**:
   - **Uncheck `Auto Update`** (so future updates don't overwrite the tuned files).
   - Keep **Backend = `DirectML`** and select your discrete AMD GPU.
4. In **Output**, pick **Encoder = `AMD`**, **Codec = `AV1`** (or `HEVC`), **Output format = `10-bit 4:2:0`**, and keep **Final Resize = `0 px` / `100%`** to stay on the zero-copy GPU path.
   - Recommended **FFmpeg Output Video Settings** for 10-bit AV1:
     - **Fastest (~180–200+ fps on HD Performance, small file):**
       ```text
       av1_amf -quality balanced -rc cqp -qp_i 49 -qp_p 49
       ```
     - **Highest compression efficiency (~75–80 fps ceiling at 4K 10-bit):**
       ```text
       av1_amf -quality quality -rc cqp -qp_i 49 -qp_p 49
       ```
     - **Adaptive quality-based VBR (CRF-like, `1–51` scale; lower = higher quality):**
       ```text
       av1_amf -quality balanced -rc qvbr -qvbr_quality_level 22 -b:v 50M -maxrate 75M
       ```

### 2. mpv-AnimeJaNai 3.13.0
1. Close `mpv` and open `mpv-upscale-2x_animejanai-v3.13.0\animejanai\inference\`.
2. **Back up** `aji.dll`, `aji_vk.dll`, and `aji_dml.dll`, then copy `aji.dll`, `aji_vk.dll`, and `aji_dml.dll` from the zip into that folder *(you don't need `aji_encode.exe` for mpv)*.
3. Keep `backend=DirectML` in `animejanai\animejanai.conf` — on AMD RDNA3/4 GPUs `aji.dll` automatically uses Vulkan `cm16` / FP8 WMMA.
   - *(Note: requires mpv-AnimeJaNai **3.13.0+** matching ABI v9; older 3.7.x releases use an older `libaji` ABI.)*

### 3. MangaJaNai GUI 2.9.0 / MangaJaNaiCLI
1. Close MangaJaNai GUI and locate the folder containing `aji.dll` (alongside `aji_dml.dll`, `onnxruntime.dll`, and `DirectML.dll`).
2. **Back up** `aji.dll`, `aji_vk.dll` (if present), and `aji_dml.dll`, then copy `aji.dll`, `aji_vk.dll`, and `aji_dml.dll` from the zip into that folder.
3. Keep **Backend = `DirectML`** and select your discrete AMD GPU (and uncheck **Auto Update** if enabled).
   - *(Note: on first run of a new model/tile size, `aji_vk` spends ~1–2 seconds auto-tuning tile variants and caches the result in a `.variants` file next to the model.)*

### Optional Environment Toggles
- `AJI_VK_FP8=0` — disable RDNA4 FP8 WMMA and use exact FP16 `cm16` (`62–66 dB` vs FP32).
- `AJI_NO_AMD_VK_BRIDGE=1` — bypass the AMD Vulkan bridge and force stock DirectML (`aji_dml.dll`).
- `AJI_AMF_HWDEC=1` — force D3D11VA hardware decode instead of CPU decode offload when encoding `≤1080p` to AMF.
- `AJI_AV1_SKIP_HELD=0` — disable AV1 `show_existing_frame` OBU bypass on held frames.

---

## Hardware Compatibility (CPUs & GPUs)

Every feature is gated by runtime hardware capability checks:

| Hardware | Status | Automatic Behavior |
|---|---|---|
| **Intel & AMD x64 CPUs** | **Supported** | Runtime CPUID check (`cpu_has_avx2()`) enables AVX2 held-frame detection & planar upload on Intel Haswell (4th-gen, 2013)+ and AMD Zen+ CPUs; older CPUs fall back cleanly to scalar C. |
| **AMD RDNA 4** *(RX 9000)* | **Verified** *(RX 9070 XT)* | Full v1.2.0 stack: RDNA4 **FP8 WMMA**, tuned **FP16 `cm16`**, vectorized `TemporalFix`, MangaJaNai bridge, and zero-copy `av1_amf` / VCN fast-path. |
| **AMD RDNA 3 / 3.5** *(RX 7000, 780M/880M/890M)* | **Supported** *(untested on physical RX 7000)* | Hardware WMMA detected (`bf16` cooperative matrix) → runs tuned **FP16 `cm16`**, vectorized `TemporalFix`, MangaJaNai bridge, and the full VideoJaNai `av1_amf` / VCN fast-path. Automatically skips FP8 (stays on exact FP16). |
| **AMD RDNA 2** *(RX 6000, 680M)* | **Verified safe fallback** | No hardware WMMA → inference stays on **DirectML** (`aji_dml.dll`) to avoid slow Vulkan `plain`, while VideoJaNai still gets zero-copy `hevc_amf` / VCN CPU-decode offload, 4-slot staging ring, and AVX2 held detection. |
| **NVIDIA / Intel GPUs** | **Untouched** | All AMD shader/dispatch changes are gated to vendor `0x1002`; non-AMD defaults are unchanged. |

---

## Benchmarks (AMD Radeon RX 9070 XT)

**Test system:** AMD Radeon RX 9070 XT (RDNA4, `1002:7550`, 16 GiB VRAM, stock clocks), Windows 11 Pro (build 26300), Adrenalin 26.12.1 (`32.0.32031.5009`, Vulkan 1.4.367).

### 1. VideoJaNai 2.15.0 — End-to-End 1080p → 4K 10-bit `av1_amf`

Warm runs on an identical 240-frame 1080p anime clip (`av1_amf -quality balanced -rc cqp -qp_i 49 -qp_p 49`, `--pix-fmt yuv420p10`, `--no-reuse-held-frames`) across **official shipped VideoJaNai models**:

![VideoJaNai 2.15.0 Stock DirectML vs AMD Optimizer v1.2.0 Speedup](docs/videojanai-amd-speedup.svg)

| VideoJaNai Model / Workflow | Output | Stock 2.15.0 (DirectML) | v1.1.0 (FP16 cm16) | **v1.2.0 (FP8 + VCN Fast-Path)** | **Speedup vs Stock** | Est. 24-min Episode |
|---|---|---:|---:|---:|---:|---:|
| **`HD V3.1 Performance` (2×)** | 1080p → 4K 10-bit AV1 | 58.8 fps | 176.1 fps | **189.6 fps** | **3.22×** | 9.7 min → **3.0 min** |
| **`HD V3.1 Balanced` (2×)** | 1080p → 4K 10-bit AV1 | 50.9 fps | 91.1 fps | **119.2 fps** | **2.34×** | 11.2 min → **4.8 min** |
| **`SD Compact` (2×)** | 1080p → 4K 10-bit AV1 | 26.5 fps | 40.4 fps | **68.8 fps** | **2.60×** | 21.5 min → **8.3 min** |
| **`TemporalFix s3` (1×)** | 1080p → 1080p 10-bit AV1 | 31.9 fps | 53.4 fps | **59.7 fps** | **1.87×** | 17.9 min → **9.6 min** |
| **`TemporalFix s3 + HD Perf` (2×)** | 1080p → 4K 10-bit AV1 | 24.6 fps | 42.1 fps | **48.5 fps** | **1.97×** | 23.2 min → **11.8 min** |
| **`RIFE v4.26` (2× interp)** | 1080p 24 → 48 fps AV1 | 80.2 fps | 119.5 fps | **170.9 fps** | **2.13×** | 14.2 min → **6.7 min** |
| **`RIFE v4.26 + HD Perf` (2×+2×)** | 1080p → 4K 48 fps AV1 | 37.2 fps | 56.2 fps | **73.9 fps** | **1.99×** | 30.7 min → **15.5 min** |

*With VideoJaNai's default held-frame reuse enabled, real anime episodes (typically 20–35% held frames) bypass both GPU upload and VCN encoding via AV1 `show_existing_frame` OBUs for even faster completion.*

### 2. mpv-AnimeJaNai 3.13.0 — Real-Time 1080p → 4K Playback

Measured with real `mpv.exe --no-config --hwdec=d3d11va --vo=null --ao=null --untimed` on a 451-frame 1080p anime clip:

![mpv-AnimeJaNai 3.13.0 Stock DirectML vs AMD Optimizer v1.2.0 Speedup](docs/mpv-amd-speedup.svg)

| mpv-AnimeJaNai Profile | Output | Stock 3.13.0 (DirectML) | v1.1.0 (FP16 cm16) | **v1.2.0 (FP8 + Vec TFix)** | **Speedup vs Stock** |
|---|---|---:|---:|---:|---:|
| **`HD V3.1 Performance` (2×)** | 1080p → 4K | 93.2 fps | 157.7 fps | **190.0 fps** | **2.04×** |
| **`HD V3.1 Balanced` (2×)** | 1080p → 4K | 53.3 fps | 84.2 fps | **111.4 fps** | **2.09×** |
| **`SD Compact` (2×)** | 1080p → 4K | 26.5 fps | 38.6 fps | **64.7 fps** | **2.44×** |
| **`TemporalFix s3` (1×)** | 1080p | 27.7 fps | 44.4 fps | **48.8 fps** | **1.76×** |
| **`TemporalFix s3 + HD Perf` (2×)** | 1080p → 4K | 22.2 fps *(drops frames)* | 35.8 fps | **40.1 fps** *(smooth 24p)* | **1.81×** |
| **`RIFE v4.26 + HD Perf` (2×+2×)** | 1080p → 4K 48 fps | 52.7 fps | 90.0 fps | **103.7 fps** | **1.97×** |

### 3. MangaJaNai & IllustrationJaNai (`aji_image --backend dml`, 1024×1440 page)

Measured end-to-end (model load + GPU tiling + upscale + save) comparing Stock DirectML (`AJI_NO_AMD_VK_BRIDGE=1`) vs AMD Optimizer (`aji.dll` bridge → Vulkan `cm16`):

| Model (1024×1440 page) | Output Size | Stock DirectML | **AMD Optimizer** | **Speedup** | Parity / Notes |
|---|---|---:|---:|---:|---|
| `2x_MangaJaNai_1600p_V1_ESRGAN` | 2048×2880 | 1.52 s | **0.86 s** | **1.77×** | 56.0 dB RGB; 256 vs 1,066 MB act VRAM (-76%) |
| `4x_MangaJaNai_1600p_V1_ESRGAN` | 4096×5760 | 3.59 s | **2.45 s** | **1.47×** | Full 24 MP page on Vulkan `cm16` |
| `2x_IllustrationJaNai_V3detail_SPAN_S` | 2048×2880 | 0.46 s | **0.27 s** | **1.69×** | 56.9 dB vs DML |
| `2x_IllustrationJaNai_V3detail_FDAT_M` | 2048×2880 | 2.67 s | **0.79 s** | **3.37×** | 59.3 dB vs DML (max 2 levels) |
| `4x_IllustrationJaNai_V3detail_FDAT_M` | 4096×5760 | 13.73 s | **3.02 s** | **4.55×** | 60.4 dB vs DML |
| `4x_IllustrationJaNai_V3detail_DAT2_bf16` | 4096×5760 | Fails *(bf16 unsup)* | **8.10 s** | **Runs!** | Full 24 MP page on Vulkan `cm16` |
| `4x_IllustrationJaNai_V3detail_HAT_L_bf16` | 4096×5760 | Fails *(bf16 unsup)* | **18.88 s** | **Runs!** | Full 24 MP page on Vulkan `cm16` |

### 4. Pure GPU Inference Highlights — 1920×1080 Input

| Model | Stock DirectML | v1.1.0 (FP16 cm16) | **v1.2.0 (FP8 / Vec TFix)** | **Speedup vs Stock** | RTX 5090 CUDA ref |
|---|---:|---:|---:|---:|---:|
| `span-hd-performance` | 9.06 ms | 5.07 ms | **3.81 ms** *(262 fps)* | **2.38×** | 2.20 ms |
| `span-hd-balanced` | 17.45 ms | 10.35 ms | **6.71 ms** *(149 fps)* | **2.60×** | 4.75 ms |
| `compact-sd` | 36.45 ms | 25.16 ms | **11.59 ms** *(86 fps)* | **3.14×** | 12.12 ms |
| `temporalfix-s3` *(cached)* | 31.16 ms | 20.76 ms | **16.71 ms** *(60 fps)* | **1.86×** | 3.23 ms |
| `rife-4.26` | 13.82 ms | 4.40 ms | **4.40 ms** *(227 fps)* | **3.14×** | 2.02 ms |

See [BENCHMARKS.md](BENCHMARKS.md) and [bench/baseline-rx9070xt-vulkan.json](bench/baseline-rx9070xt-vulkan.json) for full methodology and FP16 `release_bench.py` data.

---

## What Changed vs Upstream (`the-database/animejanai-inference`)

1. **RDNA4 FP8 (E4M3) Hardware WMMA Kernels (`src/vk/device.{h,cpp}`, `kernels.{h,cpp}`, `executor.{h,cpp}`, `conv3x3_fp8_cm16.comp`, `conv3x3_fp8_gate2_cm16.comp`, `fused2_fp8_cm16.comp`):**
   - Uses `VK_EXT_shader_float8` 16×16×16 FP8 cooperative matrices (`388.6 TFLOPS`) on RDNA4 for SPANF3 (`HD V3.1 Performance` / `Balanced`, `TW=32` body + zero-spill `TW=32` `GATE=2` attention) and Compact (`SD Compact` `TW=32, WR=2` + 32-ch 2-layer LDS fusion), keeping head/tail/residual highways in FP16 (`45.0–47.1 dB PSNR` vs FP32, `AJI_VK_FP8=0` switches back to exact FP16).
2. **Tuned FP16 Vulkan `cm16` WMMA for AMD RDNA3/4 (`src/vk/shaders/conv3x3_cm16.comp`, `concat1x1_cm16.comp`, `gconv_cm16.comp`, `tfm.comp`, `tfm_gemm_cm16.comp`):**
   - Column-major B packing, 32 KiB LDS tiles, FP32-accumulated `gconv_cm16`, and zero-scratch AMD transformer kernels (`FDAT`, `HAT-L`, `DAT-2`).
3. **Vectorized 128-bit `TemporalFix` (`src/vk/shaders/tfix.comp`):**
   - Replaced scalar 16-bit loads/stores with coalesced 128-bit `uvec4` transfers (`sv8`/`lv8`) across `dw`, `pw`, `conf_in`, `frame`, `full`, `down`, `resize`, and `warp` (bit-exact FP16/FP32, zero quality loss).
4. **Unified AMD RDNA3/4 `DirectML → Vulkan` Drop-In Bridge (`src/aji_dispatch.cpp`, `src/aji_img_dispatch.cpp`, `src/aji_dml.cpp`):**
   - Allows VideoJaNai, mpv-AnimeJaNai, and MangaJaNai to stay on `Backend = DirectML` while automatically running supported models on tuned Vulkan and falling back to real `aji_dml.dll` for unsupported models or RDNA2 GPUs.
5. **Zero-Copy Windows AMF & VCN Fast-Path (`CMakeLists.txt`, `src/encode.c`):**
   - CUDA-free Windows x64 `aji_encode.exe` build, zero-copy D3D11 → `av1_amf`/`hevc_amf`/`h264_amf`, automatic 10-bit `bitdepth=10` injection, GPU `NV12 ↔ P010`, safe AMF pool rebind for RIFE-only chains, CPU decode offload for `≤1080p` AMF, 4-slot D3D11 staging ring with AVX2 planar packing, AVX2 pre-upload 8-bit held-frame detector, and AV1 `show_existing_frame` OBU bypass on held frames.

---

## Building From Source (Windows x64, Vulkan + DirectML, No CUDA)

Requires Visual Studio 2022+ Build Tools (C++, CMake, Ninja), Vulkan SDK (`glslc`), Python 3.12+, and FFmpeg 9.0.2 shared dev libraries (`AJI_FFMPEG_ROOT`).

```powershell
# From an x64 Native Tools Command Prompt / Developer PowerShell:
cmake -B build-win-x64-vk -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DAJI_CUDA=OFF `
  -DAJI_VULKAN=ON `
  -DAJI_FFMPEG_ROOT="C:/path/to/ffmpeg-9.0.2-full_build-shared"
cmake --build build-win-x64-vk -j
ctest --test-dir build-win-x64-vk -L cpu --output-on-failure
```

---

## Credits & Upstream Project

This repository is a fork/derivative of **[the-database/animejanai-inference](https://github.com/the-database/animejanai-inference)** created by **the-database** for [VideoJaNai](https://github.com/the-database/VideoJaNai), [mpv-AnimeJaNai](https://github.com/the-database/mpv-AnimeJaNai), and [MangaJaNai](https://github.com/the-database/MangaJaNaiGUI). All upstream architecture, models, and original codebase belong to their respective authors.

---

<details>
<summary>Original upstream animejanai-inference documentation</summary>

### Overview

A GPU inference engine for upscaling. `libaji` runs ONNX upscaling models, plus RIFE
interpolation and temporal models, entirely on the GPU, with backends for TensorRT,
TensorRT-RTX, CUDA native, DirectML, and Vulkan. Callers load it at runtime through
one of two C ABIs (`include/aji.h` for video and `include/aji_image.h` for still images).

Optional addon interfaces are documented in [docs/ADDON-API.md](docs/ADDON-API.md).
See [CLAUDE.md](CLAUDE.md) for the full architecture and [docs/BUILD-WINDOWS.md](docs/BUILD-WINDOWS.md)
for Windows build instructions.

</details>

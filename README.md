# VideoJaNai & MangaJaNai AMD Optimizer

High-performance AMD RDNA3 / RDNA4 Vulkan (`cm16` WMMA) inference engine and zero-copy Windows `av1_amf` / `hevc_amf` offline encoding pipeline for **[VideoJaNai 2.15.0](https://github.com/the-database/VideoJaNai)** and **[MangaJaNai GUI 2.9.0 / MangaJaNaiCLI](https://github.com/the-database/MangaJaNaiGUI)** (and other `libaji` apps like **mpv-AnimeJaNai**), based on **[the-database/animejanai-inference](https://github.com/the-database/animejanai-inference)**.

> **Disclosure:** The AMD Vulkan kernel optimizations, zero-copy Windows AMF encoding pipeline, benchmark tooling, and compatibility test suites in this repository were **implemented with the help of AI**, and were built, profiled, and verified directly on an **AMD Radeon RX 9070 XT** (Windows 11, Adrenalin 26.12.1) against FP32 CPU references, DirectML, and a 24-case VideoJaNai video-format test matrix.

---

## Highlights (AMD Radeon RX 9070 XT, Windows 11)

All speedups below are measured against **Stock VideoJaNai 2.15.0 (DirectML)** — the backend VideoJaNai ships by default on Windows AMD GPUs:

- **3.00× faster end-to-end 1080p → 4K 10-bit `av1_amf` encoding** on VideoJaNai's default `HD V3.1 Performance` model (`58.8 fps → 176.1 fps` sustained — cutting a 24-minute episode from ~9.7 min to ~3.2 min, bit-for-bit identical `PSNR = ∞` vs non-zerocopy), and **1.49× to 3.00× faster** across every shipped VideoJaNai model & workflow.
- **1.13× to 4.17× faster pure GPU inference** than stock DirectML on every 1080p model (and up to **3.85× faster** at 480p), plus support for models DirectML cannot load (`fdat-m-2x` 1080p, `hat-l-4x`, `dat2-4x`).
- **22% to 72% less peak VRAM** than stock DirectML across every 1080p model.
- **1.47× to 4.55× faster MangaJaNai & IllustrationJaNai page upscaling** on MangaJaNai GUI 2.9.0 / CLI (`4x FDAT-M`: **13.73 s → 3.02 s, 4.55×**; `2x FDAT-M`: **2.67 s → 0.79 s, 3.37×**; `2x ESRGAN`: **1.52 s → 0.86 s, 1.77×** with **76% less activation VRAM**; plus bf16 `HAT-L` / `DAT-2` support that DirectML cannot load).
- **Drop-in replacement for both VideoJaNai 2.15.0 and MangaJaNai GUI 2.9.0** — keep `Backend = DirectML`; `aji.dll` automatically routes AMD RDNA3/4 hardware-WMMA GPUs to tuned Vulkan `cm16` and lazily falls back to real `aji_dml.dll` for any unsupported model (set `AJI_NO_AMD_VK_BRIDGE=1` to disable the bridge).
- **Zero regressions to other GPUs** — every behavior change is gated to AMD (`0x1002`) GPUs reporting hardware WMMA support (`DeviceInfo::cm16_col_b` in `src/vk/device.cpp`); RDNA2 stays safely on `plain` and non-AMD shaders/defaults are untouched.

---

## Quick Install (Windows x64 — VideoJaNai 2.15.0 & MangaJaNai GUI 2.9.0)

Download **`VideoJaNai-MangaJaNai-AMD-Optimizer-win-x64.zip`** (~9 MB) from the **[Releases](../../releases)** page. It contains `aji.dll`, `aji_vk.dll`, `aji_dml.dll` (real DirectML fallback), and `aji_encode.exe`.

### VideoJaNai 2.15.0
1. Close VideoJaNai and open `VideoJaNai\animejanai\inference\`.
2. **Back up** the existing `aji.dll`, `aji_vk.dll`, `aji_dml.dll`, and `aji_encode.exe`, then copy all 4 files from the zip into `VideoJaNai\animejanai\inference\`.
3. Open VideoJaNai → **App Settings**:
   - **Uncheck `Auto Update`** (so future updates don't overwrite the tuned files).
   - Keep **Backend = `DirectML`** and select your discrete AMD GPU.
4. In **Output**, pick **Encoder = `AMD`**, **Codec = `AV1`** (or `HEVC`), **Output format = `10-bit 4:2:0`**, and keep **Final Resize = `0 px` / `100%`** to stay on the zero-copy GPU path.
   - Recommended **FFmpeg Output Video Settings** for 10-bit AV1:
     - **Fastest (~150–185 fps on lightweight models, small file):**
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

### MangaJaNai GUI 2.9.0 / MangaJaNaiCLI
1. Close MangaJaNai GUI and locate the folder containing `aji.dll` (inside your MangaJaNai installation directory alongside `aji_dml.dll` / `onnxruntime.dll` / `DirectML.dll`).
2. **Back up** the existing `aji.dll`, `aji_vk.dll` (if present), and `aji_dml.dll`, then copy `aji.dll`, `aji_vk.dll`, and `aji_dml.dll` from the zip into that folder *(you don't need `aji_encode.exe` for MangaJaNai)*.
3. Open MangaJaNai GUI → keep **Backend = `DirectML`** and select your discrete AMD GPU (and uncheck **Auto Update** if enabled).
   - On AMD RDNA3/4 GPUs, `aji.dll` automatically runs MangaJaNai ESRGAN, IllustrationJaNai FDAT / HAT-L / DAT-2 / SPAN, and AnimeJaNai Compact models on tuned Vulkan `cm16`, and falls back automatically to `aji_dml.dll` for any model Vulkan cannot lower.
   - *(Note: On first run of a new model/tile size, `aji_vk` spends ~1–2 seconds auto-tuning tile variants and caches the result in a `.variants` file next to the model. Set `AJI_NO_AMD_VK_BRIDGE=1` to bypass Vulkan and force stock DirectML.)*

---

## What Changed vs Upstream (`the-database/animejanai-inference`)

### 1. Enabled & Tuned Vulkan `cm16` (WMMA) for AMD RDNA3 / RDNA4
- **Hardware WMMA detection (`src/vk/device.{h,cpp}`):** Upstream disabled `cm16` on AMD (falling back to `plain` on RDNA3/4 because AMD reports wave32/64 rather than 16-lane subgroups, and existing `cm16` tiles exceeded AMD Vulkan's 32 KiB `maxComputeSharedMemorySize`). We now detect hardware WMMA (`bf16` 16×16×16 cooperative matrix or RADV) and enable `cm16` via a single gate (`DeviceInfo::cm16_col_b`), keeping RDNA2 safely on `plain`.
- **Column-major B weight packing & 32 KiB tile variants (`src/vk/kernels.cpp`, `src/vk/executor.cpp`, `src/vk/shaders/conv3x3_cm16.comp`, `concat1x1_cm16.comp`, `shaders.txt`):** Packed weights as `[taps][COUTP][CINP]` for coalesced `buffer_load_b64` WMMA loads, added 32 KiB LDS tile variants (`cb_w4r2`, `cb_w8r1`, `cb_w8r2`), batched halo loads, unrolled horizontal taps, subgroup-local coalesced writers/gate epilogue, and barrier-free 8-warp `concat1x1_cm16`.
- **Full-rate FP32 accumulation in `gconv_cm16` (`src/vk/shaders/gconv_cm16.comp`, `gconv_common.glsl`):** Uses full-rate `fp32` WMMA accumulation cast to `fp16` on store (zero extra LDS), cutting `aji_vk_gconv_test` max error **18×** (`0.0160 → 0.0009`) and lifting transformer/RIFE/TemporalFix PSNR to **61.6–64.8 dB**.
- **Zero-scratch AMD transformer kernels (`src/vk/tnet.cpp`, `src/vk/shaders/tfm.comp`, `tfm_gemm_cm16.comp`):** Added 8-warp `KC=64` column-major `tfm_gemm_cm16_cb` + `tfm_chanfold_cb`, zero-scratch `tfm_dw_amd` (`304 → 0 B` scratch) and `tfm_winattn_amd` (`144 → 0 B` scratch, `61 → 25 KB` code), wave32 vectorized `tfm_ln_amd` (`0 B` LDS), and `tfm_chanstats_amd` for FDAT, HAT-L, and DAT-2.

### 2. Zero-Copy Windows Offline Video Encoding (`aji_encode` + `aji_dml.cpp`)
- **CUDA-free `aji_encode` build (`CMakeLists.txt`, `src/encode.c`):** Allows building `aji_encode.exe` on Windows with `AJI_CUDA=OFF AJI_VULKAN=ON` against FFmpeg 9.0.2 shared libraries.
- **Full GPU zero-copy pipeline (`D3D11VA decode → Vulkan cm16 → av1_amf / hevc_amf / h264_amf`):** Eliminated CPU decode uploads and CPU frame readbacks on Windows AMD by keeping decoded frames in shared D3D11 textures, importing into `aji_vk` via D3D12/Vulkan interop, and handing finished D3D11 textures directly to AMD AMF (with automatic `bitdepth=10` injection for 10-bit `av1_amf`).
- **GPU `NV12 ↔ P010` conversion (`src/aji_dml.cpp`):** Split input and output staging keys so 8-bit anime sources (`NV12`) upscale directly into 10-bit `P010` textures on the GPU without host `swscale`.
- **Safe AMF pool rebinding for RIFE-only chains (`src/encode.c`):** FFmpeg's `amfenc` asserts that every submitted frame shares `avctx->hw_frames_ctx`. When a RIFE-only chain mixes original frames (`src_pool`) and interpolated frames (`aji_pool`), `emit_output` performs a GPU-only `CopySubresourceRegion` into the encoder's pool.

### 3. Benchmark Tooling (`bench/release_bench.py`, `bench/baseline-rx9070xt-vulkan.json`)
- Added `--backend vulkan` and `--backend directml` support to `bench/release_bench.py` (keeping the upstream TensorRT path unchanged) and recorded full RX 9070 XT baselines.

---

## Benchmarks (AMD Radeon RX 9070 XT)

**Test system:** AMD Radeon RX 9070 XT (RDNA4, `1002:7550`, 16 GiB VRAM, stock clocks), Windows 11 Pro (build 26300), Adrenalin 26.12.1 (`32.0.32031.5009`, Vulkan 1.4.367).

### End-to-End VideoJaNai 2.15.0 Benchmark — Stock DirectML vs AMD Optimizer (1080p → 4K 10-bit `av1_amf`)

Warm interleaved runs on an identical 240-frame 1080p anime clip (`av1_amf -quality balanced -rc cqp -qp_i 49 -qp_p 49`, `--pix-fmt yuv420p10`, `--no-reuse-held-frames`) across **all models & workflows shipped with VideoJaNai 2.15.0** (Before = stock VideoJaNai 2.15.0 DirectML; After = VideoJaNai AMD Optimizer with Vulkan `cm16` + zero-copy D3D11VA → AMF):

![VideoJaNai 2.15.0 Stock DirectML vs AMD Optimizer Speedup](docs/videojanai-amd-speedup.svg)

| VideoJaNai Model / Workflow | Output | Stock 2.15.0 (Before) | **AMD Optimizer (After)** | **Speedup** | Est. 24-min Episode (Before → After) |
|---|---|---:|---:|---:|---:|
| **`HD V3.1 Performance` (2×)** | 1080p → 4K 10-bit AV1 | 58.8 fps | **176.1 fps** | **3.00×** | 9.7 min → **3.2 min** |
| **`HD V3.1 Balanced` (2×)** | 1080p → 4K 10-bit AV1 | 50.9 fps | **91.1 fps** | **1.79×** | 11.2 min → **6.3 min** |
| **`SD Compact` (2×)** | 1080p → 4K 10-bit AV1 | 26.5 fps | **40.4 fps** | **1.52×** | 21.5 min → **14.1 min** |
| **`TemporalFix s3` (1×)** | 1080p → 1080p 10-bit AV1 | 31.9 fps | **53.4 fps** | **1.67×** | 17.9 min → **10.7 min** |
| **`TemporalFix s3 + HD Perf` (2×)** | 1080p → 4K 10-bit AV1 | 24.6 fps | **42.1 fps** | **1.71×** | 23.2 min → **13.6 min** |
| **`RIFE v4.26` (2× interp)** | 1080p 24 → 48 fps 10-bit AV1 | 80.2 fps | **119.5 fps** | **1.49×** | 14.2 min → **9.6 min** |
| **`RIFE v4.26 Heavy` (2× interp)** | 1080p 24 → 48 fps 10-bit AV1 | 79.0 fps | **118.7 fps** | **1.50×** | 14.5 min → **9.6 min** |
| **`RIFE v4.22 Lite` (2× interp)** | 1080p 24 → 48 fps 10-bit AV1 | 80.0 fps | **119.8 fps** | **1.50×** | 14.3 min → **9.5 min** |
| **`RIFE v4.26 + HD Perf` (2× + 2×)** | 1080p → 4K 48 fps 10-bit AV1 | 37.2 fps | **56.2 fps** | **1.51×** | 30.7 min → **20.3 min** |

*Note: Zero-copy Vulkan `cm16` vs `--no-zerocopy` output is bit-for-bit identical (`PSNR = ∞`). With VideoJaNai's default held-frame reuse enabled, real anime episodes finish even faster.*

### MangaJaNai & IllustrationJaNai Image Benchmark (`aji_image --backend dml`, 1024×1440 page)

Measured end-to-end (model load + GPU tiling + upscale + save) on the same RX 9070 XT comparing Stock DirectML (`AJI_NO_AMD_VK_BRIDGE=1`) vs AMD Optimizer (`aji.dll` bridge → Vulkan `cm16`):

| Model (1024×1440 page) | Output Size | Stock DirectML | **AMD Optimizer** | **Speedup** | Parity / Notes |
|---|---|---:|---:|---:|---|
| `2x_MangaJaNai_1600p_V1_ESRGAN` | 2048×2880 | 1.52 s | **0.86 s** | **1.77×** | 56.0 dB RGB; 256 vs 1,066 MB act VRAM (-76%) |
| `4x_MangaJaNai_1600p_V1_ESRGAN` | 4096×5760 | 3.59 s | **2.45 s** | **1.47×** | Matches/beats `plain` vs DML on screentones |
| `2x_IllustrationJaNai_V3detail_SPAN_S` | 2048×2880 | 0.46 s | **0.27 s** | **1.69×** | 56.9 dB vs DML |
| `2x_IllustrationJaNai_V3detail_FDAT_M` | 2048×2880 | 2.67 s | **0.79 s** | **3.37×** | 59.3 dB vs DML (max 2 levels) |
| `4x_IllustrationJaNai_V3detail_FDAT_M` | 4096×5760 | 13.73 s | **3.02 s** | **4.55×** | 60.4 dB vs DML |
| `4x_IllustrationJaNai_V3detail_DAT2_bf16` | 4096×5760 | Fails (bf16 unsup) | **8.10 s** | **Runs!** | Full 24 MP page on Vulkan `cm16` |
| `4x_IllustrationJaNai_V3detail_HAT_L_bf16` | 4096×5760 | Fails (bf16 unsup) | **18.88 s** | **Runs!** | Full 24 MP page on Vulkan `cm16` |

### Pure GPU Inference Suite — 1920×1080 Input (`bench/release_bench.py`, median of 3 fresh processes)

Baseline = **Stock VideoJaNai DirectML** on the same RX 9070 XT (with stock upstream Vulkan `plain` and RTX 5090 CUDA-native included for reference):

| Model | Stock DirectML (ms) | Stock DirectML FPS | **AMD Optimizer (ms)** | **AMD Optimizer FPS** | **Speedup vs Stock** | **VRAM (After vs Stock)** | VK `plain` ref (ms) | RTX 5090 CUDA (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `span-hd-balanced` | 17.45 | 57.3 | **10.35** | **96.6** | **1.69×** | **739 MB** (vs 1,336, -45%) | 69.60 | 4.75 |
| `span-hd-performance` | 9.06 | 110.3 | **5.07** | **197.2** | **1.79×** | **639 MB** (vs 822, -22%) | 27.74 | 2.20 |
| `compact-sd` | 36.45 | 27.4 | **25.16** | **39.7** | **1.45×** | **862 MB** (vs 1,333, -35%) | 173.87 | 12.12 |
| `span-s-2x` | 47.80 | 20.9 | **20.07** | **49.8** | **2.38×** | **1,492 MB** (vs 2,356, -37%) | 115.37 | 11.74 |
| `esrgan-2x` | 279.49 | 3.6 | **246.69** | **4.1** | **1.13×** | **2,408 MB** (vs 8,550, -72%) | 1,214.83 | 109.85 |
| `esrgan-4x` | 1,105.10 | 0.9 | **946.07** | **1.1** | **1.17×** | **9,313 MB** (vs 17,490, -47%) | 5,027.51 | 442.58 |
| `fdat-m-2x` | — *(unsupported)* | — | **256.16** | **3.9** | **runs** *(3.08× vs `plain`)* | **2,694 MB** | 789.92 | 81.49 |
| `temporalfix-s3` | 31.16 | 32.1 | **18.09** | **55.3** | **1.72×** | **1,169 MB** (vs 3,418, -66%) | 33.47 | 3.23 |
| `rife-4.26` | 13.82 | 72.4 | **4.40** | **227.2** | **3.14×** | **560 MB** (vs 1,597, -65%) | 15.72 | 2.02 |
| `rife-4.26-heavy` | 23.83 | 42.0 | **5.71** | **175.1** | **4.17×** | **752 MB** (vs 2,622, -71%) | 18.01 | 2.57 |
| `rife-4.22-lite` | 11.73 | 85.3 | **4.40** | **227.2** | **2.67×** | **558 MB** (vs 1,595, -65%) | 16.28 | 2.01 |

### Pure GPU Inference Suite — 640×480 Input (`bench/release_bench.py`, median of 3 fresh processes)

| Model | Stock DirectML (ms) | Stock DirectML FPS | **AMD Optimizer (ms)** | **AMD Optimizer FPS** | **Speedup vs Stock** | **VRAM (After vs Stock)** | VK `plain` ref (ms) | RTX 5090 CUDA (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `span-hd-balanced` | 2.03 | 492.8 | **1.61** | **619.3** | **1.26×** | 146 MB (vs 202) | 10.27 | 0.66 |
| `span-hd-performance` | 1.00 | 999.8 | **0.78** | **1,278.3** | **1.28×** | 127 MB (vs 134) | 4.25 | 0.32 |
| `compact-sd` | 5.00 | 199.9 | **3.82** | **261.6** | **1.31×** | 162 MB (vs 194) | 25.07 | 1.54 |
| `span-s-2x` | 5.65 | 176.9 | **3.01** | **332.0** | **1.88×** | 253 MB (vs 321) | 16.49 | 1.49 |
| `esrgan-2x` | 31.17 | 32.1 | **36.49** | **27.4** | 0.85× | 412 MB (vs 1,147) | 200.44 | 15.59 |
| `esrgan-4x` | 145.67 | 6.9 | **144.25** | **6.9** | **1.01×** | 1,436 MB (vs 4,325) | 715.77 | 60.95 |
| `fdat-m-2x` | 98.16 | 10.2 | **37.68** | **26.5** | **2.60×** | 467 MB (vs 583) | 118.68 | 11.56 |
| `fdat-m-4x` | 588.15 | 1.7 | **152.60** | **6.6** | **3.85×** | 1,612 MB (vs 2,223) | 441.46 | 47.78 |
| `fdat-xl-4x` | 2,784.11 | 0.4 | **731.32** | **1.4** | **3.81×** | 2,330 MB (vs 2,271) | 2,301.40 | 227.81 |
| `hat-l-4x` | — *(unsupported)* | — | **1,254.44** | **0.8** | **runs** *(3.85× vs `plain`)* | 1,618 MB | 4,828.74 | 305.93 |
| `dat2-4x` | — *(unsupported)* | — | **520.56** | **1.9** | **runs** *(3.01× vs `plain`)* | 2,141 MB | 1,567.16 | 144.67 |
| `temporalfix-s3` | 4.36 | 229.3 | **3.83** | **261.1** | **1.14×** | 211 MB (vs 484) | 8.15 | 0.63 |
| `rife-4.26` | 2.51 | 398.9 | **1.29** | **777.3** | **1.95×** | 125 MB (vs 247) | 6.24 | 0.68 |
| `rife-4.26-heavy` | 4.18 | 239.0 | **1.62** | **616.5** | **2.58×** | 155 MB (vs 375) | 6.67 | 0.81 |
| `rife-4.22-lite` | 2.13 | 468.4 | **1.26** | **795.4** | **1.69×** | 123 MB (vs 241) | 5.90 | 0.63 |

See [BENCHMARKS.md](BENCHMARKS.md) and [bench/baseline-rx9070xt-vulkan.json](bench/baseline-rx9070xt-vulkan.json) for full methodology and raw data.

---

## Verification & Video Compatibility

- **Unit & GPU correctness tests:** `ctest -L cpu` **13/13**, `aji_vk_spirv_test` **986/986**, `aji_vk_conv_test` **118/118**, `aji_vk_gconv_test` **34/34** (max err ≤ `0.0010`), and **61.6–65.7 dB PSNR** vs FP32 CPU reference (max 1–2 8-bit levels).
- **24-case VideoJaNai format compatibility matrix (24/24 passed):**
  - **Codecs & bit depths:** H.264 8-bit, HEVC 10-bit, HEVC 10-bit HDR10 (`bt2020 / smpte2084` PQ preserved), AV1 10-bit hwdec → hwenc, VP9 WebM, MPEG-2 DVD, 10-bit 4:4:4 (`yuv444p10le`), lossless RGB (`gbrp` FFV1).
  - **Geometry & video features:** Anamorphic DVD + `--square-pixels`, interlaced 480i (`--deinterlace bwdif`), telecined NTSC (`--deinterlace ivtc`), true odd dimensions (`853×480` → `1706×960`), non-16 (`1918×1078`), portrait (`540×960`), final resize (`--final-resize-height` & `--final-resize-factor`), held-frame reuse, VFR + audio + SRT subtitle stream copy, `--preview`, and `--preview-session`.
  - **Encoders & chains:** `av1_amf` (8/10-bit), `hevc_amf` (8/10-bit), `h264_amf`, `libx265`, `libx264`, `ffv1`, RIFE 2× + upscale, RIFE 2× only (VP9 & 10-bit HEVC hwdec), and TemporalFix + upscale.

### GPU Support & Known Notes
- **AMD RDNA4 (RX 9000 series):** Fully tested and verified (`RX 9070 XT`, Windows 11, Adrenalin 26.12.1).
- **AMD RDNA3 (RX 7000 series):** Enabled via hardware WMMA capability detection; feedback from RX 7000 users is welcome.
- **AMD RDNA2 (RX 6000 series) & older:** Verified on RDNA2 iGPU to stay safely on `plain` (passes 118/118 conv + 34/34 gconv tests); these GPUs do not have hardware WMMA.
- **NVIDIA / Intel / Adreno:** Not modified and not tested in this fork; all changes are gated to AMD (`0x1002`).
- **`av1_amf` width alignment:** AMD's `av1_amf` hardware encoder aligns non-multiple-of-8 widths up (e.g. `3836×2156 → 3840×2156`); use `hevc_amf` if exact non-multiple-of-8 output dimensions are required.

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

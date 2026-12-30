# GPU Compatibility, Build & Configuration Guide (`basalt-turbo-v0.11`)

## Short Answer: Is This RTX 50-Series Only?

**Yes for your primary GPU — with peer-tier support for RTX 40 / RTX 30 / A100 as a secondary card.**

Like upstream [`jesdga95/basalt`](https://github.com/jesdga95/basalt), the core inference kernels in `basalt-turbo-v0.11` use **NVIDIA Blackwell native NVFP4 Tensor Cores, TMA, and Programmatic Dependent Launch (PDL)** instructions (`sm_120` / `sm_121`).

- **Primary GPU (required):** Any **NVIDIA Blackwell GPU**:
  - **Desktop / Workstation (`sm_120`):** RTX 5090, RTX 5080, RTX 5070 Ti, RTX 5070, RTX 5060 Ti, RTX 5060, RTX PRO 6000 / 5000 / 4500 / 4000 Blackwell.
  - **Arm64 Integrated Blackwell (`sm_121`):** NVIDIA DGX Spark (GB10) and RTX Spark laptops.
- **Secondary Peer GPU (optional):** **RTX 40 Series (Ada, `sm_89`)** and **RTX 30 Series / A100 (Ampere, `sm_86` / `sm_80`)** can run as a **peer expert-tier GPU** alongside a Blackwell primary card by building with `-DPEER_ADA=ON` or `-DPEER_AMPERE=ON`.
- **Non-Blackwell Standalone GPUs (RTX 4090/4080/3090, AMD ROCm, Apple Silicon):** Cannot run Basalt standalone because hardware NVFP4 Tensor Core instructions do not exist on pre-Blackwell architectures.

---

## Card-by-Card Benefits & Recommended Settings

All RTX 50-series cards receive our **generalized SM-count `mid_chain` (`OUT_DB`)**, **64-row tool-grammar & plain copy verifier**, **DFlash 2 NVFP4 repacking (`-112.5 MiB` VRAM + 81K vocab)**, **PR `#4610` window GEMMs**, and **serve/thinking-loop upgrades**.

| GPU Tier | VRAM | Expected Expert Placement (`Qwen4-35B-A3B-NVFP4`) | Key Benefits From This Fork | Recommended Tweaks |
|---|---:|---|---|---|
| **RTX 5090 / RTX PRO Blackwell** | **32–96 GB** | **100% VRAM resident** (0% RAM offload, zero-doorbell) | Full 64-row copies (incl. tool calls), `OUT_DB` TMA `mid_chain` (all SM counts), PR `#4610`, DFlash2 NVFP4 + 81K vocab, n-gram loop breaker | Omit `prompt-lend-ram-mib` (not needed); `kv: "nvfp4"` or `"int8"`, `spec: 32`, `vram-reserve-mib: 512` |
| **RTX 5080 / RTX 5070 Ti / RTX 5060 Ti (16 GB)** | **16 GB** | **~65% VRAM / ~35% Pinned RAM** (`~6,600` GPU slots) | Huge gain on tool-call edits (**2,000+ t/s**), `+7–20%` long-context decode, `-112.5 MiB` DFlash2 VRAM = `+67` extra GPU experts, WDDM-safe RAM cap + on-demand KV homes | `kv: "nvfp4"`, `spec: 32`; **32 GB RAM:** `prompt-lend-ram-mib: 2048` or `3072`; **64 GB+ RAM:** omit `prompt-lend-ram-mib` |
| **RTX 5070 (12 GB)** | **12 GB** | **~45% VRAM / ~55% Pinned RAM** | Same 64-row tool-call copy & DFlash2 NVFP4 savings (`+67` GPU experts matters even more at 12 GB!), on-demand KV RAM homes | `kv: "nvfp4"`, `spec: 32`, `prompt-lend-ram-mib: 0` or `1024`; optionally test `linear_rows = 32` to save `~148 MiB` VRAM (~88 GPU slots) |
| **RTX 5060 / 5060 Ti (8 GB)** | **8 GB** | **~25% VRAM / ~75% Pinned RAM** | `-112.5 MiB` DFlash2 VRAM savings, PR `#4568` reuse-adaptive RAM eviction, on-demand KV RAM homes, wide copies on repeated edits | `kv: "nvfp4"`, `spec: 32`, `prompt-lend-ram-mib: 0`; consider `linear_rows = 32` (or `--exp solo_max_t=8` if VRAM is too tight for 64-row buffers) |
| **DGX Spark / GB10 (`sm_121`)** | **Unified (128 GB)** | Unified memory (`sm_121`) | All serve/spec/tool-grammar wide copies + `sm_121` Blackwell kernels | Build with `-DCMAKE_CUDA_ARCHITECTURES=121`; omit `prompt-lend-ram-mib` |
| **Blackwell + RTX 40xx/30xx Peer** | **Combined** | Experts split across both GPUs | Stage 1 serve upgrades, BPE fast-path, DFlash2 NVFP4, on-demand KV homes, PR `#4568`/`#4610` | Build with `-DPEER_ADA=ON` (40xx) or `-DPEER_AMPERE=ON` (30xx); note `linear_rows = 64` auto-disables when a peer/multi-GPU is active |

---

## What You Need to Change to Use It

Before launching, adjust these **5 items** for your machine:

1. **CUDA Architecture (at build time):**
   - Desktop / Laptop RTX 50-series (`x86_64`): `-DCMAKE_CUDA_ARCHITECTURES=120` (default on x64).
   - DGX Spark / GB10 / RTX Spark (`Arm64`): `-DCMAKE_CUDA_ARCHITECTURES=121`.
   - Adding a secondary Ada/Ampere peer GPU: append `-DPEER_ADA=ON` or `-DPEER_AMPERE=ON`.
2. **Model Path (`models[0].model`):**
   - Point `"model"` in your JSON config to your downloaded `.basalt` pack (e.g. `Qwen4-35B-A3B-NVFP4.basalt`).
3. **VRAM Reserve (`vram-reserve-mib`):**
   - **Driving displays on the same GPU:** use `512`–`700` MiB so your desktop compositor never triggers WDDM/VRAM OOM.
   - **Headless / display running on another GPU or iGPU:** you can lower to `256` MiB to maximize resident GPU expert slots.
4. **System RAM Cap (`prompt-lend-ram-mib`):**
   - **64 GB+ system RAM:** **omit** `prompt-lend-ram-mib` (default unlimited) so 100% of borrowed prompt slots stay in pinned RAM for fastest 38K–200K cold prefill.
   - **32 GB system RAM + 16 GB GPU (Windows WDDM especially):** set `"prompt-lend-ram-mib": 3072` (sweet spot: `~9.5 GiB` pinned, 100% async 16K prefill, ~7 GiB free RAM at idle) or `2048` if you run heavier background apps.
   - **16–24 GB system RAM (or ultra-low RAM footprint):** set `"prompt-lend-ram-mib": 0` — our on-demand KV-tail homing still backs evicted experts dynamically if RAM permits.
5. **Optional 32-Row vs 64-Row VRAM Tradeoff (8–12 GB Cards):**
   - 64-row buffers add `~258 MiB` VRAM over 8-row (`~150` expert slots).
   - To compile with 32-row buffers (`~148 MiB` lighter, `+88` GPU experts), edit line 75 of `src/models/qwen4exp/load/weights.cpp`:
     ```cpp
     o.linear_rows = 32;   // change from 64 -> 32 for 8-12 GB cards
     ```
   - Or cap runtime window width without recompiling via `--exp solo_max_t=32` (keeps buffer size, limits window width).

---

## Building From Source

### Prerequisites
- **NVIDIA Driver:** R580+ (Blackwell support).
- **CUDA Toolkit:** CUDA 13.x (`nvcc` + `cublas64_13` / `libcublas`).
- **Compiler & Tools:**
  - **Linux:** GCC 13+ (or Clang 18+), CMake 3.30+, Ninja, `uv` (or Python 3.12+).
  - **Windows:** Visual Studio 2022 (Desktop C++ workload), CMake 3.30+, Ninja, `uv` (or Python 3.12+).

### Fast Build (`qwen4exp` only — ~2–4 minutes with Ninja)

**Linux:**
```bash
git clone https://github.com/iostream-dev/basalt-turbo-v0.11.git
cd basalt-turbo-v0.11

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=qwen4exp \
  -DCMAKE_CUDA_ARCHITECTURES=120

cmake --build build --target basalt basalt-bench
uv sync
```
*(Omit `-DBASALT_MODELS=qwen4exp` to compile all Basalt model architectures. Add `-DPEER_ADA=ON` or `-DPEER_AMPERE=ON` if pairing a 40/30-series peer GPU.)*

**Windows (x64 Native Tools Command Prompt for VS 2022):**
```bat
git clone https://github.com/iostream-dev/basalt-turbo-v0.11.git
cd basalt-turbo-v0.11

cmake -S . -B build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DBASALT_MODELS=qwen4exp ^
  -DCMAKE_CUDA_ARCHITECTURES=120

cmake --build build --target basalt basalt-bench
uv sync
```
*(Ensure `cublas64_13.dll` and `cublasLt64_13.dll` from your CUDA 13 `bin\x64` folder are on `PATH` or copied next to `bin\basalt.exe`.)*

### Verify Your Build (Optional Parity & Unit Tests)
Configure with `-DBUILD_TESTING=ON`, then run:
```bash
# C++ host & grammar wide-copy unit tests
cmake --build build --target grammar_tests serving_session_test reply_rows_test script_guard_test tier_policy_test loan_moves_test
ctest --test-dir build -R "^(grammar_tests|serving_session_test|reply_rows_test|script_guard_test|tier_policy_test|loan_moves_test)$" --output-on-failure

# GPU kernel parity suites (run while server is stopped)
cmake --build build --target gdn_copy_parity linear_route_parity i8p_head_parity window_gemm_parity mid_chain_parity
./build/gdn_copy_parity
./build/linear_route_parity
./build/i8p_head_parity 20096 2
./build/window_gemm_parity
./build/mid_chain_parity --a3b-parity

# Python serve tests
.venv/bin/pytest serve/tests/test_thinking_loop_ngram.py serve/tests/test_sse_burst_drain.py -q
```

---

## Ready-to-Use v2 Config Templates

### 1. 16 GB Blackwell + 32 GB RAM (RTX 5080 / 5070 Ti / 5060 Ti 16 GB)
```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-NVFP4.basalt",
      "alias": "qwen4-turbo",
      "gpu": "0",
      "kv": "nvfp4",
      "spec": 32,
      "vram-reserve-mib": 512,
      "max-context": 409600,
      "ple-io": "direct",
      "prompt-lend-ram-mib": 3072,
      "ram-reserve-mib": 512,
      "conversation-cache-min-free-mib": 512,
      "checkpoint-pool-mib": 1024,
      "script-filter": "auto",
      "thinking-loop-tokens": 256,
      "thinking-loop-ngram": 32,
      "thinking-loop-ngram-repeats": 4,
      "reasoning-wrap-up": "model",
      "answer-room": "auto"
    }
  ],
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}
```
*(Lower `vram-reserve-mib` to `256` if your display is not running on this GPU. If you have **64 GB+ RAM**, delete the `"prompt-lend-ram-mib"` line.)*

### 2. 32 GB+ Blackwell (RTX 5090 / RTX PRO Blackwell)
```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-NVFP4.basalt",
      "alias": "qwen4-turbo",
      "gpu": "0",
      "kv": "nvfp4",
      "spec": 32,
      "vram-reserve-mib": 512,
      "max-context": 409600,
      "ple-io": "direct",
      "checkpoint-pool-mib": 2048,
      "script-filter": "auto",
      "thinking-loop-tokens": 256,
      "thinking-loop-ngram": 32,
      "thinking-loop-ngram-repeats": 4,
      "reasoning-wrap-up": "model",
      "answer-room": "auto"
    }
  ],
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}
```

### 3. 8–12 GB Blackwell + 16–32 GB RAM (RTX 5070 12 GB / RTX 5060 8 GB)
```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-NVFP4.basalt",
      "alias": "qwen4-turbo",
      "gpu": "0",
      "kv": "nvfp4",
      "spec": 32,
      "vram-reserve-mib": 512,
      "max-context": 131072,
      "ple-io": "direct",
      "prompt-lend-ram-mib": 0,
      "ram-reserve-mib": 512,
      "conversation-cache-min-free-mib": 512,
      "checkpoint-pool-mib": 512,
      "script-filter": "auto",
      "thinking-loop-tokens": 256,
      "thinking-loop-ngram": 32,
      "thinking-loop-ngram-repeats": 4,
      "reasoning-wrap-up": "model",
      "answer-room": "auto"
    }
  ],
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}
```

Launch with:
```bash
./bin/basalt serve --config basalt_config.json
```
Check `engine.log` at startup for:
- `dflash2: repacked Q8_0 projections to NVFP4_PLANES (saved 112.5 MiB VRAM)`
- `dflash2: extended draft head over 81920 tokens`
- `verify: linear copy window: up to 64 rows (ordinary solo up to 8)`

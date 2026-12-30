# Basalt Turbo v0.12 — Architecture, Model Setup & Benchmarks

**`basalt-turbo-v0.12`** is a community performance fork of **[`jesdga95/basalt`](https://github.com/jesdga95/basalt)** (MIT License), combining **Basalt `0.12.0` Qwen4 speedups**, Blackwell `sm_120` kernels from **[`huimengya/basalt-5060ti-turbo`](https://github.com/huimengya/basalt-5060ti-turbo)** (MIT License), **64-row tool-grammar speculative copying**, **Windows WDDM RAM/loan engineering**, and **Python `serve/` fast-paths**.

> **Quick links:** [All-GPUs Compatibility & Tuning Guide](docs/GPU-GUIDE.md) · [Credits & Attribution](CREDITS.md)

---

## Verified Benchmarks (Windows 11, RTX 5070 Ti 16 GB, Ryzen 7 9800X3D, 32 GB RAM)

Tested with **`Qwen4-35B-A3B` NVFP4** (`kv=nvfp4`, `spec=32`, `ple-io=direct`, `prompt-lend-ram-mib=4096`, `prefill=auto:16384`, `exp=df2_fp4=1,df2_swiglu_fuse=1,wide_copy_min_acc=0.40`):

| Workload | Result | Details |
|---|---|---|
| **Conversation (`tg conv`)** | **`456.3 tok/s`** | `57.7%` accept, `3.65` draft len (`--prefill auto`) |
| **Structured JSON (`tg struct`)** | **`883.8 tok/s`** | `88.7%` accept, `6.88` draft len (`869.5 tok/s` with `auto:16384`) |
| **Prose (`tg prose`)** | **`329.4 tok/s`** | `45.0%` accept, `2.22` draft len |
| **JSON Schema Grammar (`tg grammar`)** | **`441.8 tok/s`** | `59.7%` accept, `0` pruned drafts |
| **Prefill 64K (`pp65536`)** | **`22,752 tok/s`** | `22,134 tok/s` wall (`auto:16384`), **0 SSD refills**, 100% async loan return |
| **36-Function Code Edit (Copy-64)** | **`2,438.1 tok/s`** | `4,698` tokens in `2.34s` wall (`2,003.6 tok/s` wall), `98%` accept, `51.1` tok/window |
| **Needle-in-a-Haystack (27.7K / 110.6K / 221.2K)** | **3 / 3 PASS** | Exact verbatim recall up to **221,208 tokens** in `11.53s` (`0` SSD refills) |
| **41.5K Park & Disk Restore** | **PASS** | `41,532` tokens (`0.43 GB`) read from SSD in `85.8 ms`, live restored in `379 ms` |

---

## Exact Target Model & Adapter Setup

1. **Base Model (NVFP4 `.basalt` pack, ~34.4 GB, 400K context):**
   - Architecture: **`Qwen/Qwen4-35B-A3B`** (`qwen4exp`, 40 layers, 256 experts, top-8 routing, 10 QSA + 30 GDN layers, 409,600 context).
   - Tested pack: **`nokeepai/Qwen4-35B-A3B-Unbound` v2.0 NVFP4** converted/packed to `.basalt` (NVFP4 experts, INT8 dense projections, direct-I/O PLE n-gram table). Any standard `Qwen/Qwen4-35B-A3B` NVFP4 `.basalt` pack works identically.
2. **Optional Coding LoRA Adapter (zero extra base-weight VRAM):**
   - **[`harness-hub/Qwen4-35B-A3B-opencode-adapted`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted)** (`r=32`, `alpha=64`, `q_proj`/`k_proj`/`v_proj`/`o_proj`, PEFT `adapter_model.safetensors`).
   - Reduces agent output tokens per solved task by 24–45% across `low` / `high` / `xhigh` reasoning efforts while hot-swapping cleanly over the resident base model.
3. **Optional Companion Files:**
   - **Draft vocabulary:** `qwen4-en-code-vocab.bin` (`81,920` EN + code tokens for DFlash2 2-bit screen).
   - **Expert routing profile:** `expert-profile-unbound.txt` (`10,240` ranked `(layer, expert)` pairs to pre-fill the hottest ~6,645 experts into 16 GB VRAM).

---

## What Basalt Turbo v0.12 Combines

### 1. Upstream Basalt `0.12.0` Qwen4 Port (All 7 Subsystems)
- **QSA & Indexer:** Direct-from-SMEM INT8/NVFP4 fused multi-span verify attention (`#5132`), complete-block QSA selection + visible tail (`ab7517c29`), streaming BF16 QSA block selection (`qsa_prompt_stream` + Windows `pilot` rename), deferred index updates, `scores_in_logits` VRAM aliasing (`#3093`), resident FP16 solo window.
- **GDN & HC-FP8:** Dedicated full-grid A3B INT8 recurrence CTAs, width-specialized GDN decode, 3-block/SM BF16 GDN (`#3674`), compact FP8 mix warp activation staging + pre-wait weight fragment loading, fused Q8_1 up-projection across `1..512` rows, and double-buffered `CommitSmem` (`gdn_commit`).
- **DFlash2, Superblock `i8p` Head & Sampler:** 32-row superblock TMA `i8p` head + 2-bit tensor-core draft head screen (`head_topk_screen.cu`) + bulk `i8_planes_gemm.cu`, specialized 2048-col fused `dyn_conv2_add_norm_pack`, full end-to-end **BF16 taps** (halving tap VRAM & bandwidth), driver VRAM floor for solo DFlash2 draft graphs (`ccda73a01`), pair-score tempering (`0.6f`), device-staged context selectors, and warp-sync sampler fixes.
- **MoE, Router & Verify:** Expert input packing beside the paired router (`4694996e7`), register-mask tie resolution, PTX device-scoped atomics & doorbells (`#4097`), bounded `host_wait` abort safety, and `cp_async16_ef` evict-first TMA loads.
- **Prefill Powerhouse:** Zero-spill 8-warp L2-aware odd-raster + streaming-store `i8_gemm` (`#3723`), discrete-GPU largest slices for HC (`#4022`) and GDN, early chunk-0 PLE gather overlap (`#4871`), dead final-layer QSA `kv_only` tail skip, fused MXFP8 SwiGLU epilogues, and deterministic cuBLASLt pinning.
- **Tiering & Windows Direct I/O:** Recently-routed solo loan-return prioritization (`73561cd6e`), 8-window hit protection, decayed-lookup RAM victim ranking, Windows direct reads into `dst` (`1d5e9d0eb`), opened-pack descriptor reads (`#5191`), pageable WDDM checkpoint pool with sized bounce DMA (`3dd6e7164`/`c9eb0eac6`), and mapped-view reclaim before conversation shedding (`#5398`).
- **Serve & Speculative Decoding:** Persistent single-card RAM-backed prompt loans, suffix drafter sync overlapped with prefill, partial read folding into first reply window, idle conversation RAM retention (`batch_slots=1`), unbiased sampled lookup adoption (`10f5bbd33`), adaptive `WideCopy`, generation-numbered `STOP` cancellation, and async disk restore beside windows.

### 2. Custom Turbo + Waves 1–3 + Python `serve/` Optimizations
- **64-row independent linear copy verifier (`linear_rows = 64`)** — working inside active JSON/tool grammars (`keep_legal()` + `copy_tile()`).
- **Generalized `sm_120` `OUT_DB` `mid_chain`**, DFlash2 on-load `Q8_0 -> NVFP4_PLANES` repack (`~112.5 MiB` VRAM saved) + widened 81K solo draft vocab (now backed by 2-bit screen).
- **`--prompt-lend-ram-mib N`** + on-demand elastic KV-tail RAM homes + **`--thinking-loop-ngram`** O(1) rolling breaker + Qwen4 `reasoning_ban`.
- **Opt-in Wave 3 flags:** `--route-prior` (`256x8` + `128x8`), `--route-tail-skip` weight renorm, `128E` REAP50 fast router/verifier unlock, `dm_combine4_kernel<8>`, and opt-in thinking-only `--relaxed-drafting`.
- **Python `serve/` speedups (-37.8% overhead, exact SHA-256 parity):** bounded JSON monitor, copy-on-write Qwen4 encoding + tool cache, single-pass UTF-8 prompt byte offsets, binary stdin writes, cached `inspect.signature`.

---

## Building From Source (Windows x64 + CUDA 13.5, `sm_120`)

### Prerequisites
- Windows 10/11 x64, NVIDIA R580+ driver, RTX 50-series GPU (`sm_120`)
- Visual Studio 2022 Build Tools (Desktop C++ workload, Ninja, CMake 3.30+)
- CUDA Toolkit 13.5 (portable or installed) + optional `ccache`
- Python 3.12 + `uv` (`uv sync --locked` inside the repo root for `.venv`)

### Build Commands
```powershell
# 1. Configure (Release, qwen4exp, sm_120, Ninja)
cmake -S . -B build-qwen4 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DBASALT_MODELS=qwen4exp `
  -DBUILD_TESTING=ON `
  -DBASALT_PYTHON_ENV=OFF `
  -DBASALT_CUDA_RUNPATH=OFF `
  -DCMAKE_CUDA_ARCHITECTURES=120

# 2. Build basalt + basalt-bench
cmake --build build-qwen4 --target basalt basalt-bench

# 3. Verify layering + CPU tests + Python serve tests
python tools/check_model_layering.py
ctest --test-dir build-qwen4 -L cpu -j 8 --output-on-failure
.\.venv\Scripts\python.exe -m pytest -n auto -q serve\tests
```

### Recommended 16 GB VRAM / 32 GB RAM Config (`qwen4-turbo-yolo.json`)
```json
{
  "version": 2,
  "models": [
    {
      "model": "C:\\Basalt\\models\\Qwen4-35B-A3B-Unbound-NVFP4.basalt",
      "alias": "qwen4-35b-a3b-custom-unbound-v20",
      "gpu": "0",
      "kv": "nvfp4",
      "spec": 32,
      "draft-vocab": "C:\\Basalt\\qwen4-en-code-vocab.bin",
      "expert-profile": "C:\\Basalt\\expert-profile-unbound.txt",
      "vram-reserve-mib": 256,
      "max-context": 409600,
      "ple-io": "direct",
      "prompt-lend-ram-mib": 4096,
      "prefill": "auto:16384",
      "short-read": 256,
      "ram-reserve-mib": 1024,
      "conversation-cache-min-free-mib": 2560,
      "conversation-cache-page-lock": "off",
      "conversation-cache-disk-mib": 8192,
      "conversation-cache-park-mode": "stream",
      "idle-unload": 900,
      "checkpoint-pool-mib": 448,
      "script-filter": "auto",
      "terse": true,
      "thinking-loop-tokens": 256,
      "thinking-loop-ngram": 8,
      "thinking-loop-ngram-repeats": 4,
      "reasoning-wrap-up": "model",
      "answer-room": "auto",
      "exp": "df2_fp4=1,df2_swiglu_fuse=1,wide_copy_min_acc=0.40"
    },
    {
      "alias": "qwen4-35b-a3b-turbo-coder",
      "base": "qwen4-35b-a3b-custom-unbound-v20",
      "adapter": "C:\\Basalt\\models\\adapters\\opencode-adapted\\adapter_model.safetensors"
    }
  ],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

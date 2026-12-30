# Credits & Open-Source Attribution (`basalt-turbo-v0.11`)

This repository (`basalt-turbo-v0.11`) stands on the shoulders of extraordinary open-source systems engineering. Every upstream repository, fork, pull request, kernel optimization, and ancestor engine used or referenced is credited below under its respective open-source license.

---

## Primary Upstream Engine

- **[`jesdga95/basalt`](https://github.com/jesdga95/basalt)** — **MIT License**
  Created and led by **Jesús Gulfo** and contributors.
  Provides the core Blackwell (`sm_120` / `sm_121`) inference engine, NVFP4 KV cache, Qwen4-35B-A3B (`qwen4exp`) architecture, DFlash 2 & MTP speculative decoding, `i8p_vhead`, full-K bulk TMA MoE kernels, `FileExpertSource`, `serve/` OpenAI/Anthropic API, `POST /v1/answer_now`, `ThinkWatch`, `data/flags.toml`, and the parity/PDL verification framework.

## Primary Performance Fork Referenced & Ported

- **[`huimengya/basalt-5060ti-turbo`](https://github.com/huimengya/basalt-5060ti-turbo)** — **MIT License**
  Engineered by **`huimengya`** (with commit attributions including **`wz`**, **`Basalt Polish`**, and **Codex**-assisted commits on `turbo-5060ti`, tip `7d280fc28`, forked from Basalt `v0.7.2` `eb92b199b`).
  Major contributions ported or adapted:
  - Prompt-edit resumption & counterexample stopping (`aeb429b2`), deterministic continuation splicing (`a95e1104`), long copy source preservation (`d610d8ae`), quadratic second-difference series drafting (`944b4934`), and single-byte BPE fast path (`96aa668d`).
  - 1-round-earlier async RAM->GPU expert prefetch (`43650868`), overlapped `rank_ahead()` behind DFlash2/DMTP (`a910b41d`), and async pinned `d_hist` staging (`f84fdb2e`).
  - DFlash2 on-load `Q8_0 -> NVFP4_PLANES` repacking + fused NVFP4 SwiGLU (`80fffc7b`, reclaiming `~112.5 MiB` VRAM) and widened solo draft vocabulary (`690040be`, `c9c64589`).
  - 64-row independent linear copy verifier (`171ca596`, `a3fb3944`, `c47cb803`, `65d66ed2`, `d357ddf5`, `4975fe3d`, `f07edb2a`, `2af33150`, `a188ba80`), double-buffered TMA `mid_chain` `out` (`80fffc7b`, generalized here beyond `sms == 36`), single-grid dual shared INT8 tiling (`ff5cb122`), and the `gdn_copy_parity` / `linear_route_parity` parity tests.

---

## Upstream PRs, Branches & Contributors Credited

| Contributor | Repo / PR / Commit(s) | Contribution |
| :--- | :--- | :--- |
| **Jesús Gulfo** | `jesdga95/basalt` (`upstream/main`, `codex/qwen4-series`) | Basalt creator; `serve/service_think.py`, `POST /v1/answer_now` (`162710933`), `#2701` `service.py` split, `data/flags.toml` generator, greedy series drafting |
| **`indicozy`** | `jesdga95/basalt` PR `#4610` (`59ef04b0`) | Window GEMM MXFP8 planes and faster 25–32 row NVFP4 64-row block kernels |
| **`rohan-patra`** | `jesdga95/basalt` PR `#4568` (`569bd7bf`) | Reuse-adaptive RAM expert eviction (LRU vs bounded repeat protection) |
| **James Zhao (`Noir-Lime`)** | `jesdga95/basalt` PR `#4470` (`8dc45db3f`) | Drain burst tokens and coalesce SSE events |
| **Phillis** | `jesdga95/basalt` PR `#2796` (`8f99c16ed`) | Qwen4 Qwen Sharp terse block (`terse`) & effort aliases (incorporating [`peculiar-ragdoll/Qwen-Sharp-Chat-Templates`](https://github.com/peculiar-ragdoll/Qwen-Sharp-Chat-Templates), **Apache-2.0**) |
| **Raine (`rainelee55`)** | `jesdga95/basalt` PR `#4418` (`ba6107da3`, `f3fa5f455`) | Mid-line DSML & split `<tool_call>` hold/retry hardening |
| **Giveen** | `jesdga95/basalt` (`24ce80286`, `b40cbbdb0`, `884768430`, `8fc8ccbc4`, `63ef4094e`) | `script-filter`, direct-decode NVFP4 `verify_attn`, adaptive-swap private backing, Windows host VMM pin-budget scoping |
| **Federico Marras (`MarrasFederico`)** | `jesdga95/basalt` (`#2196`, `#2519`, `#4163`, `#4175`) | Bare thinking close, idle-slot reuse (`eb46b0af5`), and Windows WDDM pinned-memory investigation |
| **`pjdu`** | `jesdga95/basalt` Issue `#4175` | Windows WDDM pinned-memory & VRAM cap diagnosis on 16 GB Blackwell GPUs |
| **`nisekoe`** | `jesdga95/basalt` (`832d3e37d`) | `_ban_reasoning` reopening guard after forced thinking close |
| **DongMin Yeo** | `jesdga95/basalt` (`#3649`, `#3653`, `#3753`, `#3885`) | Thinking wrap-up cue, `--ram-reserve-mib` accounting, Windows heap-allocated `ExpertTier` tests |
| **`Dy_Xer` (`TheDyXer`)** | `jesdga95/basalt` (`#4234`, `8c2def4e7`, `edd001cb3`, `37bccb4f9`) | Tool-call & streaming quote/parameter parser hardening |
| **`yehya` / `xyehya`** | `jesdga95/basalt` (`#2177`, `#3034`, `782ad3018`, `cbce76dc8`) | External `--draft-vocab`, `mid_chain` scale staging & tail parallelization, shared-expert `T=2..3` tile launch |
| **Lance Woodson** | `jesdga95/basalt` (`#3046`, `#3798`) | `hc_fp8_mix` warp writes, `head_topk` warp decode, `q80_vhead` 2-CTA/SM |
| **Eason Liang** | `jesdga95/basalt` PR `#3669` (`8d2ed5883`) | Separated 32-row verifier limits (`kVerifySegMaxT`, `kVerifyDmMaxRows`, `kVerifyHostMaxT`) |
| **Hyacinth** | `jesdga95/basalt` PR `#4020` | `dense_sk` weight load coalescing & register reduction chains |
| **Felix Dreier** | `jesdga95/basalt` PR `#3592` | Zero-miss overhead elimination in `kv_stream_resolve_disk` |
| **`glasscricketbat`** | `jesdga95/basalt` PR `#1488` (`b3f804cc8`) | DFlash 2 drafter layers captured as per-part CUDA graphs |
| **`disillusioned` (`0xfha`)** | `jesdga95/basalt` (`0e3928857`) | WDDM-aware solo DFlash 2 batch-graph reuse |
| **`jaanav34`** | `jesdga95/basalt` (`5e359465a`) | DFlash 2 mapped host prompt taps & chunked lane-1 commits |
| **Marko** | `jesdga95/basalt` (`9787cdc91`, `e829be30c`) | Shared RAM expert cache complement across pool replicas |
| **`operantboog`** | `jesdga95/basalt` (`9ad5daedf`) | Unified page-cache headroom policy across loader, expert tier, and complement |
| **Harold Agudelo** | `jesdga95/basalt` (`a5a41fb91`) | `DraftPolicy` measured window size selection |
| **`fukc-gihtub`** | `jesdga95/basalt` (`#3583`, `62a3710b7`–`74c8c7c47`) | Fencing failed adaptive copies & bounded hashed session date pinning |
| **`crazymelo1005` & `yijiang`** | `jesdga95/basalt` (`#4261`, `76dba8579`) | Windows test suite compatibility fixes |
| **`Landhund`, `rezin77`, `Mukkesh Ganesh`** | `jesdga95/basalt` (`upstream/main`) | Prompt-flight coalescing (`7f8b2d922`), kernel parity, and continuous optimization |

---

## Upstream Ancestor Lineages (per Basalt `THIRD_PARTY_LICENSES`)

- **[Strata](https://github.com/Niko1221/Strata)** (MIT License)
- **[Infernix](https://github.com/Wallawalla47/Infernix)** (Apache-2.0 License)
- **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT License)
- **[NInfer](https://github.com/Neroued/ninfer)** (Apache-2.0 License)

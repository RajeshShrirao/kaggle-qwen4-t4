# Kaggle 2× T4 — Qwen4-35B-A3B Uncensored (Spellbreaker v2)

Zero-compile Kaggle runner + GitHub Actions builder for running **Spellbreaker v2** (`spellbreak/Qwen4-35B-A3B-uncensored-GGUF`) on Kaggle's free **2× NVIDIA Tesla T4** (32 GB VRAM, Turing `sm_75`).

## What's Optimized
- **Turing `sm_75` Native Build (`scripts/build_t4_llama.sh`):**
  - `-DCMAKE_CUDA_ARCHITECTURES=75` — Turing SASS only (smaller binary, zero PTX JIT startup stall)
  - `-DGGML_CUDA_FA_ALL_QUANTS=ON` — Turing FlashAttention kernels for `q8_0` and `q4_0` KV caches
  - `-DGGML_CUDA_FORCE_MMQ=ON` — quantized integer/MMQ matmul kernels instead of FP16 cuBLAS dequantization
  - `-DGGML_CUDA_GRAPHS=ON` + `-DGGML_LTO=ON` — lower per-token decode overhead
  - `-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON` — portable across Kaggle's Intel Xeon CPUs (no `SIGILL`)
- **Spellbreaker v2 + Lazy PLE (`-lzm auto`):** Keeps the ~10.7 GiB Per-Layer Embedding table out of GPU VRAM and memory-mapped in `/tmp` + OS page cache, leaving ~20.5 GiB active VRAM (`IQ4_XS`) across both T4s for 128K–256K context + Vision.
- **Instant Prefill & Agent Speed:** Single-slot `-np 1`, `-cram 0` (no RAM prompt-cache thrash), and `--spec-type ngram-mod` (zero-VRAM 2–3× boost on code edits / OpenCode agent loops; optional `draft-mtp` toggle).
- **Safe for Public Repos:** Zero hardcoded tokens. Reads `NGROK_AUTHTOKEN`, `NGROK_DOMAIN`, and `API_KEY` from Kaggle Secrets, and falls back to a free Cloudflare Quick Tunnel if no ngrok token is set.

## 3-Step Setup
1. **Push this repo to GitHub** (public or private).
2. **Build your `sm_75` binary on GitHub Actions:**
   - Open **Actions → Build Turing sm_75 llama.cpp for Kaggle 2xT4 → Run workflow**.
   - After ~5 minutes, it publishes `llama-bin-t4-sm75.tgz` and `SHA256SUMS.txt` to your repo's **Releases** page.
3. **Run on Kaggle:**
   - Upload `local-ai-model-runner-v5.ipynb` to Kaggle (**GPU T4 x2**, **Internet On**).
   - Already preconfigured to `RajeshShrirao/kaggle-qwen4-t4` (`llama-t4-sm75`) with SHA-256 verification enabled in Cell 2 (clear `CUSTOM_GITHUB_REPO` to fall back to the latest official `ggml-org/llama.cpp` CUDA 12 release).
   - *(Optional)* Add `NGROK_AUTHTOKEN`, `NGROK_DOMAIN`, and `API_KEY` under **Add-ons → Secrets**, then run Cells 1–4.

## Recommended 2× T4 Profiles
| Quant | Disk (`/tmp`) | Active VRAM (`-lzm auto`) | Recommended Context & KV |
| :--- | :---: | :---: | :--- |
| **`IQ4_XS`** *(default)* | 30.2 GiB | ~20.5 GiB | `131072` (`q8_0`) or `262144` (`q4_0`) + Vision |
| **`Q4_K_M`** | 32.5 GiB | ~22.5 GiB | `65536`–`131072` (`q8_0` / `q4_0`) + Vision |
| **`IQ3_XXS`** | 25.7 GiB | ~15.0 GiB | `262144` (`q8_0`) + Vision |

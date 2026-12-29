# The Black Book of LLM Design: Codebase & Exercises

> **This project has moved.** For the latest code, corrections and reader discussions, visit
> [timothyageorge/blackbookllmdesign](https://github.com/timothyageorge/blackbookllmdesign).

This directory contains the companion exercise scripts and core model architectures for **"The Black Book of LLM Design: Create and Run Modern Local LLMs: From Latent Attention and Fine-Grained MoE to GRPO Reasoning"** by Timothy A. George.

> **Important Prerequisite — Building `spark_auditor_adv.py` from the Book:**  
> Every chapter script imports `SparkAuditor`, `OverfittingDetector`, and `FlatTreeCheckpointManager` / `CheckpointManager` from `spark_auditor_adv.py`. To respect book readers and protect full-repo value, **`spark_auditor_adv.py` is intentionally omitted from this public GitHub repository**. Before running any exercise script below, assemble `spark_auditor_adv.py` in this directory directly from **Chapter 2** and the complete drop-in listing in **Appendix J, Section J.4** of the book.

**Website:** <https://bitviper.github.io/blackbookllmdesign/> · **Trained weights and data (coming soon):** [Releases](https://github.com/bitviper/blackbookllmdesign/releases) · **Corrections:** [ERRATA.md](ERRATA.md)

---

## 1. Quickstart Environment Setup

All exercises are built on **JAX** with native CUDA acceleration. **Python 3.12** is recommended; CUDA GPU acceleration (`jax[cuda12]`) requires **Linux or Windows WSL2**.

```bash
# 1. Create a virtual environment
python3 -m venv ~/jax_env

# 2. Activate the environment
source ~/jax_env/bin/activate

# 3. Upgrade pip & install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Enable GPU CUDA acceleration for JAX (CUDA 12)
pip install -U "jax[cuda12]<=0.6.2"
```

Verify GPU visibility:
```bash
python3 -c "import jax; print('JAX Devices:', jax.devices())"
```

---

## 2. Standardized 6-Option Interactive Menu

Every exercise script implements a uniform interactive CLI:

```text
============================================================
[a] Train a fresh model from scratch
[b] Resume training from the latest checkpoint (fallback to best)
[c] Resume training from the overall best checkpoint (fallback to latest)
[d] Run interactive inference mode only
[e] Freeze best checkpoint parameter states to npz format
[f] Run automated test suite (in-distribution + edge cases)
============================================================
```

### Running an Automated Test Suite
To verify an exercise against all in-distribution cases, edge cases, and architectural format guards, launch the script and select `[f]` at the prompt (or pipe `f` non-interactively):
```bash
printf "f\n" | python3 chapter_01_llm_addition.py
```

### Plotting Training Telemetry
Universal loss, validation, and exact-match telemetry curves are logged to disk via `SparkAuditor`. To visualize:
```bash
python3 plotter.py
```

---

## 3. Chapter-to-Code Mapping

| Chapter / Appendix | Topic | Primary Script(s) | Key Architecture / Technique |
| :--- | :--- | :--- | :--- |
| **Ch 1** | Spark Decoder & Four Operations | `spark_llm.py`, `chapter_02_llm_four_ops.py` | Causal Decoder (RMSNorm, RoPE, GQA, SwiGLU), Grokfast EMA, 4-op math |
| **Ch 2** | Forensic Auditor & Telemetry | `spark_auditor_adv.py` *(book-only: Ch. 2 & Appendix J.4)* | Gradient auditing, patience detection, checkpoint pruning |
| **Ch 3** | TinyStories Language Model | `chapter_01_llm_addition.py`, `chapter_03_llm_tinystories.py` | SentencePiece BPE, Cross-Entropy, end-to-end story generation |
| **Ch 4** | MLA & Chain-of-Thought (CoT) | `chapter_04_llm_cot.py`, `chapter_04_llm_math_cot.py`, `chapter_04b_math_cot_division.py` | Multi-Head Latent Attention, `<think>` scratchpads, long division CoT |
| **Ch 5** | Multi-Step Instructions & KV Cache | `chapter_05_llm_kv_cache.py`, `spark_mla.py` | Compressed MLA KV caching, sequential token generation |
| **Ch 6** | Caesar Cipher Decoder | `chapter_06_llm_caesar.py` | Algorithmic shift decoding, log-probability separation |
| **Ch 7** | RAG-Enhanced Tool Integration | `chapter_07_llm_rag_caesar.py`, `chapter_08b_llm7_rag_caesar_long.py` | Retrieval-augmented decoding with atomic `<check>` tools & long-context RAG |
| **Ch 8** | Masked Language Modeling (MLM-1) | `chapter_08_mlm_math.py`, `spark_mlm.py` | Bidirectional masking, data biasing & curriculum scheduling |
| **Ch 9** | Ancient Words & Redaction Recovery | `chapter_09_mlm_ancient_words.py`, `chapter_09_mlm2_document_declassifier.py`, `chapter_09_fetch_ufo_data.py` | Multilingual MLM, redacted document restoration, UFO OCR fetcher |
| **Ch 10** | Digits & RF Telemetry Separation | `chapter_10_mlm_digit.py`, `chapter_10_mlm_single_stem.py`, `chapter_10_mlm_single_stem_mem.py`, `chapter_10_rf_telemetry_separation.py`, `spark_mlm_flash.py` | Digit CoT MLM, STFT Dual-Tone FSK demultiplexing, Flash Attention + Memory Bank |
| **Ch 11** | Causal Enigma M3 & Hybrid Solver | `chapter_11_enigma_causal.py`, `chapter_13_spark_rtx.py`, `enigma_machine.py` | 9-step rotor CoT & Hybrid Latent Encoder-Decoder |
| **Ch 12** | Bidirectional Enigma Cracking | `chapter_12_enigma_mlm.py` | SparkBERT bidirectional crib cracking |
| **Ch 13** | Spark RTX Engine (TRT-LLM / AWQ) | `trt_enigma_runtime.py` | JAX-to-TRT weight export, INT4 AWQ search, Roofline profiler |
| **Ch 14** | Vision Transformers & Latent VAE | `chapter_14_vit_autoencoder_mla.py`, `chapter_12_generate_cartoonset.py` | ViT patch projection, compressed MLA latent autoencoding, CartoonSet generator |
| **Ch 15** | Scratchpads, Forms & Extraction | `chapter_15_visible_scratchpad.py`, `chapter_15_form_filler.py`, `chapter_15b_contract_extractor.py`, `chapter_15b_data_curator.py` | Visible `<think>` scratchpad, structured JSON/XML parsing, lease data curation |
| **Ch 16** | MLA Snake Pathfinding | `chapter_16_mla_snake.py` | Spatial BFS reasoning with `<think>` scratchpad paths |
| **Ch 17** | MLA Sudoku Solver | `chapter_17_mla_sudoku.py` | Constraint propagation, 4x4 naked-single deduction |
| **Ch 18** | Fine-Grained DeepSeek MoE | `chapter_18_deepseek_moe.py` | Routed expert dispatch, load-balancing auxiliary loss |
| **Ch 19** | GRPO Test-Time Reasoning | `chapter_19_mla_grpo_reasoning.py` | Group Relative Policy Optimization, rule-based reward |
| **Ch 20** | Master Training Curriculum | `chapter_20_curriculum_trainer.py` | MD5 split isolation, soft-mixture staging, WSD-S ($1-\sqrt{p}$) annealing, 20% replay, STaR |
| **App G / Utils** | Manual Backprop, Diagnostics & Plots | `chapter_XX_mha_backpropagation.py`, `gpu_check.py`, `plotter.py`, `spark_dashboard.py`, `TEMPLATE_EXERCISE.py` | Explicit hand-derived MHA gradients, CUDA check, TSV telemetry plots, exercise template |

*Note: Several script filenames (`chapter_01_llm_addition.py`, `chapter_02_llm_four_ops.py`, `chapter_12_generate_cartoonset.py`, `chapter_13_spark_rtx.py`) retain their original draft prefixes from before final chapter ordering.*

---

## 4. Public Companion Repo Structure & Exclusions

- **Shared Engines (Included):** `spark_llm.py`, `spark_mla.py`, `spark_mlm.py`, `spark_mlm_flash.py`, `enigma_machine.py`, `plotter.py`, `spark_dashboard.py`.
- **Book-Only Utility (Excluded from Public GitHub):** `spark_auditor_adv.py` (readers assemble this locally from **Chapter 2** & **Appendix J, Section J.4**).
- **Large Binaries / Checkpoints (Excluded):** Raw checkpoints (`.pkl` / `.npz`), archive directories (`Iterations/`, `Gemma-Book/`), and bulk downloadable corpora (`cartoonset10k/`, `ufo_training_data.txt`). Run the bundled dataset generator scripts or chapter `[a]` modes to regenerate local training data cleanly, or attach pre-trained `.npz` bundles via GitHub Releases / Hugging Face Hub.

---

## 5. License

Companion source code and scripts in this repository are licensed under the [MIT License](LICENSE). The book text (*The Black Book of LLM Design*) remains Copyright © 2026 Timothy A. George, All Rights Reserved.

"""
Spark BERT — Unified 4-Channel RF Telemetry Demultiplexer (Band-Split Dual-Path)
=================================================================================
Single unified model that separates all 4 RF telemetry superposition channels
simultaneously in one forward pass using a Band-Split Dual-Path bidirectional
SparkBERT backbone (Time Attention + Frequency-Band Attention with XLA Flash
Attention & RoPE), a 32-slot Cross-Attention Memory Bank, and a 4-way
Energy-Conserving Softmax mask.

Channels separated in one pass:
    [0] signal   — Coherent Dual-Tone FSK telemetry (8-char / 40-bit Baudot)
    [1] pulses   — Broadband impulsive radar / spark-gap bursts & sweeps (500–3000 Hz)
    [2] hum      — Power-line harmonics (100–300 Hz) + drifting heterodyne (700–1350 Hz)
    [3] noise    — Pink + Gaussian broadband atmospheric static (0–8000 Hz)

Key property — Exact Energy Conservation:
    Softmax over the channel axis guarantees:
        signal + pulses + hum + noise = mixture  (exactly)
    Re-summing all 4 reconstructed channels reproduces the original mixture cleanly.

Data modes (--mode flag):
    structured — Self-contained deterministic 4-channel RF telemetry generator
    musdb      — Compatible deterministic RF benchmark mode (with EQ augmentation)

Standardized 6-Option Menu:
    [a] Train a fresh model from scratch
    [b] Resume training from the latest checkpoint (fallback to best)
    [c] Resume training from the overall best checkpoint (fallback to latest)
    [d] Run interactive inference mode only
    [e] Freeze best checkpoint parameter states to npz format
    [f] Run automated test suite (in-distribution + edge cases)
"""

import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import sys
import math
import glob
import queue
import argparse
import threading
from functools import partial
from dataclasses import dataclass, replace, field
from typing import Tuple, List, Dict

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.signal import stft as jax_stft, istft as jax_istft
import soundfile as sf

from spark_mlm import (
    precompute_rope_freqs,
    init_memory_params,
    memory_write_attn,
    memory_read_attn,
)
from spark_llm import (
    rms_norm,
    mlp,
    apply_rope,
    init_optimizer_state,
    apply_adamw_update,
    clip_grads,
)
from spark_auditor_adv import (
    SparkAuditor,
    CheckpointManager,
    OverfittingDetector,
    compute_grad_telemetry,
)


STEMS = ["signal", "pulses", "hum", "noise"]
N_STEMS = 4

# Fixed-width 32-symbol 5-bit Baudot/cipher codebook (26 uppercase A-Z + {0,1,3,7} + space + hyphen)
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0137 -"
CHAR_TO_IDX = {c: i for i, c in enumerate(ALPHABET)}
CANONICAL_INTERCEPTS = ["BLETCHLY", "ENIGMA03", "WETTER01", "BISKAYA7"]

# RF telemetry sub-band widths for n_fft=512 at 16,000 Hz (F=257 bins, 31.25 Hz/bin):
#   0–375 Hz       : 2 bands x 6 bins    (12 bins) — Power-line harmonic hum (100–300 Hz)
#   375–625 Hz     : 1 band  x 8 bins    ( 8 bins) — Lower guard & pulse sweep entry
#   625–1375 Hz    : 3 bands x 8 bins    (24 bins) — FSK fundamentals (f0~750, f1~1250) + heterodyne (700–1350 Hz)
#   1375–2312.5 Hz : 3 bands x 10 bins   (30 bins) — 2nd harmonic 2*f0 (~1500 Hz) & mid-band sweeps
#   2312.5–3062.5  : 2 bands x 12 bins   (24 bins) — 2nd harmonic 2*f1 (~2500 Hz) & upper pulse cutoff (3000 Hz)
#   3062.5–8000 Hz : 5 bands (20,25,32,40,42 = 159 bins) — Atmospheric broadband static (0–8000 Hz)
# Total = 16 sub-bands covering 12+8+24+30+24+159 = 257 bins exactly.
BAND_WIDTHS_512 = (6, 6, 8, 8, 8, 8, 10, 10, 10, 12, 12, 20, 25, 32, 40, 42)


def _compute_band_slices(n_freq_bins: int) -> Tuple[Tuple[int, int], ...]:
    """Return contiguous (start, end) bin slices covering [0, n_freq_bins)."""
    if n_freq_bins == 257 and sum(BAND_WIDTHS_512) == 257:
        widths = BAND_WIDTHS_512
    else:
        n_bands = min(16, n_freq_bins)
        base, rem = divmod(n_freq_bins, n_bands)
        widths = tuple(base + (1 if i < rem else 0) for i in range(n_bands))
    slices = []
    pos = 0
    for w in widths:
        slices.append((pos, pos + w))
        pos += w
    assert pos == n_freq_bins, f"Band sum {pos} != {n_freq_bins}"
    return tuple(slices)


def print_stem_vital_layer_norms(layer_norms: dict, step: int) -> None:
    """Print per-component gradient L2 norms for the Dual-Path SparkBERT RF model."""
    vitals = {}
    if "band_in" in layer_norms and "band_00" in layer_norms["band_in"]:
        vitals["BandIn_00"] = float(layer_norms["band_in"]["band_00"]["weight"])
    if "band_out" in layer_norms and "band_00" in layer_norms["band_out"]:
        vitals["BandOut_00"] = float(layer_norms["band_out"]["band_00"]["w2"])
    if "dp_layers" in layer_norms and "layer_0" in layer_norms["dp_layers"]:
        l0 = layer_norms["dp_layers"]["layer_0"]
        if "time" in l0 and "self_attn" in l0["time"]:
            vitals["L0_TimeQKV"] = float(l0["time"]["self_attn"]["qkv_proj"])
        if "freq" in l0 and "self_attn" in l0["freq"]:
            vitals["L0_FreqQKV"] = float(l0["freq"]["self_attn"]["qkv_proj"])
    if "memory_head" in layer_norms and "w_out_read" in layer_norms["memory_head"]:
        vitals["Mem_Read"] = float(layer_norms["memory_head"]["w_out_read"])

    parts = [f"{k}: {v:.4f}" for k, v in vitals.items()]
    print(f"    └─ 📋 [Step {step:06d} Vitals] " + " | ".join(parts))


@dataclass(frozen=True)
class AudioAdvConfig:
    """Configuration for Band-Split Dual-Path SparkBERT 4-channel RF demultiplexing."""
    # Transformer backbone
    d_model: int = 192
    num_layers: int = 6
    num_heads: int = 6          # head_dim = 192 / 6 = 32
    num_kv_heads: int = 6
    ffn_hidden: int = 512
    band_hidden: int = 192
    eps_rms: float = 1e-5
    adam_b1: float = 0.9
    adam_b2: float = 0.999
    adam_eps: float = 1e-8
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    lr: float = 3e-4

    # RF & STFT domain
    n_fft: int = 512
    hop_length: int = 128
    sample_rate: int = 16000
    n_freq_bins: int = 257      # = n_fft // 2 + 1
    duration: float = 4.0
    batch_size: int = 2
    acc_steps: int = 4
    n_stems: int = 4

    # Phase 2 SI-SDR fine-tuning schedule
    enable_phase2: bool = False
    phase2_start_step: int = 300

    # Cross-Attention Memory Bank
    use_memory: bool = True
    memory_write_layer: int = 2
    memory_read_layer: int = 4
    memory_slots: int = 32
    memory_dim: int = 128

    # Derived fields
    chunk_samples: int = field(init=False)
    seq_len: int = field(init=False)
    band_slices: Tuple[Tuple[int, int], ...] = field(init=False)
    num_bands: int = field(init=False)

    def __post_init__(self):
        n_samp = int(round(self.duration * self.sample_rate))
        n_overlap = self.n_fft - self.hop_length
        _, _, z = jax_stft(
            np.zeros((1, n_samp), dtype=np.float32),
            nperseg=self.n_fft,
            noverlap=n_overlap,
            nfft=self.n_fft,
        )
        slices = _compute_band_slices(self.n_freq_bins)
        object.__setattr__(self, "chunk_samples", n_samp)
        object.__setattr__(self, "seq_len", int(z.shape[-1]))
        object.__setattr__(self, "band_slices", slices)
        object.__setattr__(self, "num_bands", len(slices))


def _init_transformer_block(key: jax.Array, d_model: int, num_heads: int,
                            num_kv_heads: int, ffn_hidden: int) -> dict:
    """Initialize a single pre-norm RoPE Attention + SwiGLU block (pure dict)."""
    k_qkv, k_o, k_g, k_u, k_d = jax.random.split(key, 5)
    head_dim = d_model // num_heads
    scale = 1.0 / math.sqrt(d_model)
    ffn_scale = 1.0 / math.sqrt(ffn_hidden)
    return {
        "rms_attn": {"scale": jnp.zeros(d_model, dtype=jnp.float32)},
        "rms_ffn": {"scale": jnp.zeros(d_model, dtype=jnp.float32)},
        "self_attn": {
            "qkv_proj": jax.random.normal(
                k_qkv, (d_model, (num_heads + 2 * num_kv_heads) * head_dim)
            ) * scale,
            "o_proj": jax.random.normal(
                k_o, (num_heads * head_dim, d_model)
            ) * scale,
        },
        "mlp": {
            "gate_proj": jax.random.normal(k_g, (d_model, ffn_hidden)) * scale,
            "up_proj": jax.random.normal(k_u, (d_model, ffn_hidden)) * scale,
            "down_proj": jax.random.normal(k_d, (ffn_hidden, d_model)) * ffn_scale,
        },
    }


def init_params_audio_adv(key: jax.Array, config: AudioAdvConfig) -> dict:
    """Initialize all parameters as pure nested dicts (compatible with .npz freezing)."""
    keys = jax.random.split(key, 4 + config.num_bands * 2 + config.num_layers * 2)
    idx = 0

    band_in = {}
    band_out = {}
    for b, (lo, hi) in enumerate(config.band_slices):
        w_b = hi - lo
        k_in = keys[idx]; idx += 1
        k_o1, k_o2 = jax.random.split(keys[idx]); idx += 1
        band_in[f"band_{b:02d}"] = {
            "weight": jax.random.normal(k_in, (w_b, config.d_model)) / math.sqrt(max(1, w_b)),
            "bias": jnp.zeros(config.d_model, dtype=jnp.float32),
        }
        band_out[f"band_{b:02d}"] = {
            "norm_scale": jnp.zeros(config.d_model, dtype=jnp.float32),
            "w1": jax.random.normal(k_o1, (config.d_model, config.band_hidden)) / math.sqrt(config.d_model),
            "b1": jnp.zeros(config.band_hidden, dtype=jnp.float32),
            "w2": jax.random.normal(k_o2, (config.band_hidden, config.n_stems * w_b)) / math.sqrt(config.band_hidden),
            "b2": jnp.zeros(config.n_stems * w_b, dtype=jnp.float32),
        }

    dp_layers = {}
    for i in range(config.num_layers):
        k_t = keys[idx]; idx += 1
        k_f = keys[idx]; idx += 1
        dp_layers[f"layer_{i}"] = {
            "time": _init_transformer_block(
                k_t, config.d_model, config.num_heads, config.num_kv_heads, config.ffn_hidden
            ),
            "freq": _init_transformer_block(
                k_f, config.d_model, config.num_heads, config.num_kv_heads, config.ffn_hidden
            ),
        }

    params = {
        "band_emb": jax.random.normal(keys[idx], (config.num_bands, config.d_model)) * 0.02,
        "input_rms": {"scale": jnp.zeros(config.d_model, dtype=jnp.float32)},
        "final_rms": {"scale": jnp.zeros(config.d_model, dtype=jnp.float32)},
        "band_in": band_in,
        "band_out": band_out,
        "dp_layers": dp_layers,
    }
    if config.use_memory:
        params["memory_head"] = init_memory_params(
            keys[idx + 1],
            d_model=config.d_model,
            num_slots=config.memory_slots,
            mem_dim=config.memory_dim,
        )
    return params


def _flash_rope_block(x: jax.Array, block: dict, num_heads: int, num_kv_heads: int,
                      head_dim: int, cos: jax.Array, sin: jax.Array,
                      eps_rms: float) -> jax.Array:
    """Run one Pre-Norm RoPE Flash-Attention + SwiGLU MLP block on shape (N, L, D)."""
    N, L, D = x.shape
    h = rms_norm(x, block["rms_attn"]["scale"], eps_rms)
    qkv = h @ block["self_attn"]["qkv_proj"]
    q_end = num_heads * head_dim
    k_end = q_end + num_kv_heads * head_dim

    q = qkv[:, :, :q_end].reshape(N, L, num_heads, head_dim)
    k = qkv[:, :, q_end:k_end].reshape(N, L, num_kv_heads, head_dim)
    v = qkv[:, :, k_end:].reshape(N, L, num_kv_heads, head_dim)

    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    if num_kv_heads != num_heads:
        rep = num_heads // num_kv_heads
        k = jnp.repeat(k, rep, axis=2)
        v = jnp.repeat(v, rep, axis=2)

    attn_out = jax.nn.dot_product_attention(
        query=q, key=k, value=v, is_causal=False, implementation="xla"
    )
    x = x + (attn_out.reshape(N, L, D) @ block["self_attn"]["o_proj"])
    x = x + mlp(rms_norm(x, block["rms_ffn"]["scale"], eps_rms), block, key=None, dropout_rate=0.0)
    return x


@partial(jax.remat, static_argnums=(4, 5, 6, 7), policy=jax.checkpoint_policies.nothing_saveable)
def _dual_path_layer(z: jax.Array, layer_params: dict,
                     cos_t: jax.Array, sin_t: jax.Array,
                     num_heads: int, num_kv_heads: int, head_dim: int,
                     eps_rms: float,
                     cos_k: jax.Array, sin_k: jax.Array) -> jax.Array:
    """Alternating Time-axis and Frequency-Band-axis SparkBERT layer on (B, T, K, D)."""
    B, T, K, D = z.shape

    # 1. Time-axis self-attention (parallel across B*K sub-band streams)
    zt = z.transpose(0, 2, 1, 3).reshape(B * K, T, D)
    zt = _flash_rope_block(zt, layer_params["time"], num_heads, num_kv_heads, head_dim, cos_t, sin_t, eps_rms)
    z = zt.reshape(B, K, T, D).transpose(0, 2, 1, 3)

    # 2. Frequency-band self-attention (parallel across B*T time frames)
    zf = z.reshape(B * T, K, D)
    zf = _flash_rope_block(zf, layer_params["freq"], num_heads, num_kv_heads, head_dim, cos_k, sin_k, eps_rms)
    z = zf.reshape(B, T, K, D)
    return z


@partial(jax.jit, static_argnames=("config",))
def forward_audio_adv(params: dict, mix_stft_mag: jax.Array,
                      config: AudioAdvConfig) -> jax.Array:
    """
    Unified 4-channel Band-Split Dual-Path forward pass.

    Args:
        params       : parameter PyTree from init_params_audio_adv()
        mix_stft_mag : linear mixture STFT magnitude, shape (B, T, n_freq_bins)
        config       : AudioAdvConfig

    Returns:
        estimates : (B, T, 4, n_freq_bins) with exact sum over axis=2 == mix_stft_mag
    """
    B, T, _F = mix_stft_mag.shape
    D = config.d_model
    head_dim = D // config.num_heads

    # 1. Scale-invariant log1p spectral compression (preserves zero-input exactness)
    clip_rms = jnp.sqrt(jnp.mean(mix_stft_mag ** 2, axis=(1, 2), keepdims=True)) + 1e-6
    x_scaled = mix_stft_mag / clip_rms
    x_log = jnp.log1p(x_scaled * 10.0)

    # 2. RF Band-Split encoder -> (B, T, K=16, D)
    band_tokens = []
    for b, (lo, hi) in enumerate(config.band_slices):
        bp = params["band_in"][f"band_{b:02d}"]
        tok = x_log[:, :, lo:hi] @ bp["weight"] + bp["bias"]
        band_tokens.append(tok)
    z = jnp.stack(band_tokens, axis=2) + params["band_emb"][None, None, :, :]
    z = rms_norm(z, params["input_rms"]["scale"], config.eps_rms)

    # Precompute RoPE tables in (1, seq, 1, head_dim) layout for dot_product_attention
    cos_t_raw, sin_t_raw = precompute_rope_freqs(T, head_dim)
    cos_t = jnp.transpose(cos_t_raw, (0, 2, 1, 3))
    sin_t = jnp.transpose(sin_t_raw, (0, 2, 1, 3))

    cos_k_raw, sin_k_raw = precompute_rope_freqs(config.num_bands, head_dim)
    cos_k = jnp.transpose(cos_k_raw, (0, 2, 1, 3))
    sin_k = jnp.transpose(sin_k_raw, (0, 2, 1, 3))

    # 3. Dual-Path SparkBERT layers + 32-Slot Cross-Attention Memory Bank
    memory_bank = None
    for i in range(config.num_layers):
        z = _dual_path_layer(
            z,
            params["dp_layers"][f"layer_{i}"],
            cos_t, sin_t,
            config.num_heads, config.num_kv_heads, head_dim, config.eps_rms,
            cos_k, sin_k,
        )
        if config.use_memory and i == config.memory_write_layer:
            z_pool = jnp.mean(z, axis=2)  # (B, T, D)
            memory_bank = memory_write_attn(z_pool, params["memory_head"], config.memory_slots)
        elif config.use_memory and i == config.memory_read_layer and memory_bank is not None:
            z_pool = jnp.mean(z, axis=2)
            mem_out = memory_read_attn(z_pool, memory_bank, params["memory_head"])
            z = z + mem_out[:, :, None, :]

    z = rms_norm(z, params["final_rms"]["scale"], config.eps_rms)

    # 4. Per-band 4-channel mask decoder -> (B, T, 4, F=257)
    band_logits = []
    for b, (lo, hi) in enumerate(config.band_slices):
        w_b = hi - lo
        bo = params["band_out"][f"band_{b:02d}"]
        zb = rms_norm(z[:, :, b, :], bo["norm_scale"], config.eps_rms)
        h = jax.nn.silu(zb @ bo["w1"] + bo["b1"])
        logits_b = (h @ bo["w2"] + bo["b2"]).reshape(B, T, config.n_stems, w_b)
        band_logits.append(logits_b)

    mask_logits = jnp.concatenate(band_logits, axis=-1)  # (B, T, 4, 257)

    # 5. Softmax over channel axis: sum_k M_k(t, f) == 1.0 (exact energy conservation)
    masks = jax.nn.softmax(mask_logits, axis=2)
    return masks * mix_stft_mag[:, :, None, :]


# ====================================================================
# LOSS FUNCTIONS (Multi-Resolution STFT + Time L1 + Active SI-SDR)
# ====================================================================

def compute_si_sdr_active(target: jax.Array, estimate: jax.Array,
                          eps: float = 1e-6, min_power: float = 1e-4) -> jax.Array:
    """Positive SI-SDR loss (40.0 - SI-SDR) masked over non-silent channels."""
    t_zm = target - jnp.mean(target, axis=-1, keepdims=True)
    e_zm = estimate - jnp.mean(estimate, axis=-1, keepdims=True)
    norm_sq = jnp.sum(t_zm ** 2, axis=-1, keepdims=True)
    active = (norm_sq[..., 0] > min_power).astype(jnp.float32)

    dot = jnp.sum(t_zm * e_zm, axis=-1, keepdims=True)
    alpha = dot / (norm_sq + eps)
    t_scaled = alpha * t_zm
    noise = e_zm - t_scaled
    ratio = jnp.sum(t_scaled ** 2, axis=-1) / (jnp.sum(noise ** 2, axis=-1) + eps)
    sdr = 10.0 * jnp.log10(ratio + eps)
    sdr = jnp.clip(sdr, -30.0, 28.0)
    # Offset by 28.0 dB so loss remains strictly >= 0.0 (preserving plotter regex)
    return jnp.sum((28.0 - sdr) * active) / jnp.maximum(jnp.sum(active), 1.0)


def _wave_to_stft_mag_phase(wave: jax.Array, n_fft: int, hop_length: int) -> Tuple[jax.Array, jax.Array]:
    """Compute JAX STFT magnitude (B, T, F) and phase (B, F, T) from waveform (B, L)."""
    _, _, z = jax_stft(wave, nperseg=n_fft, noverlap=n_fft - hop_length, nfft=n_fft)
    mag = jnp.abs(z).transpose(0, 2, 1)
    phase = jnp.angle(z)
    return mag, phase


def compute_multistem_hybrid_loss(params: dict, mix_wave: jax.Array,
                                  targets_wave: jax.Array,
                                  config: AudioAdvConfig) -> jax.Array:
    """
    Scale-invariant Multi-Resolution STFT + Log-Spectral + Time-Domain loss.

    Args:
        mix_wave     : (B, L)
        targets_wave : (B, 4, L)
    """
    B, n_stems, L = targets_wave.shape
    wave_rms = jnp.sqrt(jnp.mean(mix_wave ** 2, axis=-1)) + 1e-6  # (B,)

    mix_mag, mix_phase = _wave_to_stft_mag_phase(mix_wave, config.n_fft, config.hop_length)
    tgt_flat = targets_wave.reshape(B * n_stems, L)
    tgt_mag_flat, _ = _wave_to_stft_mag_phase(tgt_flat, config.n_fft, config.hop_length)
    tgt_mag = tgt_mag_flat.reshape(B, n_stems, -1, config.n_freq_bins).transpose(0, 2, 1, 3)

    estimates = forward_audio_adv(params, mix_mag, config)  # (B, T, 4, F)

    # 1. Scale-normalized primary STFT L1 + Log-STFT L1 (512-pt)
    mag_scale = 1.0 / (jnp.mean(mix_mag, axis=(1, 2), keepdims=True) + 1e-6)
    ms4 = mag_scale[:, :, None, :]
    l1_lin = jnp.mean(jnp.abs(estimates - tgt_mag) * ms4)
    l1_log = jnp.mean(jnp.abs(jnp.log1p(estimates * ms4) - jnp.log1p(tgt_mag * ms4)))

    # 2. Reconstruct estimated waveforms with mixture phase via exact inverse JAX iSTFT
    est_complex = estimates.transpose(0, 2, 3, 1) * jnp.exp(1j * mix_phase[:, None, :, :])
    _, est_wave = jax_istft(
        est_complex, nperseg=config.n_fft, noverlap=config.n_fft - config.hop_length, nfft=config.n_fft
    )
    est_wave = est_wave[..., :L]

    # Normalize waveforms by mixture clip RMS for steady gradients
    norm_w = wave_rms[:, None, None]
    est_w_norm = est_wave / norm_w
    tgt_w_norm = targets_wave / norm_w

    # 3. Time-domain L1
    time_l1 = jnp.mean(jnp.abs(est_w_norm - tgt_w_norm))

    # 4. Multi-resolution STFT loss (128, 256, 512) for transient & tone sharpness
    mr_loss = 0.0
    ew_flat = est_w_norm.reshape(B * n_stems, L)
    tw_flat = tgt_w_norm.reshape(B * n_stems, L)
    for mr_fft in (128, 256, 512):
        mr_hop = mr_fft // 4
        em, _ = _wave_to_stft_mag_phase(ew_flat, mr_fft, mr_hop)
        tm, _ = _wave_to_stft_mag_phase(tw_flat, mr_fft, mr_hop)
        mr_loss = mr_loss + jnp.mean(jnp.abs(jnp.log1p(em * 100.0) - jnp.log1p(tm * 100.0)))
        mr_loss = mr_loss + 10.0 * jnp.mean(jnp.abs(em - tm))
    mr_loss = mr_loss / 3.0

    total_loss = 0.35 * l1_lin + 0.35 * l1_log + 0.50 * time_l1 + 0.35 * mr_loss

    if config.enable_phase2:
        sdr_loss = compute_si_sdr_active(tgt_w_norm, est_w_norm)
        total_loss = total_loss + 0.02 * sdr_loss

    return total_loss


@partial(jax.jit, static_argnames=("config",))
def accumulated_audio_adv_train_step(
    params: dict,
    opt_state: dict,
    micro_batch_mix_wave: jax.Array,
    micro_batch_targets_wave: jax.Array,
    config: AudioAdvConfig,
    lr: float = 3e-4,
):
    """Gradient-accumulated training step using custom spark_llm AdamW."""
    acc_steps = micro_batch_mix_wave.shape[0]

    def micro_step(accumulated_grads, inputs):
        mix_w, tgt_w = inputs
        loss_fn = lambda p: compute_multistem_hybrid_loss(p, mix_w, tgt_w, config)
        loss_val, grads = jax.value_and_grad(loss_fn)(params)
        new_acc = jax.tree_util.tree_map(lambda a, g: a + g, accumulated_grads, grads)
        return new_acc, loss_val

    zero_grads = jax.tree_util.tree_map(jnp.zeros_like, params)
    summed_grads, loss_array = jax.lax.scan(
        micro_step, zero_grads, (micro_batch_mix_wave, micro_batch_targets_wave)
    )

    mean_grads = jax.tree_util.tree_map(lambda g: g / acc_steps, summed_grads)
    clipped_grads, g_norm = clip_grads(mean_grads, max_norm=config.max_grad_norm)
    new_params, new_opt_state = apply_adamw_update(
        params,
        clipped_grads,
        opt_state,
        lr,
        config.adam_b1,
        config.adam_b2,
        config.adam_eps,
        config.weight_decay,
    )
    return new_params, new_opt_state, jnp.mean(loss_array), g_norm, mean_grads


# ====================================================================
# 1. CONFIGURATION
# ====================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Spark BERT 4-Channel RF Telemetry Demultiplexer (Band-Split Dual-Path)")
    p.add_argument("--mode", choices=["musdb", "structured"], default="structured",
                   help="Data source mode: both execute the deterministic 4-channel RF pipeline")
    p.add_argument("--musdb_path", type=str, default="./musdb18",
                   help="Legacy path flag accepted for CLI compatibility")
    p.add_argument("--is_wav", action="store_true",
                   help="Legacy WAV flag accepted for CLI compatibility")
    p.add_argument("--steps", type=int, default=600,
                   help="Total training steps (default: 600)")
    p.add_argument("--log_every", type=int, default=25,
                   help="Validation probe & telemetry logging interval")
    p.add_argument("--save_every", type=int, default=200,
                   help="Periodic checkpoint interval")
    p.add_argument("--full_song", action="store_true",
                   help="Compatibility flag for full-clip evaluation")
    p.add_argument("--d_model", type=int, default=192,
                   help="Per-band Dual-Path transformer hidden width (default: 192)")
    p.add_argument("--num_layers", type=int, default=6,
                   help="Dual-Path layers (each has 1 Time + 1 Freq block)")
    p.add_argument("--lr", type=float, default=3e-4,
                   help="Peak learning rate")
    p.add_argument("--batch_size", type=int, default=2,
                   help="Micro-batch size per GPU step")
    p.add_argument("--acc_steps", type=int, default=4,
                   help="Gradient accumulation micro-steps (effective batch = batch_size * acc_steps)")
    p.add_argument("--mask_power", type=float, default=1.0,
                   help="Mask exponent at inference (1.0=exact energy conservation)")
    p.add_argument("--temporal_smooth", type=int, default=1,
                   help="Median filter kernel width over time frames (1=off)")
    p.add_argument("--input_wav", type=str, default=None,
                   help="[Inference] Optional real .wav file to demultiplex into 4 channels")
    p.add_argument("--use_griffinlim", action="store_true",
                   help="Use Griffin-Lim instead of mixture phase (not recommended)")
    p.add_argument("--out_dir", type=str, default="./infer_out/adv",
                   help="Output directory for separated RF telemetry channels")
    p.add_argument("--log_file", type=str, default="textbook_rf_telemetry.tsv",
                   help="Dedicated TSV telemetry log file path")
    return p.parse_args()


args = parse_args()

audio_config = AudioAdvConfig(
    d_model=args.d_model,
    num_layers=args.num_layers,
    num_heads=max(2, args.d_model // 32),
    num_kv_heads=max(2, args.d_model // 32),
    ffn_hidden=max(256, int(round(args.d_model * 2.667 / 64) * 64)),
    band_hidden=max(128, args.d_model),
    batch_size=args.batch_size,
    acc_steps=args.acc_steps,
    lr=args.lr,
    use_memory=True,
    memory_slots=32,
    memory_dim=128,
    memory_write_layer=2,
    memory_read_layer=4,
)


@dataclass(frozen=True)
class TrainingConfig:
    total_steps: int = 600
    additional_steps: int = 600
    max_checkpoints: int = 3
    overfit_patience: int = 50
    overfit_max_deg: float = 30.0
    log_freq: int = 25
    save_freq: int = 200
    save_directory: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", "stem_adv")


train_config = TrainingConfig(
    total_steps=args.steps,
    log_freq=args.log_every,
    save_freq=args.save_every,
)


# ====================================================================
# 2. RF FSK CODEC, DEMODULATOR & STFT UTILITIES
# ====================================================================

def encode_text_to_bits(text: str) -> np.ndarray:
    """Encode an 8-character uppercase intercept into 40 Baudot bits (5 bits/char)."""
    cleaned = text.upper().ljust(8)[:8]
    bits = []
    for ch in cleaned:
        idx = CHAR_TO_IDX.get(ch, CHAR_TO_IDX[" "])
        for b in range(4, -1, -1):
            bits.append((idx >> b) & 1)
    return np.array(bits, dtype=np.int32)


def decode_bits_to_text(bits: np.ndarray) -> str:
    """Decode 40 Baudot bits (8 x 5-bit symbols) back into an 8-character string."""
    chars = []
    for i in range(0, min(40, len(bits)), 5):
        val = 0
        for b in range(5):
            val = (val << 1) | int(bits[i + b])
        chars.append(ALPHABET[val & 31])
    return "".join(chars)


def demodulate_fsk_wave(
    wave: np.ndarray,
    sample_rate: int = 16000,
    n_bits: int = 40,
    n_fft: int = 512,
    hop_length: int = 128,
) -> Tuple[str, np.ndarray, float]:
    """
    Deterministic STFT matched-bank FSK demodulator.
    Integrates STFT power around Space (f0 = 750 + df, 2*f0) vs Mark (f1 = 1250 + df, 2*f1)
    across 40 symbol slots (0.10 s/bit), scanning unknown carrier offset df in [-62.5, +62.5] Hz.
    """
    _, _, z = jax_stft(
        jnp.asarray(wave[None, :], dtype=jnp.float32),
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        nfft=n_fft,
    )
    mag = np.abs(np.asarray(z[0])).T  # (T, F)
    T_frames, n_bins = mag.shape
    bin_hz = sample_rate / float(n_fft)

    samples_per_bit = len(wave) / float(n_bits)
    frame_times = np.arange(T_frames) * hop_length
    slot_pow = np.zeros((n_bits, n_bins), dtype=np.float64)
    for b in range(n_bits):
        s_start = b * samples_per_bit
        s_end = (b + 1) * samples_per_bit
        idx = np.where((frame_times >= s_start + hop_length) & (frame_times <= s_end - hop_length))[0]
        if len(idx) == 0:
            idx = np.where((frame_times >= s_start) & (frame_times < s_end))[0]
        slot_pow[b] = np.mean(mag[idx] ** 2, axis=0)

    def sample_energy(freq_hz: float) -> np.ndarray:
        pos = freq_hz / bin_hz
        lo = int(np.clip(np.floor(pos), 0, n_bins - 1))
        hi = min(n_bins - 1, lo + 1)
        frac = pos - lo
        return (1.0 - frac) * slot_pow[:, lo] + frac * slot_pow[:, hi]

    df_grid = np.linspace(-62.5, 62.5, 41)
    e0_all = np.zeros((n_bits, len(df_grid)), dtype=np.float64)
    e1_all = np.zeros((n_bits, len(df_grid)), dtype=np.float64)
    for g, df in enumerate(df_grid):
        f0 = 750.0 + df
        f1 = 1250.0 + df
        e0_all[:, g] = sample_energy(f0) + 0.5 * sample_energy(2.0 * f0)
        e1_all[:, g] = sample_energy(f1) + 0.5 * sample_energy(2.0 * f1)

    scores = np.sum(np.abs(e1_all - e0_all), axis=0)
    g_idx = int(np.argmax(scores))
    best_df = float(df_grid[g_idx])
    best_bits = (e1_all[:, g_idx] > e0_all[:, g_idx]).astype(np.int32)
    return decode_bits_to_text(best_bits), best_bits, best_df


def compute_stft_mag_phase(wave: np.ndarray, n_fft: int, hop_length: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute STFT magnitude (T, F) and phase (F, T) matching training JAX STFT."""
    _, _, z = jax_stft(
        jnp.asarray(wave[None, :], dtype=jnp.float32),
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        nfft=n_fft,
    )
    z_np = np.asarray(z[0])  # (F, T)
    return np.abs(z_np).T.astype(np.float32), np.angle(z_np).astype(np.float32)


def _make_pink_noise(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n_samples).astype(np.float32)
    fft = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples)
    freqs[0] = 1.0
    pink = np.fft.irfft(fft / np.sqrt(freqs), n=n_samples).astype(np.float32)
    std = float(np.std(pink))
    return (pink / std).astype(np.float32) if std > 0 else pink


def _bandpass_fft(x: np.ndarray, f_lo: float, f_hi: float, sample_rate: int = 16000) -> np.ndarray:
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / sample_rate)
    spec[(freqs < f_lo) | (freqs > f_hi)] = 0.0
    out = np.fft.irfft(spec, n=len(x)).astype(np.float32)
    std = float(np.std(out))
    return (out / std).astype(np.float32) if std > 1e-8 else out


def istft_with_mixture_phase(
    est_mag: np.ndarray,
    mix_wave: np.ndarray,
    n_fft: int = 512,
    hop_length: int = 128,
    mask_power: float = 1.0,
    temporal_smooth: int = 1,
    use_griffinlim: bool = False,
) -> np.ndarray:
    """Reconstruct time-domain channel matching exact JAX STFT/iSTFT scaling."""
    _, _, z_mix = jax_stft(
        jnp.asarray(mix_wave[None, :], dtype=jnp.float32),
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        nfft=n_fft,
    )
    mix_stft = np.asarray(z_mix[0])  # (F, T)
    mix_mag = np.abs(mix_stft)
    est_mag_T = est_mag.T[:, :mix_mag.shape[1]]

    if temporal_smooth > 1 and temporal_smooth % 2 == 1:
        from scipy.signal import medfilt
        mask = np.clip(est_mag_T / (mix_mag + 1e-8), 0.0, 1.0)
        mask = np.stack([medfilt(mask[f], temporal_smooth) for f in range(mask.shape[0])])
        est_mag_T = mask * mix_mag

    if mask_power != 1.0:
        mask = np.clip(est_mag_T / (mix_mag + 1e-8), 0.0, 1.0)
        est_mag_T = np.power(mask, mask_power) * mix_mag

    if use_griffinlim:
        import librosa
        rec_wave = librosa.griffinlim(
            est_mag_T * (n_fft / 2.0), n_iter=32, hop_length=hop_length, win_length=n_fft
        )
    else:
        phase = np.angle(mix_stft)
        est_complex = est_mag_T * np.exp(1j * phase)
        _, rec_jnp = jax_istft(
            jnp.asarray(est_complex[None, :, :]),
            nperseg=n_fft,
            noverlap=n_fft - hop_length,
            nfft=n_fft,
        )
        rec_wave = np.asarray(rec_jnp[0])[:len(mix_wave)]

    return rec_wave.astype(np.float32)


def compute_si_sdr_np(target: np.ndarray, estimate: np.ndarray, eps: float = 1e-8) -> float:
    """Numpy SI-SDR in dB for evaluation probes and test suites."""
    n = min(len(target), len(estimate))
    t = target[:n].astype(np.float64)
    e = estimate[:n].astype(np.float64)
    t = t - np.mean(t)
    e = e - np.mean(e)
    t_pow = float(np.sum(t * t))
    if t_pow < 1e-8:
        return float("nan")
    alpha = float(np.sum(t * e)) / (t_pow + eps)
    proj = alpha * t
    noise = e - proj
    return float(10.0 * np.log10((np.sum(proj * proj) + eps) / (np.sum(noise * noise) + eps)))


# ====================================================================
# 3. SELF-CONTAINED RF TELEMETRY DATA PIPELINE
# ====================================================================

def synthesize_rf_telemetry_clip(
    rng: np.random.Generator,
    sample_rate: int = 16000,
    duration: float = 4.0,
    text: str = None,
    augment: bool = True,
) -> Tuple[np.ndarray, np.ndarray, str, np.ndarray, float]:
    """
    Generate one 4-channel RF telemetry superposition clip:
        [0] signal : Coherent Dual-Tone FSK (8-char / 40-bit Baudot, f0=750+df, f1=1250+df + 2nd harmonics)
        [1] pulses : Impulsive radar / spark-gap bursts + chirps (500–3000 Hz) hitting 45–60% of slots
        [2] hum    : Power-line harmonic hum (100–300 Hz) + continuous drifting heterodyne (700–1350 Hz)
        [3] noise  : Pink + Gaussian atmospheric static (0–8000 Hz)

    Synchronized gain and optional Butterworth EQ augmentation are applied identically
    to ALL 4 channels prior to summation so exact waveform additivity holds strictly.
    """
    n_samples = int(round(sample_rate * duration))
    samples_per_bit = n_samples // 40  # 1600 samples = 0.10 s/bit

    if text is None:
        if rng.random() < 0.25:
            text = CANONICAL_INTERCEPTS[int(rng.integers(len(CANONICAL_INTERCEPTS)))]
        else:
            text = "".join(ALPHABET[int(rng.integers(len(ALPHABET)))] for _ in range(8))
    bits = encode_text_to_bits(text)

    delta_f = float(rng.uniform(-62.5, 62.5))
    f0 = 750.0 + delta_f
    f1 = 1250.0 + delta_f

    # 1. SIGNAL: Coherent Dual-Tone FSK (fundamental + coherent 2nd harmonic)
    inst_freq = np.repeat(np.where(bits == 1, f1, f0), samples_per_bit).astype(np.float64)
    phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
    phase2 = float(rng.uniform(0.0, 2.0 * np.pi))
    phi = 2.0 * np.pi * np.cumsum(inst_freq) / sample_rate + phase0
    h2_ratio = float(rng.uniform(0.50, 0.70))
    sig_raw = np.sin(phi) + h2_ratio * np.sin(2.0 * phi + phase2)
    sig_raw = (sig_raw / (np.std(sig_raw) + 1e-8)).astype(np.float32)
    sig_amp = float(rng.uniform(0.52, 0.65))
    sig_wave = (sig_raw * sig_amp).astype(np.float32)

    # 2. PULSES: Broadband impulsive radar/spark-gap jamming bursts + sweeps (500–3000 Hz)
    # Corrupts ~45–60% of the 40 symbol slots
    pulses_wave = np.zeros(n_samples, dtype=np.float32)
    n_corrupt = int(rng.integers(18, 25))
    corrupt_slots = rng.choice(40, size=n_corrupt, replace=False)
    for sl in corrupt_slots:
        s0 = sl * samples_per_bit
        burst_len = int(samples_per_bit * rng.uniform(0.05, 0.08))
        off = int(rng.integers(128, samples_per_bit - burst_len - 128))
        bp = _bandpass_fft(rng.standard_normal(burst_len).astype(np.float32), 500.0, 3000.0, sample_rate)
        f_start = float(rng.uniform(500.0, 1200.0))
        f_end = float(rng.uniform(1500.0, 3000.0))
        if rng.random() < 0.5:
            f_start, f_end = f_end, f_start
        ph = 2.0 * np.pi * np.cumsum(np.linspace(f_start, f_end, burst_len)) / sample_rate + float(rng.uniform(0.0, 2.0 * np.pi))
        slot_p = (0.75 * bp + 0.65 * np.sin(ph).astype(np.float32)) * np.hanning(burst_len).astype(np.float32)
        slot_p /= (np.std(slot_p) + 1e-8)
        pulses_wave[s0 + off : s0 + off + burst_len] += float(rng.uniform(1.5, 2.2)) * slot_p

    # 3. HUM: Power-line harmonic hum (100–300 Hz) + continuous drifting heterodyne (700–1350 Hz)
    t_full = np.arange(n_samples, dtype=np.float64) / sample_rate
    hum_power = np.zeros(n_samples, dtype=np.float64)
    f_line = 50.0 if rng.random() < 0.5 else 60.0
    for h in range(2, 7):
        fh = f_line * h
        if 100.0 <= fh <= 300.0:
            hum_power += float(rng.uniform(0.3, 0.7)) * np.sin(
                2.0 * np.pi * fh * t_full + float(rng.uniform(0.0, 2.0 * np.pi))
            )
    hum_power /= (np.std(hum_power) + 1e-8)

    if rng.random() < 0.5:
        hc = 750.0 + (62.0 if delta_f <= 0 else -52.0) + float(rng.uniform(-6.0, 6.0))
        hc = float(np.clip(hc, 700.0, 822.0))
    else:
        hc = 1250.0 + (62.5 if delta_f <= 0 else -62.5) + float(rng.uniform(-6.0, 6.0))
        hc = float(np.clip(hc, 1185.0, 1345.0))
    het_freq = np.clip(
        hc + 8.0 * np.sin(2.0 * np.pi * float(rng.uniform(0.2, 0.6)) * t_full + float(rng.uniform(0.0, 2.0 * np.pi))),
        700.0,
        1350.0,
    )
    het_phi = 2.0 * np.pi * np.cumsum(het_freq) / sample_rate + float(rng.uniform(0.0, 2.0 * np.pi))
    het_tone = np.sin(het_phi)
    het_tone /= (np.std(het_tone) + 1e-8)
    hum_wave = (float(rng.uniform(0.35, 0.50)) * hum_power + float(rng.uniform(0.65, 0.85)) * het_tone).astype(np.float32)

    # 4. NOISE: Pink + Gaussian broadband atmospheric static (0–8000 Hz)
    pink = _make_pink_noise(n_samples, rng)
    gauss = rng.standard_normal(n_samples).astype(np.float32)
    noise_wave = (float(rng.uniform(0.08, 0.13)) * pink + float(rng.uniform(0.08, 0.13)) * gauss).astype(np.float32)

    stems = [sig_wave, pulses_wave, hum_wave, noise_wave]

    # Synchronized gain & spectral EQ augmentation applied identically to all 4 stems before summing
    if augment:
        gain = float(rng.uniform(0.6, 1.4)) * (1.0 if rng.random() < 0.5 else -1.0)
        stems = [(s * gain).astype(np.float32) for s in stems]
        if rng.random() < 0.30:
            from scipy.signal import butter, sosfilt
            if rng.random() < 0.5:
                sos = butter(2, float(rng.uniform(3200.0, 7000.0)), "low", fs=sample_rate, output="sos")
            else:
                sos = butter(2, float(rng.uniform(60.0, 130.0)), "high", fs=sample_rate, output="sos")
            stems = [sosfilt(sos, s).astype(np.float32) for s in stems]

    mix_wave = np.sum(stems, axis=0).astype(np.float32)
    mp = float(np.abs(mix_wave).max())
    if mp > 0:
        scale = 0.9 / mp
        stems = [(s * scale).astype(np.float32) for s in stems]
        mix_wave = (mix_wave * scale).astype(np.float32)

    return mix_wave, np.stack(stems, axis=0), text, bits, delta_f


def rf_multistem_generator(
    acc_steps: int = 4,
    batch_size: int = 2,
    sample_rate: int = 16000,
    duration: float = 4.0,
    seed: int = 0,
    augment: bool = True,
):
    """Infinite deterministic 4-channel RF telemetry waveform generator."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(sample_rate * duration))
    acc_mix_w = np.zeros((acc_steps, batch_size, n_samples), dtype=np.float32)
    acc_tgt_w = np.zeros((acc_steps, batch_size, N_STEMS, n_samples), dtype=np.float32)

    while True:
        for step in range(acc_steps):
            for b in range(batch_size):
                mix_w, stems_w, _, _, _ = synthesize_rf_telemetry_clip(
                    rng, sample_rate=sample_rate, duration=duration, augment=augment
                )
                acc_mix_w[step, b] = mix_w
                acc_tgt_w[step, b] = stems_w
        yield acc_mix_w.copy(), acc_tgt_w.copy()


def build_data_generator_adv(mode: str, config: AudioAdvConfig, musdb_path: str,
                             split: str = "train", is_wav: bool = False,
                             augment: bool = True, seed: int = None, **kwargs):
    """Build infinite 4-channel RF generator with disjoint train/val/test seeds."""
    if seed is None:
        seed_map = {"train": 0, "valid": 10000, "test": 20000}
        seed = seed_map.get(split, 0)
    if mode == "musdb":
        print(f"  [rf-musdb] Self-contained 4-channel RF telemetry generator (split={split}, is_wav={is_wav}, seed={seed})")
    return rf_multistem_generator(
        acc_steps=config.acc_steps,
        batch_size=config.batch_size,
        sample_rate=config.sample_rate,
        duration=config.duration,
        seed=seed,
        augment=augment,
    )


def build_static_val_pool(mode: str, config: AudioAdvConfig, musdb_path: str = "./musdb18",
                          is_wav: bool = False, n_batches: int = 6,
                          seed: int = 10000) -> List[Dict[str, object]]:
    """Create a deterministic, unaugmented RF validation/test pool with ground-truth intercepts."""
    rng = np.random.default_rng(seed)
    pool = []
    for batch_idx in range(n_batches):
        mix_list, tgt_list, texts, bits_list = [], [], [], []
        for b in range(config.batch_size):
            idx = batch_idx * config.batch_size + b
            preset_text = CANONICAL_INTERCEPTS[idx] if idx < len(CANONICAL_INTERCEPTS) else None
            mix_w, stems_w, txt, bits, _ = synthesize_rf_telemetry_clip(
                rng,
                sample_rate=config.sample_rate,
                duration=config.duration,
                text=preset_text,
                augment=False,
            )
            mix_list.append(mix_w)
            tgt_list.append(stems_w)
            texts.append(txt)
            bits_list.append(bits)
        pool.append({
            "mix_w": jnp.asarray(np.stack(mix_list, axis=0)),
            "tgt_w": jnp.asarray(np.stack(tgt_list, axis=0)),
            "texts": texts,
            "bits": bits_list,
        })
    return pool


# ====================================================================
# 4. EVALUATION PROBE (Static Pool + Spectral Acc + SI-SDR + FSK Decode)
# ====================================================================

def probe_separation_adv(params, val_pool: list, config: AudioAdvConfig, auditor) -> dict:
    """Evaluate 4-channel RF model on deterministic pool with SI-SDR & FSK Bit/Char accuracy."""
    per_stem_l1 = {s: 0.0 for s in STEMS}
    per_stem_sdr = {s: [] for s in STEMS}
    per_stem_mix_sdr = {s: [] for s in STEMS}
    est_bit_accs, est_char_accs = [], []
    raw_bit_accs, raw_char_accs = [], []
    total_loss = 0.0
    total_est_err = 0.0
    total_tgt_norm = 0.0
    mask_ranges = []
    # Keep validation reconstruction loss on one continuous Phase-1 spectral+waveform scale
    # across Phase 1 and Phase 2 so training curves show no artificial metric-offset jump.
    val_loss_cfg = replace(config, enable_phase2=False) if config.enable_phase2 else config

    for item in val_pool:
        mix_w = item["mix_w"]
        tgt_w = item["tgt_w"]
        texts = item["texts"]
        bits_list = item["bits"]

        loss_val = float(compute_multistem_hybrid_loss(params, mix_w, tgt_w, val_loss_cfg))
        total_loss += loss_val

        mix_mag, mix_phase = _wave_to_stft_mag_phase(mix_w, config.n_fft, config.hop_length)
        B, n_stems, L = tgt_w.shape
        tgt_mag_flat, _ = _wave_to_stft_mag_phase(tgt_w.reshape(B * n_stems, L), config.n_fft, config.hop_length)
        tgt_mag = tgt_mag_flat.reshape(B, n_stems, -1, config.n_freq_bins).transpose(0, 2, 1, 3)

        est_mag = forward_audio_adv(params, mix_mag, config)
        total_est_err += float(jnp.sum(jnp.abs(est_mag - tgt_mag)))
        total_tgt_norm += float(jnp.sum(jnp.abs(tgt_mag)))

        est_complex = est_mag.transpose(0, 2, 3, 1) * jnp.exp(1j * mix_phase[:, None, :, :])
        _, est_wave = jax_istft(
            est_complex, nperseg=config.n_fft, noverlap=config.n_fft - config.hop_length, nfft=config.n_fft
        )
        est_wave_np = np.asarray(est_wave[..., :L])
        tgt_wave_np = np.asarray(tgt_w)
        mix_wave_np = np.asarray(mix_w)

        for k, stem_name in enumerate(STEMS):
            per_stem_l1[stem_name] += float(jnp.mean(jnp.abs(est_mag[:, :, k, :] - tgt_mag[:, :, k, :])))
            for b in range(B):
                sdr_val = compute_si_sdr_np(tgt_wave_np[b, k], est_wave_np[b, k])
                mix_sdr = compute_si_sdr_np(tgt_wave_np[b, k], mix_wave_np[b])
                if math.isfinite(sdr_val) and math.isfinite(mix_sdr):
                    per_stem_sdr[stem_name].append(sdr_val)
                    per_stem_mix_sdr[stem_name].append(mix_sdr)

        for b in range(B):
            est_txt, est_bits, _ = demodulate_fsk_wave(
                est_wave_np[b, 0], config.sample_rate, n_bits=40,
                n_fft=config.n_fft, hop_length=config.hop_length
            )
            raw_txt, raw_bits, _ = demodulate_fsk_wave(
                mix_wave_np[b], config.sample_rate, n_bits=40,
                n_fft=config.n_fft, hop_length=config.hop_length
            )
            gt_bits = bits_list[b]
            gt_txt = texts[b]
            est_bit_accs.append(float(np.mean(est_bits == gt_bits) * 100.0))
            est_char_accs.append(float(np.mean([a == c for a, c in zip(est_txt, gt_txt)]) * 100.0))
            raw_bit_accs.append(float(np.mean(raw_bits == gt_bits) * 100.0))
            raw_char_accs.append(float(np.mean([a == c for a, c in zip(raw_txt, gt_txt)]) * 100.0))

        mix_a = np.asarray(mix_mag[0])
        est_0 = np.asarray(est_mag[0, :, 0, :])
        mask_ = est_0 / (mix_a + 1e-8)
        mask_ranges.append(float(mask_.max() - mask_.min()))

    n_b = max(1, len(val_pool))
    mean_val_loss = total_loss / n_b
    per_stem_loss = {s: per_stem_l1[s] / n_b for s in STEMS}
    mean_stem_sdr = {
        s: (float(np.mean(per_stem_sdr[s])) if per_stem_sdr[s] else 0.0) for s in STEMS
    }
    mean_mix_sdr = {
        s: (float(np.mean(per_stem_mix_sdr[s])) if per_stem_mix_sdr[s] else 0.0) for s in STEMS
    }
    mean_sdr = float(np.mean(list(mean_stem_sdr.values())))
    mean_gain = mean_sdr - float(np.mean(list(mean_mix_sdr.values())))
    spec_acc = max(0.0, min(100.0, (1.0 - total_est_err / max(total_tgt_norm, 1e-8)) * 100.0))
    sdr_score = max(0.0, min(100.0, (mean_sdr + 10.0) * 3.5))
    composite_acc = 0.50 * spec_acc + 0.50 * sdr_score

    auditor.update_val_loss(mean_val_loss)
    return {
        "val_loss": mean_val_loss,
        "per_stem_loss": per_stem_loss,
        "per_stem_sdr": mean_stem_sdr,
        "per_stem_mix_sdr": mean_mix_sdr,
        "mean_sdr": mean_sdr,
        "mean_gain": mean_gain,
        "bit_acc": float(np.mean(est_bit_accs)) if est_bit_accs else 0.0,
        "char_acc": float(np.mean(est_char_accs)) if est_char_accs else 0.0,
        "raw_bit_acc": float(np.mean(raw_bit_accs)) if raw_bit_accs else 0.0,
        "raw_char_acc": float(np.mean(raw_char_accs)) if raw_char_accs else 0.0,
        "mask_range": float(np.mean(mask_ranges)),
        "spec_acc": spec_acc,
        "full_result_acc": composite_acc,
    }


# ====================================================================
# 5. LEARNING RATE SCHEDULE (PURE PYTHON, EXPLICIT TO TRAIN STEP)
# ====================================================================

def get_lr(step: int, warmup_steps: int, base_lr: float, total_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return max(1e-6, base_lr * 0.5 * (1.0 + math.cos(math.pi * progress)))


# ====================================================================
# 6. TRAINING LOOP & PREFETCHER
# ====================================================================

class PrefetchQueue:
    def __init__(self, generator, maxsize: int = 4):
        self.generator = generator
        self.queue = queue.Queue(maxsize=maxsize)
        self.stopped = False
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        for mix_w, tgt_w in self.generator:
            if self.stopped:
                break
            self.queue.put((jnp.asarray(mix_w), jnp.asarray(tgt_w)))

    def next(self):
        return self.queue.get()

    def stop(self):
        self.stopped = True


def train_audio_adv(start_step: int, params: dict, opt_state: dict,
                    train_gen, val_pool: list,
                    config: AudioAdvConfig, t_config: TrainingConfig,
                    detector_state=None):
    """Training loop with SparkAuditor, OverfittingDetector, and max_checkpoints=3."""
    if start_step == 0:
        for stale in glob.glob(os.path.join(t_config.save_directory, "*.pkl")):
            os.remove(stale)
    ckpt_mgr = CheckpointManager(t_config.save_directory, max_checkpoints=t_config.max_checkpoints)
    if start_step == 0:
        ckpt_mgr.best_metric = float("-inf")
    auditor = SparkAuditor(tokenizer=None, max_grad_norm=config.max_grad_norm)
    auditor.overfit_patience = t_config.overfit_patience
    auditor.start_file_log(args.log_file, flush_every=1, resume_step=start_step)
    detector = OverfittingDetector(patience=t_config.overfit_patience, max_degradation=t_config.overfit_max_deg)
    if detector_state is not None:
        detector.set_state(detector_state)
        detector.stopped = False
        detector.wait_count = 0
        print(f"  [ckpt] Restored OverfittingDetector: best={detector.best_val_acc:.1f}%")

    total_steps = t_config.total_steps
    if start_step >= total_steps:
        total_steps = start_step + t_config.additional_steps
        print(f"  Horizon extended! Training from {start_step} to {total_steps}")
    else:
        print(f"  Training from step {start_step} to {total_steps}")

    if start_step >= config.phase2_start_step and not config.enable_phase2:
        config = replace(config, enable_phase2=True)

    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"\n{'=' * 74}")
    print("  Spark BERT — Band-Split Dual-Path 4-Channel RF Telemetry Demultiplexer")
    print(f"  Data mode     : {args.mode} (is_wav={args.is_wav})")
    print(f"  d_model/bands : {config.d_model} / {config.num_bands} RF bands | layers: {config.num_layers} (Time+Freq)")
    print(f"  Batch         : {config.batch_size} x acc {config.acc_steps} = {config.batch_size * config.acc_steps}")
    print(f"  n_fft / hop   : {config.n_fft} / {config.hop_length} ({config.sample_rate / config.n_fft:.2f} Hz/bin @ {config.sample_rate} Hz)")
    print(f"  seq_len       : {config.seq_len} frames ({config.n_freq_bins} freq bins, {config.duration:.1f}s = {config.chunk_samples} samples)")
    print(f"  Memory Bank   : {config.use_memory} ({config.memory_slots} slots x {config.memory_dim}d, W={config.memory_write_layer}, R={config.memory_read_layer})")
    print(f"  Parameters    : {n_params:,}")
    print(f"  Total steps   : {total_steps} | Phase-2 SI-SDR @ step {config.phase2_start_step} | Log -> {args.log_file}")
    print(f"{'=' * 74}\n")

    print("  Compiling XLA Band-Split Dual-Path graph...")
    _dmix, _dtgt = next(train_gen)
    _p, _o = params, opt_state
    _p, _o, _, _, _ = accumulated_audio_adv_train_step(
        _p, _o, jnp.asarray(_dmix), jnp.asarray(_dtgt), config, lr=config.lr
    )
    del _p, _o, _dmix, _dtgt
    try:
        mstats = jax.devices()[0].memory_stats()
        peak_gb = mstats.get("peak_bytes_in_use", 0) / (1024 ** 3)
        print(f"  XLA compiled OK. Peak GPU VRAM in use: {peak_gb:.2f} GiB\n")
    except Exception:
        print("  XLA compiled OK.\n")

    train_prefetcher = PrefetchQueue(train_gen, maxsize=4)
    loss_history = []
    initial_acc = None
    final_acc = None

    try:
        for step in range(start_step + 1, total_steps + 1):
            if detector.stopped:
                break

            mix_jnp, targets_jnp = train_prefetcher.next()
            lr = get_lr(step, warmup_steps=min(500, max(10, total_steps // 10)),
                        base_lr=config.lr, total_steps=total_steps)

            params, opt_state, loss, g_norm, grads = accumulated_audio_adv_train_step(
                params, opt_state, mix_jnp, targets_jnp, config, lr=lr
            )

            loss_val = float(loss)
            gnorm_val = float(g_norm)
            loss_history.append(loss_val)

            auditor.check_gradient_anomaly(gnorm_val, step)
            if auditor.monitor_loss_anomaly(loss_val):
                print(f"  ⚠️ [AUDITOR] Loss anomaly at step {step}: {loss_val:.5f}")
            if step % 10 == 0 and step % t_config.log_freq != 0:
                print(
                    f"  Step {step:>5}/{total_steps} | Loss: {loss_val:.4f} | GNorm: {gnorm_val:.3f} | lr: {lr:.2e}\r",
                    end="", flush=True,
                )

            if step % t_config.log_freq == 0 or step == total_steps:
                probe = probe_separation_adv(params, val_pool, config, auditor)
                should_stop, status = detector(probe["full_result_acc"])
                cur_acc = probe["full_result_acc"]
                is_best = cur_acc > ckpt_mgr.best_metric

                if initial_acc is None:
                    initial_acc = cur_acc
                final_acc = cur_acc

                sdr_str = " | ".join(f"{s}:{probe['per_stem_sdr'][s]:+.2f}dB" for s in STEMS)
                print(
                    f"Step {step:>5}/{total_steps} | Loss: {loss_val:.4f} | Val Loss: {probe['val_loss']:.4f} | "
                    f"Val Acc: {cur_acc:.1f}% | Bit/Char: {probe['bit_acc']:.1f}%/{probe['char_acc']:.1f}% | "
                    f"Mean SDR: {probe['mean_sdr']:+.2f}dB (Δ{probe['mean_gain']:+.2f}dB) | {sdr_str} | lr: {lr:.2e}"
                    + (" 🌟 best" if is_best else "")
                )

                auditor.log_event(
                    step=step,
                    loss=float(loss_val),
                    val=float(probe["val_loss"]),
                    em=float(cur_acc),
                    sdr=float(probe["mean_sdr"]),
                    sig_sdr=float(probe["per_stem_sdr"]["signal"]),
                    bit=float(probe["bit_acc"]),
                    char=float(probe["char_acc"]),
                    gn=float(gnorm_val),
                    lr=float(lr),
                )

                # Phase 2 SI-SDR fine-tuning engages at step 300
                if (not config.enable_phase2) and (step >= config.phase2_start_step):
                    print(f"\n{'*' * 74}")
                    print(f"  🔥 ENGAGING PHASE 2 SI-SDR FINE-TUNING (step={step}, val_acc={cur_acc:.1f}%) 🔥")
                    print(f"{'*' * 74}")
                    config = replace(config, enable_phase2=True)
                    _p, _o, _, _, _ = accumulated_audio_adv_train_step(
                        params, opt_state, mix_jnp, targets_jnp, config, lr=lr
                    )
                    print("  [XLA] Phase 2 graph compiled OK.\n")

                diag = auditor.diagnose_bottleneck()
                print(f"    └─ {diag}")
                grad_stats = compute_grad_telemetry(grads)
                print_stem_vital_layer_norms(grad_stats["layer_norms"], step)

                is_overfitting, of_msg = auditor.check_overfitting()
                if is_overfitting:
                    print(f"  ⚠️ [AUDITOR] {of_msg}")

                if is_best or step % t_config.save_freq == 0 or step == total_steps:
                    ckpt_mgr.save(params, opt_state, step, probe, is_best=is_best, detector_ref=detector)

                if should_stop:
                    print(f"\n{'!' * 70}\n  STOPPED BY OVERFITTING DETECTOR: {status}\n{'!' * 70}")
                    break
    finally:
        train_prefetcher.stop()
        auditor.flush_log()

    best_ckpt = ckpt_mgr.load_best()
    best_acc = ckpt_mgr.best_metric if ckpt_mgr.best_metric != float("-inf") else None
    print(f"\n{'=' * 74}")
    print(f"  Training complete. Mode: {args.mode} | Band-Split Dual-Path 4-Channel RF")
    if loss_history:
        init_l, final_l = loss_history[0], loss_history[-1]
        print(f"  Initial loss     : {init_l:.5f}")
        print(f"  Final   loss     : {final_l:.5f}")
    if best_acc is not None and best_ckpt is not None:
        best_m = best_ckpt.get("metrics", {})
        print(f"  Best Val Acc     : {best_acc:.2f}% (step {best_ckpt.get('step', 'N/A')}) | "
              f"Mean SI-SDR: {best_m.get('mean_sdr', 0.0):+.2f} dB | "
              f"Bit/Char: {best_m.get('bit_acc', 0.0):.1f}% / {best_m.get('char_acc', 0.0):.1f}%")
    print(f"{'=' * 74}")
    return best_ckpt["params"] if best_ckpt else params


# ====================================================================
# 7. SLIDING-WINDOW INFERENCE (Exact Energy-Conserving OLA)
# ====================================================================

def predict_full_spectrogram_adv(params: dict, mix_mag: np.ndarray,
                                 config: AudioAdvConfig) -> np.ndarray:
    """50%-overlap Hann-windowed sliding inference preserving exact sum == mix_mag."""
    T_total, F = mix_mag.shape
    win = config.seq_len
    hop = max(1, win // 2)

    output_sum = np.zeros((T_total, N_STEMS, F), dtype=np.float32)
    weight_sum = np.zeros((T_total, 1, 1), dtype=np.float32)
    hann_win = np.hanning(win + 2)[1:-1].astype(np.float32)

    starts = list(range(0, max(1, T_total - win + 1), hop))
    if not starts or starts[-1] + win < T_total:
        starts.append(max(0, T_total - win))

    for start in starts:
        end = min(start + win, T_total)
        chunk = mix_mag[start:end, :]
        if chunk.shape[0] < win:
            chunk = np.concatenate(
                [chunk, np.zeros((win - chunk.shape[0], F), dtype=np.float32)], axis=0
            )
        est = forward_audio_adv(params, jnp.asarray(chunk[np.newaxis]), config)
        est_np = np.asarray(est[0])
        actual_len = end - start
        w = hann_win[:actual_len][:, np.newaxis, np.newaxis]
        output_sum[start:end] += est_np[:actual_len] * w
        weight_sum[start:end] += w

    return output_sum / np.maximum(weight_sum, 1e-8)


def run_inference_adv(params: dict, config: AudioAdvConfig, out_dir: str,
                      musdb_path: str = "./musdb18", is_wav: bool = False,
                      mask_power: float = 1.0, temporal_smooth: int = 1):
    """Run RF demultiplexing inference, export WAVs, print SI-SDR, DAW sum & FSK decode comparison."""
    os.makedirs(out_dir, exist_ok=True)
    # Remove any legacy music stem files in out_dir so only RF channels remain
    for old_wav in glob.glob(os.path.join(out_dir, "*.wav")):
        os.remove(old_wav)

    gt_waves = None
    gt_text = None
    gt_bits = None

    if args.input_wav:
        print(f"  Input : external RF wav file -> {args.input_wav}")
        mix_wave, file_sr = sf.read(args.input_wav, dtype="float32", always_2d=True)
        mix_wave = mix_wave.mean(axis=1).astype(np.float32)
        if file_sr != config.sample_rate:
            import librosa
            mix_wave = librosa.resample(mix_wave, orig_sr=file_sr, target_sr=config.sample_rate).astype(np.float32)
    else:
        print("  Input : unseen 4-channel RF telemetry test intercept ('BLETCHLY')")
        rng = np.random.default_rng(30000)
        mix_wave, stems_arr, gt_text, gt_bits, true_df = synthesize_rf_telemetry_clip(
            rng, sample_rate=config.sample_rate, duration=config.duration, text="BLETCHLY", augment=False
        )
        gt_waves = {s: stems_arr[k] for k, s in enumerate(STEMS)}
        print(f"  Carrier Offset: Δf = {true_df:+.2f} Hz | Ground Truth Message: '{gt_text}'")

    mix_mag, _ = compute_stft_mag_phase(mix_wave, config.n_fft, config.hop_length)
    all_stems_mag = predict_full_spectrogram_adv(params, mix_mag, config)

    # One shared headroom scale across mixture and all 4 channels preserves exact DAW sum
    peak = float(np.max(np.abs(mix_wave)))
    shared_scale = (0.95 / peak) if peak > 0.95 else 1.0

    mix_path = os.path.join(out_dir, "mixture.wav")
    sf.write(mix_path, mix_wave * shared_scale, config.sample_rate, subtype="PCM_16")
    print(f"\n  Output files exported to '{out_dir}':")
    print(f"    1. Mixture            : {mix_path}")

    est_waves = {}
    for k, stem_name in enumerate(STEMS):
        stem_wav = istft_with_mixture_phase(
            all_stems_mag[:, k, :],
            mix_wave,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            mask_power=mask_power,
            temporal_smooth=temporal_smooth,
            use_griffinlim=args.use_griffinlim,
        )
        est_waves[stem_name] = stem_wav
        stem_path = os.path.join(out_dir, f"{stem_name}_estimate.wav")
        sf.write(stem_path, stem_wav * shared_scale, config.sample_rate, subtype="PCM_16")
        print(f"    {k + 2}. {stem_name.capitalize():<10} Estimate : {stem_path}")

    if gt_waves is not None:
        print("\n  Separation Quality vs. Ground Truth:")
        sdrs = []
        gains = []
        for s in STEMS:
            gt_s = gt_waves[s]
            est_s = est_waves[s]
            sdr = compute_si_sdr_np(gt_s, est_s)
            mix_sdr = compute_si_sdr_np(gt_s, mix_wave)
            gt_path = os.path.join(out_dir, f"ground_truth_{s}.wav")
            sf.write(gt_path, gt_s * shared_scale, config.sample_rate, subtype="PCM_16")
            if math.isfinite(sdr):
                sdrs.append(sdr)
                gains.append(sdr - mix_sdr)
                print(f"    • {s:<7}: SI-SDR = {sdr:+6.2f} dB (mixture baseline = {mix_sdr:+6.2f} dB, gain = {sdr - mix_sdr:+.2f} dB)")
        if sdrs:
            print(f"    • Mean SI-SDR across 4 channels: {np.mean(sdrs):+.2f} dB (mean Δ = {np.mean(gains):+.2f} dB)")

        summed = sum(est_waves.values())
        recon_err = float(np.max(np.abs(summed[:len(mix_wave)] - mix_wave[:len(summed)])))
        print(f"    • DAW Re-Sum Max Error |Σ stems - mixture|: {recon_err:.6e}")

    # Side-by-side FSK Telemetry Decode Comparison
    raw_txt, raw_bits, raw_df = demodulate_fsk_wave(
        mix_wave, config.sample_rate, n_bits=40, n_fft=config.n_fft, hop_length=config.hop_length
    )
    est_txt, est_bits, est_df = demodulate_fsk_wave(
        est_waves["signal"], config.sample_rate, n_bits=40, n_fft=config.n_fft, hop_length=config.hop_length
    )
    print("\n  Side-by-Side FSK Intercept Demodulation:")
    if gt_text is not None:
        raw_bit_acc = float(np.mean(raw_bits == gt_bits) * 100.0)
        raw_char_acc = float(np.mean([a == b for a, b in zip(raw_txt, gt_text)]) * 100.0)
        est_bit_acc = float(np.mean(est_bits == gt_bits) * 100.0)
        est_char_acc = float(np.mean([a == b for a, b in zip(est_txt, gt_text)]) * 100.0)
        print(f"    • Ground Truth Intercept : '{gt_text}'")
        print(f"    • Jammed Mixture Decode  : '{raw_txt}' (df={raw_df:+.1f} Hz | Bit Acc={raw_bit_acc:5.1f}%, Char Acc={raw_char_acc:5.1f}%)")
        print(f"    • Isolated Signal Decode : '{est_txt}' (df={est_df:+.1f} Hz | Bit Acc={est_bit_acc:5.1f}%, Char Acc={est_char_acc:5.1f}%)")
    else:
        print(f"    • Raw Mixture Decode     : '{raw_txt}' (df={raw_df:+.1f} Hz)")
        print(f"    • Isolated Signal Decode : '{est_txt}' (df={est_df:+.1f} Hz)")


# ====================================================================
# 8. AUTOMATED EXERCISE TEST SUITE (OPTION [f])
# ====================================================================

def run_automated_test_suite(params: dict, config: AudioAdvConfig) -> None:
    print("\n" + "=" * 74)
    print("   AUTOMATED EXERCISE TEST SUITE (CHAPTER 10 BAND-SPLIT 4-CHANNEL RF)")
    print("=" * 74)

    failures = []

    # Battery 1: 4-Channel Separation & Unseen Test Intercept Decoding
    print("\n--- TEST BATTERY 1: 4-Channel RF Separation & Unseen Intercept Decoding ---")
    auditor = SparkAuditor(tokenizer=None, max_grad_norm=config.max_grad_norm)
    test_pool = build_static_val_pool(
        args.mode, config, args.musdb_path, is_wav=args.is_wav, n_batches=8, seed=20000
    )
    probe = probe_separation_adv(params, test_pool, config, auditor)
    sig_sdr = probe["per_stem_sdr"]["signal"]
    mean_gain = probe["mean_gain"]
    bit_acc = probe["bit_acc"]
    char_acc = probe["char_acc"]
    raw_bit = probe["raw_bit_acc"]
    raw_char = probe["raw_char_acc"]

    sdr_str = " | ".join(f"{s}: {probe['per_stem_sdr'][s]:+.2f}dB" for s in STEMS)
    b1_sep_ok = (sig_sdr >= 14.0) and (mean_gain >= 12.0)
    b1_dec_ok = (bit_acc >= 98.0) and (char_acc >= 95.0) and (raw_bit < 65.0) and (raw_char < 30.0)

    print(f"  {'✅ PASS' if b1_sep_ok else '❌ FAIL'} 4-Channel Separation: Val Loss={probe['val_loss']:.4f} | SpecAcc={probe['full_result_acc']:.1f}%")
    print(f"          Per-Channel SI-SDR: {sdr_str} | Mean={probe['mean_sdr']:+.2f}dB (Δ={mean_gain:+.2f}dB)")
    print(f"          Thresholds: signal SI-SDR >= +14.0 dB ({sig_sdr:+.2f}), Mean ΔSI-SDR >= +12.0 dB ({mean_gain:+.2f})")
    print(f"  {'✅ PASS' if b1_dec_ok else '❌ FAIL'} Unseen Intercept FSK Decode (16 unseen clips):")
    print(f"          Raw Jammed Mix  -> Bit Acc: {raw_bit:5.1f}% (<65%) | Char Acc: {raw_char:5.1f}% (<30%)")
    print(f"          Isolated Signal -> Bit Acc: {bit_acc:5.1f}% (>=98%) | Char Acc: {char_acc:5.1f}% (>=95%)")

    # Show 4 canonical test intercepts side-by-side
    rng_canon = np.random.default_rng(25001)
    print("          Canonical Intercepts:")
    for phrase in CANONICAL_INTERCEPTS:
        mw, sw, gt_txt, gt_b, _ = synthesize_rf_telemetry_clip(
            rng_canon, sample_rate=config.sample_rate, duration=config.duration, text=phrase, augment=False
        )
        mm, _ = compute_stft_mag_phase(mw, config.n_fft, config.hop_length)
        est_mags = predict_full_spectrogram_adv(params, mm, config)
        sig_est_w = istft_with_mixture_phase(est_mags[:, 0, :], mw, config.n_fft, config.hop_length)
        raw_t, _, _ = demodulate_fsk_wave(mw, config.sample_rate, n_bits=40, n_fft=config.n_fft, hop_length=config.hop_length)
        est_t, est_b, _ = demodulate_fsk_wave(sig_est_w, config.sample_rate, n_bits=40, n_fft=config.n_fft, hop_length=config.hop_length)
        b_acc = float(np.mean(est_b == gt_b) * 100.0)
        print(f"            GT='{gt_txt}' | RawMix='{raw_t}' -> Isolated='{est_t}' ({b_acc:.1f}% bits)")

    if not b1_sep_ok:
        failures.append(f"Battery 1 separation failed: signal={sig_sdr:+.2f}dB, mean_gain={mean_gain:+.2f}dB")
    if not b1_dec_ok:
        failures.append(f"Battery 1 decode failed: est=({bit_acc:.1f}%,{char_acc:.1f}%), raw=({raw_bit:.1f}%,{raw_char:.1f}%)")

    # Battery 2: Energy Conservation & Silence Boundary
    print("\n--- TEST BATTERY 2: Softmax Energy Conservation & Silence Boundaries ---")
    mix_w = test_pool[0]["mix_w"]
    mix_mag, _ = _wave_to_stft_mag_phase(mix_w[:1], config.n_fft, config.hop_length)
    est = forward_audio_adv(params, mix_mag, config)
    summed = jnp.sum(est, axis=2)
    energy_diff = float(jnp.max(jnp.abs(summed - mix_mag)))
    energy_ok = energy_diff < 1e-6
    print(f"  {'✅ PASS' if energy_ok else '❌ FAIL'} Softmax Energy Conservation (max |Σ_k stem_k - mix| < 1e-6): {energy_diff:.6e}")
    if not energy_ok:
        failures.append(f"Battery 2 conservation failed: {energy_diff:.6e}")

    zero_est = forward_audio_adv(params, jnp.zeros_like(mix_mag), config)
    zero_max = float(jnp.max(jnp.abs(zero_est)))
    zero_ok = zero_max == 0.0
    print(f"  {'✅ PASS' if zero_ok else '❌ FAIL'} Zero-Energy Silence Boundary (max |est| == 0.0): {zero_max:.6e}")
    if not zero_ok:
        failures.append(f"Battery 2 zero boundary failed: {zero_max:.6e}")

    # Battery 3: STFT/iSTFT Roundtrip, DAW Re-Sum, and Memory Bank Active Guard
    print("\n--- TEST BATTERY 3: STFT/iSTFT Roundtrip, DAW Re-Sum & Memory Bank Guard ---")
    n_s = int(config.sample_rate * 2.0)
    t_vec = np.arange(n_s, dtype=np.float32) / config.sample_rate
    test_wave = 0.5 * np.sin(2.0 * np.pi * 750.0 * t_vec).astype(np.float32)
    mag, _ = compute_stft_mag_phase(test_wave, config.n_fft, config.hop_length)
    rec_wave = istft_with_mixture_phase(mag, test_wave, config.n_fft, config.hop_length)
    rt_err = float(np.max(np.abs(test_wave - rec_wave)))
    rt_ok = bool(np.all(np.isfinite(rec_wave))) and rt_err < 1e-6
    print(f"  {'✅ PASS' if rt_ok else '❌ FAIL'} STFT/iSTFT Roundtrip Max Error (< 1e-6): {rt_err:.6e}")
    if not rt_ok:
        failures.append(f"Battery 3 roundtrip failed: {rt_err:.6e}")

    mix_np = np.asarray(mix_w[0])
    mix_mag_full, _ = compute_stft_mag_phase(mix_np, config.n_fft, config.hop_length)
    full_est = predict_full_spectrogram_adv(params, mix_mag_full, config)
    daw_waves = [
        istft_with_mixture_phase(full_est[:, k, :], mix_np, config.n_fft, config.hop_length)
        for k in range(N_STEMS)
    ]
    daw_sum = sum(daw_waves)
    daw_err = float(np.max(np.abs(daw_sum[:len(mix_np)] - mix_np[:len(daw_sum)])))
    daw_ok = daw_err < 1e-6
    print(f"  {'✅ PASS' if daw_ok else '❌ FAIL'} DAW Waveform Re-Sum Max Error (< 1e-6): {daw_err:.6e}")
    if not daw_ok:
        failures.append(f"Battery 3 DAW re-sum failed: {daw_err:.6e}")

    has_mem = (not config.use_memory) or ("memory_head" in params)
    gate_delta = 0.0
    if config.use_memory and has_mem:
        alt_params = {
            **params,
            "memory_head": {
                **params["memory_head"],
                "log_gate": jnp.array(5.0, dtype=jnp.float32),
            },
        }
        est_alt = forward_audio_adv(alt_params, mix_mag, config)
        gate_delta = float(jnp.max(jnp.abs(est_alt - est)))
    mem_active = has_mem and ((not config.use_memory) or (gate_delta > 1e-4))
    print(f"  {'✅ PASS' if mem_active else '❌ FAIL'} Cross-Attention Memory Bank Active Guard (slots={config.memory_slots}, gate_delta={gate_delta:.4e}): {mem_active}")
    if not mem_active:
        failures.append(f"Battery 3 memory guard failed: has_mem={has_mem}, gate_delta={gate_delta:.4e}")

    print("=" * 74)
    if failures:
        print("❌ TEST SUITE FAILED:")
        for fmsg in failures:
            print(f"   - {fmsg}")
        sys.exit(1)
    print("✅ ALL TEST BATTERIES PASSED SUCCESSFULLY!")


# ====================================================================
# 9. MAIN ENTRY ROUTING (STANDARDIZED 6-OPTION MENU)
# ====================================================================

if __name__ == "__main__":
    ckpt_mgr = CheckpointManager(train_config.save_directory, max_checkpoints=train_config.max_checkpoints)

    print("\n" + "=" * 68)
    print("   SPARK BERT — 4-CHANNEL RF TELEMETRY DEMULTIPLEXER (DUAL-PATH)")
    print("=" * 68)
    print(f"  Data mode     : {args.mode} (is_wav={args.is_wav})")
    print(f"  d_model/bands : {audio_config.d_model} / {audio_config.num_bands} RF bands | n_fft={audio_config.n_fft} ({audio_config.sample_rate} Hz)")
    print(f"  Checkpoints -> {train_config.save_directory}")
    print("-" * 68)
    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    print("=" * 68)

    mode_choice = input("Select an option (a/b/c/d/e/f) [default: b]: ").strip().lower()
    if not mode_choice:
        mode_choice = "b"
    while mode_choice not in ["a", "b", "c", "d", "e", "f"]:
        mode_choice = input("Invalid. Select (a/b/c/d/e/f) [default: b]: ").strip().lower()
        if not mode_choice:
            mode_choice = "b"

    if mode_choice in ["a", "b", "c"]:
        print("\nBuilding 4-channel RF telemetry data pipeline & deterministic validation pool...")
        train_gen = build_data_generator_adv(
            args.mode, audio_config, args.musdb_path, split="train", is_wav=args.is_wav, augment=True, seed=0
        )
        val_pool = build_static_val_pool(
            args.mode, audio_config, args.musdb_path, is_wav=args.is_wav, n_batches=6, seed=10000
        )

    if mode_choice == "a":
        print("\nInitializing fresh weights...")
        ckpt_mgr.best_metric = float("-inf")
        key = jax.random.PRNGKey(42)
        params = init_params_audio_adv(key, audio_config)
        opt_st = init_optimizer_state(params)
        params = train_audio_adv(0, params, opt_st, train_gen, val_pool, audio_config, train_config)

    elif mode_choice == "b":
        print("\nSearching for latest checkpoint...")
        ckpt = ckpt_mgr.load_latest() or ckpt_mgr.load_best()
        if not ckpt or "dp_layers" not in ckpt.get("params", {}) or ckpt["params"]["band_emb"].shape[0] != audio_config.num_bands:
            print("⚠️  No compatible RF Band-Split checkpoint found. Starting fresh.")
            ckpt_mgr.best_metric = float("-inf")
            key = jax.random.PRNGKey(42)
            params = init_params_audio_adv(key, audio_config)
            opt_st = init_optimizer_state(params)
            start = 0
            det_st = None
        else:
            params = ckpt["params"]
            opt_st = ckpt["opt_state"]
            start = int(ckpt["step"])
            det_st = ckpt.get("detector_state", None)
            print(f"🎯 Loaded checkpoint at step {start}")
        params = train_audio_adv(start, params, opt_st, train_gen, val_pool, audio_config, train_config, det_st)

    elif mode_choice == "c":
        print("\nSearching for best checkpoint...")
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if not ckpt or "dp_layers" not in ckpt.get("params", {}) or ckpt["params"]["band_emb"].shape[0] != audio_config.num_bands:
            print("⚠️  No compatible RF Band-Split checkpoint found. Starting fresh.")
            ckpt_mgr.best_metric = float("-inf")
            key = jax.random.PRNGKey(42)
            params = init_params_audio_adv(key, audio_config)
            opt_st = init_optimizer_state(params)
            start = 0
            det_st = None
        else:
            params = ckpt["params"]
            opt_st = ckpt["opt_state"]
            start = int(ckpt["step"])
            det_st = ckpt.get("detector_state", None)
            print(f"🎯 Loaded best checkpoint at step {start}")
        params = train_audio_adv(start, params, opt_st, train_gen, val_pool, audio_config, train_config, det_st)

    elif mode_choice == "d":
        print("\nLoading checkpoint for inference...")
        ckpt_best = ckpt_mgr.load_best()
        ckpt_latest = ckpt_mgr.load_latest()
        ckpt = ckpt_best or ckpt_latest
        if not ckpt or "dp_layers" not in ckpt.get("params", {}) or ckpt["params"]["band_emb"].shape[0] != audio_config.num_bands:
            sys.exit("❌ No compatible RF Band-Split checkpoint found. Train the model first [a].")
        params = ckpt["params"]
        print(f"🎯 Loaded checkpoint at step {ckpt['step']}")
        run_inference_adv(
            params,
            audio_config,
            out_dir=args.out_dir,
            musdb_path=args.musdb_path,
            is_wav=args.is_wav,
            mask_power=args.mask_power,
            temporal_smooth=args.temporal_smooth,
        )

    elif mode_choice == "e":
        print("\nFreezing best checkpoint to .npz...")
        src = os.path.join(train_config.save_directory, "best_checkpoint.pkl")
        tgt = os.path.join(train_config.save_directory, "frozen_4stem_model.npz")
        if not os.path.exists(src):
            sys.exit(f"❌ No best checkpoint at {src}. Train first.")
        auditor = SparkAuditor(tokenizer=None)
        auditor.freeze_to_production_asset(pkl_checkpoint_path=src, out_npz_path=tgt)

    elif mode_choice == "f":
        print("\nLoading checkpoint for automated test suite...")
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if not ckpt or "dp_layers" not in ckpt.get("params", {}) or ckpt["params"]["band_emb"].shape[0] != audio_config.num_bands:
            print("Initializing fresh Band-Split parameters for automated test suite...")
            params = init_params_audio_adv(jax.random.PRNGKey(42), audio_config)
        else:
            params = ckpt["params"]
            print(f"🎯 Loaded checkpoint at step {ckpt['step']} for automated testing.")
        run_automated_test_suite(params, audio_config)

"""
Spark BERT — Single-Stem RF Telemetry Separation & FSK Decoding (Flash + Memory Bank)
======================================================================================
Isolates the target `signal` channel (Coherent Dual-Tone FSK Baudot intercept)
from a 4-channel RF superposition ["signal", "pulses", "hum", "noise"] in a
single bidirectional forward pass across 4.0-second windows (T = 501 STFT frames)
using XLA Flash Attention + @jax.remat + RoPE, augmented with an 8-slot
Cross-Attention Memory Bank (write layer 2, read layer 4) tracking clip-wide
carrier offset Δf and heterodyne interference.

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
import glob
import math
import queue
import inspect
import argparse
import threading
from functools import partial
from dataclasses import dataclass, field
from typing import Tuple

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
)


STEMS = ["signal", "pulses", "hum", "noise"]
N_STEMS = 4

# Fixed-width 32-symbol 5-bit Baudot/cipher codebook (26 uppercase A-Z + {0,1,3,7} + space + hyphen)
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0137 -"
CHAR_TO_IDX = {c: i for i, c in enumerate(ALPHABET)}
CANONICAL_INTERCEPTS = ["BLETCHLY", "ENIGMA03", "WETTER01", "BISKAYA7"]


@dataclass(frozen=True)
class AudioConfig:
    """Single-stem RF FSK separation config with 8-slot Cross-Attention Memory Bank."""
    d_model: int = 256
    num_layers: int = 6
    num_heads: int = 4          # head_dim = 64
    num_kv_heads: int = 4
    ffn_hidden: int = 704
    eps_rms: float = 1e-5
    use_memory: bool = True
    memory_write_layer: int = 2
    memory_read_layer: int = 4
    memory_slots: int = 8
    memory_dim: int = 64
    adam_b1: float = 0.9
    adam_b2: float = 0.999
    adam_eps: float = 1e-8
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    lr: float = 3e-4

    # RF FSK domain (16 kHz, 4.0 s -> L=64000, n_fft=512 -> 31.25 Hz/bin, T=501)
    n_fft: int = 512
    hop_length: int = 128
    sample_rate: int = 16000
    n_freq_bins: int = 257
    duration: float = 4.0
    batch_size: int = 2
    acc_steps: int = 4

    chunk_samples: int = field(init=False)
    seq_len: int = field(init=False)

    def __post_init__(self):
        n_samp = int(round(self.duration * self.sample_rate))
        n_overlap = self.n_fft - self.hop_length
        _, _, z = jax_stft(
            np.zeros((1, n_samp), dtype=np.float32),
            nperseg=self.n_fft,
            noverlap=n_overlap,
            nfft=self.n_fft,
        )
        object.__setattr__(self, "chunk_samples", n_samp)
        object.__setattr__(self, "seq_len", int(z.shape[-1]))


def init_params_audio(key: jax.Array, config: AudioConfig) -> dict:
    """Initialize parameters as pure nested dicts (compatible with .npz freezing)."""
    k_proj, k_head, k_mem, k_layers = jax.random.split(key, 4)
    layer_keys = jax.random.split(k_layers, config.num_layers)
    head_dim = config.d_model // config.num_heads
    scale = 1.0 / math.sqrt(config.d_model)
    ffn_scale = 1.0 / math.sqrt(config.ffn_hidden)

    layers = {}
    for i, lk in enumerate(layer_keys):
        lk_qkv, lk_o, lk_g, lk_u, lk_d = jax.random.split(lk, 5)
        layers[f"layer_{i}"] = {
            "rms_attn": {"scale": jnp.zeros(config.d_model, dtype=jnp.float32)},
            "rms_ffn": {"scale": jnp.zeros(config.d_model, dtype=jnp.float32)},
            "self_attn": {
                "qkv_proj": jax.random.normal(
                    lk_qkv, (config.d_model, (config.num_heads + 2 * config.num_kv_heads) * head_dim)
                ) * scale,
                "o_proj": jax.random.normal(
                    lk_o, (config.num_heads * head_dim, config.d_model)
                ) * scale,
            },
            "mlp": {
                "gate_proj": jax.random.normal(lk_g, (config.d_model, config.ffn_hidden)) * scale,
                "up_proj": jax.random.normal(lk_u, (config.d_model, config.ffn_hidden)) * scale,
                "down_proj": jax.random.normal(lk_d, (config.ffn_hidden, config.d_model)) * ffn_scale,
            },
        }

    bert_dict = {
        "input_rms": {"scale": jnp.zeros(config.d_model, dtype=jnp.float32)},
        "transformer": {
            "layers": layers,
            "rms_final": {"scale": jnp.zeros(config.d_model, dtype=jnp.float32)},
        },
    }
    if config.use_memory:
        bert_dict["memory_head"] = init_memory_params(
            k_mem, d_model=config.d_model, num_slots=config.memory_slots, mem_dim=config.memory_dim
        )

    return {
        "freq_proj": {
            "weight": jax.random.normal(k_proj, (config.n_freq_bins, config.d_model)) / math.sqrt(config.n_freq_bins),
            "bias": jnp.zeros(config.d_model, dtype=jnp.float32),
        },
        "mask_head": {
            "weight": jax.random.normal(k_head, (config.d_model, config.n_freq_bins)) * scale,
            "bias": jnp.zeros(config.n_freq_bins, dtype=jnp.float32),
        },
        "bert": bert_dict,
    }


@partial(jax.remat, static_argnums=(4, 5, 6, 7), policy=jax.checkpoint_policies.nothing_saveable)
def _flash_audio_layer(x: jax.Array, layer: dict, cos: jax.Array, sin: jax.Array,
                       num_heads: int, num_kv_heads: int, head_dim: int,
                       eps_rms: float) -> jax.Array:
    """Single Pre-Norm XLA Flash Attention + RoPE + SwiGLU layer with activation checkpointing."""
    B, T, D = x.shape
    h = rms_norm(x, layer["rms_attn"]["scale"], eps_rms)
    qkv = h @ layer["self_attn"]["qkv_proj"]
    q_end = num_heads * head_dim
    k_end = q_end + num_kv_heads * head_dim

    q = qkv[:, :, :q_end].reshape(B, T, num_heads, head_dim)
    k = qkv[:, :, q_end:k_end].reshape(B, T, num_kv_heads, head_dim)
    v = qkv[:, :, k_end:].reshape(B, T, num_kv_heads, head_dim)

    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    if num_kv_heads != num_heads:
        rep = num_heads // num_kv_heads
        k = jnp.repeat(k, rep, axis=2)
        v = jnp.repeat(v, rep, axis=2)

    attn_out = jax.nn.dot_product_attention(
        query=q, key=k, value=v, is_causal=False, implementation="xla"
    )
    x = x + (attn_out.reshape(B, T, D) @ layer["self_attn"]["o_proj"])
    x = x + mlp(rms_norm(x, layer["rms_ffn"]["scale"], eps_rms), layer, key=None, dropout_rate=0.0)
    return x


def _bert_encode(bert_params: dict, x: jax.Array, config: AudioConfig) -> jax.Array:
    """Run Flash Attention RoPE SparkBERT layers with wired 8-slot Cross-Attention Memory Bank."""
    _B, T, _D = x.shape
    head_dim = config.d_model // config.num_heads
    cos_raw, sin_raw = precompute_rope_freqs(T, head_dim)
    cos = jnp.transpose(cos_raw, (0, 2, 1, 3))
    sin = jnp.transpose(sin_raw, (0, 2, 1, 3))

    x = rms_norm(x, bert_params["input_rms"]["scale"], config.eps_rms)
    memory_bank = None

    for i in range(config.num_layers):
        layer = bert_params["transformer"]["layers"][f"layer_{i}"]
        x = _flash_audio_layer(
            x, layer, cos, sin, config.num_heads, config.num_kv_heads, head_dim, config.eps_rms
        )
        if config.use_memory and i == config.memory_write_layer:
            memory_bank = memory_write_attn(x, bert_params["memory_head"], config.memory_slots)
        elif config.use_memory and i == config.memory_read_layer and memory_bank is not None:
            mem_out = memory_read_attn(x, memory_bank, bert_params["memory_head"])
            x = x + mem_out

    return rms_norm(x, bert_params["transformer"]["rms_final"]["scale"], config.eps_rms)


@partial(jax.jit, static_argnames=("config",))
def forward_audio(params: dict, mix_stft_mag: jax.Array, config: AudioConfig) -> jax.Array:
    """Single-stem forward pass with wired Cross-Attention Memory Bank."""
    clip_rms = jnp.sqrt(jnp.mean(mix_stft_mag ** 2, axis=(1, 2), keepdims=True)) + 1e-6
    x_log = jnp.log1p((mix_stft_mag / clip_rms) * 10.0)
    x = x_log @ params["freq_proj"]["weight"] + params["freq_proj"]["bias"]
    encoded = _bert_encode(params["bert"], x, config)
    mask_logits = encoded @ params["mask_head"]["weight"] + params["mask_head"]["bias"]
    mask = jax.nn.sigmoid(mask_logits)
    return mask * mix_stft_mag


def _wave_to_stft_mag_phase(wave: jax.Array, n_fft: int, hop_length: int) -> Tuple[jax.Array, jax.Array]:
    _, _, z = jax_stft(wave, nperseg=n_fft, noverlap=n_fft - hop_length, nfft=n_fft)
    return jnp.abs(z).transpose(0, 2, 1), jnp.angle(z)


def compute_mask_hybrid_loss(params: dict, mix_wave: jax.Array,
                             signal_wave: jax.Array, config: AudioConfig) -> jax.Array:
    """Scale-invariant Spectral L1 + Log-Spectral L1 + Waveform L1 loss for target signal."""
    _B, L = mix_wave.shape
    wave_rms = jnp.sqrt(jnp.mean(mix_wave ** 2, axis=-1)) + 1e-6

    mix_mag, mix_phase = _wave_to_stft_mag_phase(mix_wave, config.n_fft, config.hop_length)
    tgt_mag, _ = _wave_to_stft_mag_phase(signal_wave, config.n_fft, config.hop_length)
    est_mag = forward_audio(params, mix_mag, config)

    mag_scale = 1.0 / (jnp.mean(mix_mag, axis=(1, 2), keepdims=True) + 1e-6)
    l1_lin = jnp.mean(jnp.abs(est_mag - tgt_mag) * mag_scale)
    l1_log = jnp.mean(jnp.abs(jnp.log1p(est_mag * mag_scale) - jnp.log1p(tgt_mag * mag_scale)))

    est_complex = est_mag.transpose(0, 2, 1) * jnp.exp(1j * mix_phase)
    _, est_wave = jax_istft(
        est_complex, nperseg=config.n_fft, noverlap=config.n_fft - config.hop_length, nfft=config.n_fft
    )
    est_wave = est_wave[..., :L]

    time_l1 = jnp.mean(jnp.abs(est_wave - signal_wave) / wave_rms[:, None])
    return 0.35 * l1_lin + 0.35 * l1_log + 0.5 * time_l1


@partial(jax.jit, static_argnames=("config",))
def accumulated_audio_train_step(
    params: dict,
    opt_state: dict,
    micro_batch_mix_wave: jax.Array,
    micro_batch_signal_wave: jax.Array,
    config: AudioConfig,
    lr: float = 3e-4,
):
    """Gradient-accumulated step using custom spark_llm AdamW optimizer."""
    acc_steps = micro_batch_mix_wave.shape[0]

    def micro_step(accumulated_grads, inputs):
        mix_w, sig_w = inputs
        loss_fn = lambda p: compute_mask_hybrid_loss(p, mix_w, sig_w, config)
        loss_val, grads = jax.value_and_grad(loss_fn)(params)
        new_acc = jax.tree_util.tree_map(lambda a, g: a + g, accumulated_grads, grads)
        return new_acc, loss_val

    zero_grads = jax.tree_util.tree_map(jnp.zeros_like, params)
    summed_grads, loss_array = jax.lax.scan(
        micro_step, zero_grads, (micro_batch_mix_wave, micro_batch_signal_wave)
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
    p = argparse.ArgumentParser(description="Spark BERT Single-Stem RF FSK Separator (Memory Bank)")
    p.add_argument("--mode", choices=["musdb", "structured"], default="structured",
                   help="Data mode alias (both use self-contained RF FSK synthesis)")
    p.add_argument("--musdb_path", type=str, default="./musdb18",
                   help="Unused compatibility flag (no external dataset required)")
    p.add_argument("--is_wav", action="store_true",
                   help="Compatibility flag (no external dataset required)")
    p.add_argument("--steps", type=int, default=500, help="Total training steps")
    p.add_argument("--log_every", type=int, default=50, help="Validation probe interval")
    p.add_argument("--save_every", type=int, default=250, help="Checkpoint interval")
    p.add_argument("--full_song", action="store_true", help="Compatibility flag")
    p.add_argument("--d_model", type=int, default=256, help="Transformer d_model (default: 256)")
    p.add_argument("--num_layers", type=int, default=6, help="BERT transformer layers")
    p.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    p.add_argument("--batch_size", type=int, default=2, help="Micro-batch size (default: 2)")
    p.add_argument("--acc_steps", type=int, default=4, help="Gradient accumulation steps")
    p.add_argument("--mask_power", type=float, default=1.0, help="Inference mask exponent")
    p.add_argument("--input_wav", type=str, default=None, help="[Inference] Real .wav file")
    p.add_argument("--out_dir", type=str, default="./infer_out/single_mem", help="Output directory")
    p.add_argument("--log_file", type=str, default="chapter_10_single_stem_mem.tsv", help="Dedicated TSV log")
    return p.parse_args()


args = parse_args()

audio_config = AudioConfig(
    d_model=args.d_model,
    num_layers=args.num_layers,
    num_heads=max(2, args.d_model // 64),
    num_kv_heads=max(2, args.d_model // 64),
    ffn_hidden=max(512, int(round(args.d_model * 2.667 / 64) * 64)),
    batch_size=args.batch_size,
    acc_steps=args.acc_steps,
    lr=args.lr,
    duration=4.0,
    use_memory=True,
    memory_slots=8,
    memory_dim=64,
    memory_write_layer=2,
    memory_read_layer=4,
)


@dataclass(frozen=True)
class TrainingConfig:
    total_steps: int = 500
    additional_steps: int = 500
    max_checkpoints: int = 3
    overfit_patience: int = 50
    overfit_max_deg: float = 30.0
    log_freq: int = 50
    save_freq: int = 250
    save_directory: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", "stem_adv_mem")


train_config = TrainingConfig(
    total_steps=args.steps,
    log_freq=args.log_every,
    save_freq=args.save_every,
)


# ====================================================================
# 2. BAUDOT FSK CODEC, DEMODULATOR & STFT UTILITIES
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
    delta_f: float = None,
) -> Tuple[str, np.ndarray, float]:
    """
    Deterministic STFT matched-bank FSK demodulator.
    Integrates STFT magnitude energy around Space (f0 = 750 + df, 2*f0) vs
    Mark (f1 = 1250 + df, 2*f1) across 40 symbol slots (0.10 s/bit), scanning
    carrier offset df in [-62.5, +62.5] Hz when delta_f is None.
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

    if delta_f is None:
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

    est_df = float(delta_f)
    f0 = 750.0 + est_df
    f1 = 1250.0 + est_df
    e0 = sample_energy(f0) + 0.5 * sample_energy(2.0 * f0)
    e1 = sample_energy(f1) + 0.5 * sample_energy(2.0 * f1)
    best_bits = (e1 > e0).astype(np.int32)
    return decode_bits_to_text(best_bits), best_bits, est_df


def compute_stft_mag_phase(wave: np.ndarray, n_fft: int, hop_length: int) -> Tuple[np.ndarray, np.ndarray]:
    _, _, z = jax_stft(
        jnp.asarray(wave[None, :], dtype=jnp.float32),
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        nfft=n_fft,
    )
    z_np = np.asarray(z[0])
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


def istft_with_mixture_phase(est_mag: np.ndarray, mix_wave: np.ndarray,
                             n_fft: int = 512, hop_length: int = 128,
                             mask_power: float = 1.0) -> np.ndarray:
    _, _, z_mix = jax_stft(
        jnp.asarray(mix_wave[None, :], dtype=jnp.float32),
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        nfft=n_fft,
    )
    mix_stft = np.asarray(z_mix[0])
    mix_mag = np.abs(mix_stft)
    est_mag_T = est_mag.T[:, :mix_mag.shape[1]]
    if mask_power != 1.0:
        mask = np.clip(est_mag_T / (mix_mag + 1e-8), 0.0, 1.0)
        est_mag_T = np.power(mask, mask_power) * mix_mag
    est_complex = est_mag_T * np.exp(1j * np.angle(mix_stft))
    _, rec_jnp = jax_istft(
        jnp.asarray(est_complex[None, :, :]),
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        nfft=n_fft,
    )
    return np.asarray(rec_jnp[0])[:len(mix_wave)].astype(np.float32)


def compute_si_sdr_np(target: np.ndarray, estimate: np.ndarray, eps: float = 1e-8) -> float:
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
        [1] pulses : Impulsive radar / spark-gap bursts + chirps (500-3000 Hz) hitting 45-60% of slots
        [2] hum    : Power-line harmonic hum (100-300 Hz) + continuous drifting heterodyne (700-1350 Hz)
        [3] noise  : Pink + Gaussian atmospheric static (0-8000 Hz)

    Synchronized gain and optional Butterworth EQ augmentation are applied identically
    to ALL 4 channels prior to summation so exact waveform additivity holds strictly.
    """
    n_samples = int(round(sample_rate * duration))
    samples_per_bit = n_samples // 40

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

    # 2. PULSES: Broadband impulsive spark-gap/radar bursts & sweeps (500-3000 Hz) across ~45-60% of slots
    pulses_wave = np.zeros(n_samples, dtype=np.float32)
    n_corrupt = int(rng.integers(18, 25))
    corrupt_slots = rng.choice(40, size=n_corrupt, replace=False)
    for sl in corrupt_slots:
        s0 = int(sl) * samples_per_bit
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

    # 3. HUM: Power-line harmonic hum (100-300 Hz) + continuous drifting heterodyne (700-1350 Hz)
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
    hum_wave = (float(rng.uniform(0.65, 0.90)) * hum_power + float(rng.uniform(0.65, 0.85)) * het_tone).astype(np.float32)

    # 4. NOISE: Pink + Gaussian broadband atmospheric static (0-8000 Hz)
    pink = _make_pink_noise(n_samples, rng)
    gauss = rng.standard_normal(n_samples).astype(np.float32)
    noise_wave = (float(rng.uniform(0.08, 0.13)) * pink + float(rng.uniform(0.08, 0.13)) * gauss).astype(np.float32)

    stems = [sig_wave, pulses_wave, hum_wave, noise_wave]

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


def rf_single_stem_generator(
    acc_steps: int = 4,
    batch_size: int = 2,
    sample_rate: int = 16000,
    duration: float = 4.0,
    seed: int = 0,
    augment: bool = True,
):
    """Infinite deterministic single-stem (target=`signal`) RF telemetry generator."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(sample_rate * duration))
    acc_mix_w = np.zeros((acc_steps, batch_size, n_samples), dtype=np.float32)
    acc_sig_w = np.zeros((acc_steps, batch_size, n_samples), dtype=np.float32)

    while True:
        for step in range(acc_steps):
            for b in range(batch_size):
                mix_w, stems_w, _, _, _ = synthesize_rf_telemetry_clip(
                    rng, sample_rate=sample_rate, duration=duration, augment=augment
                )
                acc_mix_w[step, b] = mix_w
                acc_sig_w[step, b] = stems_w[0]
        yield acc_mix_w.copy(), acc_sig_w.copy()


def build_data_generator(mode: str, config: AudioConfig, musdb_path: str = "./musdb18",
                         split: str = "train", is_wav: bool = False,
                         augment: bool = True, seed: int = None):
    """Build self-contained RF FSK generator (disjoint seeds; works with structured/musdb/is_wav)."""
    if seed is None:
        seed = {"train": 0, "valid": 10000, "test": 20000}.get(split, 0)
    if mode == "musdb":
        print(f"  [rf-musdb] Self-contained RF FSK generator (split={split}, is_wav={is_wav}, seed={seed})")
    return rf_single_stem_generator(
        acc_steps=config.acc_steps,
        batch_size=config.batch_size,
        sample_rate=config.sample_rate,
        duration=config.duration,
        seed=seed,
        augment=augment,
    )


def build_static_val_pool(mode: str, config: AudioConfig, musdb_path: str = "./musdb18",
                          is_wav: bool = False, n_batches: int = 6, seed: int = 10000) -> list:
    """Create deterministic, unaugmented validation/test pool with ground-truth FSK labels."""
    rng = np.random.default_rng(seed)
    pool = []
    for _ in range(n_batches):
        mix_list, sig_list, texts, bits_list = [], [], [], []
        for _ in range(config.batch_size):
            mw, stems_w, txt, bits, _ = synthesize_rf_telemetry_clip(
                rng, sample_rate=config.sample_rate, duration=config.duration, augment=False
            )
            mix_list.append(mw)
            sig_list.append(stems_w[0])
            texts.append(txt)
            bits_list.append(bits)
        pool.append({
            "mix_w": jnp.asarray(np.stack(mix_list, axis=0)),
            "sig_w": jnp.asarray(np.stack(sig_list, axis=0)),
            "texts": texts,
            "bits": bits_list,
        })
    return pool


# ====================================================================
# 4. EVALUATION PROBE & TRAINING LOOP
# ====================================================================

def probe_separation(params: dict, val_pool: list, config: AudioConfig, auditor) -> dict:
    total_loss = 0.0
    total_err = 0.0
    total_tgt = 0.0
    sdrs = []
    gains = []
    mask_ranges = []
    est_bit_accs, est_char_accs = [], []
    raw_bit_accs, raw_char_accs = [], []

    for item in val_pool:
        mix_w, sig_w = item["mix_w"], item["sig_w"]
        total_loss += float(compute_mask_hybrid_loss(params, mix_w, sig_w, config))
        mix_mag, mix_phase = _wave_to_stft_mag_phase(mix_w, config.n_fft, config.hop_length)
        tgt_mag, _ = _wave_to_stft_mag_phase(sig_w, config.n_fft, config.hop_length)
        est_mag = forward_audio(params, mix_mag, config)

        total_err += float(jnp.sum(jnp.abs(est_mag - tgt_mag)))
        total_tgt += float(jnp.sum(jnp.abs(tgt_mag)))

        est_complex = est_mag.transpose(0, 2, 1) * jnp.exp(1j * mix_phase)
        _, est_wave = jax_istft(
            est_complex, nperseg=config.n_fft, noverlap=config.n_fft - config.hop_length, nfft=config.n_fft
        )
        est_np = np.asarray(est_wave[..., :mix_w.shape[1]])
        sig_np = np.asarray(sig_w)
        mix_np = np.asarray(mix_w)
        for b in range(mix_w.shape[0]):
            sdr = compute_si_sdr_np(sig_np[b], est_np[b])
            mix_sdr = compute_si_sdr_np(sig_np[b], mix_np[b])
            if math.isfinite(sdr) and math.isfinite(mix_sdr):
                sdrs.append(sdr)
                gains.append(sdr - mix_sdr)

            gt_txt = item["texts"][b]
            gt_bits = item["bits"][b]
            raw_txt, raw_bits, _ = demodulate_fsk_wave(
                mix_np[b], config.sample_rate, n_bits=40, n_fft=config.n_fft, hop_length=config.hop_length
            )
            est_txt, est_bits, _ = demodulate_fsk_wave(
                est_np[b], config.sample_rate, n_bits=40, n_fft=config.n_fft, hop_length=config.hop_length
            )
            raw_bit_accs.append(float(np.mean(raw_bits == gt_bits) * 100.0))
            raw_char_accs.append(float(np.mean([a == c for a, c in zip(raw_txt, gt_txt)]) * 100.0))
            est_bit_accs.append(float(np.mean(est_bits == gt_bits) * 100.0))
            est_char_accs.append(float(np.mean([a == c for a, c in zip(est_txt, gt_txt)]) * 100.0))

        m = np.asarray(est_mag[0]) / (np.asarray(mix_mag[0]) + 1e-8)
        mask_ranges.append(float(m.max() - m.min()))

    n_b = max(1, len(val_pool))
    mean_val_loss = total_loss / n_b
    mean_sdr = float(np.mean(sdrs)) if sdrs else 0.0
    mean_gain = float(np.mean(gains)) if gains else 0.0
    spec_acc = max(0.0, min(100.0, (1.0 - total_err / max(total_tgt, 1e-8)) * 100.0))
    auditor.update_val_loss(mean_val_loss)
    return {
        "val_loss": mean_val_loss,
        "per_stem_loss": {"signal": mean_val_loss},
        "mean_sdr": mean_sdr,
        "mean_gain": mean_gain,
        "bit_acc": float(np.mean(est_bit_accs)) if est_bit_accs else 0.0,
        "char_acc": float(np.mean(est_char_accs)) if est_char_accs else 0.0,
        "raw_bit_acc": float(np.mean(raw_bit_accs)) if raw_bit_accs else 0.0,
        "raw_char_acc": float(np.mean(raw_char_accs)) if raw_char_accs else 0.0,
        "mask_range": float(np.mean(mask_ranges)),
        "full_result_acc": spec_acc,
    }


def get_lr(step: int, warmup_steps: int, base_lr: float, total_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return max(1e-6, base_lr * 0.5 * (1.0 + math.cos(math.pi * progress)))


class PrefetchQueue:
    def __init__(self, generator, maxsize: int = 3):
        self.generator = generator
        self.queue = queue.Queue(maxsize=maxsize)
        self.stopped = False
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        for mix_w, sig_w in self.generator:
            if self.stopped:
                break
            self.queue.put((jnp.asarray(mix_w), jnp.asarray(sig_w)))

    def next(self):
        return self.queue.get()

    def stop(self):
        self.stopped = True


def train_audio(start_step: int, params: dict, opt_state: dict,
                train_gen, val_pool: list,
                config: AudioConfig, t_config: TrainingConfig, detector_state=None):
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

    total_steps = t_config.total_steps
    if start_step >= total_steps:
        total_steps = start_step + t_config.additional_steps

    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"\n{'=' * 74}")
    print(f"  Spark BERT — Single-Stem RF Signal (Flash 4.0s + {config.memory_slots}-Slot Memory Bank)")
    print(f"  Data mode     : {args.mode} (is_wav={args.is_wav})")
    print(f"  d_model       : {config.d_model} | layers={config.num_layers} | seq_len={config.seq_len} ({config.n_freq_bins} bins)")
    print(f"  Parameters    : {n_params:,} | Log -> {args.log_file}")
    print(f"{'=' * 74}\n")

    print("  Compiling XLA Flash Attention + Memory Bank RF graph...")
    _dm, _ds = next(train_gen)
    _p, _o = params, opt_state
    _p, _o, _, _, _ = accumulated_audio_train_step(_p, _o, jnp.asarray(_dm), jnp.asarray(_ds), config, lr=config.lr)
    del _p, _o, _dm, _ds
    print("  XLA compiled OK.\n")

    prefetcher = PrefetchQueue(train_gen, maxsize=3)
    try:
        for step in range(start_step + 1, total_steps + 1):
            if detector.stopped:
                break
            mix_jnp, sig_jnp = prefetcher.next()
            lr = get_lr(step, warmup_steps=min(400, max(10, total_steps // 10)),
                        base_lr=config.lr, total_steps=total_steps)
            params, opt_state, loss, g_norm, _grads = accumulated_audio_train_step(
                params, opt_state, mix_jnp, sig_jnp, config, lr=lr
            )
            loss_val = float(loss)
            gnorm_val = float(g_norm)
            auditor.check_gradient_anomaly(gnorm_val, step)
            if step % 10 == 0 and step % t_config.log_freq != 0:
                print(f"  Step {step:>5}/{total_steps} | Loss: {loss_val:.4f} | GNorm: {gnorm_val:.3f} | lr: {lr:.2e}\r",
                      end="", flush=True)

            if step % t_config.log_freq == 0 or step == total_steps:
                probe = probe_separation(params, val_pool, config, auditor)
                should_stop, status = detector(probe["full_result_acc"])
                cur_acc = probe["full_result_acc"]
                is_best = cur_acc > ckpt_mgr.best_metric
                gate_val = float(jax.nn.sigmoid(params["bert"]["memory_head"]["log_gate"]))
                print(
                    f"Step {step:>5}/{total_steps} | Loss: {loss_val:.4f} | Val Loss: {probe['val_loss']:.4f} | "
                    f"Val Acc: {cur_acc:.1f}% | Signal SI-SDR: {probe['mean_sdr']:+.2f}dB (Δ{probe['mean_gain']:+.2f}dB) | "
                    f"Bit/Char Acc: {probe['bit_acc']:.1f}%/{probe['char_acc']:.1f}% | MemGate: {gate_val:.3f} | lr: {lr:.2e}"
                    + (" 🌟 best" if is_best else "")
                )
                auditor.log_event(
                    step=step, loss=loss_val, val=probe["val_loss"],
                    em=cur_acc, sdr=probe["mean_sdr"], bit_acc=probe["bit_acc"],
                    char_acc=probe["char_acc"], mem_gate=gate_val, gn=gnorm_val, lr=lr,
                )
                print(f"    └─ {auditor.diagnose_bottleneck()}")
                if is_best or step % t_config.save_freq == 0 or step == total_steps:
                    ckpt_mgr.save(params, opt_state, step, probe, is_best=is_best, detector_ref=detector)
                if should_stop:
                    print(f"\n  STOPPED BY OVERFITTING DETECTOR: {status}")
                    break
    finally:
        prefetcher.stop()
        auditor.flush_log()

    best_ckpt = ckpt_mgr.load_best()
    return best_ckpt["params"] if best_ckpt else params


# ====================================================================
# 5. SINGLE-STEM INFERENCE & AUTOMATED TEST SUITE
# ====================================================================

def predict_full_spectrogram(params: dict, mix_mag: np.ndarray, config: AudioConfig) -> np.ndarray:
    """50%-overlap Hann-windowed signal magnitude prediction (T_total, F)."""
    T_total, F = mix_mag.shape
    win = config.seq_len
    hop = max(1, win // 2)
    output_sum = np.zeros((T_total, F), dtype=np.float32)
    weight_sum = np.zeros((T_total, 1), dtype=np.float32)
    hann_win = np.hanning(win + 2)[1:-1].astype(np.float32)

    starts = list(range(0, max(1, T_total - win + 1), hop))
    if not starts or starts[-1] + win < T_total:
        starts.append(max(0, T_total - win))

    for start in starts:
        end = min(start + win, T_total)
        chunk = mix_mag[start:end, :]
        if chunk.shape[0] < win:
            chunk = np.concatenate([chunk, np.zeros((win - chunk.shape[0], F), dtype=np.float32)], axis=0)
        est = forward_audio(params, jnp.asarray(chunk[np.newaxis]), config)
        est_np = np.asarray(est[0])
        actual_len = end - start
        w = hann_win[:actual_len][:, np.newaxis]
        output_sum[start:end] += est_np[:actual_len] * w
        weight_sum[start:end] += w
    return output_sum / np.maximum(weight_sum, 1e-8)


def run_inference(params: dict, config: AudioConfig, out_dir: str,
                  musdb_path: str = "./musdb18", is_wav: bool = False, mask_power: float = 1.0):
    os.makedirs(out_dir, exist_ok=True)
    for old_wav in glob.glob(os.path.join(out_dir, "*.wav")):
        os.remove(old_wav)

    gt_signal = None
    gt_text = None
    gt_bits = None

    if args.input_wav:
        mix_wave, file_sr = sf.read(args.input_wav, dtype="float32", always_2d=True)
        mix_wave = mix_wave.mean(axis=1).astype(np.float32)
        if file_sr != config.sample_rate:
            import librosa
            mix_wave = librosa.resample(mix_wave, orig_sr=file_sr, target_sr=config.sample_rate).astype(np.float32)
    else:
        rng = np.random.default_rng(30000)
        mix_wave, stems_arr, gt_text, gt_bits, true_df = synthesize_rf_telemetry_clip(
            rng, sample_rate=config.sample_rate, duration=config.duration, text="BLETCHLY", augment=False
        )
        gt_signal = stems_arr[0]
        print(f"  Unseen RF Intercept ('{gt_text}') | Carrier Offset Δf = {true_df:+.2f} Hz")

    mix_mag, _ = compute_stft_mag_phase(mix_wave, config.n_fft, config.hop_length)
    sig_mag = predict_full_spectrogram(params, mix_mag, config)
    sig_wav = istft_with_mixture_phase(sig_mag, mix_wave, config.n_fft, config.hop_length, mask_power=mask_power)
    interf_wav = (mix_wave[:len(sig_wav)] - sig_wav).astype(np.float32)

    peak = float(np.max(np.abs(mix_wave)))
    scale = (0.95 / peak) if peak > 0.95 else 1.0
    sf.write(os.path.join(out_dir, "mixture.wav"), mix_wave * scale, config.sample_rate, subtype="PCM_16")
    sf.write(os.path.join(out_dir, "signal_estimate.wav"), sig_wav * scale, config.sample_rate, subtype="PCM_16")
    sf.write(os.path.join(out_dir, "interference_estimate.wav"), interf_wav * scale, config.sample_rate, subtype="PCM_16")
    if gt_signal is not None:
        sf.write(os.path.join(out_dir, "ground_truth_signal.wav"), gt_signal * scale, config.sample_rate, subtype="PCM_16")
        sdr = compute_si_sdr_np(gt_signal, sig_wav)
        base = compute_si_sdr_np(gt_signal, mix_wave)
        print(f"  Signal SI-SDR: {sdr:+.2f} dB (mixture baseline = {base:+.2f} dB, gain = {sdr - base:+.2f} dB)")

    raw_txt, raw_bits, raw_df = demodulate_fsk_wave(
        mix_wave, config.sample_rate, n_bits=40, n_fft=config.n_fft, hop_length=config.hop_length
    )
    est_txt, est_bits, est_df = demodulate_fsk_wave(
        sig_wav, config.sample_rate, n_bits=40, n_fft=config.n_fft, hop_length=config.hop_length
    )
    if gt_text is not None:
        raw_b = float(np.mean(raw_bits == gt_bits) * 100.0)
        raw_c = float(np.mean([a == b for a, b in zip(raw_txt, gt_text)]) * 100.0)
        est_b = float(np.mean(est_bits == gt_bits) * 100.0)
        est_c = float(np.mean([a == b for a, b in zip(est_txt, gt_text)]) * 100.0)
        print(f"  Jammed Mixture Decode  : '{raw_txt}' (df={raw_df:+.1f} Hz | Bit={raw_b:5.1f}%, Char={raw_c:5.1f}%)")
        print(f"  Isolated Signal Decode : '{est_txt}' (df={est_df:+.1f} Hz | Bit={est_b:5.1f}%, Char={est_c:5.1f}%)")
    else:
        print(f"  Jammed Mixture Decode  : '{raw_txt}' (df={raw_df:+.1f} Hz)")
        print(f"  Isolated Signal Decode : '{est_txt}' (df={est_df:+.1f} Hz)")
    print(f"  Exported RF signal & interference WAVs to '{out_dir}'.")


def run_automated_test_suite(params: dict, config: AudioConfig) -> None:
    print("\n" + "=" * 74)
    print("   AUTOMATED EXERCISE TEST SUITE (CHAPTER 10 SINGLE-STEM RF MEM BANK)")
    print("=" * 74)
    failures = []

    print("\n--- TEST BATTERY 1: Unseen RF FSK Separation + Memory Bank Decoding ---")
    auditor = SparkAuditor(tokenizer=None, max_grad_norm=config.max_grad_norm)
    test_pool = build_static_val_pool(
        args.mode, config, args.musdb_path, is_wav=args.is_wav, n_batches=8, seed=20000
    )
    probe = probe_separation(params, test_pool, config, auditor)
    sig_sdr = probe["mean_sdr"]
    delta_sdr = probe["mean_gain"]
    bit_acc = probe["bit_acc"]
    char_acc = probe["char_acc"]
    raw_bit = probe["raw_bit_acc"]
    raw_char = probe["raw_char_acc"]

    b1_ok = (
        sig_sdr >= 12.0
        and delta_sdr >= 18.0
        and bit_acc >= 97.0
        and char_acc >= 90.0
        and raw_bit < 65.0
        and raw_char < 30.0
    )
    print(f"  {'✅ PASS' if b1_ok else '❌ FAIL'} Val Loss: {probe['val_loss']:.4f} | SpecAcc: {probe['full_result_acc']:.1f}%")
    print(f"          Signal SI-SDR: {sig_sdr:+.2f} dB (>= +12.0 dB) | ΔSI-SDR: {delta_sdr:+.2f} dB (>= +18.0 dB)")
    print(f"          Raw Jammed Mix  -> Bit Acc: {raw_bit:5.1f}% (<65%) | Char Acc: {raw_char:5.1f}% (<30%)")
    print(f"          Isolated Signal -> Bit Acc: {bit_acc:5.1f}% (>=97%) | Char Acc: {char_acc:5.1f}% (>=90%)")

    rng_canon = np.random.default_rng(25000)
    print("          Canonical Cryptanalytic Intercepts:")
    for phrase in CANONICAL_INTERCEPTS:
        mw, sw_all, gt_txt, gt_b, _ = synthesize_rf_telemetry_clip(
            rng_canon, sample_rate=config.sample_rate, duration=config.duration, text=phrase, augment=False
        )
        mm, _ = compute_stft_mag_phase(mw, config.n_fft, config.hop_length)
        est_m = predict_full_spectrogram(params, mm, config)
        est_w = istft_with_mixture_phase(est_m, mw, config.n_fft, config.hop_length)
        raw_t, _, _ = demodulate_fsk_wave(mw, config.sample_rate, n_bits=40, n_fft=config.n_fft, hop_length=config.hop_length)
        est_t, est_b, _ = demodulate_fsk_wave(est_w, config.sample_rate, n_bits=40, n_fft=config.n_fft, hop_length=config.hop_length)
        b_pct = float(np.mean(est_b == gt_b) * 100.0)
        sdr_c = compute_si_sdr_np(sw_all[0], est_w)
        print(f"            GT='{gt_txt}' | RawMix='{raw_t}' -> Isolated='{est_t}' ({b_pct:.1f}% bits, {sdr_c:+.2f} dB)")
    if not b1_ok:
        failures.append(
            f"Battery 1 failed: sdr={sig_sdr:+.2f}, delta={delta_sdr:+.2f}, bit={bit_acc:.1f}%, char={char_acc:.1f}%, raw_bit={raw_bit:.1f}%"
        )

    print("\n--- TEST BATTERY 2: Sigmoid Mask Bounds & Silence Boundary ---")
    mix_w = test_pool[0]["mix_w"]
    mix_mag, _ = _wave_to_stft_mag_phase(mix_w, config.n_fft, config.hop_length)
    est = forward_audio(params, mix_mag, config)
    within_bounds = bool(jnp.all(est >= -1e-6) and jnp.all(est <= mix_mag + 1e-5))
    print(f"  {'✅ PASS' if within_bounds else '❌ FAIL'} Sigmoid Mask Bounded Estimate (0 <= est <= mix): {within_bounds}")
    if not within_bounds:
        failures.append("Battery 2 sigmoid bounds failed")

    zero_est = forward_audio(params, jnp.zeros_like(mix_mag), config)
    zero_max = float(jnp.max(jnp.abs(zero_est)))
    zero_ok = zero_max == 0.0
    print(f"  {'✅ PASS' if zero_ok else '❌ FAIL'} Zero-Energy Silence Boundary: max |est| = {zero_max:.6e}")
    if not zero_ok:
        failures.append(f"Battery 2 zero boundary failed: {zero_max}")

    print("\n--- TEST BATTERY 3: Flash Attention, STFT Roundtrip & Memory Bank Sensitivity Guard ---")
    attn_src = inspect.getsource(_flash_audio_layer)
    flash_ok = ('implementation="xla"' in attn_src or "implementation='xla'" in attn_src) and ("remat" in attn_src) and hasattr(_flash_audio_layer, "__wrapped__")
    test_w = np.asarray(mix_w[0])
    mag, _ = compute_stft_mag_phase(test_w, config.n_fft, config.hop_length)
    rec_w = istft_with_mixture_phase(mag, test_w, config.n_fft, config.hop_length)
    rt_err = float(np.max(np.abs(test_w - rec_w)))
    rt_ok = bool(np.all(np.isfinite(rec_w))) and rt_err < 1e-6
    print(f"  {'✅ PASS' if flash_ok else '❌ FAIL'} XLA Flash Attention + @jax.remat Active: {flash_ok}")
    print(f"  {'✅ PASS' if rt_ok else '❌ FAIL'} 4.0s RF STFT/iSTFT Roundtrip (T={mag.shape[0]} frames, <1e-6): max_err={rt_err:.6e}")

    has_mem = "memory_head" in params.get("bert", {})
    gate_delta = 0.0
    if has_mem:
        alt_params = {
            **params,
            "bert": {
                **params["bert"],
                "memory_head": {
                    **params["bert"]["memory_head"],
                    "log_gate": jnp.array(5.0, dtype=jnp.float32),
                },
            },
        }
        est_alt = forward_audio(alt_params, mix_mag, config)
        gate_delta = float(jnp.max(jnp.abs(est_alt - est)))
    mem_active = has_mem and gate_delta > 1e-4
    print(f"  {'✅ PASS' if mem_active else '❌ FAIL'} Memory Bank Initialized & Active (slots={config.memory_slots}, dim={config.memory_dim}, gate_delta={gate_delta:.4e} > 1e-4)")
    if not (flash_ok and rt_ok and mem_active):
        failures.append(f"Battery 3 failed: flash_ok={flash_ok}, rt_err={rt_err:.6e}, mem_active={mem_active}, gate_delta={gate_delta:.4e}")

    print("=" * 74)
    if failures:
        print("❌ TEST SUITE FAILED:")
        for msg in failures:
            print(f"   - {msg}")
        sys.exit(1)
    print("✅ ALL TEST BATTERIES PASSED SUCCESSFULLY!")


# ====================================================================
# 6. MAIN ENTRY ROUTING (STANDARDIZED 6-OPTION MENU)
# ====================================================================

if __name__ == "__main__":
    ckpt_mgr = CheckpointManager(train_config.save_directory, max_checkpoints=train_config.max_checkpoints)

    print("\n" + "=" * 64)
    print("   SPARK BERT — SINGLE-STEM RF SEPARATION (MEM BANK)")
    print("=" * 64)
    print(f"  Data mode     : {args.mode} (is_wav={args.is_wav})")
    print(f"  d_model       : {audio_config.d_model} (Flash 4.0s + {audio_config.memory_slots}-Slot Memory Bank)")
    print(f"  Checkpoints -> {train_config.save_directory}")
    print("-" * 64)
    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    print("=" * 64)

    mode_choice = input("Select an option (a/b/c/d/e/f) [default: b]: ").strip().lower() or "b"
    while mode_choice not in ["a", "b", "c", "d", "e", "f"]:
        mode_choice = input("Invalid. Select (a/b/c/d/e/f) [default: b]: ").strip().lower() or "b"

    if mode_choice in ["a", "b", "c"]:
        train_gen = build_data_generator(
            args.mode, audio_config, args.musdb_path, split="train", is_wav=args.is_wav, augment=True, seed=0
        )
        val_pool = build_static_val_pool(
            args.mode, audio_config, args.musdb_path, is_wav=args.is_wav, n_batches=6, seed=10000
        )

    def _is_compatible(ckpt_obj) -> bool:
        if not ckpt_obj:
            return False
        p = ckpt_obj.get("params", {})
        if "memory_head" not in p.get("bert", {}) or "freq_proj" not in p:
            return False
        return p["freq_proj"]["weight"].shape == (audio_config.n_freq_bins, audio_config.d_model)

    if mode_choice == "a":
        ckpt_mgr.best_metric = float("-inf")
        params = init_params_audio(jax.random.PRNGKey(42), audio_config)
        opt_st = init_optimizer_state(params)
        train_audio(0, params, opt_st, train_gen, val_pool, audio_config, train_config)
    elif mode_choice in ["b", "c"]:
        ckpt = (ckpt_mgr.load_latest() or ckpt_mgr.load_best()) if mode_choice == "b" else (ckpt_mgr.load_best() or ckpt_mgr.load_latest())
        if not _is_compatible(ckpt):
            print("⚠️  No compatible RF Memory checkpoint found. Starting fresh.")
            ckpt_mgr.best_metric = float("-inf")
            params = init_params_audio(jax.random.PRNGKey(42), audio_config)
            opt_st = init_optimizer_state(params)
            start, det_st = 0, None
        else:
            params, opt_st, start, det_st = ckpt["params"], ckpt["opt_state"], int(ckpt["step"]), ckpt.get("detector_state")
        train_audio(start, params, opt_st, train_gen, val_pool, audio_config, train_config, det_st)
    elif mode_choice == "d":
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if not _is_compatible(ckpt):
            sys.exit("❌ No compatible RF Memory checkpoint found. Train first [a].")
        run_inference(ckpt["params"], audio_config, args.out_dir, args.musdb_path, args.is_wav, args.mask_power)
    elif mode_choice == "e":
        src = os.path.join(train_config.save_directory, "best_checkpoint.pkl")
        tgt = os.path.join(train_config.save_directory, "frozen_single_stem_mem.npz")
        if not os.path.exists(src):
            sys.exit(f"❌ No best checkpoint at {src}. Train first.")
        SparkAuditor(tokenizer=None).freeze_to_production_asset(pkl_checkpoint_path=src, out_npz_path=tgt)
    elif mode_choice == "f":
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if not _is_compatible(ckpt):
            params = init_params_audio(jax.random.PRNGKey(42), audio_config)
        else:
            params = ckpt["params"]
        run_automated_test_suite(params, audio_config)

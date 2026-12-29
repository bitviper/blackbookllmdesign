# spark_mlm.py
# Modern Bidirectional Transformer (BERT-style) with LLaMA architecture.
# - Decoupled Scaled RoPE
# - SwiGLU Activations
# - RMSNorm
# - Tied Embeddings
# - Grouped Query Attention (GQA)

import jax
import jax.numpy as jnp
from functools import partial
import pickle
import os
import jax.tree_util

from dataclasses import dataclass

from spark_llm import (
    rms_norm,
    swish,
    apply_dropout,
    mlp,
    init_optimizer_state,
    apply_adamw_update,
    clip_grads,
    apply_rope
)

@dataclass(frozen=True)
class BertConfig:
    vocab_size: int = 5000
    mask_token_id: int = 4999
    dropout_rate: float = 0.1
    d_model: int = 512
    num_layers: int = 8
    num_heads: int = 8
    num_kv_heads: int = 8
    ffn_hidden: int = 1280
    seq_len: int = 32
    lr: float = 3e-4
    batch_size: int = 128
    chunk_size: int = 20
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    eps_rms: float = 1e-5
    adam_b1: float = 0.9
    adam_b2: float = 0.999
    adam_eps: float = 1e-8
    # 🧠 Structured Memory Head (NTM-style differentiable RAM)
    use_memory: bool = False
    memory_write_layer: int = 2
    memory_read_layer: int = 3
    memory_slots: int = 8
    memory_dim: int = 64

USE_BF16 = False

import math as _math

# ================================================================
# CROSS-ATTENTION MEMORY BANK
# Replaces the lax.scan RNN approach that caused gradient explosion.
#
# Architecture:
#   WRITE (layer N):  Compress the full sequence [B, T, D] into a fixed-size
#                     memory bank [B, S, mem_dim] via learned attention pooling.
#                     S learned query vectors attend over the T token hidden
#                     states and aggregate them into S summary slots.
#                     -> No sequential dependency, no gradient chain.
#
#   READ  (layer N+1): Each of the T tokens cross-attends over the S memory
#                      slots. token t can query the full compressed summary.
#                      -> Pure parallel matmul, gradient-safe by construction.
# ================================================================
def init_memory_params(key, d_model, num_slots=8, mem_dim=64):
    """Initializes weights for the Cross-Attention Memory Bank."""
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    scale     = 1.0 / _math.sqrt(d_model)
    out_scale = 0.01   # tiny output init so memory starts as identity bypass
    return {
        # WRITE: learned slot queries + key/value projections
        # slot_queries: S independent query vectors, each specialises in
        # compressing a different aspect of the cipher evidence.
        "slot_queries": jax.random.normal(k1, (num_slots, d_model)) * scale,
        "w_q_write":    jax.random.normal(k2, (d_model, mem_dim)) * scale,
        "w_k_write":    jax.random.normal(k3, (d_model, mem_dim)) * scale,
        "w_v_write":    jax.random.normal(k4, (d_model, mem_dim)) * scale,
        # READ: query projection + output projection
        "w_q_read":     jax.random.normal(k5, (d_model, mem_dim)) * scale,
        "w_out_read":   jax.random.normal(k6, (mem_dim, d_model)) * out_scale,
        # Learnable output gate: sigmoid(-3) ≈ 0.047 at init.
        # Opens gradually once attention heads stabilise the base loss.
        "log_gate":     jnp.array(-3.0),
    }


def memory_write_attn(hidden, mem_params, num_slots):
    """
    Compress the entire sequence into num_slots memory slots.

    Each slot uses a learned query vector that attends over ALL T positions
    simultaneously, aggregating them into a compact [B, S, mem_dim] bank.

    Critical property: ZERO sequential dependency.
    Gradient norm is O(1) like any standard attention layer.

    hidden:    [B, T, d_model]
    returns:   memory_bank [B, S, mem_dim]
    """
    B, T, D = hidden.shape
    mem_dim  = mem_params["w_k_write"].shape[1]

    # Broadcast S learned slot queries over the batch
    slot_q = jnp.broadcast_to(
        mem_params["slot_queries"][None], (B, num_slots, D)
    )  # [B, S, d_model]

    q_slots = jnp.dot(slot_q, mem_params["w_q_write"])  # [B, S, mem_dim]
    k_write = jnp.dot(hidden, mem_params["w_k_write"])   # [B, T, mem_dim]
    v_write = jnp.dot(hidden, mem_params["w_v_write"])   # [B, T, mem_dim]

    # Cross-attention: each slot attends over all T token positions
    scores     = jnp.matmul(q_slots, k_write.swapaxes(-1, -2)) / _math.sqrt(mem_dim)  # [B, S, T]
    write_attn = jax.nn.softmax(scores, axis=-1)   # [B, S, T]
    memory_bank = jnp.matmul(write_attn, v_write)  # [B, S, mem_dim]

    return memory_bank


def memory_read_attn(hidden, memory_bank, mem_params):
    """
    Each token cross-attends over the compressed memory bank.

    Every token (including CONFIG [MASK] tokens) can query the full
    cipher-evidence summary stored in the S memory slots.

    hidden:       [B, T, d_model]
    memory_bank:  [B, S, mem_dim]
    returns:      residual contribution [B, T, d_model]
    """
    mem_dim = memory_bank.shape[-1]
    gate    = jax.nn.sigmoid(mem_params["log_gate"])  # scalar, learned

    q_read = jnp.dot(hidden, mem_params["w_q_read"])  # [B, T, mem_dim]

    # Cross-attention: each token attends over S memory slots
    scores    = jnp.matmul(q_read, memory_bank.swapaxes(-1, -2)) / _math.sqrt(mem_dim)  # [B, T, S]
    read_attn = jax.nn.softmax(scores, axis=-1)                                           # [B, T, S]
    retrieved = jnp.matmul(read_attn, memory_bank)                                        # [B, T, mem_dim]

    # Gate keeps memory contribution small until the network is ready
    return gate * jnp.dot(retrieved, mem_params["w_out_read"])  # [B, T, d_model]

def cast_to_bf16(pytree):
    return jax.tree_util.tree_map(
        lambda x: x.astype(jnp.bfloat16) if x.dtype == jnp.float32 else x, pytree
    )

def precompute_rope_freqs(seq_len, rope_dim, base=10000.0, ntk_scale=1.0):
    """
    Computes Scaled RoPE frequencies for a specific rope_dim.
    """
    half = rope_dim // 2
    scaled_base = base * (ntk_scale ** (half / (half - 2))) if half > 2 else base * ntk_scale
    positions = jnp.arange(seq_len)
    dims = jnp.arange(half)
    inv_freq = 1.0 / (scaled_base ** (dims / half))
    angles = jnp.outer(positions, inv_freq)
    cos = jnp.repeat(jnp.cos(angles), 2, axis=-1)[None, None, :, :]
    sin = jnp.repeat(jnp.sin(angles), 2, axis=-1)[None, None, :, :]
    return cos, sin

def attention(x, layer, num_heads, num_kv_heads, head_dim, cos, sin,
              mask=None, return_weights=False, key=None, dropout_rate=0.0):
    B, T, D = x.shape
    qkv = x @ layer["self_attn"]["qkv_proj"]
    q_end = num_heads * head_dim
    k_end = q_end + num_kv_heads * head_dim

    # Keep layout as (B, T, num_heads, head_dim)
    q = qkv[:, :, :q_end].reshape(B, T, num_heads, head_dim)
    k = qkv[:, :, q_end:k_end].reshape(B, T, num_kv_heads, head_dim)
    v = qkv[:, :, k_end:].reshape(B, T, num_kv_heads, head_dim)

    # Decoupled RoPE: Apply RoPE only to the first half of the head dimensions
    rope_dim = cos.shape[-1]
    
    # cos, sin from precompute_rope_freqs are (1, 1, T, rope_dim)
    # Transpose to (1, T, 1, rope_dim) for correct broadcasting with (B, T, num_heads, rope_dim)
    cos = jnp.transpose(cos, (0, 2, 1, 3))
    sin = jnp.transpose(sin, (0, 2, 1, 3))
    
    q_rope = apply_rope(q[..., :rope_dim], cos, sin)
    k_rope = apply_rope(k[..., :rope_dim], cos, sin)
    
    q = jnp.concatenate([q_rope, q[..., rope_dim:]], axis=-1)
    k = jnp.concatenate([k_rope, k[..., rope_dim:]], axis=-1)

    k_rep = jnp.repeat(k, num_heads // num_kv_heads, axis=2)
    v_rep = jnp.repeat(v, num_heads // num_kv_heads, axis=2)

    # Flash Attention via XLA
    out = jax.nn.dot_product_attention(
        query=q, key=k_rep, value=v_rep, mask=mask,
        is_causal=False, implementation='xla', 
        dropout_rate=dropout_rate, rng_key=key
    )

    attn_out = out.reshape(B, T, D) @ layer["self_attn"]["o_proj"]
    return attn_out, None

@partial(jax.remat, static_argnums=(8, 9, 10, 11), policy=jax.checkpoint_policies.nothing_saveable)
def transformer_layer_fn(layer, x_emb, cos, sin, padding_mask, k1, k2, eps_rms, num_heads, num_kv_heads, head_dim, dropout_rate):
    attn_out, _ = attention(
        rms_norm(x_emb, layer["rms_attn"]["scale"], eps_rms),
        layer, num_heads, num_kv_heads, head_dim, cos, sin, padding_mask,
        return_weights=False, key=k1, dropout_rate=dropout_rate
    )
    x_emb = x_emb + attn_out
    x_emb = x_emb + mlp(
        rms_norm(x_emb, layer["rms_ffn"]["scale"], eps_rms),
        layer, key=k2, dropout_rate=dropout_rate
    )
    return x_emb

@partial(jax.jit, static_argnames=("config", "return_internals"))
def forward(params, input_ids, padding_mask, config: BertConfig, cos, sin, dropout_key, return_internals=False):
    if USE_BF16:
        params = cast_to_bf16(params)
    
    B, T = input_ids.shape
    tok_emb = params["tok_embeddings"]["weight"]
    x = tok_emb[input_ids]

    head_dim = config.d_model // config.num_heads

    # padding_mask shape: (B, T). We expand to (B, 1, 1, T) for broadcast
    mask = padding_mask[:, jnp.newaxis, jnp.newaxis, :] if padding_mask is not None else None

    if dropout_key is not None:
        keys = jax.random.split(dropout_key, config.num_layers * 2)
    else:
        keys = [None] * (config.num_layers * 2)

    # 🧠 Memory bank: filled at write layer, queried at read layer
    use_mem     = getattr(config, "use_memory", False)
    memory_bank = None   # [B, S, mem_dim] — set at memory_write_layer

    attn_maps = []
    internals = {}
    for i, layer in enumerate(params["transformer"]["layers"]):
        normed_x = rms_norm(x, layer["rms_attn"]["scale"], config.eps_rms)
        attn_out, weights = attention(
            normed_x, layer, config.num_heads, config.num_kv_heads,
            head_dim, cos, sin, mask,
            return_weights=return_internals,
            key=keys[2*i], dropout_rate=config.dropout_rate
        )
        if return_internals and weights is not None:
            attn_maps.append(weights)

        # 🧠 CROSS-ATTENTION MEMORY ROUTING
        if use_mem and i == config.memory_write_layer:
            # WRITE: compress T tokens → S slots (pure parallel matmul, no gradient chain)
            memory_bank = memory_write_attn(x, params["memory_head"], config.memory_slots)
            x = x + attn_out   # standard residual — write only compresses, doesn't inject
            if return_internals:
                internals["latent_memory_slots"] = memory_bank

        elif use_mem and i == config.memory_read_layer:
            # READ: each token cross-attends over the S compressed slots
            mem_out = memory_read_attn(x, memory_bank, params["memory_head"])
            x = x + attn_out + mem_out

        else:
            x = x + attn_out

        x = x + mlp(
            rms_norm(x, layer["rms_ffn"]["scale"], config.eps_rms),
            layer, key=keys[2*i+1], dropout_rate=config.dropout_rate
        )

    x = rms_norm(x, params["transformer"]["rms_final"]["scale"], config.eps_rms)
    
    # Tied Embeddings: use tok_embeddings.T to map back to vocab!
    logits = (x @ tok_emb.T).astype(jnp.float32)
    
    if return_internals:
        internals["attn_maps"] = attn_maps
        return logits, internals
    return logits

def init_params_bert(key, config: BertConfig):
    k_tok, k_layers = jax.random.split(key)
    
    # Vocabulary token embeddings
    tok_emb = jax.random.normal(k_tok, (config.vocab_size, config.d_model)) * 0.02
    
    layers = []
    layer_keys = jax.random.split(k_layers, config.num_layers)
    head_dim = config.d_model // config.num_heads
    
    for lk in layer_keys:
        lk_qkv, lk_o, lk_gate, lk_up, lk_down = jax.random.split(lk, 5)
        
        # SwiGLU MLP
        ffn_hidden = config.ffn_hidden
        
        layers.append({
            "rms_attn": {"scale": jnp.ones(config.d_model)},
            "rms_ffn":  {"scale": jnp.ones(config.d_model)},
            "self_attn": {
                "qkv_proj": jax.random.normal(lk_qkv, (config.d_model, (config.num_heads + 2 * config.num_kv_heads) * head_dim)) * 0.02,
                "o_proj":   jax.random.normal(lk_o, (config.num_heads * head_dim, config.d_model)) * 0.02,
            },
            "mlp": {
                "gate_proj": jax.random.normal(lk_gate, (config.d_model, ffn_hidden)) * 0.02,
                "up_proj":   jax.random.normal(lk_up, (config.d_model, ffn_hidden)) * 0.02,
                "down_proj": jax.random.normal(lk_down, (ffn_hidden, config.d_model)) * 0.02,
            }
        })
    
    params = {
        "tok_embeddings": {"weight": tok_emb},
        "transformer": {
            "layers": layers,
            "rms_final": {"scale": jnp.ones(config.d_model)}
        }
    }
    
    # 🧠 Conditionally initialise the Structured Memory Head
    if getattr(config, "use_memory", False):
        key, subkey = jax.random.split(k_layers)
        params["memory_head"] = init_memory_params(
            subkey,
            d_model=config.d_model,
            num_slots=config.memory_slots,
            mem_dim=config.memory_dim,
        )
    
    return params

# -------------------------------------------------------------------
# MLM Batch Creation
# -------------------------------------------------------------------
def create_mlm_batch(ids, config: BertConfig, mask_prob=0.25, rng_key=None):
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)

    B, T = ids.shape
    rng_key, sub = jax.random.split(rng_key)
    mask_sel = jax.random.uniform(sub, (B, T)) < mask_prob

    input_ids = ids.copy()
    rng_key, sub1, sub2 = jax.random.split(rng_key, 3)
    mask_type = jax.random.uniform(sub1, (B, T))

    mask_mask = mask_sel & (mask_type < 0.8)
    input_ids = jnp.where(mask_mask, config.mask_token_id, input_ids)

    rand_mask = mask_sel & (mask_type >= 0.8) & (mask_type < 0.9)
    rand_tokens = jax.random.randint(sub2, (B, T), 0, config.vocab_size)
    input_ids = jnp.where(rand_mask, rand_tokens, input_ids)

    target_ids = jnp.where(mask_sel, ids, 0)
    return input_ids, target_ids, mask_sel

# -------------------------------------------------------------------
# MLM Loss
# -------------------------------------------------------------------
def mlm_loss(params, input_ids, target_ids, mlm_mask, padding_mask, config: BertConfig, cos, sin, dropout_key):
    if USE_BF16:
        params = cast_to_bf16(params)
    logits = forward(
        params, input_ids, padding_mask,
        config, cos, sin, dropout_key, False
    )
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    vocab_dim = logits.shape[-1]
    one_hot = jax.nn.one_hot(target_ids, vocab_dim)
    token_logp = jnp.sum(one_hot * log_probs, axis=-1)
    masked_logp = token_logp * mlm_mask
    loss = -jnp.sum(masked_logp) / jnp.maximum(jnp.sum(mlm_mask), 1.0)
    
    # Calculate entropy telemetry
    probs = jax.nn.softmax(logits, axis=-1)
    entropy = -jnp.sum(probs * jnp.log(probs + 1e-9), axis=-1)
    mean_entropy = jnp.sum(entropy * mlm_mask) / jnp.maximum(jnp.sum(mlm_mask), 1.0)
    return loss, (mean_entropy, logits)

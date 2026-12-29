"""
Chapter 18: DeepSeekMoE — Fine-Grained Expert Segmentation & Shared Isolation
-----------------------------------------------------------------------------
This script implements a production-grade DeepSeekMoE architecture featuring:
  - 2 Shared Experts (Always active for domain-invariant syntax & formatting)
  - 8 Fine-Grained Routed Experts (Specialized for multi-domain token streams)
  - Top-2 Routing with Softmax Normalization
  - Auxiliary Load-Balancing Loss to prevent expert collapse
  - Standardized 6-Option Menu ([a] through [f])
  - Comprehensive Automated Test Suite (In-Distribution, Router Entropy, Edge Cases)
  - Universal File Logging (plotter.py compatible) & 4 GB VRAM optimization
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import sys
import math
import time
import random
import pickle
import numpy as np
import jax
import jax.numpy as jnp
from functools import partial

import spark_llm as spark_model
from spark_auditor_adv import (
    SparkAuditor,
    FlatTreeCheckpointManager,
    OverfittingDetector,
)

# ==============================================================================
# 1. ARCHITECTURAL CONFIGURATION (4 GB VRAM BOUNDARY)
# ==============================================================================
CONFIG = {
    "d_model": 256,
    "num_layers": 4,
    "num_heads": 4,
    "num_kv_heads": 2,
    "head_dim": 64,
    "num_shared_experts": 2,
    "num_routed_experts": 8,
    "top_k": 2,
    "d_expert": 256,           # Fine-grained expert width
    "seq_len": 128,
    "batch_size": 32,
    "lr": 5e-4,
    "min_lr": 2e-5,
    "warmup_steps": 100,
    "total_steps": 3500,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "eps_rms": 1e-6,
    "aux_loss_weight": 0.01,
    "grokfast_alpha": 0.98,
    "grokfast_lambda": 0.05,
    "adam_b1": 0.9,
    "adam_b2": 0.98,
    "adam_eps": 1e-8,
}

SAVE_DIR = "./checkpoints/deepseek_moe"
LOG_FILE = "deepseek_moe_telemetry.tsv"

# ==============================================================================
# 2. MULTI-DOMAIN TOKENIZER
# ==============================================================================
class CharacterTokenizer:
    def __init__(self):
        chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 +-*:?[]=,.<>_()/"
        self.special_tokens = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
        self.vocab = self.special_tokens + list(chars)
        self.char_to_id = {c: i for i, c in enumerate(self.vocab)}
        self.id_to_char = {i: c for i, c in enumerate(self.vocab)}
        self.vocab_size = len(self.vocab)
        self.pad_id = self.char_to_id["<PAD>"]
        self.bos_id = self.char_to_id["<BOS>"]
        self.eos_id = self.char_to_id["<EOS>"]
        
    def encode(self, text):
        return [self.char_to_id.get(c, self.char_to_id["<UNK>"]) for c in text]
        
    def decode(self, ids):
        out = []
        for i in ids:
            i = int(i)
            if i in (self.pad_id, self.bos_id, self.eos_id):
                continue
            out.append(self.id_to_char.get(i, "?"))
        return "".join(out)

tokenizer = CharacterTokenizer()

# ==============================================================================
# 3. SYNTHETIC MULTI-DOMAIN DATASET GENERATION
# ==============================================================================
WORDS = [
    "deepseek", "mixture", "expert", "spark", "router", "vector", "latent",
    "matrix", "tensor", "kernel", "gradient", "entropy", "linear", "memory",
    "attention", "forward", "backward", "neuron", "layer", "weight", "token"
]

def generate_sample():
    """Generates a sample from one of three distinct computational domains."""
    domain = random.choice(["math", "reverse", "logic"])
    
    if domain == "math":
        op = random.choice(["+", "-", "*"])
        if op == "+":
            if random.random() < 0.25:
                a, b = random.randint(0, 15), random.randint(0, 15)
            else:
                a, b = random.randint(0, 99), random.randint(0, 99)
            ans = a + b
            prompt = f"[MATH] {a:02d}+{b:02d}="
            target = f"{ans:03d}?"
        elif op == "-":
            if random.random() < 0.25:
                a, b = random.randint(0, 15), random.randint(0, 15)
            else:
                a, b = random.randint(0, 99), random.randint(0, 99)
            if a < b:
                a, b = b, a
            ans = a - b
            prompt = f"[MATH] {a:02d}-{b:02d}="
            target = f"{ans:03d}?"
        else:
            a, b = random.randint(0, 12), random.randint(0, 12)
            ans = a * b
            prompt = f"[MATH] {a:02d}*{b:02d}="
            target = f"{ans:03d}?"
            
    elif domain == "reverse":
        if random.random() < 0.40:
            word = random.choice(WORDS)
        else:
            length = random.randint(1, 3) if random.random() < 0.30 else random.randint(1, 10)
            word = "".join(random.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(length))
        prompt = f"[REV] {word}="
        target = f"{word[::-1]}?"
        
    else: # logic / parity
        sub = random.choice(["par", "cmp"])
        if sub == "par":
            num = random.randint(0, 99)
            par = "EVEN" if num % 2 == 0 else "ODD"
            prompt = f"[LOGIC] {num:02d} is "
            target = f"{par}?"
        else:
            if random.random() < 0.15:
                n1 = n2 = random.randint(0, 99)
            else:
                n1, n2 = random.randint(0, 99), random.randint(0, 99)
            cmp_res = "TRUE" if n1 > n2 else "FALSE"
            prompt = f"[LOGIC] {n1:02d}>{n2:02d} is "
            target = f"{cmp_res}?"
            
    return prompt, target

def prepare_batch(num_samples, seq_len):
    x_list, y_list, m_list = [], [], []
    for _ in range(num_samples):
        prompt, target = generate_sample()
        p_ids = tokenizer.encode(prompt)
        t_ids = tokenizer.encode(target)
        seq = p_ids + t_ids
        
        if len(seq) > seq_len:
            seq = seq[:seq_len]
            
        x = np.pad(seq[:-1], (0, seq_len - len(seq) + 1), constant_values=tokenizer.pad_id)[:seq_len]
        y = np.pad(seq[1:],  (0, seq_len - len(seq) + 1), constant_values=tokenizer.pad_id)[:seq_len]
        
        mask = np.zeros(seq_len, dtype=np.float32)
        valid_len = len(seq) - 1
        mask[len(p_ids)-1:valid_len] = 1.0
        
        x_list.append(x)
        y_list.append(y)
        m_list.append(mask)
        
    return np.array(x_list, dtype=np.int32), np.array(y_list, dtype=np.int32), np.array(m_list, dtype=np.float32)

# ==============================================================================
# 4. DEEPSEEKMOE MODEL PRIMITIVES
# ==============================================================================
def init_moe_params(key, config):
    vocab_size = tokenizer.vocab_size
    d_model = config["d_model"]
    num_layers = config["num_layers"]
    num_heads = config["num_heads"]
    num_kv_heads = config["num_kv_heads"]
    head_dim = config["head_dim"]
    n_shared = config["num_shared_experts"]
    n_routed = config["num_routed_experts"]
    d_expert = config["d_expert"]
    
    k_tok, key = jax.random.split(key)
    params = {
        "tok_embeddings": {"weight": jax.random.normal(k_tok, (vocab_size, d_model)) * 0.02},
        "transformer": {
            "layers": [],
            "rms_final": {"scale": jnp.zeros((d_model,), dtype=jnp.float32)},
        }
    }
    
    for _ in range(num_layers):
        k_qkv, k_o, k_router, k_sg, k_su, k_sd, k_rg, k_ru, k_rd, key = jax.random.split(key, 10)
        qkv_dim = (num_heads + 2 * num_kv_heads) * head_dim
        layer = {
            "self_attn": {
                "qkv_proj": jax.random.normal(k_qkv, (d_model, qkv_dim)) * 0.02,
                "o_proj":   jax.random.normal(k_o,   (d_model, d_model)) * 0.02,
            },
            "moe": {
                "router": jax.random.normal(k_router, (d_model, n_routed)) * 0.02,
                # Shared experts: shape (n_shared, d_model, d_expert)
                "shared_gate": jax.random.normal(k_sg, (n_shared, d_model, d_expert)) * 0.02,
                "shared_up":   jax.random.normal(k_su, (n_shared, d_model, d_expert)) * 0.02,
                "shared_down": jax.random.normal(k_sd, (n_shared, d_expert, d_model)) * 0.02,
                # Fine-grained routed experts: shape (n_routed, d_model, d_expert)
                "routed_gate": jax.random.normal(k_rg, (n_routed, d_model, d_expert)) * 0.02,
                "routed_up":   jax.random.normal(k_ru, (n_routed, d_model, d_expert)) * 0.02,
                "routed_down": jax.random.normal(k_rd, (n_routed, d_expert, d_model)) * 0.02,
            },
            "rms_attn": {"scale": jnp.zeros((d_model,), dtype=jnp.float32)},
            "rms_moe":  {"scale": jnp.zeros((d_model,), dtype=jnp.float32)},
        }
        params["transformer"]["layers"].append(layer)
        
    return params

def causal_attention(x, layer_params, config, cos, sin, mask=None):
    B, T, D = x.shape
    num_heads = config["num_heads"]
    num_kv_heads = config["num_kv_heads"]
    head_dim = config["head_dim"]
    
    qkv = x @ layer_params["self_attn"]["qkv_proj"]
    q_end = num_heads * head_dim
    k_end = q_end + num_kv_heads * head_dim
    
    q = qkv[:, :, :q_end].reshape(B, T, num_heads, head_dim).transpose(0, 2, 1, 3)
    k = qkv[:, :, q_end:k_end].reshape(B, T, num_kv_heads, head_dim).transpose(0, 2, 1, 3)
    v = qkv[:, :, k_end:].reshape(B, T, num_kv_heads, head_dim).transpose(0, 2, 1, 3)
    
    q = spark_model.apply_rope(q, cos, sin)
    k = spark_model.apply_rope(k, cos, sin)
    
    k_rep = jnp.repeat(k, num_heads // num_kv_heads, axis=1)
    v_rep = jnp.repeat(v, num_heads // num_kv_heads, axis=1)
    
    scores = (q @ k_rep.transpose(0, 1, 3, 2)) / math.sqrt(head_dim)
    if mask is not None:
        scores = jnp.where(mask, scores, -1e9)
        
    attn_weights = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(scores.dtype)
    out = attn_weights @ v_rep
    return out.transpose(0, 2, 1, 3).reshape(B, T, D) @ layer_params["self_attn"]["o_proj"]

def deepseek_moe_layer(x, moe_params, config):
    """
    Computes DeepSeekMoE forward:
      y = sum_s(E_s(x)) + sum_{r in Top2}(w_r * E_r(x))
    Returns: (output, router_probs, top2_indices)
    """
    n_routed = config["num_routed_experts"]
    top_k = config["top_k"]
    
    # 1. Shared Experts (always active)
    # act_s: (B, T, n_shared, d_expert)
    act_s = spark_model.swish(jnp.einsum('btd,sdh->btsh', x, moe_params["shared_gate"])) * \
            jnp.einsum('btd,sdh->btsh', x, moe_params["shared_up"])
    shared_out = jnp.einsum('btsh,shd->btd', act_s, moe_params["shared_down"])
    
    # 2. Router Gating
    # router_logits: (B, T, n_routed)
    router_logits = x @ moe_params["router"]
    router_probs = jax.nn.softmax(router_logits.astype(jnp.float32), axis=-1)
    
    # 3. Top-K Routing Selection
    topk_vals, topk_idx = jax.lax.top_k(router_logits, top_k)
    topk_weights = jax.nn.softmax(topk_vals.astype(jnp.float32), axis=-1)  # Normalized across top-2
    
    # Expand top-k weights to full routed expert dimension (B, T, n_routed)
    one_hot = jax.nn.one_hot(topk_idx, n_routed)  # (B, T, top_k, n_routed)
    routing_weights = jnp.sum(topk_weights[:, :, :, None] * one_hot, axis=2) # (B, T, n_routed)
    
    # 4. Routed Experts Computation (Vectorized)
    act_r = spark_model.swish(jnp.einsum('btd,edh->bted', x, moe_params["routed_gate"])) * \
            jnp.einsum('btd,edh->bted', x, moe_params["routed_up"])
    routed_expert_out = jnp.einsum('bted,edh->bteh', act_r, moe_params["routed_down"]) # (B, T, n_routed, d_model)
    routed_out = jnp.einsum('bte,bted->btd', routing_weights, routed_expert_out)
    
    total_out = shared_out + routed_out
    return total_out, router_probs, topk_idx

def moe_forward(params, x, config, return_telemetry=False):
    B, T = x.shape
    cos, sin = spark_model.precompute_rope_freqs(T, config["head_dim"])
    causal_mask = jnp.tril(jnp.ones((1, 1, T, T), dtype=bool))
    
    tok_emb = params["tok_embeddings"]["weight"]
    h = jnp.take(tok_emb, x, axis=0)
    
    all_router_probs = []
    all_topk_idx = []
    
    for layer in params["transformer"]["layers"]:
        # Attention sub-block with Pre-RMSNorm
        normed_attn = spark_model.rms_norm(h, layer["rms_attn"]["scale"], config["eps_rms"])
        attn_out = causal_attention(normed_attn, layer, config, cos, sin, causal_mask)
        h = h + attn_out
        
        # DeepSeekMoE sub-block with Pre-RMSNorm
        normed_moe = spark_model.rms_norm(h, layer["rms_moe"]["scale"], config["eps_rms"])
        moe_out, r_probs, r_idx = deepseek_moe_layer(normed_moe, layer["moe"], config)
        h = h + moe_out
        
        all_router_probs.append(r_probs)
        all_topk_idx.append(r_idx)
        
    h = spark_model.rms_norm(h, params["transformer"]["rms_final"]["scale"], config["eps_rms"])
    logits = h @ tok_emb.T
    
    if return_telemetry:
        return logits, all_router_probs, all_topk_idx
    return logits

# ==============================================================================
# 5. LOSS FUNCTION & AUXILIARY LOAD BALANCING
# ==============================================================================
def compute_loss_and_telemetry(params, x, y, mask, config):
    logits, all_r_probs, all_topk_idx = moe_forward(params, x, config, return_telemetry=True)
    
    # 1. Main Language Modeling Cross-Entropy Loss
    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    one_hot = jax.nn.one_hot(y, tokenizer.vocab_size)
    token_loss = -jnp.sum(one_hot * log_probs, axis=-1)
    valid_tokens = jnp.maximum(1.0, jnp.sum(mask))
    task_loss = jnp.sum(token_loss * mask) / valid_tokens
    
    # 2. DeepSeek Auxiliary Load Balancing Loss
    # L_bal = alpha * N_routed * sum_{e=1}^{N_routed} (f_e * P_e)
    # where f_e is the fraction of tokens routed to expert e, and P_e is avg router probability
    n_routed = config["num_routed_experts"]
    total_aux_loss = 0.0
    
    for r_probs, topk_idx in zip(all_r_probs, all_topk_idx):
        # r_probs: (B, T, n_routed)
        # Average probability allocated to expert e
        p_e = jnp.sum(r_probs * mask[:, :, None], axis=(0, 1)) / valid_tokens
        
        # Top-K dispatch frequency: one-hot count of selected tokens
        # topk_idx: (B, T, top_k)
        selected_e = jnp.sum(jax.nn.one_hot(topk_idx, n_routed), axis=2) # (B, T, n_routed)
        f_e = jnp.sum(selected_e * mask[:, :, None], axis=(0, 1)) / (config["top_k"] * valid_tokens)
        
        layer_bal = config["aux_loss_weight"] * n_routed * jnp.sum(f_e * p_e)
        total_aux_loss = total_aux_loss + layer_bal
        
    aux_loss = total_aux_loss / len(all_r_probs)
    total_loss = task_loss + aux_loss
    return total_loss, (task_loss, aux_loss, all_r_probs[-1])

@jax.jit
def train_step(params, opt_state, x, y, mask, lr):
    grad_fn = jax.value_and_grad(
        lambda p: compute_loss_and_telemetry(p, x, y, mask, CONFIG),
        has_aux=True
    )
    (total_loss, (task_loss, aux_loss, last_probs)), grads = grad_fn(params)
    grads, grad_norm = spark_model.clip_grads(grads, CONFIG["max_grad_norm"])
    params, opt_state = spark_model.apply_adamw_update(
        params, grads, opt_state, lr,
        b1=CONFIG["adam_b1"], b2=CONFIG["adam_b2"], eps=CONFIG["adam_eps"],
        weight_decay=CONFIG["weight_decay"],
        grokfast_alpha=CONFIG["grokfast_alpha"],
        grokfast_lambda=CONFIG["grokfast_lambda"]
    )
    return params, opt_state, total_loss, task_loss, aux_loss, grad_norm, last_probs

def generate_greedy(params, prompt_text, max_new_tokens=40):
    seq_len = CONFIG["seq_len"]
    tokens = tokenizer.encode(prompt_text)
    generated = list(tokens)
    
    for _ in range(max_new_tokens):
        cur_len = len(generated)
        if cur_len >= seq_len:
            break
        x = np.pad(generated, (0, seq_len - cur_len), constant_values=tokenizer.pad_id)[None, :]
        logits = moe_forward(params, x, CONFIG, return_telemetry=False)
        next_tok = int(jnp.argmax(logits[0, cur_len - 1]))
        generated.append(next_tok)
        if next_tok == tokenizer.char_to_id["?"]:
            break
            
    return tokenizer.decode(generated[len(tokens):])

# ==============================================================================
# 6. STANDARDIZED AUTOMATED TEST SUITE (OPTION [F])
# ==============================================================================
def run_automated_test_suite(params, config, tokenizer):
    print("\n" + "=" * 70)
    print("  CHAPTER 18: DEEPSEEKMOE ARCHITECTURE — AUTOMATED TEST SUITE")
    print("=" * 70)
    
    # Battery 1: In-Distribution Multi-Domain Evaluation
    print("\n  [Battery 1/4] In-Distribution Multi-Domain Correctness (n=15)")
    b1_cases = [
        # Domain 1: Math
        ("[MATH] 45+28=", "073?"),
        ("[MATH] 89-42=", "047?"),
        ("[MATH] 12*08=", "096?"),
        ("[MATH] 50+50=", "100?"),
        ("[MATH] 75-25=", "050?"),
        # Domain 2: Reverse
        ("[REV] spark=", "kraps?"),
        ("[REV] expert=", "trepxe?"),
        ("[REV] router=", "retuor?"),
        ("[REV] vector=", "rotcev?"),
        ("[REV] latent=", "tnetal?"),
        # Domain 3: Logic / Parity
        ("[LOGIC] 47 is ", "ODD?"),
        ("[LOGIC] 88 is ", "EVEN?"),
        ("[LOGIC] 52>31 is ", "TRUE?"),
        ("[LOGIC] 14>89 is ", "FALSE?"),
        ("[LOGIC] 20 is ", "EVEN?"),
    ]
    b1_correct = 0
    for prompt, expected in b1_cases:
        gen = generate_greedy(params, prompt, max_new_tokens=20)
        match = (gen.strip() == expected.strip())
        if match:
            b1_correct += 1
        status = "PASS" if match else "FAIL"
        print(f"    [{status}] Prompt: {prompt:<20} | Expected: {expected:<10} | Pred: {gen}")
    b1_acc = (b1_correct / len(b1_cases)) * 100.0
    print(f"  -> Battery 1 Exact Match Accuracy: {b1_acc:.1f}% ({b1_correct}/{len(b1_cases)})")

    # Battery 2: Router Entropy & Load Balancing Verification
    print("\n  [Battery 2/4] Router Entropy & Expert Utilization Distribution")
    test_x, test_y, test_m = prepare_batch(100, config["seq_len"])
    logits, all_r_probs, all_topk = moe_forward(params, test_x, config, return_telemetry=True)
    
    # Compute router entropy across final layer
    last_layer_probs = np.array(all_r_probs[-1]) # (B, T, 8)
    mask_expanded = test_m[:, :, None]
    avg_probs = np.sum(last_layer_probs * mask_expanded, axis=(0, 1)) / np.maximum(1.0, np.sum(test_m))
    
    # Shannon Entropy: H = -sum(p * log2(p))
    entropy = -np.sum(avg_probs * np.log2(np.maximum(1e-12, avg_probs)))
    max_entropy = np.log2(config["num_routed_experts"]) # 3.0 bits for 8 experts
    entropy_ratio = entropy / max_entropy
    
    print(f"    Observed Router Entropy: {entropy:.3f} / {max_entropy:.3f} bits ({entropy_ratio*100:.1f}% of theoretical max)")
    print("    Expert Probability Allocation:")
    for idx, p in enumerate(avg_probs):
        print(f"      Expert {idx}: {p*100.0:.1f}% [{'#' * int(p * 50)}]")
        
    selections = np.asarray(all_topk[-1])[np.asarray(test_m, dtype=bool)]
    counts = np.bincount(selections.ravel(), minlength=config["num_routed_experts"])
    expected = int(np.sum(test_m)) * config["top_k"]
    shares = counts / max(expected, 1)
    print(f"    Top-K dispatch counts ({expected} assignments): {counts.tolist()}")
    print(f"    Dispatch shares (%): {np.round(100 * shares, 2).tolist()}")
    coverage = counts.sum() == expected and np.all(counts > 0)
    print(f"    Dispatch coverage: {'PASS' if coverage else 'FAIL'}")
    b2_passed = coverage and (entropy > 1.2) and (np.max(avg_probs) < 0.65)
    print(f"  -> Battery 2 Probability and Dispatch Check: {'PASS' if b2_passed else 'FAIL'} (No Expert Monopoly)")

    # Battery 3: Boundary Edge Cases
    print("\n  [Battery 3/4] Boundary & Minimal Length Edge Cases (n=5)")
    b3_cases = [
        ("[REV] a=", "a?"),
        ("[MATH] 01+00=", "001?"),
        ("[MATH] 09-09=", "000?"),
        ("[LOGIC] 02 is ", "EVEN?"),
        ("[LOGIC] 00>00 is ", "FALSE?"),
    ]
    b3_correct = 0
    for prompt, expected in b3_cases:
        gen = generate_greedy(params, prompt, max_new_tokens=15)
        match = (gen.strip() == expected.strip())
        if match:
            b3_correct += 1
        status = "PASS" if match else "FAIL"
        print(f"    [{status}] Prompt: {prompt:<20} | Expected: {expected:<10} | Pred: {gen}")
    b3_acc = (b3_correct / len(b3_cases)) * 100.0
    print(f"  -> Battery 3 Boundary Accuracy: {b3_acc:.1f}% ({b3_correct}/{len(b3_cases)})")

    # Battery 4: Shared Expert Activation & Domain Isolation Verification
    print("\n  [Battery 4/4] Shared Expert Activity & Non-Degeneracy")
    first_layer = params["transformer"]["layers"][0]["moe"]
    norm_shared_g = float(jnp.linalg.norm(first_layer["shared_gate"]))
    norm_shared_u = float(jnp.linalg.norm(first_layer["shared_up"]))
    norm_shared_d = float(jnp.linalg.norm(first_layer["shared_down"]))
    shared_active = (norm_shared_g > 0.01) and (norm_shared_u > 0.01) and (norm_shared_d > 0.01)
    print(f"    Shared Expert Weight L2 Norms: Gate={norm_shared_g:.4f}, Up={norm_shared_u:.4f}, Down={norm_shared_d:.4f}")
    print(f"  -> Battery 4 Shared Isolation Verification: {'PASS' if shared_active else 'FAIL'}")

    print("\n" + "=" * 70)
    total_acc = (b1_correct + b3_correct) / (len(b1_cases) + len(b3_cases)) * 100.0
    print(f"  OVERALL RESULT: {total_acc:.1f}% EXACT MATCH | ROUTER ENTROPY: {entropy:.2f} BITS")
    print("=" * 70 + "\n")

# ==============================================================================
# 7. INTERACTIVE INFERENCE & PRODUCTION DRIVER
# ==============================================================================
def interactive_mode(params):
    print("\n" + "=" * 65)
    print("  CHAPTER 24: DEEPSEEKMOE INTERACTIVE MULTI-DOMAIN PROMPT ENGINE")
    print("  Prefix queries with domain tags: [MATH], [REV], or [LOGIC]")
    print("  Examples: [MATH] 25+18= | [REV] deepseek= | [LOGIC] 47 is ")
    print("=" * 65)
    while True:
        try:
            line = input("\nQuery > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line.lower() in ("exit", "quit"):
            break
        if not line:
            continue
        # Ensure trailing space if logic
        if not line.endswith("=") and not line.endswith(" "):
            line = line + "="
            
        x_ids = tokenizer.encode(line)
        seq_len = CONFIG["seq_len"]
        x_arr = np.pad(x_ids, (0, seq_len - len(x_ids)), constant_values=tokenizer.pad_id)[None, :]
        logits, all_r_probs, all_topk = moe_forward(params, x_arr, CONFIG, return_telemetry=True)
        
        pred = generate_greedy(params, line)
        routed_last = [int(i) for i in all_topk[-1][0, len(x_ids)-1]]
        print(f"  Generated : {pred}")
        print(f"  Top-2 Routed Experts at Boundary: E{routed_last[0]} & E{routed_last[1]}")

def main():
    print("=" * 65)
    print("  Chapter 18: DeepSeekMoE Fine-Grained Expert Architecture")
    print("=" * 65)
    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    
    choice = input("\nSelect an option [a-f]: ").strip().lower()
    if choice not in ('a', 'b', 'c', 'd', 'e', 'f'):
        print("Invalid choice. Exiting.")
        return
        
    os.makedirs(SAVE_DIR, exist_ok=True)
    ckpt_mgr = FlatTreeCheckpointManager(save_dir=SAVE_DIR, max_checkpoints=3)
    key = jax.random.PRNGKey(42)
    
    if choice in ('d', 'e', 'f'):
        ckpt_best = ckpt_mgr.load_best()
        ckpt_latest = ckpt_mgr.load_latest()
        if ckpt_latest and (not ckpt_best or ckpt_latest.get("step", 0) > ckpt_best.get("step", 0)):
            best_acc_v = ckpt_best.get("metrics", {}).get("full_result_acc", -1.0) if ckpt_best else -1.0
            lat_acc_v = ckpt_latest.get("metrics", {}).get("full_result_acc", -1.0)
            ckpt = ckpt_latest if lat_acc_v >= best_acc_v else ckpt_best
        else:
            ckpt = ckpt_best or ckpt_latest
        if choice == 'd':
            if not ckpt:
                print("No checkpoint found. Initializing model for demonstration...")
                params = init_moe_params(key, CONFIG)
            else:
                params = ckpt["params"]
            interactive_mode(params)
            return
        elif choice == 'e':
            if not ckpt:
                print("No checkpoint found to freeze.")
                return
            out_npz = os.path.join(SAVE_DIR, "deepseek_moe_production.npz")
            flat_tensors = {}
            for idx_l, arr in enumerate(jax.tree_util.tree_leaves(ckpt["params"])):
                flat_tensors[f"param_{idx_l:04d}"] = np.array(jax.device_get(arr))
            np.savez_compressed(out_npz, **flat_tensors)
            print(f"Frozen production asset created at: {out_npz} ({len(flat_tensors)} arrays)")
            return
        elif choice == 'f':
            ckpt = max(filter(None, (ckpt_best, ckpt_latest)),
                       key=lambda item: item['step'], default=None)
            if ckpt is None:
                raise SystemExit("No checkpoint available for evaluation.")
            print(f"Loaded checkpoint from step {ckpt['step']}")
            params = ckpt["params"]
            random.seed(1234)
            run_automated_test_suite(params, CONFIG, tokenizer)
            return

    # Train mode: [a], [b], or [c]
    print("\nGenerating synthetic multi-domain dataset (Math, Reverse, Logic)...")
    x_train, y_train, m_train = prepare_batch(32000, CONFIG["seq_len"])
    x_val, y_val, m_val = prepare_batch(1000, CONFIG["seq_len"])
    print(f"Generated {len(x_train)} training sequences, {len(x_val)} validation sequences.")
    
    params = init_moe_params(key, CONFIG)
    opt_state = spark_model.init_optimizer_state(params)
    start_step = 0
    
    if choice in ('b', 'c'):
        ckpt = ckpt_mgr.load_latest() if choice == 'b' else ckpt_mgr.load_best()
        if ckpt:
            params = ckpt["params"]
            opt_state = spark_model.ensure_grokfast_state(ckpt["opt_state"], params)
            start_step = ckpt.get("step", 0)
            print(f"Resumed from checkpoint step {start_step}")
            
    auditor = SparkAuditor(tokenizer)
    auditor.start_file_log(LOG_FILE, flush_every=10, resume_step=start_step if choice in ('b', 'c') and start_step > 0 else None)
    detector = OverfittingDetector(patience=200)
    best_val_acc = float("-inf")
    best_val_loss = float("inf")
    
    total_steps = CONFIG["total_steps"]
    batch_size = CONFIG["batch_size"]
    
    print("\n" + "=" * 65)
    print(f"  Starting DeepSeekMoE Training ({total_steps} steps)")
    print(f"  Shared Experts: {CONFIG['num_shared_experts']} | Routed: {CONFIG['num_routed_experts']} (Top-{CONFIG['top_k']})")
    print("=" * 65)
    
    t0 = time.time()
    for step in range(start_step, total_steps):
        idx = np.random.randint(0, len(x_train), size=batch_size)
        bx, by, bm = x_train[idx], y_train[idx], m_train[idx]
        
        # Linear Warmup + Cosine Decay
        if step < CONFIG["warmup_steps"]:
            lr = CONFIG["lr"] * (step / max(1, CONFIG["warmup_steps"]))
        else:
            progress = (step - CONFIG["warmup_steps"]) / (total_steps - CONFIG["warmup_steps"])
            lr = CONFIG["min_lr"] + 0.5 * (CONFIG["lr"] - CONFIG["min_lr"]) * (1.0 + math.cos(math.pi * progress))
            
        params, opt_state, tot_loss, task_loss, aux_loss, gn, last_probs = train_step(
            params, opt_state, bx, by, bm, lr
        )
        
        if (step + 1) % 100 == 0:
            v_idx = np.random.randint(0, len(x_val), size=batch_size)
            vx, vy, vm = x_val[v_idx], y_val[v_idx], m_val[v_idx]
            val_loss, (v_task, v_aux, _) = compute_loss_and_telemetry(params, vx, vy, vm, CONFIG)
            
            # Fast validation accuracy on 10 probe cases
            val_corr = 0
            probe_cases = [
                ("[MATH] 15+15=", "030?"), ("[MATH] 80-20=", "060?"), ("[MATH] 06*06=", "036?"),
                ("[REV] spark=", "kraps?"), ("[REV] router=", "retuor?"), ("[REV] tensor=", "rosnet?"),
                ("[LOGIC] 10 is ", "EVEN?"), ("[LOGIC] 13 is ", "ODD?"),
                ("[LOGIC] 40>10 is ", "TRUE?"), ("[LOGIC] 12>90 is ", "FALSE?")
            ]
            for p, exp in probe_cases:
                pred = generate_greedy(params, p, max_new_tokens=15)
                if pred.strip() == exp.strip():
                    val_corr += 1
            val_acc = (val_corr / len(probe_cases)) * 100.0
            
            elapsed = time.time() - t0
            time_fmt = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            print(f"Step {step+1:5d}/{total_steps} | Loss: {tot_loss:.4f} (Task:{task_loss:.4f}, Aux:{aux_loss:.4f}) | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}% | gn: {gn:.2f} | lr: {lr:.2e} [{time_fmt}]")
            
            auditor.log_event(step+1, loss=float(tot_loss), val=float(val_loss), em=float(val_acc))
            is_best = (val_acc > best_val_acc) or (val_acc == best_val_acc and float(val_loss) < best_val_loss)
            if is_best:
                best_val_acc = val_acc
                best_val_loss = float(val_loss)
            ckpt_mgr.save(params, opt_state, step+1, metrics={"accuracy": val_acc, "loss": float(val_loss), "full_result_acc": val_acc}, is_best=is_best, detector_ref=detector)
            
            should_stop, stop_msg = detector(val_acc)
            if should_stop:
                print(f"Early stopping triggered at step {step+1}: {stop_msg}")
                break

if __name__ == "__main__":
    main()


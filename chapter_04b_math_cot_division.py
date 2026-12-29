#!/usr/bin/env python3
"""
chapter_04b_math_cot_division.py
Advanced Multi-Digit Long Division with Chain-of-Thought (CoT) Scratchpad Unrolling.
Companion demonstration for Chapter 4 §4.5 Tier 2 Laboratory Challenge.

Features:
- 3-digit dividends with 1- and 2-digit divisors (e.g. 125 ÷ 04).
- Multi-step quotient extraction and remainder arithmetic.
- Repeating decimal cycle bounding to 4 decimal places (02d.4f).
- Standard 6-Option Interactive Menu ([a] through [f]).
- Full Automated Test Suite (Battery 1-4).
- SparkAuditor & OverfittingDetector integration with auto-pruning CheckpointManager.
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import sys
import random
import math
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

# Ensure root is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import spark_llm as spark_model
spark_model.USE_BF16 = False

from spark_auditor_adv import SparkAuditor, CheckpointManager, OverfittingDetector

# ====================================================================
# 1. TOKENIZER & CONFIGURATION
# ====================================================================
class MathCharTokenizer:
    def __init__(self):
        chars = "0123456789+-*=÷. ?,"
        self.char_to_id = {c: i for i, c in enumerate(chars)}
        self.id_to_char = {i: c for c, i in self.char_to_id.items()}
        self.eos_id = self.char_to_id['?']
        self.vocab_size = len(self.char_to_id)

    def encode(self, text):
        return [self.char_to_id.get(c, 0) for c in text]

    def decode(self, ids):
        return ''.join(self.id_to_char.get(int(i), '?') for i in ids)

tokenizer = MathCharTokenizer()

spark_model.CONFIG.update({
    "d_model": 512,
    "num_layers": 8,
    "num_heads": 8,
    "num_kv_heads": 8,
    "ffn_hidden": 1280,
    "seq_len": 256,
    "vocab_size": tokenizer.vocab_size,
    "lr": 3e-4,
    "batch_size": 64,
    "chunk_size": 20,
    "max_grad_norm": 1.0,
    "weight_decay": 0.01,
    "dropout_rate": 0.1,
    "warmup_steps": 500,
    "grokfast_alpha": 0.98,
    "grokfast_lambda": 2.0,
})
model_config = spark_model.CONFIG

@dataclass(frozen=True)
class TrainingConfig:
    total_steps: int = 5000
    eval_interval: int = 100
    save_dir: str = "checkpoints/chapter04b_math_division"

# ====================================================================
# 2. DATA GENERATION & LONG DIVISION SCRATCHPAD
# ====================================================================
def generate_division_pair(a, b, max_decimals=4):
    """
    Generates a structured long division Chain-of-Thought trace.
    Example:
      125÷04 = 4*30=120,125-120=5,4*1=4,5-4=1,4*2=8,10-8=2,4*5=20,20-20=0,31.2500?
    """
    if b == 0:
        b = 1
    
    quotient = a / b
    parts = f"{quotient:.{max_decimals + 1}f}".split(".")
    fmt_target = f"{int(parts[0]):02d}.{parts[1][:max_decimals]}"
    
    q0 = a // b
    r0 = a % b
    prod0 = b * q0
    
    cot_steps = [f"{b}*{q0}={prod0}", f"{a}-{prod0}={r0}"]
    
    curr_r = r0
    if curr_r > 0:
        seen_remainders = {}
        for d_idx in range(max_decimals):
            curr_val = curr_r * 10
            q_digit = curr_val // b
            prod_digit = b * q_digit
            curr_r = curr_val % b
            cot_steps.append(f"{b}*{q_digit}={prod_digit}")
            cot_steps.append(f"{curr_val}-{prod_digit}={curr_r}")
            if curr_r == 0:
                break
    
    cot_str = ",".join(cot_steps)
    inp = f"{a:03d}÷{b:02d}=?"
    out = f"{cot_str},{fmt_target}?"
    return inp, out

def generate_division_dataset(num_samples=10000, max_decimals=4):
    pairs = []
    rng = random.Random(42)
    for _ in range(num_samples):
        # 70% 3-digit / 1-to-2-digit, 30% clean whole divisions & edge cases
        r = rng.random()
        if r < 0.70:
            a = rng.randint(100, 999)
            b = rng.randint(2, 25)
        elif r < 0.90:
            b = rng.randint(2, 20)
            mult = rng.randint(5, 50)
            a = b * mult
        else:
            # Edge cases: small single-digit or exact divisors
            a = rng.randint(1, 99)
            b = rng.randint(1, 12)
        pairs.append(generate_division_pair(a, b, max_decimals=max_decimals))
    return pairs

def prepare_arrays(pairs, seq_len):
    all_x = []
    all_y = []
    all_m = []
    for inp, out in pairs:
        full = inp + out
        tokens = tokenizer.encode(full)
        if len(tokens) > seq_len:
            tokens = tokens[:seq_len]
        
        # Mask out input prompt
        prompt_len = len(tokenizer.encode(inp))
        x = np.pad(tokens[:-1], (0, seq_len - len(tokens) + 1), constant_values=tokenizer.char_to_id[' '])
        y = np.pad(tokens[1:], (0, seq_len - len(tokens) + 1), constant_values=tokenizer.char_to_id[' '])
        
        mask = np.zeros(seq_len, dtype=np.float32)
        valid_len = len(tokens) - 1
        mask[prompt_len-1:valid_len] = 1.0
        
        all_x.append(x[:seq_len])
        all_y.append(y[:seq_len])
        all_m.append(mask[:seq_len])
        
    return np.array(all_x, dtype=np.int32), np.array(all_y, dtype=np.int32), np.array(all_m, dtype=np.float32)

# ====================================================================
# 3. LOSS, JIT TRAIN STEP & INFERENCE
# ====================================================================
def forward_pass(params, x):
    num_heads = model_config["num_heads"]
    num_kv_heads = model_config["num_kv_heads"]
    head_dim = model_config["d_model"] // num_heads
    eps_rms = model_config.get("eps_rms", 1e-6)
    return spark_model.forward(params, x, x.shape[1], num_heads, num_kv_heads, head_dim, eps_rms, False)

def compute_loss(params, x, y, mask):
    logits = forward_pass(params, x)
    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    one_hot = jax.nn.one_hot(y, tokenizer.vocab_size)
    token_loss = -jnp.sum(one_hot * log_probs, axis=-1)
    return jnp.sum(token_loss * mask) / jnp.maximum(1.0, jnp.sum(mask))

@jax.jit
def train_step(params, opt_state, x, y, mask, lr):
    loss_and_grad_fn = jax.value_and_grad(compute_loss)
    loss, grads = loss_and_grad_fn(params, x, y, mask)
    grads, grad_norm = spark_model.clip_grads(grads, model_config["max_grad_norm"])
    params, opt_state = spark_model.apply_adamw_update(
        params, grads, opt_state, lr,
        model_config["adam_b1"], model_config["adam_b2"], model_config["adam_eps"],
        model_config["weight_decay"],
        grokfast_alpha=model_config["grokfast_alpha"],
        grokfast_lambda=model_config["grokfast_lambda"]
    )
    return params, opt_state, loss, grad_norm

def generate_greedy(params, prompt_text, max_new_tokens=180):
    seq_len = model_config["seq_len"]
    tokens = tokenizer.encode(prompt_text)
    
    generated = list(tokens)
    for _ in range(max_new_tokens):
        cur_len = len(generated)
        if cur_len >= seq_len:
            break
        x = np.pad(generated, (0, seq_len - cur_len), constant_values=tokenizer.char_to_id[' '])[None, :]
        logits = forward_pass(params, x)
        next_tok = int(jnp.argmax(logits[0, cur_len - 1]))
        generated.append(next_tok)
        if next_tok == tokenizer.char_to_id['?']:
            break
            
    return tokenizer.decode(generated[len(tokens):])

# ====================================================================
# 4. AUTOMATED TEST SUITE (OPTION [F])
# ====================================================================
def run_automated_test_suite(params, config, tokenizer):
    print("\n" + "=" * 70)
    print("  CHAPTER 4B: MULTI-DIGIT LONG DIVISION COT — AUTOMATED TEST SUITE")
    print("=" * 70)
    
    # Battery 1: In-Distribution 3-Digit Divisions
    print("\n  [Battery 1/4] In-Distribution 3-Digit Divisions (n=20)")
    b1_cases = [
        (125, 4), (250, 8), (480, 12), (720, 15), (999, 9),
        (500, 16), (324, 6), (812, 4), (645, 5), (144, 12),
        (375, 25), (625, 25), (800, 32), (950, 10), (105, 5),
        (216, 6), (343, 7), (512, 8), (729, 9), (900, 30)
    ]
    b1_correct = 0
    for a, b in b1_cases:
        inp = f"{a:03d}÷{b:02d}=?"
        _, expected_out = generate_division_pair(a, b)
        expected_ans = expected_out.split(",")[-1].replace("?", "").strip()
        gen = generate_greedy(params, inp)
        pred_ans = gen.split(",")[-1].replace("?", "").strip() if "," in gen else gen.strip()
        match = (pred_ans == expected_ans)
        if match:
            b1_correct += 1
        status = "PASS" if match else "FAIL"
        print(f"    [{status}] {a:03d} ÷ {b:02d} | Expected: {expected_ans} | Pred: {pred_ans}")
        
    b1_acc = 100.0 * b1_correct / len(b1_cases)
    print(f"  -> Battery 1 Exact Match Accuracy: {b1_acc:.1f}% ({b1_correct}/{len(b1_cases)})")

    # Battery 2: Clean Whole Divisions (No Remainder)
    print("\n  [Battery 2/4] Clean Whole Number Divisions (n=10)")
    b2_cases = [(200, 5), (300, 10), (450, 15), (600, 20), (840, 12),
                (120, 4), (180, 6), (240, 8), (360, 9), (720, 8)]
    b2_correct = 0
    for a, b in b2_cases:
        inp = f"{a:03d}÷{b:02d}=?"
        _, expected_out = generate_division_pair(a, b)
        expected_ans = expected_out.split(",")[-1].replace("?", "").strip()
        gen = generate_greedy(params, inp)
        pred_ans = gen.split(",")[-1].replace("?", "").strip() if "," in gen else gen.strip()
        match = (pred_ans == expected_ans)
        if match:
            b2_correct += 1
        status = "PASS" if match else "FAIL"
        print(f"    [{status}] {a:03d} ÷ {b:02d} | Expected: {expected_ans} | Pred: {pred_ans}")
    b2_acc = 100.0 * b2_correct / len(b2_cases)
    print(f"  -> Battery 2 Exact Match Accuracy: {b2_acc:.1f}% ({b2_correct}/{len(b2_cases)})")

    # Battery 3: Non-Terminating Repeating Decimals (100 ÷ 3, 200 ÷ 7, etc.)
    print("\n  [Battery 3/4] Repeating Decimal Unrolling (n=5)")
    b3_cases = [(100, 3), (200, 7), (100, 6), (500, 9), (700, 11)]
    b3_correct = 0
    for a, b in b3_cases:
        inp = f"{a:03d}÷{b:02d}=?"
        _, expected_out = generate_division_pair(a, b)
        expected_ans = expected_out.split(",")[-1].replace("?", "").strip()
        gen = generate_greedy(params, inp)
        pred_ans = gen.split(",")[-1].replace("?", "").strip() if "," in gen else gen.strip()
        match = (pred_ans == expected_ans)
        if match:
            b3_correct += 1
        status = "PASS" if match else "FAIL"
        print(f"    [{status}] {a:03d} ÷ {b:02d} | Expected: {expected_ans} | Pred: {pred_ans}")
    b3_acc = 100.0 * b3_correct / len(b3_cases)
    print(f"  -> Battery 3 Exact Match Accuracy: {b3_acc:.1f}% ({b3_correct}/{len(b3_cases)})")

    # Battery 4: Single-Digit Boundary Edge Cases (01 ÷ 02, 09 ÷ 03)
    print("\n  [Battery 4/4] Single-Digit Boundary Cases (n=5)")
    b4_cases = [(1, 2), (9, 3), (4, 5), (8, 2), (7, 8)]
    b4_correct = 0
    for a, b in b4_cases:
        inp = f"{a:03d}÷{b:02d}=?"
        _, expected_out = generate_division_pair(a, b)
        expected_ans = expected_out.split(",")[-1].replace("?", "").strip()
        gen = generate_greedy(params, inp)
        pred_ans = gen.split(",")[-1].replace("?", "").strip() if "," in gen else gen.strip()
        match = (pred_ans == expected_ans)
        if match:
            b4_correct += 1
        status = "PASS" if match else "FAIL"
        print(f"    [{status}] {a:03d} ÷ {b:02d} | Expected: {expected_ans} | Pred: {pred_ans}")
    b4_acc = 100.0 * b4_correct / len(b4_cases)
    print(f"  -> Battery 4 Exact Match Accuracy: {b4_acc:.1f}% ({b4_correct}/{len(b4_cases)})")

    print("\n" + "=" * 70)
    total_acc = (b1_correct + b2_correct + b3_correct + b4_correct) / (len(b1_cases) + len(b2_cases) + len(b3_cases) + len(b4_cases)) * 100.0
    print(f"  OVERALL RESULT: {total_acc:.1f}% COMBINED EXACT MATCH")
    print("=" * 70 + "\n")

# ====================================================================
# 5. STANDALONE INTERACTIVE & TRAINING DRIVER
# ====================================================================
def interactive_loop(params):
    print("\n" + "=" * 60)
    print("  CHAPTER 4B: INTERACTIVE 3-DIGIT LONG DIVISION INFERENCE")
    print("  Enter division equations like: 125/4 or 500/16 (or 'exit')")
    print("=" * 60)
    while True:
        try:
            line = input("\nQuery (e.g. 125/4) > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line.lower() in ("exit", "quit"):
            break
        if not line:
            continue
        line = line.replace("÷", "/")
        if "/" not in line:
            print("Please format query as dividend/divisor (e.g. 125/4)")
            continue
        try:
            parts = line.split("/")
            a, b = int(parts[0]), int(parts[1])
            prompt = f"{a:03d}÷{b:02d}=?"
            pred = generate_greedy(params, prompt)
            print(f"  Prompt : {prompt}")
            print(f"  Output : {pred}")
        except Exception as e:
            print(f"Error parsing query: {e}")

def main():
    print("=" * 60)
    print("  Chapter 4B: Multi-Digit Long Division CoT Engine")
    print("=" * 60)
    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    
    choice = input("\nSelect an option [a-f]: ").strip().lower()
    
    save_dir = "checkpoints/chapter04b_math_division"
    os.makedirs(save_dir, exist_ok=True)
    ckpt_mgr = CheckpointManager(save_dir, max_checkpoints=3)
    
    key = jax.random.PRNGKey(42)
    cos, sin = spark_model.precompute_rope_freqs(
        model_config["seq_len"], model_config["d_model"] // model_config["num_heads"]
    )
    
    if choice in ('b', 'c', 'd', 'e', 'f'):
        ckpt = ckpt_mgr.load_best() if choice in ('c', 'e') else ckpt_mgr.load_latest()
        if not ckpt:
            ckpt = ckpt_mgr.load_best() if choice == 'b' else ckpt_mgr.load_latest()
        
        if choice == 'd':
            if not ckpt:
                print("No checkpoint found. Initializing random model for demo...")
                params = spark_model.init_params(key, tokenizer.vocab_size, model_config["d_model"],
                                                 model_config["num_layers"], model_config["num_heads"],
                                                 model_config["num_kv_heads"])
            else:
                params = ckpt["params"]
                print(f"Loaded checkpoint from step {ckpt['step']}")
            interactive_loop(params)
            return
            
        elif choice == 'e':
            out_npz = os.path.join(save_dir, "frozen_production_model.npz")
            legacy_pkl = os.path.join(save_dir, "best_checkpoint.pkl")
            if ckpt is not None:
                flat = {}
                for i, arr in enumerate(jax.tree_util.tree_leaves(ckpt["params"])):
                    flat[f"param_{i:04d}"] = np.asarray(jax.device_get(arr))
                np.savez_compressed(out_npz, **flat)
                print(f"Exported frozen model ({len(flat)} arrays) to {out_npz}")
            elif os.path.exists(legacy_pkl):
                auditor = SparkAuditor(tokenizer)
                auditor.freeze_to_production_asset(legacy_pkl, out_npz)
                print(f"Exported frozen model to {out_npz}")
            else:
                sys.exit("Error: No checkpoint found to freeze.")
            return
            
        elif choice == 'f':
            if not ckpt:
                print("No checkpoint found. Running test suite with random parameters to verify battery mechanics...")
                params = spark_model.init_params(key, tokenizer.vocab_size, model_config["d_model"],
                                                 model_config["num_layers"], model_config["num_heads"],
                                                 model_config["num_kv_heads"])
            else:
                params = ckpt["params"]
                print(f"Loaded checkpoint from step {ckpt['step']}")
            run_automated_test_suite(params, model_config, tokenizer)
            return

    # Train mode: [a], [b], or [c]
    print("\nPreparing synthetic 3-digit long division dataset...")
    pairs = generate_division_dataset(num_samples=12000)
    val_pairs = generate_division_dataset(num_samples=500)
    
    x_train, y_train, m_train = prepare_arrays(pairs, model_config["seq_len"])
    x_val, y_val, m_val = prepare_arrays(val_pairs, model_config["seq_len"])
    print(f"Generated {len(x_train)} training sequences, {len(x_val)} validation sequences.")
    
    params = spark_model.init_params(key, tokenizer.vocab_size, model_config["d_model"],
                                     model_config["num_layers"], model_config["num_heads"],
                                     model_config["num_kv_heads"])
    opt_state = spark_model.init_optimizer_state(params)
    start_step = 0
    best_val_acc = -1.0
    
    if choice in ('b', 'c'):
        ckpt = ckpt_mgr.load_latest() if choice == 'b' else ckpt_mgr.load_best()
        if ckpt:
            params = ckpt["params"]
            opt_state = spark_model.ensure_grokfast_state(ckpt["opt_state"], params)
            start_step = ckpt["step"]
            best_val_acc = float(ckpt.get("metrics", {}).get("full_result_acc", -1.0))
            print(f"Resumed from step {start_step}")
            
    auditor = SparkAuditor(tokenizer)
    auditor.start_file_log(os.path.join(save_dir, "division_cot.log"), flush_every=10, resume_step=start_step)
    detector = OverfittingDetector(patience=150)
    
    total_steps = TrainingConfig.total_steps
    batch_size = model_config["batch_size"]
    
    print("\n" + "=" * 60)
    print(f"  Starting Multi-Digit Long Division Training ({total_steps} steps)")
    print("=" * 60)
    
    t0 = time.time()
    for step in range(start_step, total_steps):
        idx = np.random.randint(0, len(x_train), size=batch_size)
        bx, by, bm = x_train[idx], y_train[idx], m_train[idx]
        
        # Linear warmup then cosine decay
        if step < model_config["warmup_steps"]:
            lr = model_config["lr"] * (step / max(1, model_config["warmup_steps"]))
        else:
            progress = (step - model_config["warmup_steps"]) / (total_steps - model_config["warmup_steps"])
            lr = 1e-5 + 0.5 * (model_config["lr"] - 1e-5) * (1.0 + math.cos(math.pi * progress))
            
        params, opt_state, loss, gn = train_step(params, opt_state, bx, by, bm, lr)
        
        if (step + 1) % 100 == 0:
            v_idx = np.random.randint(0, len(x_val), size=batch_size)
            val_loss = compute_loss(params, x_val[v_idx], y_val[v_idx], m_val[v_idx])
            
            # Probe accuracy on validation samples
            val_corr = 0
            for va, vb in [(125, 4), (250, 8), (480, 12), (999, 9), (100, 3)]:
                v_inp = f"{va:03d}÷{vb:02d}=?"
                _, v_exp = generate_division_pair(va, vb)
                v_ans = v_exp.split(",")[-1].replace("?", "").strip()
                v_gen = generate_greedy(params, v_inp, max_new_tokens=100)
                v_pred = v_gen.split(",")[-1].replace("?", "").strip() if "," in v_gen else v_gen.strip()
                if v_pred == v_ans:
                    val_corr += 1
            val_acc = (val_corr / 5.0) * 100.0
            
            elapsed = time.time() - t0
            time_fmt = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            print(f"Step {step+1:5d}/{total_steps} | Loss: {loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}% | gn: {gn:.2f} | lr: {lr:.2e} [{time_fmt}]")
            
            auditor.log_event(step+1, loss=float(loss), val=float(val_loss), em=float(val_acc), lr=float(lr))
            auditor.flush_log()
            is_best = val_acc > best_val_acc
            if is_best:
                best_val_acc = val_acc
            ckpt_mgr.save(params, opt_state, step+1, metrics={"full_result_acc": val_acc}, is_best=is_best, detector_ref=detector)
            should_stop, stop_msg = detector(val_acc)
            if should_stop:
                print(f"Early stopping triggered at step {step+1}: {stop_msg}")
                break

if __name__ == "__main__":
    main()

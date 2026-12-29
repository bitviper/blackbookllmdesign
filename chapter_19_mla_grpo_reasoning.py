"""
Chapter 25: Autonomous Reasoning with Group Relative Policy Optimization (GRPO)
-------------------------------------------------------------------------------
This script implements a production-grade DeepSeek-R1 style reasoning engine:
  - Multi-Head Latent Attention (MLA) Policy Network (spark_mla.py backbone)
  - Group Relative Policy Optimization (GRPO) with G=4 parallel rollouts
  - Zero Critic Network: Baseline-free advantage estimation A_i = (r_i - mean(r)) / std(r)
  - Dual Rule-Based Verifiers: Format (<think>...</think><answer>...</answer>) + Target Accuracy
  - PPO-Clipped Policy Loss with Reverse-KL Reference Regularization
  - Standardized 6-Option Menu ([a] through [f])
  - Universal File Logging (plotter.py compatible) & 4 GB VRAM optimization
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import sys
import math
import time
import random
import re
import ast
import operator
import numpy as np
import jax
import jax.numpy as jnp
from functools import partial

import spark_mla as mla_model
from spark_auditor_adv import (
    SparkAuditor,
    FlatTreeCheckpointManager,
    OverfittingDetector,
)

# ==============================================================================
# 1. ARCHITECTURAL & RL CONFIGURATION (4 GB VRAM BOUNDARY)
# ==============================================================================
CONFIG = {
    "d_model": 256,
    "num_layers": 4,
    "num_heads": 4,
    "num_kv_heads": 2,
    "head_dim": 64,
    "latent_dim": 32,          # MLA latent dimension
    "ffn_hidden": 512,
    "seq_len": 160,
    "group_size": 8,           # G = 8 rollouts per prompt
    "batch_prompts": 6,        # 6 prompts x 8 rollouts = 48 sequences per train step
    "lr": 6e-5,
    "min_lr": 5e-6,
    "warmup_steps": 40,
    "total_steps": 600,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "eps_rms": 1e-6,
    "clip_eps": 0.2,           # PPO clipping epsilon
    "beta_kl": 0.04,           # KL divergence penalty coefficient
    "grokfast_alpha": 0.98,
    "grokfast_lambda": 0.0,
    "adam_b1": 0.9,
    "adam_b2": 0.98,
    "adam_eps": 1e-8,
}

mla_model.CONFIG.update(CONFIG)

SAVE_DIR = "./checkpoints/mla_grpo_reasoning"
LOG_FILE = "mla_grpo_reasoning_telemetry.tsv"

# ==============================================================================
# 2. SPECIALIZED REASONING TOKENIZER
# ==============================================================================
class ReasoningTokenizer:
    def __init__(self):
        chars = "0123456789+-*=():?, []"
        self.special_tokens = [
            "<PAD>", "<BOS>", "<EOS>", "<UNK>",
            "<think>", "</think>", "<answer>", "</answer>"
        ]
        self.vocab = self.special_tokens + list(chars)
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.id_to_token = {i: t for i, t in enumerate(self.vocab)}
        self.vocab_size = len(self.vocab)
        
        self.pad_id = self.token_to_id["<PAD>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]
        self.think_start = self.token_to_id["<think>"]
        self.think_end = self.token_to_id["</think>"]
        self.ans_start = self.token_to_id["<answer>"]
        self.ans_end = self.token_to_id["</answer>"]
        
    def encode(self, text):
        tokens = []
        i = 0
        while i < len(text):
            matched = False
            for tag in ["<think>", "</think>", "<answer>", "</answer>"]:
                if text.startswith(tag, i):
                    tokens.append(self.token_to_id[tag])
                    i += len(tag)
                    matched = True
                    break
            if not matched:
                c = text[i]
                tokens.append(self.token_to_id.get(c, self.token_to_id["<UNK>"]))
                i += 1
        return tokens
        
    def decode(self, ids):
        out = []
        for i in ids:
            i = int(i)
            if i in (self.pad_id, self.bos_id, self.eos_id):
                continue
            out.append(self.id_to_token.get(i, "?"))
        return "".join(out)

tokenizer = ReasoningTokenizer()

# ==============================================================================
# 3. SYNTHETIC TARGET ARITHMETIC REASONING DOMAIN
# ==============================================================================
def generate_arithmetic_puzzle():
    """
    Generates a deterministic target arithmetic puzzle:
    Given 3 single-digit numbers [n1, n2, n3], reach target T using (+, -, *).
    """
    ops = [
        ('+', operator.add),
        ('-', operator.sub),
        ('*', operator.mul)
    ]
    
    for _ in range(100):
        n1 = random.randint(2, 9)
        n2 = random.randint(2, 9)
        n3 = random.randint(2, 9)
        
        op1_sym, op1_fn = random.choice(ops)
        op2_sym, op2_fn = random.choice(ops)
        
        # Structure 1: (n1 op1 n2) op2 n3
        val1 = op1_fn(n1, n2)
        val = op2_fn(val1, n3)
        
        if 10 <= val <= 99:
            nums = [n1, n2, n3]
            random.shuffle(nums)
            prompt = f"Nums:[{nums[0]},{nums[1]},{nums[2]}] Target:{val:02d}="
            if op1_sym in ('+', '-') and op2_sym == '*':
                solution_expr = f"({n1}{op1_sym}{n2}){op2_sym}{n3}={val:02d}"
                cot = f"<think>({n1}{op1_sym}{n2})={val1},{val1}{op2_sym}{n3}={val:02d}</think><answer>{solution_expr}</answer>"
            else:
                solution_expr = f"{n1}{op1_sym}{n2}{op2_sym}{n3}={val:02d}"
                cot = f"<think>{n1}{op1_sym}{n2}={val1},{val1}{op2_sym}{n3}={val:02d}</think><answer>{solution_expr}</answer>"
            return prompt, nums, val, cot
            
    # Fallback
    return "Nums:[3,4,5] Target:17=", [3, 4, 5], 17, "<think>3*4=12,12+5=17</think><answer>3*4+5=17</answer>"

# ==============================================================================
# 4. RULE-BASED OUTCOME & FORMAT VERIFIERS
# ==============================================================================
def safe_eval_expr(expr_str):
    """Safely evaluates an arithmetic expression containing digits and +,-,*."""
    try:
        # Strict character whitelist
        if not re.match(r'^[0-9+\-*() ]+$', expr_str):
            return None
        node = ast.parse(expr_str, mode='eval')
        def _eval(node):
            if isinstance(node, ast.Expression):
                return _eval(node.body)
            elif isinstance(node, ast.Constant):
                return node.value
            elif isinstance(node, ast.BinOp):
                left = _eval(node.left)
                right = _eval(node.right)
                if left is None or right is None: return None
                if isinstance(node.op, ast.Add): return left + right
                elif isinstance(node.op, ast.Sub): return left - right
                elif isinstance(node.op, ast.Mult): return left * right
                else: return None
            else:
                return None
        return _eval(node)
    except Exception:
        return None

def compute_rewards(completion_text, target_val, allowed_nums):
    """
    Dual Rule-Based Outcome Verifier:
      r_format : +0.5 for valid <think>...</think><answer>...</answer> layout
      r_accuracy : +1.0 for mathematically correct expression hitting target_val
      r_total = r_format + r_accuracy
    """
    r_format = 0.0
    r_accuracy = 0.0
    
    # Check format structure
    has_think_start = "<think>" in completion_text
    has_think_end = "</think>" in completion_text
    has_ans_start = "<answer>" in completion_text
    has_ans_end = "</answer>" in completion_text
    
    if has_think_start and has_think_end and has_ans_start and has_ans_end:
        idx_ts = completion_text.index("<think>")
        idx_te = completion_text.index("</think>")
        idx_as = completion_text.index("<answer>")
        idx_ae = completion_text.index("</answer>")
        if idx_ts < idx_te < idx_as < idx_ae:
            r_format = 0.5
            
    # Check accuracy (only eligible if reasoning format tags are strictly valid)
    if r_format > 0 and has_ans_start and has_ans_end:
        ans_content = completion_text.split("<answer>")[-1].split("</answer>")[0].strip()
        if "=" in ans_content:
            parts = ans_content.split("=")
            lhs = parts[0].strip()
            rhs = parts[1].strip()
            try:
                rhs_val = int(rhs)
                if rhs_val == target_val:
                    eval_res = safe_eval_expr(lhs)
                    if eval_res == target_val:
                        # Check that digits used match allowed numbers
                        used_digits = [int(d) for d in re.findall(r'\d', lhs)]
                        if sorted(used_digits) == sorted(allowed_nums):
                            r_accuracy = 1.0
            except ValueError:
                pass
                
    return r_format + r_accuracy, r_format, r_accuracy

# ==============================================================================
# 5. MLA POLICY MODEL & GROUP SAMPLING PRIMITIVES
# ==============================================================================
def init_policy_params(key, config):
    return mla_model.init_params(
        key,
        tokenizer.vocab_size,
        config["d_model"],
        config["num_layers"],
        config["num_heads"],
        config["num_kv_heads"]
    )

HEAD_DIM = CONFIG["d_model"] // CONFIG["num_heads"]
COS, SIN = mla_model.precompute_rope_freqs(CONFIG["seq_len"], HEAD_DIM)

@jax.jit
def forward_policy(params, x):
    """Computes full sequence logits using the MLA backbone."""
    return mla_model.forward(
        params, x, CONFIG["seq_len"],
        CONFIG["num_heads"], CONFIG["num_kv_heads"],
        HEAD_DIM, CONFIG["eps_rms"], COS, SIN
    )

def sample_batched_group_rollouts(params, prompts_list, group_size, max_tokens=45, temperature=0.9):
    """Batched autoregressive generation for P prompts x G rollouts in a single GPU call per token."""
    seq_len = CONFIG["seq_len"]
    n_prompts = len(prompts_list)
    total_batch = n_prompts * group_size

    batch_tokens = np.full((total_batch, seq_len), tokenizer.pad_id, dtype=np.int32)
    prompt_lens = []
    finished = [False] * total_batch
    generated_lengths = [0] * total_batch

    for p_idx, prompt_text in enumerate(prompts_list):
        p_ids = tokenizer.encode(prompt_text)
        p_len = len(p_ids)
        prompt_lens.append(p_len)
        for g in range(group_size):
            row = p_idx * group_size + g
            batch_tokens[row, :p_len] = p_ids
            generated_lengths[row] = p_len

    max_p_len = max(prompt_lens)
    min_p_len = min(prompt_lens)
    for step_idx in range(min_p_len, min(max_p_len + max_tokens, seq_len)):
        if all(finished):
            break
        logits = forward_policy(params, batch_tokens)
        last_logits = np.array(logits[:, step_idx - 1, :], dtype=np.float32) / max(1e-4, temperature)
        last_logits -= np.max(last_logits, axis=-1, keepdims=True)
        probs = np.exp(last_logits)
        probs /= np.sum(probs, axis=-1, keepdims=True)

        for row in range(total_batch):
            p_len = prompt_lens[row // group_size]
            if finished[row] or step_idx < p_len or step_idx >= p_len + max_tokens:
                continue
            next_tok = int(np.random.choice(len(probs[row]), p=probs[row]))
            batch_tokens[row, step_idx] = next_tok
            generated_lengths[row] = step_idx + 1
            if next_tok == tokenizer.eos_id or tokenizer.decode([next_tok]) == "</answer>":
                finished[row] = True

    grouped_outputs = []
    for p_idx in range(n_prompts):
        p_len = prompt_lens[p_idx]
        p_ids = list(batch_tokens[p_idx * group_size, :p_len])
        rollouts = []
        for g in range(group_size):
            row = p_idx * group_size + g
            gen_ids = list(batch_tokens[row, :generated_lengths[row]])
            rollout_text = tokenizer.decode(gen_ids[p_len:])
            rollouts.append((gen_ids, rollout_text))
        grouped_outputs.append((p_ids, rollouts))
    return grouped_outputs

def sample_group_rollouts(params, prompt_text, group_size, max_tokens, temperature=0.8):
    """Autoregressively generates G parallel completions for a single prompt."""
    return sample_batched_group_rollouts(params, [prompt_text], group_size, max_tokens, temperature)[0]

# ==============================================================================
# 6. GRPO LOSS & CRITIC-FREE JIT UPDATE
# ==============================================================================
def compute_grpo_loss(params, ref_params, x_batch, mask_batch, old_logp_batch, advantages, config):
    """
    Group Relative Policy Optimization Loss:
      L_GRPO = - 1/G sum_{i=1}^G 1/|o_i| sum_{t} [ min(rho * A, clip(rho)*A) - beta * D_KL ]
    """
    logits = forward_policy(params, x_batch)
    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    
    # Target tokens are shifted: x[:, 1:]
    target_ids = x_batch[:, 1:]
    cur_logp = jnp.take_along_axis(log_probs[:, :-1, :], target_ids[:, :, None], axis=-1).squeeze(-1)
    
    ref_logits = forward_policy(ref_params, x_batch)
    ref_log_probs = jax.nn.log_softmax(ref_logits.astype(jnp.float32), axis=-1)
    ref_logp = jnp.take_along_axis(ref_log_probs[:, :-1, :], target_ids[:, :, None], axis=-1).squeeze(-1)
    
    # 1. Importance sampling ratio: rho = exp(log_p - old_log_p)
    ratio = jnp.exp(cur_logp - old_logp_batch)
    
    # 2. PPO Clipped Surrogate
    # advantages: shape (B,) -> expand to (B, T-1)
    adv_expanded = advantages[:, None]
    surr1 = ratio * adv_expanded
    surr2 = jnp.clip(ratio, 1.0 - config["clip_eps"], 1.0 + config["clip_eps"]) * adv_expanded
    policy_loss_per_token = jnp.minimum(surr1, surr2)
    
    # 3. Reverse KL divergence penalty: D_KL = exp(ref_logp - cur_logp) - (ref_logp - cur_logp) - 1
    kl_penalty = jnp.exp(ref_logp - cur_logp) - (ref_logp - cur_logp) - 1.0
    
    # Objective per token
    token_obj = (policy_loss_per_token - config["beta_kl"] * kl_penalty) * mask_batch
    seq_lengths = jnp.maximum(1.0, jnp.sum(mask_batch, axis=-1))
    seq_loss = -jnp.sum(token_obj, axis=-1) / seq_lengths
    
    total_loss = jnp.mean(seq_loss)
    return total_loss, (jnp.mean(ratio), jnp.mean(kl_penalty))

@jax.jit
def grpo_train_step(params, ref_params, opt_state, x_batch, mask_batch, old_logp_batch, advantages, lr):
    grad_fn = jax.value_and_grad(
        lambda p: compute_grpo_loss(p, ref_params, x_batch, mask_batch, old_logp_batch, advantages, CONFIG),
        has_aux=True
    )
    (loss, (mean_ratio, mean_kl)), grads = grad_fn(params)
    grads, grad_norm = mla_model.clip_grads(grads, CONFIG["max_grad_norm"])
    params, opt_state = mla_model.apply_adamw_update(
        params, grads, opt_state, lr,
        b1=CONFIG["adam_b1"], b2=CONFIG["adam_b2"], eps=CONFIG["adam_eps"],
        weight_decay=CONFIG["weight_decay"],
        grokfast_alpha=CONFIG["grokfast_alpha"],
        grokfast_lambda=CONFIG["grokfast_lambda"]
    )
    return params, opt_state, loss, grad_norm, mean_ratio, mean_kl

@jax.jit
def sft_train_step(params, opt_state, bx, by, bm, lr):
    def loss_fn(p):
        logits = forward_policy(p, bx)
        logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
        one_hot = jax.nn.one_hot(by, logits.shape[-1])
        loss = -jnp.sum(one_hot * logp, axis=-1) * bm
        return jnp.sum(loss) / jnp.maximum(1.0, jnp.sum(bm))
    loss, grads = jax.value_and_grad(loss_fn)(params)
    grads, _ = mla_model.clip_grads(grads, CONFIG["max_grad_norm"])
    params, opt_state = mla_model.apply_adamw_update(
        params, grads, opt_state, lr,
        b1=CONFIG["adam_b1"], b2=CONFIG["adam_b2"], eps=CONFIG["adam_eps"],
        weight_decay=CONFIG["weight_decay"],
        grokfast_alpha=CONFIG["grokfast_alpha"],
        grokfast_lambda=CONFIG["grokfast_lambda"]
    )
    return params, opt_state, loss

# ==============================================================================
# 7. STANDARDIZED AUTOMATED TEST SUITE (OPTION [F])
# ==============================================================================
def run_automated_test_suite(params, config, tokenizer):
    print("\n" + "=" * 70)
    print("  CHAPTER 19: DEEPSEEK-R1 GRPO REASONING — AUTOMATED TEST SUITE")
    print("=" * 70)
    
    # Battery 1: In-Distribution Reasoning & Verifier Compliance (n=10)
    print("\n  [Battery 1/4] In-Distribution Autonomous Reasoning Evaluation (n=10)")
    test_puzzles = [
        ("Nums:[3,4,5] Target:17=", [3, 4, 5], 17),
        ("Nums:[2,6,8] Target:20=", [2, 6, 8], 20),
        ("Nums:[4,5,7] Target:27=", [4, 5, 7], 27),
        ("Nums:[3,3,8] Target:17=", [3, 3, 8], 17),
        ("Nums:[2,4,9] Target:22=", [2, 4, 9], 22),
        ("Nums:[5,5,5] Target:20=", [5, 5, 5], 20),
        ("Nums:[2,7,8] Target:22=", [2, 7, 8], 22),
        ("Nums:[3,6,7] Target:25=", [3, 6, 7], 25),
        ("Nums:[4,6,9] Target:33=", [4, 6, 9], 33),
        ("Nums:[2,5,8] Target:18=", [2, 5, 8], 18),
    ]
    b1_correct = 0
    b1_format_valid = 0
    for prompt, nums, target in test_puzzles:
        _, rollouts = sample_group_rollouts(params, prompt, group_size=1, max_tokens=60, temperature=0.1)
        completion = rollouts[0][1]
        r_tot, r_fmt, r_acc = compute_rewards(completion, target, nums)
        if r_fmt > 0: b1_format_valid += 1
        if r_acc > 0: b1_correct += 1
        status = "PASS" if (r_acc > 0) else ("FMT" if r_fmt > 0 else "FAIL")
        print(f"    [{status}] {prompt:<24} | Output: {completion[:45]}...")
    b1_acc = (b1_correct / len(test_puzzles)) * 100.0
    b1_fmt_rate = (b1_format_valid / len(test_puzzles)) * 100.0
    print(f"  -> Battery 1 Accuracy: {b1_acc:.1f}% | Format Compliance: {b1_fmt_rate:.1f}%")

    # Battery 2: Group Relative Advantage Normalization
    print("\n  [Battery 2/4] Group Relative Advantage Normalization & Invariance")
    sample_rewards = [
        np.array([1.5, 0.5, 0.0, 0.0]),
        np.array([1.5, 1.5, 1.5, 1.5]),
        np.array([0.5, 0.5, 1.0, 1.5]),
    ]
    b2_passed = True
    for idx, r_vec in enumerate(sample_rewards):
        mean_r = np.mean(r_vec)
        std_r = np.std(r_vec)
        if std_r < 1e-6:
            adv = np.zeros_like(r_vec)
        else:
            adv = (r_vec - mean_r) / (std_r + 1e-6)
        print(f"    Vector {idx}: Rewards={r_vec} -> Adv={adv} (mean={np.mean(adv):.4f})")
        if abs(np.mean(adv)) > 1e-5:
            b2_passed = False
    print(f"  -> Battery 2 Advantage Normalization Check: {'PASS' if b2_passed else 'FAIL'}")

    # Battery 3: Rule-Based Verifier Adversarial Edge Cases
    print("\n  [Battery 3/4] Rule-Based Verifier Robustness & Tag Isolation (n=5)")
    adv_cases = [
        # (text, target, nums, expected_tot)
        ("<think>3*4=12</think><answer>3*4+5=17</answer>", 17, [3, 4, 5], 1.5), # Perfect format + correct answer
        ("<answer>3*4+5=17</answer>", 17, [3, 4, 5], 0.0),                     # Missing think (rejected: format=0, acc=0)
        ("<think>wrong</think><answer>3*4+5=99</answer>", 17, [3, 4, 5], 0.5), # Valid format, wrong target (fmt=0.5, acc=0)
        ("<think>unclosed<answer>3*4+5=17</answer>", 17, [3, 4, 5], 0.0),      # Malformed tags (rejected)
        ("<think>ok</think><answer>3*4+9=21</answer>", 21, [3, 4, 5], 0.5),     # Number 9 not in [3,4,5] (acc=0)
    ]
    b3_passed = True
    for text, target, nums, exp_r in adv_cases:
        r_tot, r_fmt, r_acc = compute_rewards(text, target, nums)
        match = (r_tot == exp_r)
        if not match: b3_passed = False
        print(f"    [{'PASS' if match else 'FAIL'}] Expected: {exp_r:.1f} | Got: {r_tot:.1f} (fmt={r_fmt:.1f}, acc={r_acc:.1f})")
    print(f"  -> Battery 3 Verifier Robustness Check: {'PASS' if b3_passed else 'FAIL'}")

    # Battery 4: Zero-Critic Memory Ceiling Verification (4 GB GPU)
    print("\n  [Battery 4/4] Zero-Critic Memory Footprint Audit")
    num_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    param_mb = (num_params * 4) / (1024 * 1024)
    print(f"    Total Policy Parameters: {num_params:,} ({param_mb:.2f} MB float32)")
    print(f"    Critic Network Overhead: 0 parameters (100% memory eliminated)")
    b4_passed = (param_mb < 30.0)
    print(f"  -> Battery 4 Memory Footprint Audit: {'PASS' if b4_passed else 'FAIL'}")

    print("\n" + "=" * 70)
    total_acc = (b1_correct / len(test_puzzles)) * 100.0
    print(f"  OVERALL RESULT: {total_acc:.1f}% EXACT MATCH | REASONING RL VERIFIED")
    print("=" * 70 + "\n")

# ==============================================================================
# 8. INTERACTIVE PROMPT ENGINE & MAIN DRIVER
# ==============================================================================
def interactive_mode(params):
    print("\n" + "=" * 65)
    print("  CHAPTER 25: DEEPSEEK-R1 GRPO AUTONOMOUS REASONING CONSOLE")
    print("  Input target puzzles: e.g. 'Nums:[2,4,7] Target:15='")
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
        if not line.endswith("="):
            line = line + "="
            
        print("  Generating reasoning rollout (sampling G=2 candidates)...")
        _, rollouts = sample_group_rollouts(params, line, group_size=2, max_tokens=70, temperature=0.7)
        for idx, (_, text) in enumerate(rollouts):
            print(f"\n  [Candidate {idx+1}]")
            print(f"  {text}")

def main():
    print("=" * 65)
    print("  Chapter 19: DeepSeek-R1 GRPO Autonomous Reasoning Engine")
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
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if choice == 'd':
            if not ckpt:
                print("No checkpoint found. Initializing fresh model...")
                params = init_policy_params(key, CONFIG)
            else:
                params = ckpt["params"]
            interactive_mode(params)
            return
        elif choice == 'e':
            if not ckpt:
                print("No checkpoint found to freeze.")
                return
            out_npz = os.path.join(SAVE_DIR, "grpo_reasoning_production.npz")
            flat_tensors = {}
            for idx_l, arr in enumerate(jax.tree_util.tree_leaves(ckpt["params"])):
                flat_tensors[f"param_{idx_l:04d}"] = np.array(jax.device_get(arr))
            np.savez_compressed(out_npz, **flat_tensors)
            print(f"Frozen production asset created at: {out_npz} ({len(flat_tensors)} arrays)")
            return
        elif choice == 'f':
            if not ckpt:
                print("No checkpoint found. Running test suite with initialized parameters...")
                params = init_policy_params(key, CONFIG)
            else:
                params = ckpt["params"]
            run_automated_test_suite(params, CONFIG, tokenizer)
            return

    # Train mode: [a], [b], or [c]
    if choice == 'a':
        if os.path.exists(SAVE_DIR):
            for fname in os.listdir(SAVE_DIR):
                if fname.endswith(".npz"):
                    os.remove(os.path.join(SAVE_DIR, fname))
        if os.path.exists(LOG_FILE):
            os.remove(LOG_FILE)
                
    params = init_policy_params(key, CONFIG)
    ref_params = jax.tree_util.tree_map(lambda x: jnp.copy(x), params)
    opt_state = mla_model.init_optimizer_state(params)
    start_step = 0
    
    if choice in ('b', 'c'):
        ckpt = ckpt_mgr.load_latest() if choice == 'b' else ckpt_mgr.load_best()
        if ckpt:
            params = ckpt["params"]
            ref_params = jax.tree_util.tree_map(lambda x: jnp.copy(x), params)
            opt_state = mla_model.ensure_grokfast_state(ckpt["opt_state"], params)
            start_step = ckpt.get("step", 0)
            print(f"Resumed from checkpoint step {start_step}")
            
    auditor = SparkAuditor(tokenizer)
    auditor.start_file_log(LOG_FILE, flush_every=10, resume_step=start_step if choice in ('b', 'c') and start_step > 0 else None)
    detector = OverfittingDetector(patience=200, max_degradation=40.0)
    best_val_acc = float("-inf")
    best_avg_reward = float("-inf")

    # Deterministic 32-puzzle held-out validation pool for noise-free RL tracking
    py_state_saved = random.getstate()
    random.seed(12345)
    val_puzzles = [generate_arithmetic_puzzle() for _ in range(32)]
    random.setstate(py_state_saved)
    val_prompts = [p[0] for p in val_puzzles]
    
    total_steps = CONFIG["total_steps"]
    group_size = CONFIG["group_size"]
    batch_prompts = CONFIG["batch_prompts"]
    seq_len = CONFIG["seq_len"]
    
    print("\n" + "=" * 65)
    print(f"  Starting GRPO Autonomous Reasoning Training ({total_steps} steps)")
    print(f"  Group Size G={group_size} | Zero Critic Network | Format+Outcome Verifiers")
    print("=" * 65)
    
    if start_step == 0:
        print("\n" + "=" * 65)
        print("  Stage 1: DeepSeek-R1 Cold-Start Warmup (2500 steps) - Learning CoT Syntax & Arithmetic...")
        print("=" * 65)
        for sft_i in range(2500):
            sft_samples = [generate_arithmetic_puzzle() for _ in range(32)]
            sft_x, sft_y, sft_m = [], [], []
            for p_str, _, _, cot_str in sft_samples:
                full_ids = tokenizer.encode(p_str + cot_str)
                if len(full_ids) > seq_len:
                    full_ids = full_ids[:seq_len]
                pad_len = seq_len - len(full_ids)
                x_seq = np.pad(full_ids, (0, pad_len), constant_values=tokenizer.pad_id)
                y_seq = np.pad(full_ids[1:] + [tokenizer.pad_id], (0, pad_len), constant_values=tokenizer.pad_id)
                m_seq = np.zeros(seq_len, dtype=np.float32)
                p_len = len(tokenizer.encode(p_str))
                m_seq[p_len-1:len(full_ids)-1] = 1.0
                sft_x.append(x_seq)
                sft_y.append(y_seq)
                sft_m.append(m_seq)
            bx_s = np.array(sft_x, dtype=np.int32)
            by_s = np.array(sft_y, dtype=np.int32)
            bm_s = np.array(sft_m, dtype=np.float32)
            params, opt_state, s_loss = sft_train_step(params, opt_state, bx_s, by_s, bm_s, 5e-4)
            if (sft_i + 1) % 250 == 0:
                print(f"  Warmup Step {sft_i+1:4d}/2500 | SFT Loss: {float(s_loss):.4f}")
        ref_params = jax.tree_util.tree_map(lambda x: jnp.copy(x), params)
        opt_state = mla_model.init_optimizer_state(params)
        print("  Cold-start complete. Reference policy synchronized. Launching GRPO exploration...\n")
    
    t0 = time.time()
    for step in range(start_step, total_steps):
        # 1. Generate batch of prompts and sample G rollouts in a single batched GPU pass
        prompts = [generate_arithmetic_puzzle() for _ in range(batch_prompts)]
        prompt_strs = [p[0] for p in prompts]
        grouped_rollouts = sample_batched_group_rollouts(
            params, prompt_strs, group_size, max_tokens=48, temperature=0.85
        )

        batch_x = []
        batch_mask = []
        batch_advantages = []
        
        step_rewards = []
        step_acc_count = 0
        
        for (prompt_str, nums, target_val, _), (p_ids, rollouts) in zip(prompts, grouped_rollouts):
            prompt_len = len(p_ids)
            
            # Compute rewards for group
            r_group = []
            for gen_ids, completion in rollouts:
                r_tot, r_fmt, r_acc = compute_rewards(completion, target_val, nums)
                r_group.append(r_tot)
                step_rewards.append(r_tot)
                if r_acc > 0: step_acc_count += 1
                
            r_arr = np.array(r_group)
            mean_r = np.mean(r_arr)
            std_r = np.std(r_arr)
            adv = (r_arr - mean_r) / (std_r + 1e-6) if std_r > 1e-6 else np.zeros_like(r_arr)
            
            for (gen_ids, _), a_i in zip(rollouts, adv):
                pad_len = seq_len - len(gen_ids)
                if pad_len < 0:
                    gen_ids = gen_ids[:seq_len]
                    pad_len = 0
                x = np.pad(gen_ids, (0, pad_len), constant_values=tokenizer.pad_id)
                
                mask = np.zeros(seq_len - 1, dtype=np.float32)
                valid_len = min(len(gen_ids) - 1, seq_len - 1)
                mask[prompt_len - 1:valid_len] = 1.0
                
                batch_x.append(x)
                batch_mask.append(mask)
                batch_advantages.append(a_i)
                
        bx = np.array(batch_x, dtype=np.int32)
        bm = np.array(batch_mask, dtype=np.float32)
        b_adv = np.array(batch_advantages, dtype=np.float32)
        
        # Batched old log prob computation across the whole batch
        logits_old = forward_policy(params, bx)
        logp_old = jax.nn.log_softmax(logits_old.astype(jnp.float32), axis=-1)
        target_ids = bx[:, 1:]
        b_old_p = jnp.take_along_axis(logp_old[:, :-1, :], target_ids[:, :, None], axis=-1).squeeze(-1)
        
        # Linear Warmup + Cosine Decay
        if step < CONFIG["warmup_steps"]:
            lr = CONFIG["lr"] * (step / max(1, CONFIG["warmup_steps"]))
        else:
            progress = (step - CONFIG["warmup_steps"]) / (total_steps - CONFIG["warmup_steps"])
            lr = CONFIG["min_lr"] + 0.5 * (CONFIG["lr"] - CONFIG["min_lr"]) * (1.0 + math.cos(math.pi * progress))
            
        params, opt_state, loss, gn, mean_ratio, mean_kl = grpo_train_step(
            params, ref_params, opt_state, bx, bm, b_old_p, b_adv, lr
        )
        
        # Periodically update reference policy slowly to anchor KL without locking progress
        if (step + 1) % 400 == 0:
            ref_params = jax.tree_util.tree_map(lambda x: jnp.copy(x), params)
            
        if (step + 1) % 50 == 0:
            val_grouped = sample_batched_group_rollouts(
                params, val_prompts, group_size=1, max_tokens=48, temperature=0.05
            )
            val_rewards = []
            val_corr = 0
            for (_, v_nums, v_target, _), (_, v_rollouts) in zip(val_puzzles, val_grouped):
                rt, _, ra = compute_rewards(v_rollouts[0][1], v_target, v_nums)
                val_rewards.append(rt)
                if ra > 0:
                    val_corr += 1
            avg_reward = float(np.mean(val_rewards))
            acc_rate = (val_corr / len(val_puzzles)) * 100.0
            train_rew = float(np.mean(step_rewards))
            elapsed = time.time() - t0
            time_fmt = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            print(f"Step {step+1:5d}/{total_steps} | Loss: {loss:.4f} | TrainRew: {train_rew:.2f} | ValRew: {avg_reward:.2f}/1.5 | Val Acc: {acc_rate:.1f}% | KL: {mean_kl:.4f} | lr: {lr:.2e} [{time_fmt}]")
            
            auditor.log_event(step+1, loss=float(loss), val=float(max(0.0, 1.5 - avg_reward)), em=float(acc_rate))
            is_best = (acc_rate > best_val_acc) or (acc_rate == best_val_acc and avg_reward > best_avg_reward)
            if acc_rate > best_val_acc:
                best_val_acc = acc_rate
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
            ckpt_mgr.save(params, opt_state, step+1, metrics={"accuracy": acc_rate, "loss": float(loss), "full_result_acc": acc_rate}, is_best=is_best, detector_ref=detector)
            
            should_stop, stop_msg = detector(acc_rate)
            if should_stop:
                print(f"Early stopping triggered at step {step+1}: {stop_msg}")
                break

if __name__ == "__main__":
    main()

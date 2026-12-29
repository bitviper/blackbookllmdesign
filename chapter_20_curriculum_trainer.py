#!/usr/bin/env python3
"""
Chapter 20: The Master Training Curriculum — From Data Curation to Reasoning
----------------------------------------------------------------------------
Capstone script uniting the full local-GPU LLM training pipeline on spark_mla:
  1. Offline Data Curation: entity-level MD5 split isolation (zero train/val
     leakage), overflow/deduplication filtering, canonical 02d CoT formatting,
     and noise-augmented prompt perturbations.
  2. Differential Loss Masking (Appendix K.2.1): 0.0 weight on prompts, 1.0 on
     <think> scratchpads, 1.5x upweighting on <ans>...</ans> target tokens.
  3. XLA-Safe Power-of-Bucket Length Curriculum: 3 fixed buckets (T=64, 112, 128)
     preventing per-step @jax.jit recompilation VRAM leaks (Appendix I.4.3).
  4. Competence-Gated Soft-Mixture Curriculum Controller (SparkAuditor-driven):
     - Stage 1 (Warmup Mix, T=112): 55% T1 / 30% T2 / 15% T3 until T1 EM >= 80%
       (eliminates Hard-Stage Starvation)
     - Stage 2 (Composition + Replay, T=128): >=20% T1 replay + error-weighted
       T2/T3 hard-example upweighting until T2 EM >= 85%
     - Stage 3 (WSD-S Annealing + STaR Rejection Sampling, T=128): 1 - sqrt(p)
       Warmup-Stable-Decay cooldown (final 40% of steps) + verifier-filtered
       self-generated Tier-3 CoT pool + >=20% T1 / >=22% T2 anti-forgetting floor.
  5. Controlled Scientific Benchmarks: `--baseline` (flat-random mixing + Cosine
     LR), `--hard_gated` (naive 100%-T1 900-step Stage-1 + Linear WSD starvation
     ablation), and `--linear_wsd` (Soft-Mixture + Linear WSD + 15% T1 replay
     ablation) run the exact same spark_mla model, seed, batch size, and step
     budget for direct side-by-side comparison via plotter.py.
  6. Standardized 6-Option Menu ([a]-[f]), custom spark_llm AdamW (zero optax
     optimizers), max_checkpoints=3 pruning, SparkAuditor, and OverfittingDetector.
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import sys
import re
import ast
import math
import time
import hashlib
import random
import argparse
import operator
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
import optax  # Strictly for softmax_cross_entropy_with_integer_labels loss only

import spark_mla as mla_model
from spark_auditor_adv import (
    SparkAuditor,
    FlatTreeCheckpointManager,
    OverfittingDetector,
)

# ==============================================================================
# 1. CONFIGURATION (4-6 GB CONSUMER GPU BUDGET)
# ==============================================================================
CONFIG = {
    "d_model": 256,
    "num_layers": 6,
    "num_heads": 4,
    "num_kv_heads": 2,
    "head_dim": 64,
    "latent_dim": 32,          # MLA low-rank KV latent dimension
    "ffn_hidden": 768,
    "seq_len": 128,            # Maximum sequence bucket (fits 3-step decomposed CoT, max 105 toks)
    "length_buckets": (64, 112, 128),  # Fixed XLA-safe buckets (3 compilations max)
    "batch_size": 48,
    "total_steps": 3000,
    "warmup_steps": 120,
    "base_lr": 6.0e-4,
    "min_lr": 2.0e-5,
    "weight_decay": 0.02,
    "max_grad_norm": 1.0,
    "eps_rms": 1e-6,
    "grokfast_alpha": 0.98,
    "grokfast_lambda": 1.0,
    "adam_b1": 0.9,
    "adam_b2": 0.98,
    "adam_eps": 1e-8,
    "eval_every": 100,
    # Competence-gating thresholds & safety caps
    "stage1_em_gate": 80.0,
    "stage1_max_step": 600,
    "stage2_em_gate": 85.0,
    "stage2_max_step": 1800,
    "anneal_fraction": 0.40,   # Final 40% of steps = WSD-S (1 - sqrt) cooldown
    "replay_ratio": 0.20,      # Anti-forgetting replay floor
    "star_prompts": 64,        # Unseen Tier-3 prompts for STaR rejection sampling
    "star_k": 4,               # Rollouts per prompt during STaR
    "star_temp": 0.65,
}

mla_model.CONFIG.update(CONFIG)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================================================================
# 2. SPECIALIZED STRUCTURAL TOKENIZER (ROUND-TRIP SAFE)
# ==============================================================================
class CurriculumTokenizer:
    def __init__(self):
        self.special_tokens = [
            "<PAD>", "<BOS>", "<EOS>", "<UNK>",
            "<think>", "</think>", "<ans>", "</ans>",
        ]
        chars = "0123456789+-*/=():; ,Txsolve"
        # Preserve deterministic ordering without duplicates
        unique_chars = []
        for c in chars:
            if c not in unique_chars:
                unique_chars.append(c)
        self.vocab = self.special_tokens + unique_chars
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.id_to_token = {i: t for i, t in enumerate(self.vocab)}
        self.vocab_size = len(self.vocab)

        self.pad_id = self.token_to_id["<PAD>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]
        self.unk_id = self.token_to_id["<UNK>"]
        self.ans_start_id = self.token_to_id["<ans>"]
        self.ans_end_id = self.token_to_id["</ans>"]

    def encode(self, text):
        tokens = []
        i = 0
        tags = ("<think>", "</think>", "<ans>", "</ans>", "<BOS>", "<EOS>")
        while i < len(text):
            matched = False
            for tag in tags:
                if text.startswith(tag, i):
                    tokens.append(self.token_to_id[tag])
                    i += len(tag)
                    matched = True
                    break
            if not matched:
                tokens.append(self.token_to_id.get(text[i], self.unk_id))
                i += 1
        return tokens

    def decode(self, ids, skip_special_io=True):
        out = []
        for idx in ids:
            idx = int(idx)
            if skip_special_io and idx in (self.pad_id, self.bos_id, self.eos_id):
                continue
            out.append(self.id_to_token.get(idx, "?"))
        return "".join(out)


tokenizer = CurriculumTokenizer()

# ==============================================================================
# 3. OFFLINE DATA CURATION, ENTITY ISOLATION & PROCEDURAL AUGMENTATION
# ==============================================================================
OPS = [("+", operator.add), ("-", operator.sub), ("*", operator.mul)]


def entity_belongs_to_split(entity_key: str, split: str) -> bool:
    """
    Deterministic MD5 entity-level split isolation:
      bucket 0 (10% of expression universe) -> strictly held-out 'val'/'test'
      buckets 1..9 (90% of universe)        -> strictly 'train'
    Eliminates silent train/val leakage across procedural streams.
    """
    digest = int(hashlib.md5(entity_key.encode("utf-8")).hexdigest()[:8], 16)
    is_val = (digest % 10) == 0
    return is_val if split in ("val", "test") else (not is_val)


def augment_prompt_noise(prompt: str, rng: random.Random, prob: float = 0.15) -> str:
    """Injects harmless whitespace perturbations to build formatting robustness."""
    if rng.random() >= prob:
        return prompt
    if prompt.startswith("T3:solve "):
        body = prompt[len("T3:solve "):]
        body = body.replace("+", " + ").replace("-", " - ").replace("=", " = ")
        return "T3:solve " + body
    prefix, rest = prompt.split(":", 1)
    spaced = rest.replace("+", " + ").replace("-", " - ").replace("*", " * ")
    return f"{prefix}: {spaced}"


def fmt_num(n: int) -> str:
    """Fixed-width 2-digit formatting (Chapter 1 protocol) preventing token-offset drift."""
    return f"{n:02d}"


def decomp_add_steps(a: int, b: int) -> str:
    """Compositional base-10 addition scratchpad (generalizes to unseen 2-digit pairs)."""
    a_t, a_o = (a // 10) * 10, a % 10
    b_t, b_o = (b // 10) * 10, b % 10
    o_sum = a_o + b_o
    t_sum = a_t + b_t
    total = t_sum + o_sum
    return f"{fmt_num(a_o)}+{fmt_num(b_o)}={fmt_num(o_sum)},{fmt_num(a_t)}+{fmt_num(b_t)}={fmt_num(t_sum)},{fmt_num(t_sum)}+{fmt_num(o_sum)}={fmt_num(total)}"


def decomp_sub_steps(a: int, b: int) -> str:
    """Compositional base-10 subtraction scratchpad (a >= b, generalizes to unseen pairs)."""
    b_t, b_o = (b // 10) * 10, b % 10
    mid = a - b_t
    res = mid - b_o
    return f"{fmt_num(a)}-{fmt_num(b_t)}={fmt_num(mid)},{fmt_num(mid)}-{fmt_num(b_o)}={fmt_num(res)}"


def generate_tier1_sample(rng: random.Random, split: str = "train"):
    """Tier 1 (Foundation): 1-step compositional 2-digit addition/subtraction (00..99)."""
    for _ in range(300):
        op_sym = rng.choice(["+", "-"])
        if op_sym == "+":
            a, b = rng.randint(10, 49), rng.randint(10, 49)
            res = a + b
            if res > 99:
                continue
            steps = decomp_add_steps(a, b)
        else:
            a = rng.randint(20, 89)
            b = rng.randint(10, a)
            res = a - b
            steps = decomp_sub_steps(a, b)
        entity = f"T1|{a}|{op_sym}|{b}"
        if not entity_belongs_to_split(entity, split):
            continue
        fa, fb, fr = fmt_num(a), fmt_num(b), fmt_num(res)
        prompt = f"T1:{fa}{op_sym}{fb}="
        target = f"<think>{steps}</think><ans>{fr}</ans>"
        return {"tier": 1, "subtask": "T1_basic", "entity": entity,
                "prompt": prompt, "target": target, "answer": res}
    return {"tier": 1, "subtask": "T1_basic", "entity": "T1|27|+|18",
            "prompt": "T1:27+18=", "target": f"<think>{decomp_add_steps(27, 18)}</think><ans>45</ans>", "answer": 45}


def generate_tier2_sample(rng: random.Random, split: str = "train"):
    """Tier 2 (Composition): 2-step parenthesized expressions composing Tier-1 primitives."""
    for _ in range(400):
        pattern = rng.choice(["(a+b)-c", "(a-b)+c", "a+(b-c)"])
        if pattern == "(a+b)-c":
            a, b = rng.randint(10, 45), rng.randint(10, 45)
            v1 = a + b
            if v1 > 95:
                continue
            c = rng.randint(10, min(45, v1))
            res = v1 - c
            entity = f"T2A|{a}|{b}|{c}"
            if not entity_belongs_to_split(entity, split):
                continue
            prompt = f"T2:({fmt_num(a)}+{fmt_num(b)})-{fmt_num(c)}="
            steps = f"{decomp_add_steps(a, b)};{decomp_sub_steps(v1, c)}"
        elif pattern == "(a-b)+c":
            a = rng.randint(25, 79)
            b = rng.randint(10, a - 5)
            v1 = a - b
            c = rng.randint(10, min(45, 99 - v1))
            res = v1 + c
            entity = f"T2B|{a}|{b}|{c}"
            if not entity_belongs_to_split(entity, split):
                continue
            prompt = f"T2:({fmt_num(a)}-{fmt_num(b)})+{fmt_num(c)}="
            steps = f"{decomp_sub_steps(a, b)};{decomp_add_steps(v1, c)}"
        else:
            b = rng.randint(25, 75)
            c = rng.randint(10, b - 5)
            v1 = b - c
            a = rng.randint(10, min(45, 99 - v1))
            res = a + v1
            entity = f"T2C|{a}|{b}|{c}"
            if not entity_belongs_to_split(entity, split):
                continue
            prompt = f"T2:{fmt_num(a)}+({fmt_num(b)}-{fmt_num(c)})="
            steps = f"{decomp_sub_steps(b, c)};{decomp_add_steps(a, v1)}"
        return {"tier": 2, "subtask": "T2_comp", "entity": entity,
                "prompt": prompt, "target": f"<think>{steps}</think><ans>{fmt_num(res)}</ans>", "answer": res}
    return {"tier": 2, "subtask": "T2_comp", "entity": "T2A|24|18|15",
            "prompt": "T2:(24+18)-15=",
            "target": f"<think>{decomp_add_steps(24, 18)};{decomp_sub_steps(42, 15)}</think><ans>27</ans>", "answer": 27}


def generate_tier3_sample(rng: random.Random, split: str = "train", allow_noise: bool = True):
    """
    Tier 3 (Deep Reasoning, fixed-width 02d):
      - Subtask 3A: 3-step compound expressions (a+b)-(c+d) or ((a+b)-c)+d
      - Subtask 3B: 1-variable linear algebraic equations solve x+b=rhs / solve x-b=rhs / solve 2*x+b=rhs
    """
    is_algebra = rng.random() < 0.45
    for _ in range(400):
        if is_algebra:
            mode_alg = rng.choice(["x+b", "x-b", "2x+b"])
            if mode_alg == "x+b":
                x = rng.randint(10, 55)
                b = rng.randint(10, 99 - x)
                rhs = x + b
                entity = f"T3B1|{b}|{x}"
                if not entity_belongs_to_split(entity, split):
                    continue
                prompt = f"T3:solve x+{fmt_num(b)}={fmt_num(rhs)}"
                steps = decomp_sub_steps(rhs, b)
            elif mode_alg == "x-b":
                b = rng.randint(10, 40)
                rhs = rng.randint(10, 99 - b)
                x = rhs + b
                entity = f"T3B2|{b}|{x}"
                if not entity_belongs_to_split(entity, split):
                    continue
                prompt = f"T3:solve x-{fmt_num(b)}={fmt_num(rhs)}"
                steps = decomp_add_steps(rhs, b)
            else:
                x = rng.randint(10, 35)
                b = rng.randint(10, 99 - 2 * x)
                rhs = 2 * x + b
                inter = rhs - b
                entity = f"T3B3|{b}|{x}"
                if not entity_belongs_to_split(entity, split):
                    continue
                prompt = f"T3:solve 02*x+{fmt_num(b)}={fmt_num(rhs)}"
                steps = f"{decomp_sub_steps(rhs, b)};{fmt_num(inter)}/02={fmt_num(x)}"
            if allow_noise and split == "train":
                prompt = augment_prompt_noise(prompt, rng, prob=0.15)
            return {"tier": 3, "subtask": "T3B_algebra", "entity": entity,
                    "prompt": prompt, "target": f"<think>{steps}</think><ans>{fmt_num(x)}</ans>", "answer": x}
        else:
            branch = rng.random() < 0.5
            if branch:
                # (a+b)-(c+d)
                a, b = rng.randint(15, 45), rng.randint(15, 45)
                v1 = a + b
                if v1 > 95:
                    continue
                c, d = rng.randint(10, 30), rng.randint(10, 30)
                v2 = c + d
                if v2 > v1:
                    continue
                res = v1 - v2
                entity = f"T3A1|{a}|{b}|{c}|{d}"
                if not entity_belongs_to_split(entity, split):
                    continue
                prompt = f"T3:({fmt_num(a)}+{fmt_num(b)})-({fmt_num(c)}+{fmt_num(d)})="
                steps = f"{decomp_add_steps(a, b)};{decomp_add_steps(c, d)};{decomp_sub_steps(v1, v2)}"
            else:
                # ((a+b)-c)+d
                a, b = rng.randint(12, 42), rng.randint(12, 42)
                v1 = a + b
                if v1 > 90:
                    continue
                c = rng.randint(10, min(40, v1 - 5))
                v2 = v1 - c
                d = rng.randint(10, min(35, 99 - v2))
                res = v2 + d
                entity = f"T3A2|{a}|{b}|{c}|{d}"
                if not entity_belongs_to_split(entity, split):
                    continue
                prompt = f"T3:(({fmt_num(a)}+{fmt_num(b)})-{fmt_num(c)})+{fmt_num(d)}="
                steps = f"{decomp_add_steps(a, b)};{decomp_sub_steps(v1, c)};{decomp_add_steps(v2, d)}"
            if allow_noise and split == "train":
                prompt = augment_prompt_noise(prompt, rng, prob=0.15)
            return {"tier": 3, "subtask": "T3A_compound", "entity": entity,
                    "prompt": prompt, "target": f"<think>{steps}</think><ans>{fmt_num(res)}</ans>", "answer": res}
    return {"tier": 3, "subtask": "T3B_algebra", "entity": "T3B3|12|20",
            "prompt": "T3:solve 02*x+12=52",
            "target": f"<think>{decomp_sub_steps(52, 12)};40/02=20</think><ans>20</ans>", "answer": 20}


def generate_sample_for_tier(tier: int, rng: random.Random, split: str = "train"):
    if tier == 1:
        return generate_tier1_sample(rng, split=split)
    elif tier == 2:
        return generate_tier2_sample(rng, split=split)
    else:
        return generate_tier3_sample(rng, split=split)


# ==============================================================================
# 4. DETERMINISTIC MATH & COT SCRATCHPAD VERIFIER (FOR EVAL + STaR)
# ==============================================================================
def safe_eval_arith(expr: str):
    """Safely evaluates an integer arithmetic expression (+, -, *, /), allowing 02d zero-padding."""
    try:
        cleaned = expr.strip()
        if not re.match(r"^[0-9+\-*/() ]+$", cleaned):
            return None
        # Strip leading zeros from multi-digit literals so Python AST parses '04' -> '4'
        cleaned = re.sub(r"\b0+(\d)", r"\1", cleaned)
        tree = ast.parse(cleaned, mode="eval")

        def _eval(node):
            if isinstance(node, ast.Expression):
                return _eval(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return node.value
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return -_eval(node.operand)
            if isinstance(node, ast.BinOp):
                l, r = _eval(node.left), _eval(node.right)
                if l is None or r is None:
                    return None
                if isinstance(node.op, ast.Add):
                    return l + r
                if isinstance(node.op, ast.Sub):
                    return l - r
                if isinstance(node.op, ast.Mult):
                    return l * r
                if isinstance(node.op, ast.Div):
                    if r == 0 or l % r != 0:
                        return None
                    return l // r
            return None

        val = _eval(tree)
        return int(val) if val is not None else None
    except Exception:
        return None


def verify_completion(completion: str, expected_answer: int):
    """
    Verifies both:
      1. Structural format: <think>...</think><ans>...</ans>
      2. Every intermediate equation in <think> is arithmetically valid
      3. Final integer inside <ans> matches expected_answer
    Returns (is_exact_answer, is_valid_cot, parsed_answer).
    """
    m_think = re.search(r"<think>(.*?)</think>", completion)
    m_ans = re.search(r"<ans>(-?\d+)</ans>", completion)
    if not m_think or not m_ans:
        return False, False, None

    parsed_ans = int(m_ans.group(1))
    ans_ok = (parsed_ans == expected_answer)

    steps = [s.strip() for s in re.split(r"[;,]", m_think.group(1)) if s.strip()]
    cot_ok = len(steps) > 0
    for step_eq in steps:
        if "=" not in step_eq:
            cot_ok = False
            break
        lhs, rhs = step_eq.split("=", 1)
        lhs_val = safe_eval_arith(lhs)
        rhs_val = safe_eval_arith(rhs)
        if lhs_val is None or rhs_val is None or lhs_val != rhs_val:
            cot_ok = False
            break

    return ans_ok, (ans_ok and cot_ok), parsed_ans


# ==============================================================================
# 5. BATCH ENCODING WITH DIFFERENTIAL LOSS MASKING (APPENDIX K.2.1)
# ==============================================================================
def encode_batch_differential(samples, bucket_len: int):
    """
    Encodes samples into fixed bucket_len arrays with Differential Gradient Masking:
      - Prompt tokens:            weight 0.0
      - <think>...</think> CoT:   weight 1.0
      - <ans>...</ans> + <EOS>:   weight 1.5
    """
    bsz = len(samples)
    bx = np.full((bsz, bucket_len), tokenizer.pad_id, dtype=np.int32)
    by = np.full((bsz, bucket_len), tokenizer.pad_id, dtype=np.int32)
    bw = np.zeros((bsz, bucket_len), dtype=np.float32)

    for i, s in enumerate(samples):
        p_ids = [tokenizer.bos_id] + tokenizer.encode(s["prompt"])
        t_ids = tokenizer.encode(s["target"]) + [tokenizer.eos_id]
        full = (p_ids + t_ids)[:bucket_len]
        p_len = len(p_ids)
        n = len(full)
        bx[i, :n] = full
        if n > 1:
            by[i, : n - 1] = full[1:n]
        # Differential weights on target positions predicting full[pos+1]
        in_ans = False
        for pos in range(max(0, p_len - 1), n - 1):
            nxt = full[pos + 1]
            if nxt == tokenizer.ans_start_id:
                in_ans = True
            bw[i, pos] = 1.5 if in_ans else 1.0
            if nxt == tokenizer.eos_id:
                in_ans = False

    return bx, by, bw


# ==============================================================================
# 6. MLA BACKBONE, XLA-SAFE BUCKETED KERNELS & WSD / COSINE SCHEDULES
# ==============================================================================
HEAD_DIM = CONFIG["d_model"] // CONFIG["num_heads"]
ROPE_CACHE = {
    T: mla_model.precompute_rope_freqs(T, HEAD_DIM)
    for T in CONFIG["length_buckets"]
}


def init_model_params(key, config):
    return mla_model.init_params(
        key,
        tokenizer.vocab_size,
        config["d_model"],
        config["num_layers"],
        config["num_heads"],
        config["num_kv_heads"],
    )


def get_wsd_lr(step: int, total_steps: int, warmup_steps: int,
               base_lr: float, min_lr: float, decay_start_step: int,
               linear: bool = False) -> float:
    """
    Warmup-Stable-Decay with 1-sqrt cooldown (WSD-S, MiniCPM / DeepSeek-V3 style)
    computed explicitly in Python:
      - [0, warmup_steps):            linear warmup 0 -> base_lr
      - [warmup_steps, decay_start):  constant base_lr for curriculum climbing
      - [decay_start, total_steps]:   1 - sqrt(p) cooldown by default (or linear
                                      1 - p when linear=True for ablations)
    """
    if step < warmup_steps:
        return base_lr * ((step + 1) / max(1, warmup_steps))
    if step < decay_start_step:
        return base_lr
    decay_len = max(1, total_steps - decay_start_step)
    progress = min(1.0, (step - decay_start_step) / decay_len)
    if linear:
        return min_lr + (base_lr - min_lr) * (1.0 - progress)
    return min_lr + (base_lr - min_lr) * (1.0 - math.sqrt(progress))


def get_cosine_lr(step: int, total_steps: int, warmup_steps: int,
                  base_lr: float, min_lr: float) -> float:
    """Standard linear warmup + cosine decay for the flat-random baseline."""
    if step < warmup_steps:
        return base_lr * ((step + 1) / max(1, warmup_steps))
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@partial(jax.jit, static_argnums=(6,))
def train_step_bucket(params, opt_state, bx, by, bw, lr, bucket_len):
    """
    JIT-compiled training step parameterized by static bucket_len in {64, 112, 128}.
    Strictly uses custom spark_llm AdamW + Grokfast via spark_mla (zero optax optimizers).
    """
    cos, sin = ROPE_CACHE[bucket_len]

    def loss_fn(p):
        logits = mla_model.forward(
            p, bx, bucket_len,
            CONFIG["num_heads"], CONFIG["num_kv_heads"],
            HEAD_DIM, CONFIG["eps_rms"], cos, sin,
        )
        per_tok = optax.softmax_cross_entropy_with_integer_labels(
            logits.astype(jnp.float32), by
        )
        weighted = jnp.sum(per_tok * bw) / jnp.maximum(jnp.sum(bw), 1.0)
        return weighted

    loss, grads = jax.value_and_grad(loss_fn)(params)
    grads, grad_norm = mla_model.clip_grads(grads, CONFIG["max_grad_norm"])
    params, opt_state = mla_model.apply_adamw_update(
        params,
        grads,
        opt_state,
        lr=lr,
        b1=CONFIG["adam_b1"],
        b2=CONFIG["adam_b2"],
        eps=CONFIG["adam_eps"],
        weight_decay=CONFIG["weight_decay"],
        grokfast_alpha=CONFIG["grokfast_alpha"],
        grokfast_lambda=CONFIG["grokfast_lambda"],
    )
    return params, opt_state, loss, grad_norm


@partial(jax.jit, static_argnums=(4,))
def eval_loss_bucket(params, bx, by, bw, bucket_len):
    cos, sin = ROPE_CACHE[bucket_len]
    logits = mla_model.forward(
        params, bx, bucket_len,
        CONFIG["num_heads"], CONFIG["num_kv_heads"],
        HEAD_DIM, CONFIG["eps_rms"], cos, sin,
    )
    per_tok = optax.softmax_cross_entropy_with_integer_labels(
        logits.astype(jnp.float32), by
    )
    return jnp.sum(per_tok * bw) / jnp.maximum(jnp.sum(bw), 1.0)


@jax.jit
def forward_max_bucket(params, bx):
    max_len = CONFIG["seq_len"]
    cos, sin = ROPE_CACHE[max_len]
    return mla_model.forward(
        params, bx, max_len,
        CONFIG["num_heads"], CONFIG["num_kv_heads"],
        HEAD_DIM, CONFIG["eps_rms"], cos, sin,
    )


def generate_batch_completions(params, prompts, max_new_tokens=64, temperature=0.0):
    """Batched autoregressive decoding on the max length bucket (T=128)."""
    max_len = CONFIG["seq_len"]
    n = len(prompts)
    buf = np.full((n, max_len), tokenizer.pad_id, dtype=np.int32)
    prompt_lens = []
    finished = [False] * n
    cur_lens = [0] * n

    for i, p in enumerate(prompts):
        ids = [tokenizer.bos_id] + tokenizer.encode(p)
        ids = ids[: max_len - 1]
        buf[i, : len(ids)] = ids
        prompt_lens.append(len(ids))
        cur_lens[i] = len(ids)

    min_p = min(prompt_lens)
    max_p = max(prompt_lens)
    end_limit = min(max_len, max_p + max_new_tokens)

    for pos in range(min_p, end_limit):
        if all(finished):
            break
        logits = forward_max_bucket(params, jnp.array(buf))
        step_logits = np.array(logits[:, pos - 1, :], dtype=np.float32)

        for i in range(n):
            if finished[i] or pos < prompt_lens[i] or pos >= prompt_lens[i] + max_new_tokens:
                continue
            if temperature <= 1e-4:
                nxt = int(np.argmax(step_logits[i]))
            else:
                scaled = step_logits[i] / temperature
                scaled -= np.max(scaled)
                probs = np.exp(scaled)
                probs /= np.sum(probs)
                nxt = int(np.random.choice(len(probs), p=probs))
            buf[i, pos] = nxt
            cur_lens[i] = pos + 1
            if nxt == tokenizer.eos_id or nxt == tokenizer.ans_end_id:
                finished[i] = True

    outputs = []
    for i in range(n):
        gen_ids = buf[i, prompt_lens[i] : cur_lens[i]]
        outputs.append(tokenizer.decode(gen_ids))
    return outputs


# ==============================================================================
# 7. COMPETENCE-GATED CURRICULUM CONTROLLER & STaR REJECTION SAMPLING
# ==============================================================================
class CurriculumController:
    """
    SparkAuditor-coupled competence controller supporting three staged regimes:
      - Soft-Mixture WSD-S Curriculum (default, modern DeepSeek/Llama recipe):
          Stage 1 (T=112): 55% T1 / 30% T2 / 15% T3 (zero hard-stage starvation)
          Stage 2 (T=128): 20% T1 replay + dynamic hard-example mining across T2/T3
          Stage 3 (T=128): WSD-S 1 - sqrt(p) annealing (final 40% steps) + STaR
                           verified Tier-3 pool + >=20% T1 / >=22% T2 replay floor
      - Soft-Mixture Linear WSD (`linear_wsd=True`, Run C ablation):
          Linear 1 - p cooldown + reduced 15% T1 replay floor in Stage 3
      - Hard-Gated Curriculum (`hard_gated=True`, Run A anti-pattern ablation):
          Stage 1 (T=64, 900-step cap): 100% T1 (0% T2/T3) + Linear WSD cooldown
          demonstrating Hard-Stage Starvation
    """

    def __init__(self, total_steps: int, hard_gated: bool = False, linear_wsd: bool = False):
        self.total_steps = total_steps
        self.hard_gated = hard_gated
        self.linear_wsd = linear_wsd
        self.stage = 1
        self.decay_start_step = int(total_steps * (1.0 - CONFIG["anneal_fraction"]))
        if hard_gated:
            self.stage_history = [(0, 1, "Init Stage 1 (Hard-Gated 100% T1, T=64)")]
            self.tier_weights = {1: 1.0, 2: 0.0, 3: 0.0}
        else:
            self.stage_history = [(0, 1, "Init Stage 1 (Soft-Mixture 55/30/15, T=112)")]
            self.tier_weights = {1: 0.55, 2: 0.30, 3: 0.15}
        self.star_pool = []  # Verified self-generated Tier-3 CoT traces

    @property
    def active_bucket_len(self) -> int:
        if self.hard_gated:
            return CONFIG["length_buckets"][self.stage - 1]
        # Soft-mixture starts at T=112 so preview T3 traces are never truncated
        return 112 if self.stage == 1 else 128

    def update_from_metrics(self, step: int, tier_ems: dict):
        """Advances curriculum stage based on SparkAuditor validation EM."""
        t1_em = tier_ems.get(1, 0.0)
        t2_em = tier_ems.get(2, 0.0)
        t3_em = tier_ems.get(3, 0.0)
        transitioned = False

        stage1_cap = 900 if self.hard_gated else CONFIG["stage1_max_step"]
        if self.stage == 1 and (t1_em >= CONFIG["stage1_em_gate"] or step >= stage1_cap):
            self.stage = 2
            reason = f"T1 EM={t1_em:.1f}% >= {CONFIG['stage1_em_gate']}%" if t1_em >= CONFIG["stage1_em_gate"] else "step cap"
            b_len = self.active_bucket_len
            self.stage_history.append((step, 2, f"Stage 2 (Hard-Mined Composition + 20% Replay, T={b_len}) [{reason}]"))
            transitioned = True

        elif self.stage == 2 and (
            step >= self.decay_start_step
            or t2_em >= CONFIG["stage2_em_gate"]
            or step >= CONFIG["stage2_max_step"]
        ):
            self.stage = 3
            self.decay_start_step = min(self.decay_start_step, step)
            reason = f"T2 EM={t2_em:.1f}% >= {CONFIG['stage2_em_gate']}%" if t2_em >= CONFIG["stage2_em_gate"] else "anneal schedule"
            wsd_label = "Linear WSD" if (self.hard_gated or self.linear_wsd) else "WSD-S"
            self.stage_history.append((step, 3, f"Stage 3 ({wsd_label} Annealing + STaR + Replay, T=128) [{reason}]"))
            transitioned = True

        # Online Hard-Example Upweighting with Anti-Forgetting Replay Floor
        if self.stage == 1:
            self.tier_weights = {1: 1.0, 2: 0.0, 3: 0.0} if self.hard_gated else {1: 0.55, 2: 0.30, 3: 0.15}
        elif self.stage == 2:
            err2 = max(10.0, 100.0 - t2_em)
            err3 = max(15.0, 100.0 - t3_em)
            if self.hard_gated:
                w2 = 0.80 * (0.75 * err2) / (0.75 * err2 + 0.25 * err3)
                w3 = 0.80 - w2
                self.tier_weights = {1: CONFIG["replay_ratio"], 2: w2, 3: w3}
            else:
                # Soft-mixture Stage 2: 20% T1 replay + error-weighted T2/T3 emphasizing hard T3
                w2 = 0.80 * (0.45 * err2) / (0.45 * err2 + 0.55 * err3)
                w3 = 0.80 - w2
                self.tier_weights = {1: CONFIG["replay_ratio"], 2: w2, 3: w3}
        else:
            err1 = max(5.0, 100.0 - t1_em)
            err2 = max(10.0, 100.0 - t2_em)
            err3 = max(15.0, 100.0 - t3_em)
            if self.linear_wsd:
                # Run C ablation: reduced 15% T1 replay floor under linear WSD
                w1 = 0.15
                rem = 1.0 - w1
                w2 = max(0.25, rem * (0.30 * err2) / (0.30 * err2 + 0.70 * err3))
                w3 = max(0.45, 1.0 - w1 - w2)
            else:
                # Stage 3 WSD-S Annealing: hold >=20% T1 & >=22% T2 anti-forgetting floor, focus ~55% on hard-mined T3 (+ STaR)
                w1 = max(0.20, 0.20 + 0.08 * (err1 / (err1 + err2 + err3)))
                rem = 1.0 - w1
                w2 = max(0.22, rem * (0.30 * err2) / (0.30 * err2 + 0.70 * err3))
                w3 = max(0.45, 1.0 - w1 - w2)
            tot = w1 + w2 + w3
            self.tier_weights = {1: w1 / tot, 2: w2 / tot, 3: w3 / tot}

        return transitioned

    def run_star_rejection_sampling(self, params, rng: random.Random):
        """
        STaR (Self-Taught Reasoner) round at Stage 3 entry:
        Samples K rollouts per unseen training Tier-3 prompt, keeps ONLY traces
        passing the deterministic math + CoT verifier, and deduplicates them.
        """
        prompts_meta = [generate_tier3_sample(rng, split="train", allow_noise=False)
                        for _ in range(CONFIG["star_prompts"])]
        expanded_prompts = []
        expanded_meta = []
        for s in prompts_meta:
            for _ in range(CONFIG["star_k"]):
                expanded_prompts.append(s["prompt"])
                expanded_meta.append(s)

        completions = generate_batch_completions(
            params, expanded_prompts, max_new_tokens=112, temperature=CONFIG["star_temp"]
        )
        seen_entities = set()
        accepted = []
        for s, comp in zip(expanded_meta, completions):
            if s["entity"] in seen_entities:
                continue
            _, valid_cot, _ = verify_completion(comp, s["answer"])
            if valid_cot:
                seen_entities.add(s["entity"])
                accepted.append({
                    "tier": 3,
                    "subtask": s["subtask"] + "_STaR",
                    "entity": s["entity"],
                    "prompt": s["prompt"],
                    "target": comp.strip(),
                    "answer": s["answer"],
                })
        self.star_pool = accepted
        return len(accepted), len(prompts_meta)

    def sample_batch(self, batch_size: int, rng: random.Random):
        tiers = [1, 2, 3]
        probs = [self.tier_weights[1], self.tier_weights[2], self.tier_weights[3]]
        chosen = rng.choices(tiers, weights=probs, k=batch_size)
        batch = []
        for t in chosen:
            if t == 3 and self.stage == 3 and self.star_pool and rng.random() < 0.25:
                batch.append(rng.choice(self.star_pool))
            else:
                batch.append(generate_sample_for_tier(t, rng, split="train"))
        return batch


# ==============================================================================
# 8. DETERMINISTIC HELD-OUT VALIDATION & AUTOMATED TEST SUITE (OPTION [f])
# ==============================================================================
def build_heldout_validation_sets(seed: int = 20260):
    rng = random.Random(seed)
    val_sets = {
        1: [generate_tier1_sample(rng, split="val") for _ in range(32)],
        2: [generate_tier2_sample(rng, split="val") for _ in range(32)],
        3: [generate_tier3_sample(rng, split="val", allow_noise=False) for _ in range(32)],
    }
    return val_sets


def evaluate_heldout(params, val_sets):
    """Evaluates validation cross-entropy loss and per-tier Exact Match + CoT validity."""
    all_val = val_sets[1] + val_sets[2] + val_sets[3]
    bx, by, bw = encode_batch_differential(all_val, CONFIG["seq_len"])
    val_loss = float(eval_loss_bucket(params, jnp.array(bx), jnp.array(by), jnp.array(bw), CONFIG["seq_len"]))

    all_prompts = [s["prompt"] for s in all_val]
    all_preds = generate_batch_completions(params, all_prompts, max_new_tokens=112, temperature=0.0)
    tier_ems = {}
    tier_cots = {}
    offset = 0
    for t in (1, 2, 3):
        n_t = len(val_sets[t])
        preds = all_preds[offset : offset + n_t]
        offset += n_t
        em_hits = 0
        cot_hits = 0
        for s, pred in zip(val_sets[t], preds):
            ans_ok, cot_ok, _ = verify_completion(pred, s["answer"])
            if ans_ok:
                em_hits += 1
            if cot_ok:
                cot_hits += 1
        tier_ems[t] = 100.0 * em_hits / n_t
        tier_cots[t] = 100.0 * cot_hits / n_t

    overall_em = (tier_ems[1] + tier_ems[2] + tier_ems[3]) / 3.0
    overall_cot = (tier_cots[1] + tier_cots[2] + tier_cots[3]) / 3.0
    return val_loss, overall_em, overall_cot, tier_ems, tier_cots


def run_automated_test_suite(params, config, tok):
    """
    Option [f] — Standardized 4-Battery Automated Test Suite:
      Battery 1: Held-out in-distribution accuracy across T1, T2, T3A, T3B (Answer + CoT)
      Battery 2: Boundary, negative, zero, and noise-augmented prompt edge cases
      Battery 3: Catastrophic-forgetting retention check on Stage-1 foundations
      Battery 4: Offline curation integrity (entity split isolation + tokenizer round-trip)
    """
    print("\n" + "=" * 72)
    print("  CHAPTER 20 AUTOMATED TEST SUITE — MASTER TRAINING CURRICULUM")
    print("=" * 72)

    # Battery 1: Held-out in-distribution across all 3 tiers
    val_sets = build_heldout_validation_sets(seed=99920)
    val_loss, overall_em, overall_cot, tier_ems, tier_cots = evaluate_heldout(params, val_sets)
    print("\n[Battery 1] Held-Out In-Distribution (Zero-Leakage MD5 Split):")
    for t, label in [(1, "Tier 1 (1-Step Foundation)"),
                     (2, "Tier 2 (2-Step Composition)"),
                     (3, "Tier 3 (3-Step + Algebra)")]:
        print(f"  {label:30s} | Ans EM: {tier_ems[t]:5.1f}% | Valid CoT: {tier_cots[t]:5.1f}%")
    print(f"  {'OVERALL (96 unseen probes)':30s} | Ans EM: {overall_em:5.1f}% | Valid CoT: {overall_cot:5.1f}% | Val Loss: {val_loss:.4f}")

    # Battery 2: Edge cases & noisy perturbations (fixed-width 02d compositional CoT)
    edge_cases = [
        ("Zero cancellation",         "T1:34-34=",                       0),
        ("Carry across tens",         "T1:49+49=",                      98),
        ("Borrow across tens",        "T1:72-38=",                      34),
        ("Left-nested (a+b)-c",       "T2:(28+17)-19=",                 26),
        ("Right-nested a+(b-c)",      "T2:16+(53-27)=",                 42),
        ("3-step (a+b)-(c+d)",        "T3:(38+27)-(19+14)=",            32),
        ("3-step ((a+b)-c)+d",        "T3:((26+19)-18)+24=",            51),
        ("Linear algebra x+b=rhs",    "T3:solve x+17=63",               46),
        ("Linear algebra 2x+b=rhs",   "T3:solve 02*x+14=58",            22),
        ("Noisy whitespace algebra",  "T3:solve 02*x + 16 = 64",        24),
    ]
    edge_prompts = [p for _, p, _ in edge_cases]
    edge_preds = generate_batch_completions(params, edge_prompts, max_new_tokens=112, temperature=0.0)
    edge_pass = 0
    edge_cot_pass = 0
    print("\n[Battery 2] Boundary, Zero/Negative & Noise-Augmented Edge Cases:")
    for (desc, prompt, expected), pred in zip(edge_cases, edge_preds):
        ans_ok, cot_ok, parsed = verify_completion(pred, expected)
        if ans_ok:
            edge_pass += 1
        if cot_ok:
            edge_cot_pass += 1
        status = "PASS" if cot_ok else ("ANS_ONLY" if ans_ok else "FAIL")
        print(f"  [{status:8s}] {desc:26s} | {prompt:25s} -> {pred[:48]}")
    print(f"  Edge Summary: Answer {edge_pass}/{len(edge_cases)} ({100*edge_pass/len(edge_cases):.1f}%) | Full Valid CoT {edge_cot_pass}/{len(edge_cases)}")

    # Battery 3: Catastrophic-forgetting retention check
    retention_ok = tier_ems[1] >= 85.0
    print("\n[Battery 3] Anti-Forgetting Replay Retention Audit:")
    print(f"  Stage-1 Foundation Retention: {tier_ems[1]:.1f}% ({'PASS >= 85%' if retention_ok else 'BELOW 85% TARGET'})")

    # Battery 4: Offline data curation & tokenizer round-trip check
    rng_chk = random.Random(777)
    train_entities = {generate_sample_for_tier(t, rng_chk, "train")["entity"] for t in (1, 2, 3) for _ in range(150)}
    val_entities = {generate_sample_for_tier(t, rng_chk, "val")["entity"] for t in (1, 2, 3) for _ in range(150)}
    overlap = len(train_entities & val_entities)
    rt_samples = [
        "T1:14+9=<think>14+9=23</think><ans>23</ans>",
        "T3:solve 3*x+7=22<think>22-7=15;15/3=5</think><ans>5</ans>",
    ]
    rt_ok = all(tok.decode(tok.encode(s)) == s for s in rt_samples)
    print("\n[Battery 4] Curation Split Isolation & Tokenizer Round-Trip Integrity:")
    print(f"  Train/Val Entity Overlap: {overlap} ({'PASS: Zero Leakage' if overlap == 0 else 'FAIL'})")
    print(f"  Delimiter Round-Trip:     {'PASS' if rt_ok else 'FAIL'}")
    print("=" * 72 + "\n")


# ==============================================================================
# 9. INTERACTIVE INFERENCE MODE (OPTION [d])
# ==============================================================================
def interactive_mode(params):
    print("\n" + "=" * 65)
    print("  INTERACTIVE REASONING MODE (Type 'quit' to exit)")
    print("  Examples:")
    print("    T1:27+18=")
    print("    T2:(24+18)-15=")
    print("    T3:(38+27)-(19+14)=")
    print("    T3:solve 02*x+14=58")
    print("=" * 65)
    while True:
        user_in = input("\nPrompt > ").strip()
        if user_in.lower() in ("quit", "exit", "q"):
            break
        if not user_in:
            continue
        out = generate_batch_completions(params, [user_in], max_new_tokens=96, temperature=0.0)[0]
        print(f"  Model Output: {out}")


# ==============================================================================
# 10. TRAINING LOOP (CURRICULUM + WSD + STaR vs. FLAT RANDOM BASELINE)
# ==============================================================================
def run_training(mode: str, choice: str, save_dir: str, log_file: str, total_steps: int):
    os.makedirs(save_dir, exist_ok=True)
    ckpt_mgr = FlatTreeCheckpointManager(save_dir=save_dir, max_checkpoints=3)
    key = jax.random.PRNGKey(42)

    if choice == "a":
        for fname in os.listdir(save_dir):
            if fname.endswith(".npz"):
                os.remove(os.path.join(save_dir, fname))
        if os.path.exists(log_file):
            os.remove(log_file)

    params = init_model_params(key, CONFIG)
    opt_state = mla_model.init_optimizer_state(params)
    start_step = 0

    if choice in ("b", "c"):
        ckpt = ckpt_mgr.load_latest() if choice == "b" else ckpt_mgr.load_best()
        if ckpt is None:
            ckpt = ckpt_mgr.load_best() if choice == "b" else ckpt_mgr.load_latest()
        if ckpt:
            params = ckpt["params"]
            opt_state = mla_model.ensure_grokfast_state(ckpt["opt_state"], params)
            start_step = ckpt.get("step", 0)
            print(f"[Resume] Loaded checkpoint from step {start_step} ({save_dir})")

    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))
    auditor = SparkAuditor(tokenizer)
    auditor.start_file_log(
        log_file,
        flush_every=10,
        resume_step=start_step if choice in ("b", "c") and start_step > 0 else None,
    )
    # Wide patience so staged transitions & grokking plateaus are never aborted early
    detector = OverfittingDetector(patience=400, max_degradation=45.0)
    is_staged = mode in ("curriculum", "hard_gated", "wsd_linear")
    use_linear_wsd = mode in ("hard_gated", "wsd_linear")
    controller = CurriculumController(
        total_steps=total_steps,
        hard_gated=(mode == "hard_gated"),
        linear_wsd=(mode == "wsd_linear"),
    )
    val_sets = build_heldout_validation_sets(seed=20260)
    rng = random.Random(42 + start_step)

    best_em = -1.0
    best_val_loss = float("inf")
    t0 = time.time()

    print("\n" + "=" * 72)
    print(f"  CHAPTER 20 TRAINER | Mode: {mode.upper()} | Params: {param_count:,}")
    print(f"  Steps: {total_steps} | Batch: {CONFIG['batch_size']} | SaveDir: {save_dir}")
    print(f"  Log: {log_file}")
    print("=" * 72)

    for step in range(start_step, total_steps):
        if is_staged:
            bucket_len = controller.active_bucket_len
            batch_samples = controller.sample_batch(CONFIG["batch_size"], rng)
            lr = get_wsd_lr(
                step, total_steps, CONFIG["warmup_steps"],
                CONFIG["base_lr"], CONFIG["min_lr"], controller.decay_start_step,
                linear=use_linear_wsd,
            )
        else:
            # Controlled Flat-Random Baseline: uniform T1/T2/T3 at fixed T=128 + Cosine LR
            bucket_len = CONFIG["seq_len"]
            batch_samples = [
                generate_sample_for_tier(rng.choice((1, 2, 3)), rng, split="train")
                for _ in range(CONFIG["batch_size"])
            ]
            lr = get_cosine_lr(
                step, total_steps, CONFIG["warmup_steps"],
                CONFIG["base_lr"], CONFIG["min_lr"]
            )

        bx, by, bw = encode_batch_differential(batch_samples, bucket_len)
        params, opt_state, train_loss, grad_norm = train_step_bucket(
            params, opt_state, jnp.array(bx), jnp.array(by), jnp.array(bw), lr, bucket_len
        )

        if (step + 1) % CONFIG["eval_every"] == 0 or (step + 1) == total_steps:
            val_loss, overall_em, overall_cot, tier_ems, tier_cots = evaluate_heldout(params, val_sets)
            elapsed = time.strftime("%H:%M:%S", time.gmtime(time.time() - t0))
            stage_tag = f"S{controller.stage}(T={bucket_len})" if is_staged else f"FLAT(T={bucket_len})"
            print(
                f"Step {step+1:4d}/{total_steps} | {stage_tag:11s} | "
                f"Loss: {float(train_loss):.4f} | Val Loss: {val_loss:.4f} | "
                f"Val Acc: {overall_em:5.1f}% (T1:{tier_ems[1]:.0f} T2:{tier_ems[2]:.0f} T3:{tier_ems[3]:.0f}) | "
                f"CoT: {overall_cot:5.1f}% | lr: {lr:.2e} [{elapsed}]"
            )
            auditor.log_event(
                step + 1,
                loss=float(train_loss),
                val=float(val_loss),
                em=float(overall_em),
            )

            is_best = (overall_em > best_em) or (overall_em == best_em and val_loss < best_val_loss)
            if is_best:
                best_em = overall_em
                best_val_loss = val_loss
            ckpt_mgr.save(
                params,
                opt_state,
                step + 1,
                metrics={"accuracy": overall_em, "full_result_acc": overall_em, "loss": float(train_loss), "val_loss": val_loss},
                is_best=is_best,
                detector_ref=detector,
            )

            transitioned = False
            if is_staged:
                transitioned = controller.update_from_metrics(step + 1, tier_ems)
                if transitioned:
                    _, new_s, desc = controller.stage_history[-1]
                    print(f"  >>> [CURRICULUM TRANSITION @ Step {step+1}] {desc}")
                    if new_s == 3:
                        n_acc, n_tot = controller.run_star_rejection_sampling(params, rng)
                        print(f"  >>> [STaR REJECTION SAMPLING] Accepted {n_acc}/{n_tot} verified Tier-3 CoT traces into annealing pool.")
                    # Reset overfitting patience after stage transition so new hard data isn't misread as overfitting
                    detector = OverfittingDetector(patience=400, max_degradation=45.0)

            if not transitioned:
                should_stop, stop_msg = detector(overall_em)
                if should_stop:
                    print(f"Early stopping triggered at step {step+1}: {stop_msg}")
                    break

    print("\n" + "=" * 72)
    print(f"  TRAINING COMPLETE ({mode.upper()}) | Best Overall EM: {best_em:.1f}% | Best Val Loss: {best_val_loss:.4f}")
    if is_staged:
        print("  Curriculum Stage Log:")
        for st, snum, desc in controller.stage_history:
            print(f"    Step {st:4d}: Stage {snum} — {desc}")
    print("=" * 72)
    return params


# ==============================================================================
# 11. STANDARDIZED 6-OPTION MENU & CLI ENTRYPOINT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Chapter 20: Master Training Curriculum Trainer")
    parser.add_argument("--baseline", action="store_true",
                        help="Run controlled flat-random Cosine baseline instead of staged curriculum")
    parser.add_argument("--hard_gated", action="store_true",
                        help="Run naive hard-gated 100%-T1 (900-step Stage 1) + Linear WSD starvation ablation")
    parser.add_argument("--linear_wsd", action="store_true",
                        help="Run Soft-Mixture + Linear WSD + 15% Stage-1 replay ablation (Run C)")
    parser.add_argument("--steps", type=int, default=CONFIG["total_steps"],
                        help="Total training steps (default: 3000)")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Override checkpoint directory (for safe ablations)")
    parser.add_argument("--log_file", type=str, default=None,
                        help="Override TSV telemetry log path")
    parser.add_argument("--option", type=str, default=None,
                        help="Non-interactive menu option [a-f]")
    args = parser.parse_args()

    if args.baseline:
        mode = "baseline"
    elif args.hard_gated:
        mode = "hard_gated"
    elif args.linear_wsd:
        mode = "wsd_linear"
    else:
        mode = "curriculum"
    default_dir = f"./checkpoints/chapter20_{mode}"
    default_log = f"chapter_20_{mode}.tsv"
    save_dir = args.save_dir or default_dir
    log_file = args.log_file or default_log

    print("\n" + "=" * 65)
    print("  Chapter 20: Master Training Curriculum (spark_mla)")
    print(f"  Active Mode: {mode.upper()} | Checkpoint Dir: {save_dir}")
    print("=" * 65)
    print("  [a] Train a fresh model from scratch")
    print("  [b] Resume training from the latest checkpoint (fallback to best)")
    print("  [c] Resume training from the overall best checkpoint (fallback to latest)")
    print("  [d] Run interactive inference mode only")
    print("  [e] Freeze best checkpoint parameter states to npz format")
    print("  [f] Run automated test suite (in-distribution + edge cases)")

    choice = args.option.strip().lower() if args.option else input("\nSelect an option [a-f]: ").strip().lower()
    if choice not in ("a", "b", "c", "d", "e", "f"):
        print("Invalid choice. Exiting.")
        return

    os.makedirs(save_dir, exist_ok=True)
    ckpt_mgr = FlatTreeCheckpointManager(save_dir=save_dir, max_checkpoints=3)
    key = jax.random.PRNGKey(42)

    if choice in ("d", "e", "f"):
        best = ckpt_mgr.load_best()
        latest = ckpt_mgr.load_latest() if choice == "f" or best is None else None
        ckpt = best or latest
        if choice == "d":
            params = ckpt["params"] if ckpt else init_model_params(key, CONFIG)
            interactive_mode(params)
        elif choice == "e":
            if not ckpt:
                print("No checkpoint found to freeze.")
                return
            out_npz = os.path.join(save_dir, f"chapter20_{mode}_frozen_best.npz")
            flat = {f"param_{i:04d}": np.array(jax.device_get(arr))
                    for i, arr in enumerate(jax.tree_util.tree_leaves(ckpt["params"]))}
            np.savez_compressed(out_npz, **flat)
            print(f"Frozen production asset saved to: {out_npz} ({len(flat)} arrays)")
        elif choice == "f":
            checkpoint = max(filter(None, (best, latest)),
                             key=lambda item: item["step"], default=None)
            if checkpoint is None:
                raise SystemExit(f"No checkpoint available for evaluation in {save_dir}.")
            print(f"Loaded checkpoint from step {checkpoint['step']}")
            run_automated_test_suite(checkpoint["params"], CONFIG, tokenizer)
        return

    run_training(mode, choice, save_dir, log_file, args.steps)


if __name__ == "__main__":
    main()

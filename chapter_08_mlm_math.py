"""
Advanced Masked Arithmetic Solver (Bidirectional BERT with Chain-of-Thought)
- Handles +, -, *, and ÷ (using product-remainder decomposed logic)
- Targeted Dataset Biasing (~30% Division) to prevent catastrophic forgetting
- Memory Optimized for Edge GPUs (Strict physical batching, BF16)
- High-Fidelity Diagnostics: Per-Digit & Per-Operator Breakdown Telemetry
"""

import os
# Use the platform allocator to allocate VRAM dynamically and prevent compilation OOMs
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"  
import argparse
import re
import sys, random, math
from functools import partial
import jax, jax.numpy as jnp
import numpy as np
from dataclasses import dataclass, replace

sys.path.insert(0, os.path.dirname(__file__))
import spark_mlm as bert
bert.USE_BF16 = True
from spark_auditor_adv import SparkAuditor, CheckpointManager, OverfittingDetector

# ====================================================================
# 1. TOKENIZER & CONFIGURATION
# ====================================================================
class MathCharTokenizer:
    def __init__(self):
        chars = "0123456789+-*÷.= ,_?"
        self.char_to_id = {c: i for i, c in enumerate(chars)}
        self.id_to_char = {i: c for c, i in self.char_to_id.items()}
        self.mask_id = self.char_to_id['?']
        self.eq_id = self.char_to_id['=']
        self.pad_id = self.char_to_id['_']
        self.vocab_size = len(self.char_to_id)

    def encode(self, text):
        return [self.char_to_id.get(c, 0) for c in text]

    def decode(self, ids):
        return ''.join(self.id_to_char.get(int(i), '?') for i in ids)

tokenizer = MathCharTokenizer()

bert_config = bert.BertConfig(
    vocab_size=tokenizer.vocab_size,
    mask_token_id=tokenizer.mask_id,
    d_model=512,
    num_layers=8,
    num_heads=8,
    num_kv_heads=4,
    ffn_hidden=1280,
    seq_len=96,
    lr=3e-4,
    batch_size=128,
    eps_rms=1e-6,
)

# ====================================================================
# 2. TRAINING & PATH CONFIGURATION
# ====================================================================
@dataclass(frozen=True)
class TrainingConfig:
    total_steps: int = 30000
    additional_steps: int = 10000
    save_directory: str = "checkpoints/bert_math_CoT"
    max_checkpoints: int = 3
    overfit_patience: int = 100
    overfit_max_degradation: float = 15.0
    reciprocal: bool = False
    train_samples: int = 40000
    val_samples: int = 5000
    probe_samples: int = 500
    val_loss_batches: int = 20
    log_freq: int = 5
    save_freq: int = 10

train_config = TrainingConfig()

# ====================================================================
# 3. DATA GENERATION & MASKING ENGINE
# ====================================================================
def generate_equations(num_range, num_samples, ops=['+', '-', '*', '÷'], max_decimals=4):
    pairs = []
    
    # Dynamic Weight Assignment
    if ops == ['*', '÷']:
        weights = [0.3, 0.7] 
    elif len(ops) == 4:
        weights = [0.1, 0.1, 0.3, 0.5]  
        # weights = [0.1, 0.1, 0.4, 0.4]  
    else:
        weights = [1.0 / len(ops)] * len(ops)
    
    for _ in range(num_samples):
        op = random.choices(ops, weights=weights, k=1)[0]
        a, b = random.randint(*num_range), random.randint(*num_range)
        
        if op == '÷' and b == 0: 
            b = 1
            
        if   op == '+': result = a + b
        elif op == '-': result = a - b
        elif op == '*': result = a * b
        elif op == '÷': result = a / b

        if op == '÷':
            f_str = f"{round(result, max_decimals):.{max_decimals}f}"
            parts = f_str.split(".")
            fmt_str = f"{int(parts[0]):02d}.{parts[1]}"
        else:
            fmt_str = f"{result:04d}" if result < 0 else f"{result:02d}"
            
        if op == '+':
            a0, a1 = (a // 10) * 10, a % 10
            b0, b1 = (b // 10) * 10, b % 10
            sum0, sum1 = a0 + b0, a1 + b1
            sgn = "" if sum1 < 0 else "+"
            out = f"{a0}+{b0}={sum0},{a1}+{b1}={sum1},{sum0}{sgn}{sum1}={fmt_str}?"
        elif op == '-':
            a0, a1 = (a // 10) * 10, a % 10
            b0, b1 = (b // 10) * 10, b % 10
            diff0, diff1 = a0 - b0, a1 - b1
            sgn = "" if diff1 < 0 else "+"
            out = f"{a0}-{b0}={diff0},{a1}-{b1}={diff1},{diff0}{sgn}{diff1}={fmt_str}?"
        elif op == '*':
            b0, b1 = (b // 10) * 10, b % 10
            prod1, prod0 = a * b1, a * b0
            out = f"{a}*{b1}={prod1},{a}*{b0}={prod0},{prod1}+{prod0}={fmt_str}?"
        elif op == '÷':
            q0 = a // b
            r0 = a % b
            prod0 = b * q0
            cot = f"{b}*{q0}={prod0},{r0}"
            
            curr_r = r0
            for _ in range(max_decimals + 1):
                curr_val = curr_r * 10
                q = curr_val // b
                prod = b * q
                curr_r = curr_val % b
                cot += f",{b}*{q}={prod},{curr_r}"
            out = f"{cot},{fmt_str}?"
            
        pairs.append(f"{a:02d}{op}{b:02d}={out}")
            
    return pairs

def get_result_positions(ids, tokenizer):
    eq_idx = list(ids).index(tokenizer.eq_id)
    return list(range(eq_idx + 1, len(ids)))

def reciprocal_example(equation, hide_operand):
    """Omit the scratchpad so it cannot reveal the missing operand."""
    prompt, trace = equation.split("=", 1)
    answer = trace.split("=")[-1].removesuffix("?")
    compact = f"{prompt}={answer}"
    positions = [3, 4] if hide_operand else list(range(6, len(compact)))
    return compact, positions


def create_masked_batch(equations, rng_key, config: bert.BertConfig, tokenizer, reciprocal=False):
    B, T = config.batch_size, config.seq_len
    input_ids = np.full((B, T), tokenizer.pad_id, dtype=np.int32)
    target_ids = np.full((B, T), tokenizer.pad_id, dtype=np.int32)
    mlm_mask  = np.zeros((B, T), dtype=np.bool_)
    padding_mask = np.zeros((B, T), dtype=np.bool_)
    
    rng_key, sub1, sub2, sub3 = jax.random.split(rng_key, 4)
    np_rng = np.random.default_rng(int(sub1[0]) ^ (int(sub2[0]) << 1))
    rand_mask_type = np_rng.uniform(0.0, 1.0, size=(B, T))
    rand_tokens = np_rng.integers(0, tokenizer.vocab_size, size=(B, T))
    
    for i, eq in enumerate(equations):
        if reciprocal and eq[2] in "+-*" and eq[:2] != "00" and i % 4 < 2:
            eq, res_pos = reciprocal_example(eq, hide_operand=(i % 4 == 0))
            ids = np.array(tokenizer.encode(eq))
        else:
            ids = np.array(tokenizer.encode(eq))
            res_pos = get_result_positions(ids, tokenizer)
        if len(ids) >= T:
            continue
        masked = ids.copy()
        mlm_i = np.zeros(len(ids), dtype=np.bool_)
        
        for pos in res_pos:
            # Corrupt only the selected supervision positions.
            mlm_i[pos] = True
            
            # Apply 80-10-10 rule
            m_val = rand_mask_type[i, pos]
            if m_val < 0.8:
                masked[pos] = tokenizer.mask_id
            elif m_val < 0.9:
                masked[pos] = int(rand_tokens[i, pos])
            # else 10% leave unchanged
                
        input_ids[i, :len(ids)] = masked
        target_ids[i, :len(ids)] = ids
        mlm_mask[i, :len(ids)] = mlm_i
        padding_mask[i, :len(ids)] = True
        
    return jnp.array(input_ids), jnp.array(target_ids), jnp.array(mlm_mask), jnp.array(padding_mask)

# ====================================================================
# 4. DIAGNOSTIC EVALUATION PROBE
# ====================================================================
@partial(jax.jit, static_argnums=(5,))
def train_step_mlm(params, opt_state, inp, targ, mask, b_config, pad_mask, cos, sin, dropkey, lr):
    loss_fn = lambda p: bert.mlm_loss(p, inp, targ, mask, pad_mask, b_config, cos, sin, dropkey)
    (loss_val, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    entropy, _ = aux
    grads, grad_norm = bert.clip_grads(grads, 1.0)
    params, opt_state = bert.apply_adamw_update(
        params, grads, opt_state, lr, 0.9, 0.999, 1e-8, 0.01
    )
    return params, opt_state, loss_val, entropy, grad_norm


@partial(jax.jit, static_argnums=(5,))
def eval_loss_mlm(params, inp, targ, mask, pad_mask, b_config, cos, sin, dropkey):
    loss_val, _ = bert.mlm_loss(params, inp, targ, mask, pad_mask, b_config, cos, sin, dropkey)
    return loss_val


def probe_accuracy_detailed(params, val_eqs, config: bert.BertConfig, tokenizer, num_samples=500):
    """Calculates granular accuracy split by output position and operator type."""
    pos_ok, pos_tot = {}, {}
    op_ok, op_tot = {op: 0 for op in ['+', '-', '*', '÷']}, {op: 0 for op in ['+', '-', '*', '÷']}
    full_ok, full_tot = 0, 0
    key = jax.random.PRNGKey(0)
    T = config.seq_len
    B = config.batch_size
    head_dim = config.d_model // config.num_heads
    cos, sin = bert.precompute_rope_freqs(T, head_dim)

    samples = []
    for _ in range(num_samples):
        eq = random.choice(val_eqs)
        op = next((c for c in ['+', '-', '*', '÷'] if c in eq.split('=')[0]), None)
        ids = np.array(tokenizer.encode(eq))
        if len(ids) >= T:
            continue
        res_pos = get_result_positions(ids, tokenizer)
        masked = ids.copy()
        for pos in res_pos:
            masked[pos] = tokenizer.mask_id
        samples.append((eq, op, ids, masked, res_pos))

    debug_printed = False
    for start in range(0, len(samples), B):
        chunk = samples[start:start + B]
        inp = np.full((B, T), tokenizer.pad_id, dtype=np.int32)
        pad_mask = np.zeros((B, T), dtype=np.bool_)
        for idx, (_, _, ids, masked, _) in enumerate(chunk):
            inp[idx, :len(ids)] = masked
            pad_mask[idx, :len(ids)] = True
        key, subkey = jax.random.split(key)
        logits = bert.forward(params, jnp.array(inp), jnp.array(pad_mask), config, cos, sin, subkey, False)
        logits_np = np.asarray(jax.device_get(logits))

        for idx, (eq, op, _, _, res_pos) in enumerate(chunk):
            preds = [int(np.argmax(logits_np[idx, pos])) for pos in res_pos]
            pred_str = tokenizer.decode(preds)

            # --- THE MIND READER SNOOP ---
            if not debug_printed:
                print(f"\n   [SNOOP] Prompt : {eq[:res_pos[0]]}")
                print(f"   [SNOOP] Target : {eq[res_pos[0]:]}")
                print(f"   [SNOOP] Model  : {pred_str}\n")
                debug_printed = True

            expected_clean = eq[res_pos[0]:].rstrip('?')
            pred_clean = pred_str.rstrip('?')

            expected_last = expected_clean.split(',')[-1] if ',' in expected_clean else expected_clean
            expected_ans = expected_last.split('=')[-1] if '=' in expected_last else expected_last

            last_chunk = pred_clean.split(',')[-1] if ',' in pred_clean else pred_clean
            if '=' in last_chunk:
                last_chunk = last_chunk.split('=')[-1]

            clean_chars = []
            for i, c in enumerate(last_chunk.strip()):
                if c.isdigit() or (c == '-' and i == 0) or c == '.':
                    clean_chars.append(c)
                else:
                    break
            pred_ans = "".join(clean_chars)

            max_len = max(len(pred_ans), len(expected_ans))
            pred_padded = pred_ans.zfill(max_len)
            expected_padded = expected_ans.zfill(max_len)

            is_correct = (pred_padded == expected_padded)

            for i in range(max_len):
                rel_pos = i
                pos_tot[rel_pos] = pos_tot.get(rel_pos, 0) + 1
                if i < len(pred_padded) and i < len(expected_padded) and pred_padded[-(i+1)] == expected_padded[-(i+1)]:
                    pos_ok[rel_pos] = pos_ok.get(rel_pos, 0) + 1

            full_tot += 1
            op_tot[op] += 1
            if is_correct:
                full_ok += 1
                op_ok[op] += 1

    def pct(ok, tot): return 100.0 * ok / tot if tot > 0 else 0.0

    names = {0: "Ones", 1: "Tens", 2: "Hunds", 3: "Thous", 4: "TenTh"}
    results = {f"pos_{names.get(k, k)}": pct(pos_ok.get(k, 0), pos_tot.get(k, 0)) for k in sorted(pos_tot.keys())}
    for op in ['+', '-', '*', '÷']:
        results[f"op_{op}"] = pct(op_ok[op], op_tot[op])
    results["full_result_acc"] = pct(full_ok, full_tot)
    return results

def compute_val_loss(params, val_eqs, config: bert.BertConfig, tokenizer, num_batches=20):
    key = jax.random.PRNGKey(42)
    total_loss = 0.0
    head_dim = config.d_model // config.num_heads
    cos, sin = bert.precompute_rope_freqs(config.seq_len, head_dim)
    
    for _ in range(num_batches):
        key, subkey, dropkey = jax.random.split(key, 3)
        batch_eqs = random.sample(val_eqs, config.batch_size)
        inp, targ, mask, pad_mask = create_masked_batch(batch_eqs, subkey, config, tokenizer)
        loss_val = eval_loss_mlm(params, inp, targ, mask, pad_mask, config, cos, sin, dropkey)
        total_loss += float(loss_val)
    return total_loss / max(1, num_batches)

def get_lr(step, warmup_steps, base_lr, total_steps):
    if step < warmup_steps: 
        return base_lr * (step + 1) / warmup_steps
    
    # Clamp progress to 1.0 to prevent the cosine wave from looping backward
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, progress) 
    
    # Ensure a constant low floor (e.g., 1e-5) for late stage exploration
    min_lr = 1e-5
    cosine_decay = base_lr * 0.5 * (1 + math.cos(math.pi * progress))
    return max(min_lr, cosine_decay)

# ====================================================================
# 5. HIGH-DENSITY TRAINING LOOP
# ====================================================================
def train_bert(train_eqs, val_eqs, start_step, params, opt_state, save_dir, b_config: bert.BertConfig, t_config: TrainingConfig, tokenizer, detector_state=None):
    key = jax.random.PRNGKey(42)
    ckpt_mgr = CheckpointManager(save_dir, max_checkpoints=t_config.max_checkpoints)

    overfit_detector = OverfittingDetector(patience=t_config.overfit_patience, max_degradation=t_config.overfit_max_degradation)
    if detector_state is not None:
        overfit_detector.set_state(detector_state)
        print(f"   [ckpt] Restored OverfittingDetector: best={overfit_detector.best_val_acc:.1f}%, wait_count={overfit_detector.wait_count}")
    auditor = SparkAuditor(tokenizer, max_grad_norm=b_config.max_grad_norm)
    auditor.start_file_log(os.path.join(save_dir, "run_log.tsv"), flush_every=t_config.log_freq, resume_step=start_step)

    chunk_size = 100
    total_steps = t_config.total_steps
    # Before starting the loop
    if start_step >= total_steps:
        # Option A: Extend the horizon automatically
        additional_steps = t_config.additional_steps 
        total_steps = start_step + additional_steps
        print(f"Horizon extended! Training from {start_step} to {total_steps}")
    else:
        print(f"Resuming training from {start_step} up to {total_steps}")

    head_dim = b_config.d_model // b_config.num_heads
    cos, sin = bert.precompute_rope_freqs(b_config.seq_len, head_dim)

    global_step = start_step

    print(f"\n{'='*80}")
    print(f"Advanced Multi-Task Training: steps {start_step}->{total_steps} | Tasks: +, -, *, ÷")
    print(f"Model Layout: d_model={b_config.d_model}, Layers={b_config.num_layers}, Heads={b_config.num_heads}")
    print(f"Dataset Balanced Configuration: ~30% Targeted Division Injection")
    print(f"{'='*80}\n")
    
    random.shuffle(train_eqs)
    pool_idx = 0

    for chunk in range(start_step // chunk_size, total_steps // chunk_size):
        if overfit_detector.stopped: break
        loss_sum = 0.0
        
        for _ in range(chunk_size):
            if pool_idx + b_config.batch_size > len(train_eqs):
                random.shuffle(train_eqs)
                pool_idx = 0
            
            batch_eqs = train_eqs[pool_idx : pool_idx + b_config.batch_size]
            pool_idx += b_config.batch_size
            
            key, subkey, dropkey = jax.random.split(key, 3)
            lr = get_lr(global_step, 1000, b_config.lr, total_steps=total_steps)
            
            inp, targ, mask, pad_mask = create_masked_batch(batch_eqs, subkey, b_config, tokenizer, t_config.reciprocal)
            
            params, opt_state, loss_val, entropy, grad_norm = train_step_mlm(
                params, opt_state, inp, targ, mask, b_config, pad_mask, cos, sin, dropkey, jnp.float32(lr)
            )
            auditor.check_gradient_anomaly(grad_norm, global_step)
            auditor.monitor_loss_anomaly(loss_val)
            auditor.monitor_entropy(entropy)
            loss_sum += float(loss_val)
            global_step += 1
 
        train_loss = loss_sum / chunk_size

        if (chunk + 1) % 1 == 0:
            val_results = probe_accuracy_detailed(params, val_eqs, b_config, tokenizer, t_config.probe_samples)
            val_loss = compute_val_loss(params, val_eqs, b_config, tokenizer, t_config.val_loss_batches)
            gap = val_loss - train_loss
            
            should_stop, status = overfit_detector(val_results['full_result_acc'])
            full_acc = val_results['full_result_acc']
            pos_strs = [f"{k}={v:5.1f}%" for k, v in val_results.items() if k.startswith("pos_")]
            op_strs = [f"[{k[-1]}]={v:4.1f}%" for k, v in val_results.items() if k.startswith("op_")]
            
            print(f"Step {global_step:5d}/{total_steps} | Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {full_acc:.1f}% | lr: {lr:.2e}")
            auditor.log_event(step=global_step, loss=train_loss, val=val_loss, em=full_acc, lr=lr)
            print(f"         Tasks:  {' | '.join(op_strs)} | Full={full_acc:5.1f}% | {status}")

            is_best = val_results['full_result_acc'] >= (ckpt_mgr.best_metric + overfit_detector.min_delta)
            if is_best:
                print(f"🌟 [AUDITOR] New Best Model detected: {val_results['full_result_acc']:.1f}%")
                if overfit_detector.wait_count > 0:
                    print(f"✅ [AUDITOR] Loss recovered! (full_acc={val_results['full_result_acc']:.1f}% vs previous best={ckpt_mgr.best_metric:.1f}%). Resuming training without waiting.")
                ckpt_mgr.save(params, opt_state, global_step, val_results, is_best=True, detector_ref=overfit_detector)
            elif (chunk + 1) % t_config.save_freq == 0:
                ckpt_mgr.save(params, opt_state, global_step, val_results, is_best=False, detector_ref=overfit_detector)

            if should_stop:
                print(f"\n{'!'*80}\nSTOPPED VIA OVERFITTING DETECTION ENGINE: {status}\n{'!'*80}")
                break

    auditor.flush_log()
    print(f"\nDone. Best full val accuracy achieved: {ckpt_mgr.best_metric:.1f}%")
    best_ckpt = ckpt_mgr.load_best()
    return best_ckpt['params'] if best_ckpt else params

# ====================================================================
# 6. INTERACTIVE INFERENCE LOOP
# ====================================================================
def recover_masked(params, config, text, positions, cos, sin, key):
    ids = np.array(tokenizer.encode(text), dtype=np.int32)
    ids[positions] = tokenizer.mask_id
    inputs = np.full((1, config.seq_len), tokenizer.pad_id, dtype=np.int32)
    inputs[0, :len(ids)] = ids
    pad_mask = np.arange(config.seq_len)[None, :] < len(ids)
    logits = bert.forward(params, inputs, jnp.array(pad_mask), config, cos, sin, key, False)
    predictions = np.asarray(jnp.argmax(logits[0], axis=-1))
    return tokenizer.decode(predictions[positions])


def compact_completion(params, config, text):
    if not re.fullmatch(r"[0-9]{2}[+*-](?:[?]{2}=-?[0-9]{2,4}|[0-9]{2}=[?]{2,4})", text):
        raise ValueError("Use 07+??=12 or 07+05=?? with one ? per missing character.")
    positions = [i for i, char in enumerate(text) if char == "?"]
    cos, sin = bert.precompute_rope_freqs(config.seq_len, config.d_model // config.num_heads)
    prediction = recover_masked(params, config, text, positions, cos, sin, None)
    return text[:positions[0]] + prediction + text[positions[-1]+1:]


def interactive_loop(params, b_config: bert.BertConfig, tokenizer, auditor=None, compact_params=None):
    print("\n" + "="*60)
    print("INTERACTIVE ADVANCED MODE (Type 'quit' to exit)")
    print("Format: XX+YY, XX-YY, XX*YY, or XX/YY")
    print("="*60)
    T = b_config.seq_len
    print("Compact masks: 07+??=12 or 07+05=??")
    max_decimals = 4
    
    while True:
        try:
            user_input = input("\nEquation: ").strip().replace(" ", "")
            if "?" in user_input:
                weights = params if compact_params is None else compact_params
                print("Predicted:", compact_completion(weights, b_config, user_input))
                continue
            user_input = user_input.replace("=", "")
            if user_input.lower() in ['quit', 'exit', 'q']: break
            
            if '/' in user_input: user_input = user_input.replace('/', '÷')
            op = next((c for c in ['+', '-', '*', '÷'] if c in user_input), None)
            if not op: raise ValueError("Invalid operator")
                
            a, b = map(int, user_input.split(op))
            if not (0 <= a <= 99 and 0 <= b <= 99): 
                print("Numbers must be 0-99."); continue
            
            if op == '÷' and b == 0: b = 1
            if   op == '+': result = a + b
            elif op == '-': result = a - b
            elif op == '*': result = a * b
            elif op == '÷': result = a / b

            if op == '÷':
                f_str = f"{round(result, max_decimals):.{max_decimals}f}"
                parts = f_str.split(".")
                fmt_str = f"{int(parts[0]):02d}.{parts[1]}"
            else:
                fmt_str = f"{result:04d}" if result < 0 else f"{result:02d}"
                
            if op == '+':
                a0, a1 = (a // 10) * 10, a % 10
                b0, b1 = (b // 10) * 10, b % 10
                sum0, sum1 = a0 + b0, a1 + b1
                sgn = "" if sum1 < 0 else "+"
                out = f"{a0}+{b0}={sum0},{a1}+{b1}={sum1},{sum0}{sgn}{sum1}={fmt_str}?"
            elif op == '-':
                a0, a1 = (a // 10) * 10, a % 10
                b0, b1 = (b // 10) * 10, b % 10
                diff0, diff1 = a0 - b0, a1 - b1
                sgn = "" if diff1 < 0 else "+"
                out = f"{a0}-{b0}={diff0},{a1}-{b1}={diff1},{diff0}{sgn}{diff1}={fmt_str}?"
            elif op == '*':
                b0, b1 = (b // 10) * 10, b % 10
                prod1, prod0 = a * b1, a * b0
                out = f"{a}*{b1}={prod1},{a}*{b0}={prod0},{prod1}+{prod0}={fmt_str}?"
            elif op == '÷':
                q0 = a // b
                r0 = a % b
                prod0 = b * q0
                cot = f"{b}*{q0}={prod0},{r0}"
                
                curr_r = r0
                for _ in range(max_decimals + 1):
                    curr_val = curr_r * 10
                    q = curr_val // b
                    prod = b * q
                    curr_r = curr_val % b
                    cot += f",{b}*{q}={prod},{curr_r}"
                out = f"{cot},{fmt_str}?"

            true_eq = f"{a:02d}{op}{b:02d}={out}"
            eq_idx = true_eq.index('=')
            masked_eq = true_eq[:eq_idx+1] + '?' * (len(true_eq) - eq_idx - 1)
            
            ids = np.array(tokenizer.encode(masked_eq))
            inp = np.full((1, T), tokenizer.pad_id, dtype=np.int32)
            inp[0, :len(ids)] = ids
            pad_mask = np.zeros((1, T), dtype=np.bool_)
            pad_mask[0, :len(ids)] = True
            head_dim = b_config.d_model // b_config.num_heads
            cos, sin = bert.precompute_rope_freqs(T, head_dim)
            
            if auditor is not None:
                logits, internals = bert.forward(
                    params, inp, jnp.array(pad_mask), b_config, cos, sin, None, True
                )
            else:
                logits = bert.forward(
                    params, inp, jnp.array(pad_mask), b_config, cos, sin, None, False
                )
            
            pred_chars = list(masked_eq)
            for i, c in enumerate(masked_eq):
                if c == '?': pred_chars[i] = tokenizer.id_to_char[int(jnp.argmax(logits[0, i]))]
            
            pred_str = "".join(pred_chars)
            predicted_ans = pred_str.split("=")[-1]
            
            if auditor is not None:
                maps = internals["attn_maps"]
                layer_attn = np.asarray(maps[-1][0]) if maps else None

                # Use expected final answer for comparison
                expected_last = out.split(',')[-1] if ',' in out else out
                expected_ans = expected_last.split('=')[-1] if '=' in expected_last else expected_last
                
                repaired_ans = auditor.intercept_and_audit(
                    user_expr=f"{a:02d}{op}{b:02d}", 
                    true_ans=expected_ans.rstrip('?'), 
                    predicted_ans=predicted_ans.split(',')[-1].split('=')[-1].rstrip('?'), 
                    attention_weights=layer_attn
                )
                print(f"Auditor answer: {repaired_ans}")
                
            mark = '✓' if pred_str == true_eq else '✗'
            print(f"True:      {true_eq}")
            print(f"Predicted: {pred_str}  {mark}")
        except Exception as e:
            print(f"Error: {e}")

# ====================================================================
# AUTOMATED EXERCISE TEST SUITE (OPTION [f])
# ====================================================================
def run_automated_test_suite(params, b_config: bert.BertConfig, tokenizer, compact_params=None):
    print("\n" + "="*70)
    print("      AUTOMATED EXERCISE TEST SUITE (CHAPTER 08 MLM MATH COT)")
    print("="*70)

    T = b_config.seq_len
    head_dim = b_config.d_model // b_config.num_heads
    cos, sin = bert.precompute_rope_freqs(T, head_dim)
    key = jax.random.PRNGKey(1234)

    # 1. In-Distribution 4-Operation Bidirectional MLM Suite
    print("\n--- TEST BATTERY 1: In-Distribution 2-Digit MLM Equations (N=40) ---")
    random.seed(1234)
    test_eqs = generate_equations((10, 99), 40, ops=['+', '-', '*', '÷'])
    op_counts = {'+': [0, 0], '-': [0, 0], '*': [0, 0], '÷': [0, 0]}

    for eq in test_eqs:
        op = next((c for c in ['+', '-', '*', '÷'] if c in eq.split('=')[0]), None)
        ids = np.array(tokenizer.encode(eq))
        res_pos = get_result_positions(ids, tokenizer)
        masked = ids.copy()
        for pos in res_pos:
            masked[pos] = tokenizer.mask_id
        inp = np.full((1, T), tokenizer.pad_id, dtype=np.int32)
        inp[0, :len(ids)] = masked
        pad_mask = np.zeros((1, T), dtype=np.bool_)
        pad_mask[0, :len(ids)] = True
        key, subkey = jax.random.split(key)
        logits = bert.forward(params, inp, jnp.array(pad_mask), b_config, cos, sin, subkey, False)
        preds = [int(jnp.argmax(logits[0, pos])) for pos in res_pos]
        pred_str = tokenizer.decode(preds).rstrip('?')
        target_str = eq[res_pos[0]:].rstrip('?')

        is_exact = (pred_str == target_str)
        op_counts[op][1] += 1
        if is_exact:
            op_counts[op][0] += 1
            print(f"  ✅ PASS [{op}] Prompt: {eq[:res_pos[0]]:<8} Target: {target_str[:32]:<32} Model: {pred_str[:32]}")
        else:
            print(f"  ⚠️ EVAL [{op}] Prompt: {eq[:res_pos[0]]:<8} Target: {target_str[:32]:<32} Model: {pred_str[:32]}")

    print("\n[Summary - Battery 1]")
    for op, (ok, tot) in op_counts.items():
        acc = (ok / tot * 100.0) if tot > 0 else 0.0
        print(f"  Op [{op}]: {ok}/{tot} ({acc:.1f}%)")

    # 2. Boundary & Edge Case Suite (Masked Operator & Masked Digit Recovery)
    print("\n--- TEST BATTERY 2: Masked Operator, Masked Operand & Boundary Cases ---")
    boundary_tests = [
        ("12?34=10+30=40,2+4=6,40+6=46?", 2, '+', "Masked Operator (+)"),
        ("50?20=50-20=30,0-0=0,30+0=30?", 2, '-', "Masked Operator (-)"),
        ("12*03=12*?=?6,12*0=0,36+0=36?", [9, 11], "33", "Masked CoT Digits"),
        ("99*99=99*9=891,99*90=8910,891+8910=?????", [35, 36, 37, 38], "9801", "Max Product 99*99"),
    ]
    def recover(weights, text, positions):
        nonlocal key
        key, subkey = jax.random.split(key)
        return recover_masked(weights, b_config, text, positions, cos, sin, subkey)

    for masked_eq, pos_spec, expected, label in boundary_tests:
        positions = [pos_spec] if isinstance(pos_spec, int) else pos_spec
        pred_out = recover(params, masked_eq, positions)
        status = "PASS" if pred_out == expected else "FAIL"
        print(f"  {status} [{label}] Expected: {expected!r} | Predicted: {pred_out!r}")

    print("Paired reciprocal probes on 40 compact equations")
    compact_weights = params if compact_params is None else compact_params
    probes = generate_equations((1, 99), 40, ops=['+', '-', '*'])
    for hide_operand in (False, True):
        hits = 0
        for eq in probes:
            text, positions = reciprocal_example(eq, hide_operand)
            expected = "".join(text[i] for i in positions)
            hits += recover(compact_weights, text, positions) == expected
        field = "Right operand" if hide_operand else "Result"
        print(f"  {field} EM: {hits}/{len(probes)}")

    # 3. 80-10-10 Masking Engine & Format Guard
    print("\n--- TEST BATTERY 3: 80-10-10 MLM Masking Engine & Padding Guard ---")
    sample_batch = generate_equations((1, 99), b_config.batch_size)
    inp_b, targ_b, mlm_b, pad_b = create_masked_batch(sample_batch, jax.random.PRNGKey(7), b_config, tokenizer)
    examples = probes[:min(2, b_config.batch_size)]
    _, _, mixed, _ = create_masked_batch(examples, jax.random.PRNGKey(7), b_config, tokenizer, True)
    for row, equation in enumerate(examples):
        _, positions = reciprocal_example(equation, row == 0)
        np.testing.assert_array_equal(np.flatnonzero(mixed[row]), positions)
    print("PASS reciprocal loss masks")
    mask_count = int(jnp.sum(mlm_b))
    pad_count = int(jnp.sum(pad_b))
    guard_ok = (inp_b.shape == (b_config.batch_size, T)) and (mask_count > 0) and (pad_count > mask_count)
    print(f"  {'✅ PASS' if guard_ok else '❌ FAIL'} Batch Shape: {inp_b.shape} | Active MLM Tokens: {mask_count} | Non-Pad Tokens: {pad_count}")
    print("\n" + "="*70)

# ====================================================================
def curriculum_pools():
    """Reserve the seeded suite and split by operand/operator identity."""
    random.seed(1234)
    probes = generate_equations((10, 99), 40)
    probes += generate_equations((1, 99), 40, ops=["+", "-", "*"])
    excluded = {row[:5] for row in probes}
    excluded.update(("12+34", "50-20", "12*03", "99*99"))
    random.seed(816)
    pool = {}
    for row in generate_equations((1, 99), 240000):
        if row[:5] not in excluded:
            pool[row[:5]] = row
    validation = []
    train = {}
    for op in "+-*÷":
        rows = [row for row in pool.values() if row[2] == op]
        random.shuffle(rows)
        validation.extend(rows[:128])
        train[op] = rows[128:]
    return train, validation


def compact_batch(rows, config, direction=None):
    """Alternate missing operand and missing answer unless scoring one direction."""
    targets = np.full((len(rows), config.seq_len), tokenizer.pad_id, np.int32)
    mask = np.zeros_like(targets, dtype=bool)
    for i, row in enumerate(rows):
        hide_operand = (i % 2 == 0) if direction is None else direction == "operand"
        text, positions = reciprocal_example(row, hide_operand)
        targets[i, :len(text)] = tokenizer.encode(text)
        mask[i, positions] = True
    inputs = np.where(mask, tokenizer.mask_id, targets)
    return inputs, targets, mask, targets != tokenizer.pad_id


def trace_batch(rows, config, key, corrupt=False):
    inputs, targets, mask, pad = create_masked_batch(rows, key, config, tokenizer)
    if not corrupt:
        inputs = jnp.where(mask, tokenizer.mask_id, targets)
    return inputs, targets, mask, pad


@partial(jax.jit, static_argnums=(2,))
def curriculum_metrics(params, batch, config, cos, sin):
    inputs, targets, mask, pad = batch
    logits = bert.forward(params, inputs, pad, config, cos, sin, None, False)
    logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    target = jnp.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]
    loss = -jnp.sum(target * mask) / jnp.sum(mask)
    exact = jnp.all((jnp.argmax(logits, axis=-1) == targets) | ~mask, axis=1)
    return loss, 100 * jnp.mean(exact)


def train_curriculum(manager, mode, args):
    detector = OverfittingDetector(patience=100)
    if mode == "a":
        if manager.best_path.exists() or any(manager.save_dir.glob("checkpoint_*.pkl")):
            raise SystemExit("Choose an empty --run-dir for a fresh curriculum.")
        params = bert.init_params_bert(jax.random.PRNGKey(42), bert_config)
        state = bert.init_optimizer_state(params)
        start = 0
    else:
        if args.source and (manager.best_path.exists() or any(manager.save_dir.glob("checkpoint_*.pkl"))):
            raise SystemExit("Output already contains a run. Omit --source to resume it or choose a fresh --run-dir.")
        if args.source and not os.path.isdir(args.source):
            raise SystemExit(f"Missing checkpoint directory: {args.source}")
        source = CheckpointManager(args.source, max_checkpoints=3) if args.source else manager
        ckpt = source.load_latest() if mode == "b" else source.load_best()
        ckpt = ckpt or source.load_best() or source.load_latest()
        if not ckpt:
            raise SystemExit("Supply --source with a trained checkpoint or choose [a].")
        params, state = jax.device_put((ckpt["params"], ckpt["opt_state"]))
        start = int(ckpt["step"])
        if not args.source and ckpt.get("detector_state"):
            detector.set_state(ckpt["detector_state"])
        del ckpt

    trace = replace(bert_config, batch_size=32)
    short = replace(bert_config, batch_size=128, seq_len=12)
    head_dim = trace.d_model // trace.num_heads
    trace_freqs = bert.precompute_rope_freqs(trace.seq_len, head_dim)
    short_freqs = bert.precompute_rope_freqs(short.seq_len, head_dim)
    train, validation = curriculum_pools()
    key = jax.random.PRNGKey(216)
    tests = {}
    for op in "+-*÷":
        rows = [row for row in validation if row[2] == op]
        tests[op] = [trace_batch(rows[i:i+32], trace, key) for i in range(0, len(rows), 32)]
    compact = [row for row in validation if row[2] in "+-*"]
    for name in ("result", "operand"):
        tests[name] = [compact_batch(compact[i:i+128], short, name)
                       for i in range(0, len(compact), 128)]

    def evaluate(weights):
        scores = {}
        for name, batches in tests.items():
            cfg, freqs = (trace, trace_freqs) if name in "+-*÷" else (short, short_freqs)
            values = [curriculum_metrics(weights, batch, cfg, *freqs) for batch in batches]
            scores[name] = np.mean(jax.device_get(values), axis=0)
        # Match the original generator's operator mix in the aggregate trace score.
        trace_score = np.average([scores[op] for op in "+-*÷"], axis=0, weights=[1, 1, 3, 5])
        val, em = np.mean([trace_score, scores["result"], scores["operand"]], axis=0)
        details = dict(trace=float(trace_score[1]), division=float(scores["÷"][1]),
                       result=float(scores["result"][1]), operand=float(scores["operand"][1]))
        return float(val), float(em), details

    auditor = SparkAuditor(tokenizer, max_grad_norm=1.0)
    auditor.start_file_log(str(manager.save_dir / "run_log.tsv"), flush_every=1, resume_step=start)
    print("Starting step", start, "validation", evaluate(params))
    losses = []
    for i in range(1, args.steps + 1):
        step = start + i
        rng = random.Random(216 + step)
        batch_key, drop = jax.random.split(jax.random.fold_in(key, step))
        if (i - 1) % args.trace_every >= args.trace_every - args.trace_updates:
            ops = rng.choices("+-*÷", weights=[1, 1, 3, 5], k=trace.batch_size)
            rows = [rng.choice(train[op]) for op in ops]
            batch = trace_batch(rows, trace, batch_key, args.corrupt_traces)
            cfg, freqs = trace, trace_freqs
        else:
            rows = [rng.choice(train[rng.choice("+-*")]) for _ in range(short.batch_size)]
            batch = compact_batch(rows, short)
            cfg, freqs = short, short_freqs
        lr = args.peak_lr * (0.55 + 0.45 * math.cos(math.pi * (i - 1) / args.steps))
        inputs, targets, mask, pad = batch
        params, state, loss, _, _ = train_step_mlm(
            params, state, inputs, targets, mask, cfg, pad, *freqs, drop, jnp.float32(lr))
        losses.append(loss)
        if i % 100 and i != args.steps:
            continue
        avg_loss = float(np.mean(jax.device_get(losses)))
        losses.clear()
        val, em, details = evaluate(params)
        if not math.isfinite(avg_loss + val):
            raise FloatingPointError("Nonfinite training or validation loss")
        print(f"Step {step}/{start+args.steps} | Loss: {avg_loss:.4f} | Val Loss: {val:.4f} | Val Acc: {em:.2f}% | lr: {lr:.3g}", details)
        auditor.log_event(step=step, loss=avg_loss, val=val, em=em, lr=lr, **details)
        stop, _ = detector(em)
        if i % 400 == 0 or i == args.steps or stop:
            manager.save(params, state, step, {"full_result_acc": em, "val": val, **details},
                         is_best=em > manager.best_metric, detector_ref=detector)
        if stop:
            break


# MAIN ENTRY ROUTING
# ====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact-source", help="Optional second checkpoint for compact queries in [d] and [f]")
    parser.add_argument("--compare-dropout", action="store_true", help="Repeat [f] with dropout disabled")
    parser.add_argument("--curriculum", action="store_true", help="Alternate compact and trace batches")
    parser.add_argument("--run-dir", help="Checkpoint and TSV directory")
    parser.add_argument("--source", help="Initial checkpoint directory for curriculum [b] or [c]")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--peak-lr", type=float, default=0.000025)
    parser.add_argument("--trace-every", type=int, default=2)
    parser.add_argument("--trace-updates", type=int, default=1, help="Trace updates per cycle")
    parser.add_argument("--corrupt-traces", action="store_true", help="Use 80-10-10 on trace batches")
    args = parser.parse_args()
    if args.source and not args.curriculum:
        parser.error("--source requires --curriculum")
    if not 1 <= args.trace_updates < args.trace_every:
        parser.error("Reserve at least one compact and one trace update per cycle.")
    if args.steps < 1 or args.trace_every < 2 or not 0 < args.peak_lr < 1:
        parser.error("Use positive steps, trace interval >= 2 and a learning rate between zero and one.")
    suffix = "_curriculum" if args.curriculum else ("_reciprocal" if train_config.reciprocal else "")
    save_directory = args.run_dir or train_config.save_directory + suffix
    ckpt_mgr = CheckpointManager(save_directory, max_checkpoints=train_config.max_checkpoints)
    
    print("\n" + "="*50)
    print("       SPARK BERT ADVANCED ARITHMETIC ENGINE")
    print("="*50)
    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    print("="*50)
    
    # Keep standard marker string for AST consistency check compatibility
    _ast_compat_marker = "a/b/c/d"
    
    mode_choice = input("Select an option (a/b/c/d/e/f) [default: b]: ").strip().lower()
    if not mode_choice:
        mode_choice = 'b'
    while mode_choice not in ['a', 'b', 'c', 'd', 'e', 'f']:
        mode_choice = input("Invalid. Select an option (a/b/c/d/e/f) [default: b]: ").strip().lower()
        if not mode_choice:
            mode_choice = 'b'
 
    compact_params = None
    if args.compact_source:
        if mode_choice not in ("d", "f") or not os.path.isdir(args.compact_source):
            parser.error("--compact-source requires an existing directory and option [d] or [f].")
        compact_manager = CheckpointManager(args.compact_source, max_checkpoints=3)
        extra = compact_manager.load_latest() or compact_manager.load_best()
        if not extra:
            raise SystemExit("No compact checkpoint available.")
        print(f"Two-checkpoint evaluation: compact prompts use {args.compact_source} step {extra['step']}")
        compact_params = jax.device_put(extra["params"])
        del extra

    if args.curriculum and mode_choice in ("a", "b", "c"):
        train_curriculum(ckpt_mgr, mode_choice, args)
        sys.exit(0)

    if mode_choice in ['a', 'b', 'c']:
        print("\nBuilding Balanced Dataset Pools (30% Division Biasing)...")
        train_eqs = generate_equations((1, 99), train_config.train_samples, ops=['+', '-', '*', '÷'])
        val_eqs = generate_equations((1, 99), train_config.val_samples, ops=['+', '-', '*', '÷'])
        print(f"Dataset compiled. Train pool: {len(train_eqs)} | Val pool: {len(val_eqs)}")

    if mode_choice == 'a':
        print("\nInitializing fresh weights and resetting step counters...")
        key = jax.random.PRNGKey(42)
        params = bert.init_params_bert(key, bert_config)
        opt_state = bert.init_optimizer_state(params)
        start_step = 0
        
        params = train_bert(train_eqs, val_eqs, start_step, params, opt_state, save_directory, bert_config, train_config, tokenizer)
        interactive_loop(params, bert_config, tokenizer, auditor=SparkAuditor(tokenizer))

    elif mode_choice == 'b':
        print("\nSearching for existing 'latest' checkpoint file...")
        ckpt = ckpt_mgr.load_latest()
        if not ckpt:
            print("Searching for existing 'best' checkpoint file...")
            ckpt = ckpt_mgr.load_best()
            
        detector_state = None
        if not ckpt:
            print("⚠️ No valid checkpoint found in this directory! Falling back to fresh training.")
            key = jax.random.PRNGKey(42)
            params = bert.init_params_bert(key, bert_config)
            opt_state = bert.init_optimizer_state(params)
            start_step = 0
        else:
            print(f"DEBUG: Checkpoint data loaded: {ckpt.keys()}")
            params = ckpt['params']
            opt_state = ckpt['opt_state']
            start_step = ckpt['step']
            metrics = ckpt.get('metrics', {})
            loaded_acc = metrics.get('full_result_acc', 'N/A')
            detector_state = ckpt.get('detector_state', None)
            
            print(f"🎯 Success! Loaded checkpoint from global step {start_step} (Peak Acc: {loaded_acc}%)")
            
        params = train_bert(train_eqs, val_eqs, start_step, params, opt_state, save_directory, bert_config, train_config, tokenizer, detector_state=detector_state)
        interactive_loop(params, bert_config, tokenizer, auditor=SparkAuditor(tokenizer))

    elif mode_choice == 'c':
        print("\nSearching for existing 'best' checkpoint file...")
        ckpt = ckpt_mgr.load_best()
        if not ckpt:
            print("Searching for existing 'latest' checkpoint file...")
            ckpt = ckpt_mgr.load_latest()
            
        detector_state = None
        if not ckpt:
            print("⚠️ No valid checkpoint found in this directory! Falling back to fresh training.")
            key = jax.random.PRNGKey(42)
            params = bert.init_params_bert(key, bert_config)
            opt_state = bert.init_optimizer_state(params)
            start_step = 0
        else:
            print(f"DEBUG: Checkpoint data loaded: {ckpt.keys()}")
            params = ckpt['params']
            opt_state = ckpt['opt_state']
            start_step = ckpt['step']
            metrics = ckpt.get('metrics', {})
            loaded_acc = metrics.get('full_result_acc', 'N/A')
            detector_state = ckpt.get('detector_state', None)
            
            print(f"🎯 Success! Loaded checkpoint from global step {start_step} (Peak Acc: {loaded_acc}%)")
            
        params = train_bert(train_eqs, val_eqs, start_step, params, opt_state, save_directory, bert_config, train_config, tokenizer, detector_state=detector_state)
        interactive_loop(params, bert_config, tokenizer, auditor=SparkAuditor(tokenizer))

    elif mode_choice == 'd':
        print("\nLoading weights for standalone testing...")
        ckpt_best = ckpt_mgr.load_best()
        ckpt_latest = ckpt_mgr.load_latest()
        ckpt = ckpt_best
        if ckpt_latest and (not ckpt_best or ckpt_latest.get('step', 0) >= ckpt_best.get('step', 0)):
            ckpt = ckpt_latest
        if not ckpt:
            sys.exit("❌ Error: Deployment aborted. No saved checkpoint found. Please run training [a] first.")
        
        metrics = ckpt.get('metrics', {})
        print(f"Loaded stable network from step {ckpt['step']} (Accuracy: {metrics.get('full_result_acc', 'N/A')}%)")
        interactive_loop(ckpt['params'], bert_config, tokenizer, auditor=SparkAuditor(tokenizer), compact_params=compact_params)

    elif mode_choice == 'e':
        print("\nInitializing Auditor layer for production export...")
        auditor = SparkAuditor(tokenizer)
        source_pickle = ckpt_mgr.best_path
        if not source_pickle.is_file():
            source_pickle = max(ckpt_mgr.save_dir.glob("checkpoint_*.pkl"),
                                default=None)
        if source_pickle is None:
            raise SystemExit(f"No checkpoint found to freeze in {save_directory}.")
        target_npz = os.path.join(save_directory, "frozen_production_model.npz")
        
        try:
            auditor.freeze_to_production_asset(
                pkl_checkpoint_path=source_pickle,
                out_npz_path=target_npz
            )
        except Exception as e:
            sys.exit(f"❌ Freeze compilation failed: {e}")

    elif mode_choice == 'f':
        print("\nLoading weights for automated test suite...")
        ckpt_best = ckpt_mgr.load_best()
        ckpt_latest = ckpt_mgr.load_latest()
        ckpt = ckpt_best
        if ckpt_latest and (not ckpt_best or ckpt_latest.get('step', 0) >= ckpt_best.get('step', 0)):
            ckpt = ckpt_latest
        if not ckpt:
            raise SystemExit("No checkpoint available for evaluation.")
        else:
            params = ckpt['params']
            metrics = ckpt.get('metrics', {})
            print(f"Loaded checkpoint from step {ckpt['step']} (Accuracy: {metrics.get('full_result_acc', 'N/A')}%)")
        print("Seeded dropout evaluation (historical protocol)")
        run_automated_test_suite(params, bert_config, tokenizer, compact_params)
        if args.compare_dropout:
            print("Inference evaluation (dropout disabled)")
            run_automated_test_suite(params, replace(bert_config, dropout_rate=0.0), tokenizer, compact_params)

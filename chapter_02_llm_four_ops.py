# spark_math_research_loop_adv.py
"""
Advanced closed‑loop research pipeline for character‑level arithmetic.
Supports +, -, *, ÷ operators with granular positional telemetry.
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"  
import argparse
import sys, random, math
import jax, jax.numpy as jnp
import numpy as np
from dataclasses import dataclass

import spark_llm as spark_model 
spark_model.USE_BF16 = False 

from spark_auditor_adv import SparkAuditor, CheckpointManager, OverfittingDetector

# ====================================================================
# 1. TOKENIZER & CONFIGURATION
# ====================================================================
class MathCharTokenizer:
    def __init__(self):
        chars = "0123456789+-*=÷. ?" # Added *, ÷, . for division
        self.char_to_id = {c: i for i, c in enumerate(chars)}
        self.id_to_char = {i: c for c, i in self.char_to_id.items()}
        self.eos_id = self.char_to_id['?']
        self.vocab_size = len(self.char_to_id)

    def encode(self, text):
        return [self.char_to_id.get(c, 0) for c in text]

    def decode(self, ids):
        return ''.join(self.id_to_char.get(int(i), '?') for i in ids)

tokenizer = MathCharTokenizer()

# Match bert_math_adv.py config
spark_model.CONFIG.update({
    "d_model": 512,
    "num_layers": 8,
    "num_heads": 8,
    "num_kv_heads": 8,
    "ffn_hidden": 1280,
    "seq_len": 32,
    "vocab_size": tokenizer.vocab_size,
    "lr": 3e-4,               
    "batch_size": 128,         
    "chunk_size": 20,
    "max_grad_norm": 1.0,
    "weight_decay": 0.01,
    "dropout_rate": 0.1,
    "warmup_steps": 1000,
    "grokfast_alpha": 0.98,
    "grokfast_lambda": 2.0,
})
model_config = spark_model.CONFIG

@dataclass(frozen=True)
class TrainingConfig:
    total_steps: int = 20000
    additional_steps: int = 10000
    save_directory: str = "checkpoints/chapter02_four_ops"
    max_checkpoints: int = 3
    overfit_patience: int = 100
    overfit_max_degradation: float = 15.0
    train_samples: int = 40000
    val_samples: int = 1000
    probe_samples: int = 50
    val_loss_batches: int = 10
    log_freq: int = 1
    save_freq: int = 100

train_config = TrainingConfig()

# ====================================================================
# 2. DATA GENERATION & BATCHING
# ====================================================================
def generate_equations(num_range, num_samples, ops=['+', '-', '*', '÷'], max_decimals=4):
    pairs = []
    
    if ops == ['*', '÷']:
        weights = [0.3, 0.7] 
    elif len(ops) == 4:
        weights = [0.1, 0.1, 0.4, 0.4]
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
            
        inp = f"{a:02d}{op}{b:02d}=?"
        out = f"{fmt_str}?"
        pairs.append((inp, out))
            
    return pairs

def tokens_from_pairs(pairs):
    all_ids = []
    for inp, out in pairs:
        all_ids.extend(tokenizer.encode(inp + out))
    return jnp.array(all_ids, dtype=jnp.int32)

def create_batch(train_data, rng_key, config):
    B, T = config["batch_size"], config["seq_len"]
    idx = jax.random.randint(rng_key, (B,), 0, len(train_data) - T - 1)
    batch = jax.vmap(lambda s: jax.lax.dynamic_slice(train_data, (s,), (T,)))(idx)
    return batch[:, :-1], batch[:, 1:]

# ====================================================================
# 3. DIAGNOSTIC EVALUATION PROBE
# ====================================================================
def predict(params, equation_str):
    ids = tokenizer.encode(equation_str)
    head_dim = model_config["d_model"] // model_config["num_heads"]
    num_layers = model_config["num_layers"]
    num_kv_heads = model_config["num_kv_heads"]
    seq_len = model_config["seq_len"]

    cache_dtype = jnp.bfloat16 if spark_model.USE_BF16 else jnp.float32
    kv_cache = {
        "k": jnp.zeros((num_layers, 1, num_kv_heads, seq_len, head_dim), dtype=cache_dtype),
        "v": jnp.zeros((num_layers, 1, num_kv_heads, seq_len, head_dim), dtype=cache_dtype)
    }

    for step, tok in enumerate(ids[:-1]):
        single = jnp.array([[tok]], dtype=jnp.int32)
        _, kv_cache = spark_model.generation_step_cached(
            params, kv_cache, jnp.array(step, dtype=jnp.int32), single,
            seq_len, model_config["num_heads"], num_kv_heads, head_dim,
            model_config["eps_rms"]
        )

    generated = []
    current_token = ids[-1]
    for step in range(len(ids)-1, seq_len):
        single = jnp.array([[current_token]], dtype=jnp.int32)
        logits, kv_cache = spark_model.generation_step_cached(
            params, kv_cache, jnp.array(step, dtype=jnp.int32), single,
            seq_len, model_config["num_heads"], num_kv_heads, head_dim,
            model_config["eps_rms"]
        )
        if len(generated) == 0:
            logits = logits.at[0, tokenizer.eos_id].set(-1e9)
        next_token = int(jnp.argmax(logits[0]))
        generated.append(next_token)
        if next_token == tokenizer.eos_id:
            break
        current_token = next_token
    return tokenizer.decode(generated).rstrip('?')

def probe_accuracy_detailed(params, val_pairs, config, tokenizer, num_samples=500):
    pos_ok, pos_tot = {}, {}
    op_ok, op_tot = {op: 0 for op in ['+', '-', '*', '÷']}, {op: 0 for op in ['+', '-', '*', '÷']}
    full_ok, full_tot = 0, 0
    
    for inp, expected in random.sample(val_pairs, min(num_samples, len(val_pairs))):
        pred = predict(params, inp).strip()
        expected_clean = expected.rstrip('?')
        op = next((c for c in ['+', '-', '*', '÷'] if c in inp), None)
        if not op: continue

        # Pad left to align right
        max_len = max(len(pred), len(expected_clean))
        pred_padded = pred.zfill(max_len)
        expected_padded = expected_clean.zfill(max_len)

        all_correct = True
        for i in range(max_len):
            rel_pos = max_len - 1 - i
            pos_tot[rel_pos] = pos_tot.get(rel_pos, 0) + 1
            if pred_padded[i] == expected_padded[i]:
                pos_ok[rel_pos] = pos_ok.get(rel_pos, 0) + 1
            else:
                all_correct = False
                
        full_tot += 1
        op_tot[op] += 1
        if all_correct:
            full_ok += 1
            op_ok[op] += 1

    def pct(ok, tot): return 100.0 * ok / tot if tot > 0 else 0.0

    names = {0: "Ones", 1: "Tens", 2: "Hunds", 3: "Thous", 4: "TenTh"}
    results = {f"pos_{names.get(k, k)}": pct(pos_ok.get(k, 0), pos_tot.get(k, 0)) for k in sorted(pos_tot.keys())}
    for op in ['+', '-', '*', '÷']:
        results[f"op_{op}"] = pct(op_ok[op], op_tot[op])
    results["full_result_acc"] = pct(full_ok, full_tot)
    return results

def compute_val_loss(params, val_ids, config, tokenizer, num_batches=20):
    total_loss = 0.0
    key = jax.random.PRNGKey(999)
    B, T = config["batch_size"], config["seq_len"]
    
    for _ in range(num_batches):
        key, subkey = jax.random.split(key)
        idx = jax.random.randint(subkey, (B,), 0, len(val_ids)-T-1)
        batch = jax.vmap(lambda s: jax.lax.dynamic_slice(val_ids, (s,), (T,)))(idx)
        x, y = batch[:, :-1], batch[:, 1:]
        
        # Use the actual sequence length of x
        logits = spark_model.forward(params, x, x.shape[1],
                                     config["num_heads"],
                                     config["num_kv_heads"],
                                     config["d_model"]//config["num_heads"],
                                     config["eps_rms"], False)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        one_hot = jax.nn.one_hot(y, logits.shape[-1])
        loss = -jnp.mean(jnp.sum(one_hot * log_probs, axis=-1))
        total_loss += float(loss)
    return total_loss / max(1, num_batches)

def get_lr(step, warmup_steps, base_lr, total_steps):
    if step < warmup_steps: 
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, progress) 
    min_lr = 1e-5
    cosine_decay = base_lr * 0.5 * (1 + math.cos(math.pi * progress))
    return max(min_lr, cosine_decay)

@jax.jit
def compute_loss_and_grads(params, x, y):
    def loss_fn(p):
        # Use the actual sequence length of x
        logits = spark_model.forward(p, x, x.shape[1],
                                     model_config["num_heads"], 
                                     model_config["num_kv_heads"], 
                                     model_config["d_model"] // model_config["num_heads"], 
                                     model_config["eps_rms"], False)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        one_hot = jax.nn.one_hot(y, logits.shape[-1])
        loss = -jnp.mean(jnp.sum(one_hot * log_probs, axis=-1))
        probs = jnp.exp(log_probs)
        entropy = -jnp.mean(jnp.sum(probs * log_probs, axis=-1))
        return loss, entropy
    return jax.value_and_grad(loss_fn, has_aux=True)(params)

# ====================================================================
# 4. HIGH-DENSITY TRAINING LOOP
# ====================================================================
def train_model(train_data, val_data, val_pairs, start_step, params, opt_state, save_dir, m_config, t_config, tokenizer, detector_state=None):
    key = jax.random.PRNGKey(42)
    ckpt_mgr = CheckpointManager(save_dir, max_checkpoints=t_config.max_checkpoints)

    overfit_detector = OverfittingDetector(patience=t_config.overfit_patience, max_degradation=t_config.overfit_max_degradation)
    if detector_state is not None:
        overfit_detector.set_state(detector_state)
        print(f"   [ckpt] Restored OverfittingDetector: best={overfit_detector.best_val_acc:.1f}%, wait_count={overfit_detector.wait_count}")
    elif start_step == 0:
        # If starting fresh, reset the checkpoint manager's metric so it doesn't compare against a previous run's checkpoint
        ckpt_mgr.best_metric = float('-inf')
        if os.path.exists(save_dir):
            for fname in os.listdir(save_dir):
                if fname.endswith(".pkl"):
                    os.remove(os.path.join(save_dir, fname))
        
    auditor = SparkAuditor(tokenizer, max_grad_norm=m_config["max_grad_norm"])
    auditor.start_file_log(os.path.join(save_dir, "run_log.tsv"), flush_every=t_config.log_freq, resume_step=start_step)

    chunk_size = m_config["chunk_size"]
    total_steps = t_config.total_steps
    if start_step >= total_steps:
        total_steps = start_step + t_config.additional_steps
        print(f"Horizon extended! Training from {start_step} to {total_steps}")
    else:
        print(f"Resuming training from {start_step} up to {total_steps}")

    global_step = start_step

    print(f"\n{'='*80}")
    print(f"Advanced Research Loop Training: steps {start_step}->{total_steps}")
    print(f"Model Layout: d_model={m_config['d_model']}, Layers={m_config['num_layers']}, Heads={m_config['num_heads']}")
    print(f"{'='*80}\n")
    
    hundred_pct_count = 0

    val_results = {}
    try:
        for chunk in range(start_step // chunk_size, total_steps // chunk_size):
            if overfit_detector.stopped: break
            loss_sum = 0.0
            
            for _ in range(chunk_size):
                key, subkey = jax.random.split(key)
                lr = get_lr(global_step, m_config["warmup_steps"], m_config["lr"], total_steps=total_steps)
                
                x, y = create_batch(train_data, subkey, m_config)
                
                (loss, entropy), grads = compute_loss_and_grads(params, x, y)
                
                grads, grad_norm = spark_model.clip_grads(grads, m_config["max_grad_norm"])
                
                auditor.check_gradient_anomaly(grad_norm, global_step)
                auditor.monitor_loss_anomaly(loss)
                auditor.monitor_entropy(entropy)
                
                params, opt_state = spark_model.apply_adamw_update(
                    params, grads, opt_state, jnp.float32(lr), 
                    m_config["adam_b1"], m_config["adam_b2"], 
                    m_config["adam_eps"], m_config["weight_decay"],
                    m_config["grokfast_alpha"], m_config["grokfast_lambda"]
                )
                loss_sum += float(loss)
                global_step += 1

            train_loss = loss_sum / chunk_size

            if (chunk + 1) % 1 == 0:
                val_results = probe_accuracy_detailed(params, val_pairs, m_config, tokenizer, t_config.probe_samples)
                val_loss = compute_val_loss(params, val_data, m_config, tokenizer, t_config.val_loss_batches)
                gap = val_loss - train_loss
                
                should_stop, status = overfit_detector(val_results['full_result_acc'])
                
                full_acc = val_results['full_result_acc']
                print(f"Step {global_step}/{total_steps} | Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {full_acc:.1f}% | gn: {grad_norm:.2f} | lr: {lr:.2e}")
                
                auditor.log_event(step=global_step, loss=train_loss, val=val_loss, em=full_acc)
                
                pos_strs = [f"{k}={v:5.1f}%" for k, v in val_results.items() if k.startswith("pos_")]
                op_strs = [f"[{k[-1]}]={v:4.1f}%" for k, v in val_results.items() if k.startswith("op_")]
                print(f"         Digits: {' | '.join(pos_strs)}")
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
                    
                if val_results['full_result_acc'] >= 100.0:
                    hundred_pct_count += 1
                    if hundred_pct_count >= 5:
                        print(f"\n{'!'*80}\nFAST-TRACK STOP: Reached and held 100% accuracy for 5 chunks.\n{'!'*80}")
                        break
                else:
                    hundred_pct_count = 0
                
    except KeyboardInterrupt:
        print(f"\n\n⚠️ KeyboardInterrupt caught! Saving emergency checkpoint at step {global_step} before exiting...")
        ckpt_mgr.save(params, opt_state, global_step, val_results, is_best=False, detector_ref=overfit_detector)
        print("✅ Emergency checkpoint saved.")

    print(f"\nDone. Best full val accuracy achieved: {ckpt_mgr.best_metric:.1f}%")
    best_ckpt = ckpt_mgr.load_best()
    return best_ckpt['params'] if best_ckpt else params

# ====================================================================
# 5. INTERACTIVE INFERENCE LOOP
# ====================================================================
def show_attention(params, equation_str, hide_eos=True):
    ids = tokenizer.encode(equation_str)
    T = min(len(ids), model_config["seq_len"])
    padded = ids[:T] + [0] * (model_config["seq_len"] - T)
    x = jnp.array([padded], dtype=jnp.int32)

    logits, attn_maps = spark_model.forward(
        params, x,
        model_config["seq_len"],
        model_config["num_heads"],
        model_config["num_kv_heads"],
        model_config["d_model"] // model_config["num_heads"],
        model_config["eps_rms"],
        return_internals=True
    )

    all_labels = [tokenizer.id_to_char.get(t, '?') for t in padded[:T]]

    if hide_eos:
        keep_idx = [i for i, lab in enumerate(all_labels) if lab != '?']
        if not keep_idx:
            print("(No tokens left to display)")
            return
        labels = [all_labels[i] for i in keep_idx]
        eq_str = "".join(labels)
    else:
        keep_idx = list(range(T))
        labels = all_labels
        eq_str = "".join(all_labels)

    K = len(keep_idx)
    num_layers = len(attn_maps)

    def render_block(attn_map):
        full = np.array(jnp.mean(attn_map[0], axis=0))
        sub = full[np.ix_(keep_idx, keep_idx)]
        rows = []
        for i in range(K):
            row = f"{labels[i]:>3} | "
            for j in range(K):
                w = sub[i, j]
                if w < 0.05:     row += "."
                elif w < 0.20:   row += "*"
                elif w < 0.50:   row += "#"
                else:            row += "█"
            rows.append(row)
        return rows

    blocks = [render_block(m) for m in attn_maps]
    ROW_LABEL_WIDTH = 6
    SPACER = "   "

    top_line = " " * ROW_LABEL_WIDTH
    for idx in range(num_layers):
        top_line += eq_str.ljust(K)
        if idx < num_layers - 1:
            top_line += SPACER
    print(top_line)

    for r in range(K):
        line = ""
        for idx in range(num_layers):
            line += blocks[idx][r]
            if idx < num_layers - 1:
                line += SPACER
        print(line)

    bottom_line = " " * ROW_LABEL_WIDTH
    for idx in range(num_layers):
        bottom_line += f"Layer {idx+1}".center(K)
        if idx < num_layers - 1:
            bottom_line += SPACER
    print(bottom_line)
    print("-" * (len(top_line) + 2))

def interactive_loop(params, m_config, tokenizer, auditor=None):
    print("\n" + "="*60)
    print("INTERACTIVE ARITHMETIC TEST (ADVANCED)")
    print("Type an equation like '7*8' or 'exit' to quit.")
    print("Type 'heatmap on' / 'heatmap off' to toggle auto‑heatmaps.\n")
    print("="*60)
    
    auto_heatmap = False
    while True:
        try:
            user_in = input("\nInput: ").strip()
        except EOFError:
            break
            
        if user_in.lower() in ['quit', 'exit', 'q']: break
        if user_in.lower() == 'heatmap on':
            auto_heatmap = True
            print("Auto‑heatmap: ON")
            continue
        if user_in.lower() == 'heatmap off':
            auto_heatmap = False
            print("Auto‑heatmap: OFF")
            continue
        if not user_in: continue

        user_in = user_in.replace('/', '÷')

        if user_in.endswith("=?"): core = user_in[:-2]
        elif user_in.endswith("="): core = user_in[:-1]
        elif user_in.endswith("?"): core = user_in[:-1]
        else: core = user_in

        op = next((c for c in ['+', '-', '*', '÷'] if c in core), None)
        if op is None:
            print("  Invalid format. Use e.g. 7*8 or 12÷5")
            continue

        parts = core.split(op)
        if len(parts) != 2:
            print("  Invalid format.")
            continue

        try:
            a = int(parts[0])
            b = int(parts[1])
        except ValueError:
            print("  Invalid numbers.")
            continue

        padded_input = f"{a:02d}{op}{b:02d}=?"
        padded_answer = predict(params, padded_input)
        
        try:
            if op != '÷':
                clean_answer = str(int(padded_answer))
            else:
                clean_answer = padded_answer
        except ValueError:
            clean_answer = padded_answer

        print(f"  {a}{op}{b} = {clean_answer}")
        
        if auto_heatmap:
            show_attention(params, padded_input + padded_answer)
        else:
            try:
                show = input("Show attention heatmap? (y/n): ").strip().lower().startswith('y')
            except EOFError:
                break
            if show:
                show_attention(params, padded_input + padded_answer)

# ====================================================================
# AUTOMATED EXERCISE TEST SUITE
# ====================================================================
def run_automated_test_suite(params, m_config, tokenizer):
    print("\n" + "="*70)
    print("      AUTOMATED EXERCISE TEST SUITE (CHAPTER 02 FOUR OPS)")
    print("="*70)
    
    # Exercise the same percentage-point API used by the training loop.
    monitor = OverfittingDetector(patience=2, min_delta=0.5, max_degradation=15.0)
    assert not monitor(90.0)[0]
    assert not monitor(90.5)[0]
    assert monitor(90.5)[0]
    monitor = OverfittingDetector(patience=3, max_degradation=15.0)
    assert not monitor(90.0)[0]
    assert not monitor(50.0)[0]
    assert monitor(49.9)[0]
    print("PASS detector checks: strict improvement, patience and >40-point drop")

    # 1. In-distribution suite
    print("\n--- TEST BATTERY 1: In-Distribution 2-Digit Equations ---")
    random.seed(1234)
    test_pairs = generate_equations((10, 99), 40)
    op_counts = {'+': [0, 0], '-': [0, 0], '*': [0, 0], '÷': [0, 0]}

    for inp, expected in test_pairs:
        op = next((c for c in ['+', '-', '*', '÷'] if c in inp), None)
        pred = predict(params, inp).strip()
        expected_clean = expected.rstrip('?')
        is_exact = (pred.zfill(len(expected_clean)) == expected_clean.zfill(len(expected_clean)))

        op_counts[op][1] += 1
        if is_exact:
            op_counts[op][0] += 1
            print(f"  ✅ PASS [{op}] Input: {inp:<10} Target: {expected_clean:<15} Model: {pred}")
        else:
            print(f"  ❌ FAIL [{op}] Input: {inp:<10} Target: {expected_clean:<15} Model: {pred}")

    print("\n[Summary - Battery 1]")
    for op, (ok, tot) in op_counts.items():
        acc = (ok / tot * 100.0) if tot > 0 else 0.0
        print(f"  Op [{op}]: {ok}/{tot} ({acc:.1f}%)")

    # 2. Edge Case Suite
    print("\n--- TEST BATTERY 2: Edge Cases & Boundary Conditions ---")
    edge_cases = [
        ("01+01=?", "02", "1+1 (padded)"),
        ("01+02=?", "03", "1+2 (padded)"),
        ("05-02=?", "03", "5-2 (padded)"),
        ("02*03=?", "06", "2*3 (padded)"),
        ("01÷02=?", "00.5000", "1/2 (padded)"),
        ("01÷04=?", "00.2500", "1/4 (padded)"),
        ("03÷04=?", "00.7500", "3/4 (padded)"),
        ("12÷12=?", "01.0000", "12/12 (equal)"),
        ("99÷99=?", "01.0000", "99/99 (equal)"),
        ("10-20=?", "-010", "10-20 (negative)"),
        ("31-82=?", "-051", "31-82 (negative)"),
        ("99*99=?", "9801", "99*99 (max range)"),
    ]

    edge_ok = 0
    for prompt, target, label in edge_cases:
        pred = predict(params, prompt).strip()
        ok = (pred == target)
        if ok:
            edge_ok += 1
        status = "✅ PASS" if ok else "⚠️ PARTIAL/FAIL"
        print(f"  {status} [{label:<17}] Prompt: {prompt:<10} Target: {target:<10} Output: {pred}")

    # 3. Format & Normalization Guard
    print("\n--- TEST BATTERY 3: Format & Normalization Guard ---")
    raw_inputs = [("7*8", "07*08=?"), ("12/5", "12÷05=?"), ("3+4=?", "03+04=?")]
    for raw_in, expected_norm in raw_inputs:
        clean = raw_in.replace('/', '÷').rstrip('=?')
        op = next(c for c in ['+', '-', '*', '÷'] if c in clean)
        a_str, b_str = clean.split(op)
        norm_in = f"{int(a_str):02d}{op}{int(b_str):02d}=?"
        pred = predict(params, norm_in).strip()
        norm_ok = norm_in == expected_norm
        status = "✅ PASS" if norm_ok else "❌ FAIL"
        print(f"  {status} normalization only | Raw: {raw_in:<8} -> Normalized: {norm_in:<10} -> Output: {pred}")

    print("\n" + "="*70)

# ====================================================================
def answer_batch(rows):
    # Seven prompt characters, at most seven answer characters and one terminator.
    ids = np.zeros((len(rows), 16), np.int32)
    mask = np.zeros_like(ids, dtype=bool)
    for i, (prompt, answer) in enumerate(rows):
        sequence = tokenizer.encode(prompt + answer)
        ids[i, :len(sequence)] = sequence
        mask[i, len(prompt):len(sequence)] = True
    return ids[:, :-1], ids[:, 1:], mask[:, 1:]


@jax.jit
def answer_metrics(params, batch):
    x, y, mask = batch
    cfg = model_config
    logits = spark_model.forward(params, x, x.shape[1], cfg["num_heads"],
                                 cfg["num_kv_heads"], cfg["d_model"] // cfg["num_heads"],
                                 cfg["eps_rms"], False)
    logp = jax.nn.log_softmax(logits, axis=-1)
    target = jnp.take_along_axis(logp, y[..., None], axis=-1)[..., 0]
    loss = -jnp.sum(target * mask) / jnp.sum(mask)
    exact = jnp.all((jnp.argmax(logits, axis=-1) == y) | ~mask, axis=1)
    return loss, 100 * jnp.mean(exact)


@jax.jit
def answer_update(params, state, batch, lr):
    (loss, _), grads = jax.value_and_grad(answer_metrics, has_aux=True)(params, batch)
    cfg = model_config
    grads, _ = spark_model.clip_grads(grads, cfg["max_grad_norm"])
    params, state = spark_model.apply_adamw_update(
        params, grads, state, lr, cfg["adam_b1"], cfg["adam_b2"], cfg["adam_eps"],
        cfg["weight_decay"], cfg["grokfast_alpha"], cfg["grokfast_lambda"])
    return params, state, loss


def train_answers(manager, mode, args):
    detector = OverfittingDetector(patience=100)
    if mode == "a":
        if manager.best_path.exists() or any(manager.save_dir.glob("checkpoint_*.pkl")):
            raise SystemExit("Choose an empty --run-dir for a fresh answer-only run.")
        cfg = model_config
        params = spark_model.init_params(jax.random.PRNGKey(42), tokenizer.vocab_size,
                                         cfg["d_model"], cfg["num_layers"],
                                         cfg["num_heads"], cfg["num_kv_heads"])
        state = spark_model.init_optimizer_state(params)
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
            raise SystemExit("No answer checkpoint found. Supply --source or choose [a].")
        params, state = jax.device_put((ckpt["params"], ckpt["opt_state"]))
        start = int(ckpt["step"])
        if not args.source and ckpt.get("detector_state"):
            detector.set_state(ckpt["detector_state"])
        del ckpt

    random.seed(1234)
    excluded = {x for x, _ in generate_equations((10, 99), 40)}
    random.seed(816)
    pool = {}
    for prompt, answer in generate_equations((1, 99), 240000):
        if prompt not in excluded:
            pool[prompt] = answer
    rows = list(pool.items())
    random.shuffle(rows)
    validation = answer_batch(rows[:512])
    train = rows[512:]
    auditor = SparkAuditor(tokenizer, max_grad_norm=1.0)
    auditor.start_file_log(str(manager.save_dir / "run_log.tsv"), flush_every=1, resume_step=start)
    print("Starting step", start, "validation loss and EM", answer_metrics(params, validation))
    for i in range(1, args.steps + 1):
        step = start + i
        lr = args.peak_lr * (0.55 + 0.45 * math.cos(math.pi * (i - 1) / args.steps))
        batch = answer_batch(random.choices(train, k=64))
        params, state, loss = answer_update(params, state, batch, jnp.float32(lr))
        if i % 200 and i != args.steps:
            continue
        val, em = map(float, answer_metrics(params, validation))
        if not math.isfinite(float(loss) + val):
            raise FloatingPointError("Nonfinite training or validation loss")
        print(f"Step {step}/{start+args.steps} | Loss: {loss:.4f} | Val Loss: {val:.4f} | Val Acc: {em:.2f}% | lr: {lr:.3g}")
        auditor.log_event(step=step, loss=float(loss), val=val, em=em, lr=lr)
        stop, _ = detector(em)
        if i % 1000 == 0 or i == args.steps or stop:
            manager.save(params, state, step, {"full_result_acc": em, "val": val},
                         is_best=em > manager.best_metric, detector_ref=detector)
        if stop:
            break


# MAIN ENTRY ROUTING
# ====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--answer-only", action="store_true", help="Train complete examples with answer-only loss")
    parser.add_argument("--run-dir", help="Checkpoint and TSV directory")
    parser.add_argument("--source", help="Initial checkpoint directory for answer-only [b] or [c]")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--peak-lr", type=float, default=0.0002)
    args = parser.parse_args()
    if args.source and not args.answer_only:
        parser.error("--source requires --answer-only")
    if args.steps < 1 or not 0 < args.peak_lr < 1:
        parser.error("Set positive steps and a learning rate between zero and one.")
    save_directory = args.run_dir or train_config.save_directory + ("_answers" if args.answer_only else "")
    ckpt_mgr = CheckpointManager(save_directory, max_checkpoints=train_config.max_checkpoints)
    
    print("\n" + "="*50)
    print("       SPARK RESEARCH PIPELINE ADVANCED TEMPLATE")
    print("="*50)
    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    print("="*50)
    
    mode_choice = input("Select an option (a/b/c/d/e/f) [default: b]: ").strip().lower()
    if not mode_choice:
        mode_choice = 'b'
    while mode_choice not in ['a', 'b', 'c', 'd', 'e', 'f']:
        mode_choice = input("Invalid. Select an option (a/b/c/d/e/f) [default: b]: ").strip().lower()
        if not mode_choice:
            mode_choice = 'b'

    if args.answer_only and mode_choice in ("a", "b", "c"):
        train_answers(ckpt_mgr, mode_choice, args)
        sys.exit(0)

    if mode_choice in ['a', 'b', 'c']:
        print("\nBuilding Dataset Pools...")
        random.seed(42)
        train_pairs = generate_equations((1, 99), train_config.train_samples)
        val_pairs   = generate_equations((1, 99), train_config.val_samples)
        
        train_ids = tokens_from_pairs(train_pairs)
        val_ids   = tokens_from_pairs(val_pairs)
        
        train_data = jax.device_put(train_ids)
        val_data = jax.device_put(val_ids)
        print(f"Dataset compiled. Train tokens: {len(train_data)} | Val tokens: {len(val_data)}")

    if mode_choice == 'a':
        print("\nInitializing fresh weights and resetting step counters...")
        key = jax.random.PRNGKey(42)
        
        params = spark_model.init_params(
            key,
            tokenizer.vocab_size,
            model_config["d_model"],
            model_config["num_layers"],
            model_config["num_heads"],
            model_config["num_kv_heads"]
        )
        opt_state = spark_model.init_optimizer_state(params)
        start_step = 0
        
        params = train_model(train_data, val_data, val_pairs, start_step, params, opt_state, save_directory, model_config, train_config, tokenizer)
        interactive_loop(params, model_config, tokenizer, auditor=SparkAuditor(tokenizer))

    elif mode_choice == 'b' or mode_choice == 'c':
        print(f"\nSearching for {'latest' if mode_choice == 'b' else 'best'} checkpoint file...")
        ckpt = ckpt_mgr.load_latest() if mode_choice == 'b' else ckpt_mgr.load_best()
        if not ckpt:
            print(f"Searching for {'best' if mode_choice == 'b' else 'latest'} checkpoint file...")
            ckpt = ckpt_mgr.load_best() if mode_choice == 'b' else ckpt_mgr.load_latest()
            
        detector_state = None
        if not ckpt:
            print("⚠️ No valid checkpoint found in this directory! Falling back to fresh training.")
            key = jax.random.PRNGKey(42)
            params = spark_model.init_params(
                key,
                tokenizer.vocab_size,
                model_config["d_model"],
                model_config["num_layers"],
                model_config["num_heads"],
                model_config["num_kv_heads"]
            )
            opt_state = spark_model.init_optimizer_state(params)
            start_step = 0
        else:
            params = ckpt['params']
            opt_state = ckpt['opt_state']
            opt_state = spark_model.ensure_grokfast_state(opt_state, params)
            start_step = ckpt['step']
            metrics = ckpt.get('metrics', {})
            loaded_acc = metrics.get('full_result_acc', 'N/A')
            detector_state = ckpt.get('detector_state', None)
            print(f"🎯 Success! Loaded checkpoint from global step {start_step} (Peak Acc: {loaded_acc}%)")
            
        params = train_model(train_data, val_data, val_pairs, start_step, params, opt_state, save_directory, model_config, train_config, tokenizer, detector_state=detector_state)
        interactive_loop(params, model_config, tokenizer, auditor=SparkAuditor(tokenizer))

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
        interactive_loop(ckpt['params'], model_config, tokenizer, auditor=SparkAuditor(tokenizer))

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
            print(f"✅ Frozen model saved to {target_npz}")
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
            print("⚠️ No saved checkpoint found. Initializing default model weights for structural test suite...")
            key = jax.random.PRNGKey(42)
            params = spark_model.init_params(
                key,
                tokenizer.vocab_size,
                model_config["d_model"],
                model_config["num_layers"],
                model_config["num_heads"],
                model_config["num_kv_heads"]
            )
        else:
            params = ckpt['params']
            metrics = ckpt.get('metrics', {})
            print(f"Loaded checkpoint from step {ckpt['step']} (Accuracy: {metrics.get('full_result_acc', 'N/A')}%)")
        run_automated_test_suite(params, model_config, tokenizer)

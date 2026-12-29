# spark_math_research_loop_adv.py
"""
Advanced closed‑loop research pipeline for character‑level arithmetic.
Supports +, -, *, ÷ operators with granular positional telemetry.
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"  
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
    "seq_len": 128,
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
    total_steps: int = 10000
    additional_steps: int = 10000
    save_directory: str = "checkpoints/chapter04_math_cot"
    max_checkpoints: int = 3
    overfit_patience: int = 100
    overfit_max_degradation: float = 15.0
    train_samples: int = 40000
    val_samples: int = 1000
    probe_samples: int = 100
    val_loss_batches: int = 20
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
        weights = [0.1, 0.1, 0.3, 0.5]
    else:
        weights = [1.0 / len(ops)] * len(ops)
    
    for _ in range(num_samples):
        op = random.choices(ops, weights=weights, k=1)[0]
        a, b = random.randint(*num_range), random.randint(*num_range)
        
        pairs.append(arithmetic_pair(a, op, b, max_decimals))
    return pairs


def arithmetic_pair(a, op, b, max_decimals=4):
    if op == '÷' and b == 0:
        b = 1

    if   op == '+': result = a + b
    elif op == '-': result = a - b
    elif op == '*': result = a * b
    elif op == '÷': result = a / b

    # 1. Format the final target string
    if op == '÷':
        scale = 10 ** max_decimals
        whole, fraction = divmod(a * scale // b, scale)
        fmt_str = f"{whole:02d}.{fraction:0{max_decimals}d}"
    else:
        fmt_str = f"{result:04d}" if result < 0 else f"{result:02d}"

    # 2. Generate the Chain-of-Thought (CoT) scratchpad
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
        # Granular single-digit multiplication CoT
        a0_val, a1 = (a // 10) * 10, a % 10
        b0_val, b1 = (b // 10) * 10, b % 10
        p1 = a1 * b1
        p2 = a0_val * b1
        p3 = a1 * b0_val
        p4 = a0_val * b0_val
        step1 = p1 + p2
        step2 = p3 + p4
        out = f"{a1}*{b1}={p1},{a0_val}*{b1}={p2},{p1}+{p2}={step1},{a1}*{b0_val}={p3},{a0_val}*{b0_val}={p4},{p3}+{p4}={step2},{step1}+{step2}={fmt_str}?"
    elif op == '÷':
        q0 = a // b
        r0 = a % b
        prod0 = b * q0
        # Explicit subtraction added here so the network sees how the remainder is calculated
        cot = f"{b}*{q0}={prod0},{a}-{prod0}={r0}"

        curr_r = r0
        if curr_r > 0:
            # Removed the + 1 from max_decimals to prevent phantom looping
            for _ in range(max_decimals):
                curr_val = curr_r * 10
                q = curr_val // b
                prod = b * q
                curr_r = curr_val % b
                # Explicit subtraction added here for the decimal steps
                cot += f",{b}*{q}={prod},{curr_val}-{prod}={curr_r}"
                if curr_r == 0:
                    break
        out = f"{cot},{fmt_str}?"

    inp = f"{a:02d}{op}{b:02d}=?"
    return inp, out


def tokens_from_pairs(pairs):
    all_ids = []
    all_masks = []
    for inp, out in pairs:
        inp_ids = tokenizer.encode(inp)
        out_ids = tokenizer.encode(out)
        
        all_ids.extend(inp_ids + out_ids)
        # 0.0 for prompt tokens, 1.0 for target tokens
        all_masks.extend([0.0] * len(inp_ids) + [1.0] * len(out_ids))
        
    return jnp.array(all_ids, dtype=jnp.int32), jnp.array(all_masks, dtype=jnp.float32)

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
        next_token = int(jnp.argmax(logits[0]))
        generated.append(next_token)
        if next_token == tokenizer.eos_id:
            break
        current_token = next_token
    return tokenizer.decode(generated).rstrip('?')

def score_trace(prediction, reference):
    """Compare canonical steps, the final numeric field and the complete trace."""
    actual = prediction.removesuffix('?')
    target = reference.removesuffix('?')
    got = actual.split(',')
    expected = target.split(',')
    answer_ok = got[-1].split('=')[-1] == expected[-1].split('=')[-1]
    # The last field contains the final answer. Penalize omitted and extra steps.
    hits = sum(x == y for x, y in zip(got[:-1], expected[:-1]))
    return answer_ok, actual == target, hits, max(len(got), len(expected)) - 1


def probe_accuracy_detailed(params, val_pairs, config, tokenizer, num_samples=500):
    pos_ok, pos_tot = {}, {}
    op_ok, op_tot = {op: 0 for op in ['+', '-', '*', '÷']}, {op: 0 for op in ['+', '-', '*', '÷']}
    full_ok, full_tot = 0, 0
    trace_ok = step_ok = step_total = 0
    
    debug_printed = False
    
    for inp, expected in random.sample(val_pairs, min(num_samples, len(val_pairs))):
        pred_str = predict(params, inp).strip()
        expected_clean = expected.rstrip('?')
        pred_clean = pred_str.rstrip('?')
        op = next((c for c in ['+', '-', '*', '÷'] if c in inp), None)
        if not op: continue
        
        if not debug_printed:
            print(f"\n   [SNOOP] Prompt : {inp}")
            print(f"   [SNOOP] Target : {expected_clean}")
            print(f"   [SNOOP] Model  : {pred_str}\n")
            debug_printed = True

        expected_last = expected_clean.split(',')[-1] if ',' in expected_clean else expected_clean
        expected_ans = expected_last.split('=')[-1] if '=' in expected_last else expected_last

        answer_ok, exact, hits, count = score_trace(pred_clean, expected_clean)
        trace_ok += exact
        step_ok += hits
        step_total += count
        pred_ans = pred_clean.split(',')[-1].split('=')[-1]
        max_len = max(len(pred_ans), len(expected_ans))
        pred_padded = pred_ans.zfill(max_len)
        expected_padded = expected_ans.zfill(max_len)

        for i in range(max_len):
            rel_pos = max_len - 1 - i
            pos_tot[rel_pos] = pos_tot.get(rel_pos, 0) + 1
            if pred_padded[i] == expected_padded[i]:
                pos_ok[rel_pos] = pos_ok.get(rel_pos, 0) + 1
                
        full_tot += 1
        op_tot[op] += 1
        if answer_ok:
            full_ok += 1
            op_ok[op] += 1

    def pct(ok, tot): return 100.0 * ok / tot if tot > 0 else 0.0

    names = {0: "Ones", 1: "Tens", 2: "Hunds", 3: "Thous", 4: "TenTh"}
    results = {f"pos_{names.get(k, k)}": pct(pos_ok.get(k, 0), pos_tot.get(k, 0)) for k in sorted(pos_tot.keys())}
    for op in ['+', '-', '*', '÷']:
        results[f"op_{op}"] = pct(op_ok[op], op_tot[op])
    results["full_result_acc"] = pct(full_ok, full_tot)
    results["trace_em"] = pct(trace_ok, full_tot)
    results["step_acc"] = pct(step_ok, step_total)
    return results

def compute_val_loss(params, val_ids, val_masks, config, tokenizer, num_batches=20):
    total_loss = 0.0
    key = jax.random.PRNGKey(999)
    B, T = config["batch_size"], config["seq_len"]
    
    for _ in range(num_batches):
        key, subkey = jax.random.split(key)
        idx = jax.random.randint(subkey, (B,), 0, len(val_ids)-T-1)
        
        batch_x = jax.vmap(lambda s: jax.lax.dynamic_slice(val_ids, (s,), (T + 1,)))(idx)
        batch_m = jax.vmap(lambda s: jax.lax.dynamic_slice(val_masks, (s,), (T + 1,)))(idx)
        
        x, y, mask = batch_x[:, :-1], batch_x[:, 1:], batch_m[:, 1:]
        
        logits = spark_model.forward(params, x, x.shape[1],
                                     config["num_heads"],
                                     config["num_kv_heads"],
                                     config["d_model"]//config["num_heads"],
                                     config["eps_rms"], False)
        
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        one_hot = jax.nn.one_hot(y, logits.shape[-1])
        
        token_loss = -jnp.sum(one_hot * log_probs, axis=-1)
        valid_tokens = jnp.maximum(1.0, jnp.sum(mask))
        loss = jnp.sum(token_loss * mask) / valid_tokens
        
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
def compute_loss_and_grads(params, x, y, mask):
    def loss_fn(p):
        logits = spark_model.forward(p, x, x.shape[1],
                                     model_config["num_heads"], 
                                     model_config["num_kv_heads"], 
                                     model_config["d_model"] // model_config["num_heads"], 
                                     model_config["eps_rms"], False)
        
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        one_hot = jax.nn.one_hot(y, logits.shape[-1])
        
        token_loss = -jnp.sum(one_hot * log_probs, axis=-1)
        valid_tokens = jnp.maximum(1.0, jnp.sum(mask))
        loss = jnp.sum(token_loss * mask) / valid_tokens
        
        probs = jnp.exp(log_probs)
        token_entropy = -jnp.sum(probs * log_probs, axis=-1)
        entropy = jnp.sum(token_entropy * mask) / valid_tokens
        
        return loss, entropy
    return jax.value_and_grad(loss_fn, has_aux=True)(params)

@jax.jit
def fused_train_step(params, opt_state, train_data, train_mask, rng_key, lr):
    print("⚠️ COMPILING FUSED STEP...") # Add this line
    B, T = model_config["batch_size"], model_config["seq_len"]
    
    idx = jax.random.randint(rng_key, (B,), 0, train_data.shape[0] - T - 1)
    
    batch_x = jax.vmap(lambda s: jax.lax.dynamic_slice(train_data, (s,), (T + 1,)))(idx)
    batch_m = jax.vmap(lambda s: jax.lax.dynamic_slice(train_mask, (s,), (T + 1,)))(idx)
    
    x, y, m = batch_x[:, :-1], batch_x[:, 1:], batch_m[:, 1:]
    
    (loss, entropy), grads = compute_loss_and_grads(params, x, y, m)
    
    grads, grad_norm = spark_model.clip_grads(grads, model_config["max_grad_norm"])
    
    params, opt_state = spark_model.apply_adamw_update(
        params, grads, opt_state, jnp.float32(lr), 
        model_config.get("adam_b1", 0.9), model_config.get("adam_b2", 0.999), 
        model_config.get("adam_eps", 1e-8), model_config["weight_decay"],
        model_config["grokfast_alpha"], model_config["grokfast_lambda"]
    )
    
    return params, opt_state, loss, entropy, grad_norm

# ====================================================================
# 4. HIGH-DENSITY TRAINING LOOP
# ====================================================================
def train_model(train_data, train_mask, val_data, val_mask, val_pairs, start_step, params, opt_state, save_dir, m_config, t_config, tokenizer, detector_state=None):
    key = jax.random.PRNGKey(42)
    ckpt_mgr = CheckpointManager(save_dir, max_checkpoints=t_config.max_checkpoints)

    overfit_detector = OverfittingDetector(patience=t_config.overfit_patience, max_degradation=t_config.overfit_max_degradation)
    if detector_state is not None:
        overfit_detector.set_state(detector_state)
        print(f"   [ckpt] Restored OverfittingDetector: best={overfit_detector.best_val_acc:.1f}%, wait_count={overfit_detector.wait_count}")
    elif start_step == 0:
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
            metrics_buffer = []
            
            # for _ in range(chunk_size):
            #     key, subkey = jax.random.split(key)
            #     lr = get_lr(global_step, m_config["warmup_steps"], m_config["lr"], total_steps=total_steps)
                
            #     # JIT Fused Execution (Massive GPU speedup)
            #     params, opt_state, step_loss, step_entropy, step_gn = fused_train_step(
            #         params, opt_state, train_data, train_mask, subkey, lr
            #     )
            for _ in range(chunk_size):
                key, subkey = jax.random.split(key)
                raw_lr = get_lr(global_step, m_config["warmup_steps"], m_config["lr"], total_steps=total_steps)
                # Cast to jnp.array: signals XLA this is a dynamic tensor with fixed
                # shape=()/dtype=float32 → existing compiled graph is reused every step.
                lr_array = jnp.array(raw_lr, dtype=jnp.float32)
                
                params, opt_state, step_loss, step_entropy, step_gn = fused_train_step(
                    params, opt_state, train_data, train_mask, subkey, lr_array
                )    
                # Keep loss on device as a JAX array until chunk finishes
                loss_sum += step_loss
                metrics_buffer.append((step_loss, step_entropy, step_gn, global_step))
                global_step += 1

            # Fetch the total loss exactly ONCE per chunk
            train_loss = float(loss_sum) / chunk_size
            
            # Backfill the auditor telemetry all at once
            for l, e, gn, gs in metrics_buffer:
                auditor.check_gradient_anomaly(float(gn), gs)
                auditor.monitor_loss_anomaly(float(l))
                auditor.monitor_entropy(float(e))

            if (chunk + 1) % 5 == 0:
                val_results = probe_accuracy_detailed(params, val_pairs, m_config, tokenizer, t_config.probe_samples)
                val_loss = compute_val_loss(params, val_data, val_mask, m_config, tokenizer, t_config.val_loss_batches)
                
                should_stop, status = overfit_detector(val_results['full_result_acc'])
                
                full_acc = val_results['full_result_acc']
                print(f"Step {global_step}/{total_steps} | Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {full_acc:.1f}% | gn: {float(metrics_buffer[-1][2]):.2f} | lr: {raw_lr:.2e}")
                
                auditor.log_event(step=global_step, loss=train_loss, val=val_loss, em=full_acc)
                
                pos_strs = [f"{k}={v:5.1f}%" for k, v in val_results.items() if k.startswith("pos_")]
                op_strs = [f"[{k[-1]}]={v:4.1f}%" for k, v in val_results.items() if k.startswith("op_")]
                print(f"         Digits: {' | '.join(pos_strs)}")
                print(f"         Tasks:  {' | '.join(op_strs)} | Answer={full_acc:5.1f}% | Trace={val_results['trace_em']:.1f}% | Steps={val_results['step_acc']:.1f}% | {status}")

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
                    
                if val_results['trace_em'] >= 100.0:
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

def normalize_prompt(raw):
    core = raw.replace('/', '÷').rstrip('=?')
    op = next(c for c in "+-*÷" if c in core)
    left, right = core.split(op)
    return f"{int(left):02d}{op}{int(right):02d}=?"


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

        padded_input = normalize_prompt(user_in)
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
    print("      AUTOMATED EXERCISE TEST SUITE (CHAPTER 04 MATH COT)")
    print("="*70)
    
    # 1. In-distribution suite
    print("\n--- TEST BATTERY 1: In-Distribution 2-Digit Equations ---")
    random.seed(1234)
    test_pairs = generate_equations((10, 99), 40)
    def evaluate(pairs):
        answers = traces = hits = steps = 0
        for prompt, target in pairs:
            pred = predict(params, prompt)
            answer, trace, correct, total = score_trace(pred, target)
            answers += answer
            traces += trace
            hits += correct
            steps += total
            status = "PASS" if trace else ("PARTIAL" if answer else "FAIL")
            print(f"{status} {prompt} target={target} predicted={pred}")
        print(f"Answer EM {answers}/{len(pairs)} | Trace EM {traces}/{len(pairs)} | "
              f"Intermediate steps {hits}/{steps}")

    for op in "+-*÷":
        print(f"Operator {op}")
        evaluate([pair for pair in test_pairs if pair[0][2] == op])

    print("Battery 2: boundary cases and input normalization")
    cases = [(1, "+", 1), (0, "+", 0), (5, "-", 2), (2, "*", 3),
             (1, "÷", 2), (1, "÷", 4), (3, "÷", 4), (2, "÷", 5),
             (12, "÷", 12), (46, "÷", 47), (99, "÷", 99),
             (10, "-", 20), (31, "-", 82), (99, "*", 99), (1, "+", 2)]
    evaluate([arithmetic_pair(*case) for case in cases])
    for raw, expected in [("7*8", "07*08=?"), ("01/2", "01÷02=?")]:
        assert normalize_prompt(raw) == expected
        assert normalize_prompt(expected) == expected
    print("PASS padded and unpadded prompt normalization")
    print("\n" + "="*70)

# ====================================================================
# MAIN ENTRY ROUTING
# ====================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train or evaluate arithmetic CoT.")
    parser.add_argument("--run-dir", default=train_config.save_directory,
                        help="Checkpoint directory, including a packaged run")
    save_directory = parser.parse_args().run_dir
    ckpt_mgr = CheckpointManager(save_directory, max_checkpoints=3)
    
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

    if mode_choice in ['a', 'b', 'c']:
        print("\nBuilding Dataset Pools...")
        random.seed(42)
        train_pairs = generate_equations((1, 99), train_config.train_samples)
        val_pairs   = generate_equations((1, 99), train_config.val_samples)
        
        train_ids, train_masks = tokens_from_pairs(train_pairs)
        val_ids, val_masks     = tokens_from_pairs(val_pairs)
        
        train_data = jax.device_put(train_ids)
        train_mask_data = jax.device_put(train_masks)
        
        val_data = jax.device_put(val_ids)
        val_mask_data = jax.device_put(val_masks)
        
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
        
        params = train_model(train_data, train_mask_data, val_data, val_mask_data, val_pairs, start_step, params, opt_state, save_directory, model_config, train_config, tokenizer)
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
            
        params = train_model(train_data, train_mask_data, val_data, val_mask_data, val_pairs, start_step, params, opt_state, save_directory, model_config, train_config, tokenizer, detector_state=detector_state)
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
            sys.exit("❌ Error: Test suite aborted. No saved checkpoint found. Please run training [a] first.")
        
        metrics = ckpt.get('metrics', {})
        print(f"Loaded checkpoint from step {ckpt['step']} (Accuracy: {metrics.get('full_result_acc', 'N/A')}%)")
        run_automated_test_suite(ckpt['params'], model_config, tokenizer)
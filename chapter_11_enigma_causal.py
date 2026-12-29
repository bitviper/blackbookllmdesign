# llm17_enigma_causal.py
"""
Cracking Enigma with SparkDeepSeek (Causal LLM) - Part I.
Trains the 75M parameter MLA Transformer to simulate the Enigma machine step-by-step
using Chain-of-Thought (CoT) reasoning.
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
import sys, random, math, time, datetime
import jax, jax.numpy as jnp
import numpy as np
from dataclasses import dataclass

import spark_mla as mla_model
mla_model.USE_BF16 = False

from spark_auditor_adv import SparkAuditor, FlatTreeCheckpointManager, OverfittingDetector
from enigma_machine import generate_enigma_cot_dataset_sample, EnigmaMachine

# ================================================================
# USER-EDITABLE CONSTANTS
# ================================================================
USE_REMAT = True
TOTAL_STEPS = 30000
ADDITIONAL_STEPS = 1000
FILE_NAME = "llm17_enigma_causal_2"
LOG_SAVE_INTERVAL = 10

# ================================================================
# 1. TOKENIZER (Character-level preferred for cryptography)
# ================================================================
# Enigma requires character-level precision.
class CharTokenizer:
    def __init__(self):
        chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.-:[]()<>\n'?!"
        self.special_tokens = [
            "<thinking>", "</thinking>", "[BOS]", "Output: ", 
            "S 1 (P): ", "S 2 (R R F): ", "S 3 (R M F): ", "S 4 (R L F): ", "S 5 (R): ", 
            "S 6 (R L R): ", "S 7 (R M R): ", "S 8 (R R R): ", "S 9 (P): ", " -> "
        ]
        
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id_val = 3
        
        self.str2id = {}
        self.id2str = {}
        
        start_idx = 4
        for i, st in enumerate(self.special_tokens):
            self.str2id[st] = start_idx + i
            self.id2str[start_idx + i] = st
            
        start_idx += len(self.special_tokens)
        
        self.char_start_idx = start_idx
        for i, c in enumerate(chars):
            self.str2id[c] = start_idx + i
            self.id2str[start_idx + i] = c
            
        self.vocab_size = start_idx + len(chars)
        
    def encode(self, text):
        ids = []
        i = 0
        while i < len(text):
            match = None
            for st in self.special_tokens:
                if text.startswith(st, i):
                    match = st
                    break
            if match:
                ids.append(self.str2id[match])
                i += len(match)
            else:
                c = text[i]
                ids.append(self.str2id.get(c, self.unk_id))
                i += 1
        return ids
        
    def decode(self, ids):
        return "".join([self.id2str.get(int(i), "?") for i in ids if int(i) > 3])
        
    def eos_id(self):
        return self.eos_id_val
        
    def is_char_token(self, token_id):
        return token_id >= self.char_start_idx

tokenizer = CharTokenizer()

# ================================================================
# MLA CONFIG (75M params)
# ================================================================
mla_model.CONFIG.update({
    "d_model": 768,
    "num_layers": 12,
    "num_heads": 12,
    "num_kv_heads": 4,
    "ffn_hidden": 2048,
    "seq_len": 320,            # Need enough context for the full Enigma CoT trace
    "vocab_size": tokenizer.vocab_size,
    "latent_dim": 32,
    "lr": 3e-4,
    "batch_size": 32,
    "chunk_size": 20,
    "max_grad_norm": 1.0,
    "weight_decay": 0.01,
    "dropout_rate": 0.1,
    "warmup_steps": 500,
    "eps_rms": 1e-6,
})
model_config = mla_model.CONFIG

@dataclass(frozen=True)
class TrainingConfig:
    save_directory: str = f"checkpoints/{FILE_NAME}"
    max_checkpoints: int = 3
    overfit_patience: int = 100
    overfit_max_degradation: float = 10.0
    val_loss_batches: int = 10
    save_freq: int = 10
    log_save_interval: int = LOG_SAVE_INTERVAL

train_config = TrainingConfig()

# ================================================================
# 2. DATASET: Enigma Dynamic Generator
# ================================================================
def dynamic_data_generator(config):
    B = config["batch_size"]
    T = config["seq_len"]
    needed = B * T + 1
    buffer: list = []

    while True:
        while len(buffer) < needed:
            _, _, full_text = generate_enigma_cot_dataset_sample()
            ids = tokenizer.encode(full_text)
            # Ensure it fits, though Enigma CoT trace is usually ~250 chars
            if len(ids) > T:
                ids = ids[:T]
            # Pad to EXACTLY T if it's smaller, or just rely on the rolling buffer?
            # Actually, the rolling buffer handles arbitrary lengths seamlessly!
            buffer.extend(ids)

        chunk = np.array(buffer[:needed], dtype=np.int32)
        buffer = buffer[needed:]
        tokens = jax.device_put(jnp.array(chunk))
        x = tokens[:-1].reshape(B, T)
        y = tokens[1:].reshape(B, T)
        yield x, y

def generate_static_validation_set(num_samples=500):
    val_pairs = []
    for _ in range(num_samples):
        prompt, target, _ = generate_enigma_cot_dataset_sample()
        val_pairs.append((prompt, target))
    return val_pairs

print("Generating static val/probe pairs...")
val_pairs = generate_static_validation_set(500)
probe_pairs = val_pairs[:5]

def pairs_to_ids(pairs):
    all_ids = []
    for inp, out in pairs:
        seq = tokenizer.encode(inp + out) + [tokenizer.eos_id()]
        all_ids += seq
    return jnp.array(all_ids, dtype=jnp.int32)

def pairs_to_padded_batch(pairs, seq_len):
    B = len(pairs)
    x = np.full((B, seq_len), tokenizer.pad_id, dtype=np.int32)
    y = np.full((B, seq_len), tokenizer.pad_id, dtype=np.int32)
    target_mask = np.zeros((B, seq_len), dtype=np.float32)
    for i, (inp, out) in enumerate(pairs):
        prompt_ids = tokenizer.encode(inp)
        target_ids = tokenizer.encode(out) + [tokenizer.eos_id()]
        full_ids = prompt_ids + target_ids
        full_ids = full_ids[:seq_len + 1]
        length = len(full_ids) - 1
        if length > 0:
            x[i, :length] = full_ids[:-1]
            y[i, :length] = full_ids[1:]
            
            p_len = len(prompt_ids)
            t_start = max(0, p_len - 1)
            t_end = min(length, p_len - 1 + len(target_ids))
            if t_end > t_start:
                # STRICT MASKING: Only evaluate true A-Z character tokens that follow an arrow or "Output: "
                for t in range(t_start, t_end):
                    tid = int(y[i, t])
                    if tokenizer.is_char_token(tid):
                        char = tokenizer.id2str.get(tid, "")
                        if char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                            prefix = tokenizer.decode(y[i, max(0, t-15):t].tolist())
                            if prefix.endswith("-> ") or prefix.endswith("Output: "):
                                target_mask[i, t] = 1.0
                            
    return jnp.array(x), jnp.array(y), jnp.array(target_mask)

probe_pairs = val_pairs[:100]
val_data = jax.device_put(pairs_to_padded_batch(val_pairs, model_config["seq_len"]))
probe_data = jax.device_put(pairs_to_padded_batch(probe_pairs, model_config["seq_len"]))

head_dim = model_config["d_model"] // model_config["num_heads"]
cos_full, sin_full = mla_model.precompute_rope_freqs(model_config["seq_len"], head_dim)

def mla_loss_fn(params, x, y, cos, sin):
    logits = mla_model.forward(
        params, x, model_config["seq_len"],
        model_config["num_heads"], model_config["num_kv_heads"],
        head_dim, model_config["eps_rms"], cos, sin
    )
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    one_hot = jax.nn.one_hot(y, logits.shape[-1])
    loss = -jnp.mean(jnp.sum(one_hot * log_probs, axis=-1))
    probs = jnp.exp(log_probs)
    entropy = -jnp.mean(jnp.sum(probs * log_probs, axis=-1))
    return loss, entropy

compute_loss_and_grads = jax.jit(jax.value_and_grad(mla_loss_fn, has_aux=True))

def compute_val_loss(params, val_data, config, num_batches=10):
    val_x, val_y, val_mask = val_data
    N = val_x.shape[0]
    batch_size = config["batch_size"]
    total_loss = 0.0
    total_probe_loss = 0.0
    num_eval_batches = min(num_batches, N // batch_size)
    
    for i in range(num_eval_batches):
        bx = val_x[i*batch_size : (i+1)*batch_size]
        by = val_y[i*batch_size : (i+1)*batch_size]
        bm = val_mask[i*batch_size : (i+1)*batch_size]
        logits = mla_model.forward(
            params, bx, config["seq_len"],
            config["num_heads"], config["num_kv_heads"],
            head_dim, config["eps_rms"], cos_full, sin_full
        )
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        one_hot = jax.nn.one_hot(by, logits.shape[-1])
        loss_per_token = -jnp.sum(one_hot * log_probs, axis=-1)
        
        # Standard convention: val_loss matches train loss (unmasked, but ignores padding)
        pad_mask = (by != tokenizer.pad_id)
        batch_val_loss = jnp.sum(loss_per_token * pad_mask) / jnp.maximum(1.0, jnp.sum(pad_mask))
        
        # Strict convention: probe_loss matches exact math only
        batch_probe_loss = jnp.sum(loss_per_token * bm) / jnp.maximum(1.0, jnp.sum(bm))
        
        total_loss += float(batch_val_loss)
        total_probe_loss += float(batch_probe_loss)
        
    return total_loss / max(1, num_eval_batches), total_probe_loss / max(1, num_eval_batches)

def probe_accuracy(params, probe_data, config):
    px, py, pmask = probe_data
    logits = mla_model.forward(
        params, px, config["seq_len"],
        config["num_heads"], config["num_kv_heads"],
        head_dim, config["eps_rms"], cos_full, sin_full
    )
    preds = jnp.argmax(logits, axis=-1)
    mask = (pmask > 0.5)
    correct = jnp.sum((preds == py) & mask)
    total = jnp.maximum(1, jnp.sum(mask))
    return float(correct / total) * 100.0

def generate_sample(params, prompt, length=120, temperature=0.0):
    gen_str = mla_model.generate_text(params, tokenizer, prompt, length=length, temperature=temperature, repetition_penalty=1.0)
    if "[EOS]" in gen_str:
        gen_str = gen_str.split("[EOS]")[0] + "[EOS]"
    return gen_str

def evaluate_exact_match(params, val_pairs, num_samples=20):
    correct = 0
    samples = val_pairs[:num_samples]
    for prompt, target_str in samples:
        # Extract target output letter from "Output: X"
        target_char = target_str.split("Output:")[-1].strip()[0]
        gen = generate_sample(params, prompt, length=200, temperature=0.0)
        gen_char = gen.split("Output:")[-1].strip()[:1] if "Output:" in gen else ""
        if gen_char == target_char:
            correct += 1
    return float(correct / num_samples) * 100.0

def format_side_by_side_trace(prompt, target_str, gen_str):
    t_lines = [l.strip() for l in target_str.strip().split("\n") if l.strip()]
    g_lines = [l.strip() for l in gen_str.strip().split("\n") if l.strip()]
    
    out = []
    out.append(f"\n[PROMPT]\n{prompt.strip()}\n")
    out.append(f"   {'[TARGET (Ground Truth)]':<36} {'[GENERATED (What Model Produced)]':<36}")
    out.append("-" * 80)
    
    max_l = max(len(t_lines), len(g_lines))
    for i in range(max_l):
        t_l = t_lines[i] if i < len(t_lines) else ""
        g_l = g_lines[i] if i < len(g_lines) else ""
        
        if t_l.startswith("<") or g_l.startswith("<"):
            icon = "  "
        elif t_l and g_l:
            icon = "✅" if t_l == g_l else "❌"
        else:
            icon = "  "
            
        out.append(f"{icon} {t_l:<36} {g_l:<36}")
        
    return "\n".join(out)

# ================================================================
# 4. TRAINING LOOP
# ================================================================
def adaptive_grokking_lr(step, warmup, total, max_lr, min_lr, has_grokked, grok_step):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if not has_grokked:
        # Maintain constant learning rate until sequence exact match (em_acc > 0%)
        return max_lr
    # Post-grokking cosine decay
    progress = (step - grok_step) / max(1, total - grok_step)
    progress = min(1.0, progress)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return max(min_lr, max_lr * cosine)

def train_model(train_gen, val_data, start_step, params, opt_state,
                save_dir, m_config, t_config, tokenizer):

    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=t_config.max_checkpoints)
    
    auditor = SparkAuditor(tokenizer, max_grad_norm=m_config["max_grad_norm"],
                           anomaly_threshold=1.5, vocab_size=m_config["vocab_size"])
    log_path = os.path.join(save_dir, f"{FILE_NAME}.log")
    auditor.start_file_log(log_path, flush_every=t_config.log_save_interval)
    overfit_detector = OverfittingDetector(
        patience=t_config.overfit_patience,
        max_degradation=t_config.overfit_max_degradation
    )

    total = TOTAL_STEPS
    chunk_size = m_config["chunk_size"]
    num_chunks = (total - start_step) // chunk_size
    best_ckpt = ckpt_mgr.load_best()
    best_acc = best_ckpt.get('metrics', {}).get('full_result_acc', 0.0) if (best_ckpt and 'metrics' in best_ckpt) else 0.0
    del best_ckpt  # CRITICAL: Free 1.5GB of GPU memory immediately!
    
    # Restore grokking state from latest checkpoint metrics
    latest_ckpt = ckpt_mgr.load_latest()
    latest_metrics = latest_ckpt.get('metrics', {}) if (latest_ckpt and 'metrics' in latest_ckpt) else {}
    restored_grok_step = latest_metrics.get('grok_step', -1.0)
    del latest_ckpt  # CRITICAL: Free 4.5GB of GPU memory immediately!
    
    import gc
    gc.collect()

    if restored_grok_step > 0:
        has_grokked = True
        grok_step = int(restored_grok_step)
        print(f"📊 Restored Grokking state: First breakthrough at step {grok_step}")
    else:
        has_grokked = (best_acc > 0.0)
        grok_step = start_step

    if best_acc > 0.0:
        print(f"📊 Restored previous best Exact Match: {best_acc:.1f}%")

    print(f"\n🚀 Training for {total - start_step} steps ({num_chunks} chunks)...")
    print(f"🔒 Adaptive Grokking LR active: Constant {m_config['lr']} until em_acc > 0%\n")

    global_step = start_step
    run_start_wall = time.time()

    for chunk in range(num_chunks):
        loss_sum = 0.0
        for step in range(chunk_size):
            x_b, y_b = next(train_gen)
            lr = adaptive_grokking_lr(
                global_step, m_config["warmup_steps"], TOTAL_STEPS,
                m_config["lr"], 1e-4, has_grokked, grok_step
            )
            (loss, entropy), grads = compute_loss_and_grads(params, x_b, y_b, cos_full, sin_full)
            params, opt_state = mla_model.apply_adamw_update(
                params, grads, opt_state, jnp.float32(lr),
                m_config["adam_b1"], m_config["adam_b2"],
                m_config["adam_eps"], m_config["weight_decay"]
            )
            loss_sum += float(loss)
            global_step += 1

        avg_loss = loss_sum / chunk_size
        val_loss, probe_loss = compute_val_loss(params, val_data, m_config, t_config.val_loss_batches)
        probe_acc = probe_accuracy(params, probe_data, m_config)
        em_acc = evaluate_exact_match(params, val_pairs, num_samples=20)

        # Auditor Hooks: Update metrics, check for anomalies, and log to file buffer
        auditor.update_val_loss(val_loss)
        is_anomaly = auditor.monitor_loss_anomaly(avg_loss)
        if is_anomaly:
            print(f"\n[ANOMALY DETECTED] Loss spiked abruptly (over 1.5x recent average)!\n")
            
        is_overfit, of_msg = auditor.check_overfitting()
        if is_overfit:
            print(f"\n{of_msg}\n")
            
        auditor.log_event(
            step=global_step,
            loss=avg_loss,
            val=val_loss,
            em=em_acc,
            val_loss=val_loss,
            probe_loss=probe_loss,
            probe_acc=probe_acc,
            em_acc=em_acc,
            lr=float(lr)
        )

        if em_acc > 0.0 and not has_grokked:
            has_grokked = True
            grok_step = global_step
            print(f"\n🎯 [EXACT MATCH BREAKTHROUGH] Sequence exact match reached {em_acc:.1f}% at step {global_step}! Cosine decay activated.\n")

        elapsed = time.time() - run_start_wall
        time_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))
        print(f"Step {global_step:5d}/{total} | Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {em_acc:.1f}% | Probe Acc: {probe_acc:.1f}% | lr: {lr:.2e} | Time: {time_str}")
        should_stop, stop_msg = overfit_detector(em_acc)
        if should_stop:
            print(f"  ⚠️ Overfitting detector patience notice triggered: {stop_msg}")

        ckpt_metrics = {
            "full_result_acc": em_acc,
            "grok_step": float(grok_step) if has_grokked else -1.0
        }

        is_best = em_acc > best_acc + 0.5
        if is_best:
            best_acc = em_acc
            print(f"🌟 New best Exact Match: {best_acc:.1f}%")
            ckpt_mgr.save(params, opt_state, global_step,
                          metrics=ckpt_metrics,
                          is_best=True, elapsed_seconds=elapsed)
        elif (chunk+1) % t_config.save_freq == 0:
            ckpt_mgr.save(params, opt_state, global_step,
                          metrics=ckpt_metrics,
                          is_best=False, elapsed_seconds=elapsed)
        
        is_grokked, grok_msg = auditor.check_grokking(avg_loss, val_loss)
        if is_grokked:
            print(f"\n{grok_msg}\n")
        
        if (chunk+1) % 1 == 0:
            example = random.choice(probe_pairs)
            prompt = example[0]
            gen = generate_sample(params, prompt, length=200, temperature=0.0)
            print(format_side_by_side_trace(prompt, example[1], gen) + "\n")

    return ckpt_mgr.load_best()['params']

def sync_config_from_params(params, config):
    global head_dim, cos_full, sin_full
    emb_w = params["tok_embeddings"]["weight"]
    config["vocab_size"] = int(emb_w.shape[0])
    config["d_model"] = int(emb_w.shape[1])
    config["num_layers"] = len(params["transformer"]["layers"])
    l0 = params["transformer"]["layers"][0]
    if "mla" in l0:
        config["latent_dim"] = int(l0["mla"]["w_ck"].shape[1])
        config["num_heads"] = int(l0["self_attn"]["q_proj"].shape[1] // 64)
    if "mlp" in l0:
        config["ffn_hidden"] = int(l0["mlp"]["gate_proj"].shape[1])
    head_dim = config["d_model"] // config["num_heads"]
    cos_full, sin_full = mla_model.precompute_rope_freqs(config["seq_len"], head_dim)
    mla_model.CONFIG.update(config)

def run_automated_test_suite(params):
    print("\n" + "="*80)
    print("🤖 RUNNING AUTOMATED TEST SUITE (Chapter 11: Enigma Causal CoT Simulation)")
    print("="*80)

    sync_config_from_params(params, model_config)
    is_1rotor = (model_config["num_layers"] == 8)
    num_rotors = 1 if is_1rotor else 3
    print(f"  Configuration Detected: {model_config['num_layers']} Layers | {model_config['d_model']} d_model | {num_rotors}-Rotor Task")

    # 1. Battery 1: In-Distribution Probe & Exact Match Evaluation
    print("\n--- [Battery 1: In-Distribution Enigma Probe & CoT Trace Accuracy] ---")
    eval_pairs = [generate_enigma_cot_dataset_sample(num_rotors=num_rotors)[:2] for _ in range(50)]
    eval_batch = jax.device_put(pairs_to_padded_batch(eval_pairs, model_config["seq_len"]))
    
    val_loss, probe_loss = compute_val_loss(params, eval_batch, model_config, num_batches=5)
    p_acc = probe_accuracy(params, eval_batch, model_config)
    em_acc = evaluate_exact_match(params, eval_pairs, num_samples=10)
    print(f"  Validation Loss       : {val_loss:.4f} (Probe Loss: {probe_loss:.4f})")
    print(f"  Step-by-Step Probe Acc: {p_acc:.1f}% across Enigma signal path")
    print(f"  Full Output Exact Match: {em_acc:.1f}% (N=10 samples)")

    # 2. Battery 2: Boundary & Historical Enigma Configurations
    print("\n--- [Battery 2: Boundary & Historical Enigma Configurations] ---")
    if is_1rotor:
        edge_configs = [
            ("Wikipedia Rotor I @ A", ["I"], ["A"], [("A", "B"), ("C", "D")], "A"),
            ("Rotor III @ V", ["III"], ["V"], [("Q", "W"), ("E", "R")], "K"),
            ("Rotor IV @ M", ["IV"], ["M"], [("Z", "X"), ("C", "V")], "M"),
            ("Rotor V @ Z", ["V"], ["Z"], [("G", "H"), ("J", "K")], "Z"),
        ]
    else:
        edge_configs = [
            ("Wikipedia M3 Start (I,II,III @ AAA)", ["I", "II", "III"], ["A", "A", "A"], [("A", "B"), ("C", "D")], "A"),
            ("Right Rotor Notch (III @ V -> steps Middle)", ["I", "II", "III"], ["A", "A", "V"], [("Q", "W"), ("E", "R")], "K"),
            ("Double-Stepping Anomaly (II @ E -> steps Left & Middle)", ["I", "II", "III"], ["A", "E", "V"], [("Z", "X"), ("C", "V")], "M"),
            ("Rotors IV, V, I Boundary", ["IV", "V", "I"], ["Z", "Z", "Z"], [("G", "H"), ("J", "K")], "Z"),
        ]
    for label, rotors, pos, pb, ch in edge_configs:
        m = EnigmaMachine(rotors=rotors, reflector="B", positions=pos, rings=["A"]*len(rotors), plugboard_pairs=pb)
        expected_out, expected_cot = m.encrypt_char(ch, generate_cot=True)
        r_str = f"[{', '.join(rotors)}]"
        p_str = f"[{', '.join(pos)}]"
        pb_str = f"[{pb[0][0]}-{pb[0][1]}, {pb[1][0]}-{pb[1][1]}]"
        prompt = f"Config: Rotors {r_str}, Pos {p_str}, Plugboard {pb_str}\nInput: {ch} [BOS] "
        gen = generate_sample(params, prompt, length=200, temperature=0.0)
        gen_char = gen.split("Output:")[-1].strip()[:1] if "Output:" in gen else "?"
        mark = "✅" if gen_char == expected_out else "⚠️"
        print(f"  {mark} {label:<56} | Target: {expected_out} | Pred: {gen_char}")

    # 3. Battery 3: Enigma Self-Reciprocity & Strict Masking Guard
    print("\n--- [Battery 3: Cryptographic Reciprocity & Strict Masking Guard] ---")
    m_enc = EnigmaMachine(rotors=("I", "II", "III"), reflector="B", positions=("A", "A", "A"))
    ct = m_enc.encrypt_text("AAAAA")
    m_dec = EnigmaMachine(rotors=("I", "II", "III"), reflector="B", positions=("A", "A", "A"))
    pt = m_dec.encrypt_text(ct)
    reciprocity_ok = (ct == "BDZGO" and pt == "AAAAA")
    _, _, pmask = eval_batch
    masked_transitions_per_seq = float(jnp.sum(pmask) / pmask.shape[0])
    mask_guard_ok = (masked_transitions_per_seq > 0.0)
    print(f"  {'✅' if reciprocity_ok else '❌'} Enigma M3 Reference ('AAAAA' <-> '{ct}'): {'PASSED' if reciprocity_ok else 'FAILED'}")
    print(f"  {'✅' if mask_guard_ok else '❌'} Strict Probe Masking Guard: avg {masked_transitions_per_seq:.1f} masked tokens/seq")
    print("="*80 + "\n")

# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 CHAPTER 11: ENIGMA CAUSAL BOMBE SIMULATION (75M MLA)")
    print("="*60)
    
    save_dir = train_config.save_directory
    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=train_config.max_checkpoints)

    print("Select an option:")
    print("  [a] Train a fresh model from scratch")
    print("  [b] Resume training from the latest checkpoint (fallback to best)")
    print("  [c] Resume training from the overall best checkpoint (fallback to latest)")
    print("  [d] Run interactive inference mode only")
    print("  [e] Freeze best checkpoint parameter states to npz format")
    print("  [f] Run automated test suite (in-distribution + edge cases)")

    choice = input("\nEnter choice (a/b/c/d/e/f) [default: a]: ").strip().lower() or 'a'

    if choice == 'a':
        key = jax.random.PRNGKey(42)
        params = mla_model.init_params(
            key, tokenizer.vocab_size,
            model_config["d_model"], model_config["num_layers"],
            model_config["num_heads"], model_config["num_kv_heads"]
        )
        opt_state = mla_model.init_optimizer_state(params)
        
        train_gen = dynamic_data_generator(model_config)
        params = train_model(train_gen, val_data, 0, params, opt_state,
                             save_dir, model_config, train_config, tokenizer)

    elif choice in ['b', 'c']:
        ckpt = ckpt_mgr.load_latest() if choice == 'b' else ckpt_mgr.load_best()
        if not ckpt:
            ckpt = ckpt_mgr.load_best() if choice == 'b' else ckpt_mgr.load_latest()
        if ckpt:
            params = jax.device_put(ckpt['params'])
            opt_state = jax.device_put(ckpt['opt_state'])
            start_step = int(ckpt.get('step', 0))
            print(f"✅ Resuming from checkpoint at step {start_step}...")
            train_gen = dynamic_data_generator(model_config)
            params = train_model(train_gen, val_data, start_step, params, opt_state,
                                 save_dir, model_config, train_config, tokenizer)
        else:
            print("⚠️ No checkpoint found to resume!")

    elif choice == 'd':
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt:
            while True:
                char = input("\nInput Char (or 'q' to quit): ").strip().upper()
                if not char or char == 'Q':
                    break
                rotors = input("Rotors (e.g. I,II,III): ").strip().split(',')
                if len(rotors) != 3:
                    continue
                prompt = f"Config: Rotors [{rotors[0].strip()}, {rotors[1].strip()}, {rotors[2].strip()}], Pos [A, A, A], Plugboard [A-B, C-D]\nInput: {char} [BOS] "
                out = generate_sample(ckpt['params'], prompt, length=250, temperature=0.0)
                print("Output:\n", out)
        else:
            print("❌ No checkpoint found.")

    elif choice == 'e':
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt:
            export_path = os.path.join(save_dir, f"{FILE_NAME}_frozen_best.npz")
            flat_params = {}
            for i, p in enumerate(jax.tree_util.tree_leaves(ckpt['params'])):
                flat_params[f"p_{i}"] = np.array(p)
            np.savez_compressed(export_path, **flat_params)
            print(f"✅ Exported frozen weights to {export_path}")
        else:
            print("❌ No checkpoint found to freeze.")

    elif choice == 'f':
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if not ckpt and os.path.exists("checkpoints/llm17_enigma_causal_10m"):
            ckpt_mgr_10m = FlatTreeCheckpointManager("checkpoints/llm17_enigma_causal_10m")
            ckpt = ckpt_mgr_10m.load_best() or ckpt_mgr_10m.load_latest()
        if ckpt:
            params = jax.device_put(ckpt['params'])
            emb_w = params["tok_embeddings"]["weight"]
            model_config["vocab_size"] = int(emb_w.shape[0])
            model_config["d_model"] = int(emb_w.shape[1])
            model_config["num_layers"] = len(params["transformer"]["layers"])
            l0 = params["transformer"]["layers"][0]
            if "mla" in l0:
                model_config["latent_dim"] = int(l0["mla"]["w_ck"].shape[1])
                model_config["num_heads"] = int(l0["self_attn"]["q_proj"].shape[1] // 64)
            mla_model.CONFIG.update(model_config)
            print(f"✅ Loaded checkpoint from step {ckpt.get('step', 'unknown')} (d_model={model_config['d_model']}, layers={model_config['num_layers']})")
        else:
            print("⚠️ No checkpoint found; initializing fresh parameters for structural verification...")
            params = mla_model.init_params(
                jax.random.PRNGKey(42), tokenizer.vocab_size,
                model_config["d_model"], model_config["num_layers"],
                model_config["num_heads"], model_config["num_kv_heads"]
            )
        run_automated_test_suite(params)

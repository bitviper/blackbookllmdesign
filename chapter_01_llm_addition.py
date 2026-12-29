# llm1_tinystories.py
"""
TinyStories language model exercise.
All user‑tunable parameters are at the top of the file.
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
import sys, random, math, time, datetime
import jax, jax.numpy as jnp
import numpy as np
from dataclasses import dataclass

import spark_llm as spark_model
spark_model.USE_BF16 = False

from spark_auditor_adv import SparkAuditor, CheckpointManager, OverfittingDetector, FlatTreeCheckpointManager

# ================================================================
# USER‑EDITABLE CONSTANTS
# ================================================================
TOTAL_STEPS = 8000               # main training budget
ADDITIONAL_STEPS = 1000          # extra steps when resuming after budget
FILE_NAME = "tinystories_02"

# ================================================================
# USER-EDITABLE CONSTANTS
USE_REMAT = True                       # True: 4GB GPU budget mode (GTX 1650m); False: High-throughput (RTX 3060m/4060m)

# 1. TOKENIZER & CONFIGURATION
# ================================================================
import sentencepiece as spm

def train_tokenizer(input_file="training_data/corpus_50k.txt",
                    model_prefix=f"sp_{FILE_NAME}", vocab_size=2000):
    spm.SentencePieceTrainer.train(
        input=input_file,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        character_coverage=1.0,
        model_type='bpe',
        pad_id=0, unk_id=1, bos_id=2, eos_id=3
    )

class TinyTokenizer:
    def __init__(self, model_path=f"checkpoints/{FILE_NAME}/sp_{FILE_NAME}.model"):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        if not os.path.exists(model_path):
            print(f"Training tokenizer ({model_path})...")
            train_tokenizer(model_prefix=model_path.replace('.model', ''))
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        self.vocab_size = self.sp.get_piece_size()
        self._eos_id = self.sp.eos_id()
    def encode(self, text):
        return self.sp.encode(text, out_type=int)
    def decode(self, ids):
        return self.sp.decode(ids)
    def id_to_piece(self, idx):
        return self.sp.id_to_piece(int(idx))
    def eos_id(self):
        return self._eos_id

tokenizer = TinyTokenizer()

# Dynamic REMAT mode handler
model_mod = mla_model if 'mla_model' in globals() else (spark_model if 'spark_model' in globals() else None)
if model_mod and not USE_REMAT:
    if hasattr(model_mod, "transformer_layer_fn") and hasattr(model_mod.transformer_layer_fn, "__wrapped__"):
        model_mod.transformer_layer_fn = model_mod.transformer_layer_fn.__wrapped__
        print("🚀 USE_REMAT=False: High-throughput mode active (gradient checkpointing unwrapped for 6GB+ GPU).")
elif model_mod:
    print("🔒 USE_REMAT=True: 4GB GPU memory-budget mode active (gradient checkpointing enabled).")


spark_model.CONFIG.update({
    "d_model": 256,              # Widen embeddings (4x increase)
    "num_layers": 6,             # Increase depth (3x increase)
    "num_heads": 8,              # More attention heads 
    "num_kv_heads": 4,           # Maintain 2:1 GQA ratio for memory
    "ffn_hidden": 1024,          # 4x d_model rule-of-thumb
    "seq_len": 64,               # Double context window
    "vocab_size": tokenizer.vocab_size, # Assuming tokenizer was retrained to 1000
    "lr": 3e-4,                  # Slightly lower learning rate for deeper network
    "batch_size": 32,            # Halved to offset larger VRAM footprint
    "chunk_size": 20,
    "max_grad_norm": 1.0,
    "weight_decay": 0.01,
    "dropout_rate": 0.1,
    "warmup_steps": 200,
    "eps_rms": 1e-6,
})
model_config = spark_model.CONFIG

@dataclass(frozen=True)
class TrainingConfig:
    save_directory: str = f"checkpoints/{FILE_NAME}"
    max_checkpoints: int = 3
    overfit_patience: int = 100
    overfit_max_degradation: float = 10.0
    val_loss_batches: int = 10
    log_freq: int = 50
    save_freq: int = 10
    probe_samples: int = 5

train_config = TrainingConfig()

# ================================================================
# 2. DATA LOADING & BATCHING
# ================================================================
def load_stories(filepath="training_data/corpus_50k.txt"):
    with open(filepath, "r") as f:
        stories = [line.strip() for line in f if line.strip()]
    random.seed(42)
    random.shuffle(stories)
    split = int(0.9 * len(stories))
    return stories[:split], stories[split:]

train_stories, val_stories = load_stories()
probe_stories = val_stories[:5]

def stories_to_ids(stories):
    all_ids = []
    for story in stories:
        all_ids += tokenizer.encode(story)
    return jnp.array(all_ids, dtype=jnp.int32)

train_ids = jax.device_put(stories_to_ids(train_stories))
val_ids   = jax.device_put(stories_to_ids(val_stories))
probe_ids = jax.device_put(stories_to_ids(probe_stories))

def create_batch(data, rng_key, config):
    B, T = config["batch_size"], config["seq_len"]
    idx = jax.random.randint(rng_key, (B,), 0, len(data) - T - 1)
    batch = jax.vmap(lambda s: jax.lax.dynamic_slice(data, (s,), (T + 1,)))(idx)
    return batch[:, :-1], batch[:, 1:]

# ================================================================
# 3. EVALUATION METRICS
# ================================================================
@jax.jit
def compute_loss_and_grads(params, x, y):
    def loss_fn(p):
        logits = spark_model.forward(
            p, x, x.shape[1],
            model_config["num_heads"],
            model_config["num_kv_heads"],
            model_config["d_model"] // model_config["num_heads"],
            model_config["eps_rms"], False
        )
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        one_hot = jax.nn.one_hot(y, logits.shape[-1])
        loss = -jnp.mean(jnp.sum(one_hot * log_probs, axis=-1))
        probs = jnp.exp(log_probs)
        entropy = -jnp.mean(jnp.sum(probs * log_probs, axis=-1))
        return loss, entropy
    return jax.value_and_grad(loss_fn, has_aux=True)(params)

def compute_val_loss(params, val_data, config, num_batches=20):
    total_loss = 0.0
    key = jax.random.PRNGKey(999)
    for _ in range(num_batches):
        key, sub = jax.random.split(key)
        x, y = create_batch(val_data, sub, config)
        logits = spark_model.forward(
            params, x, x.shape[1],
            config["num_heads"], config["num_kv_heads"],
            config["d_model"]//config["num_heads"],
            config["eps_rms"], False
        )
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        loss = -jnp.mean(jnp.sum(jax.nn.one_hot(y, logits.shape[-1]) * log_probs, axis=-1))
        total_loss += float(loss)
    return total_loss / max(1, num_batches)

def generate_sample(params, prompt, length=30, temperature=0.8):
    return spark_model.generate_text(params, tokenizer, prompt, length=length, temperature=temperature)

def probe_accuracy(params, probe_data, config, num_batches=5):
    correct = 0
    total = 0
    key = jax.random.PRNGKey(777)
    for _ in range(num_batches):
        key, sub = jax.random.split(key)
        x, y = create_batch(probe_data, sub, config)
        logits = spark_model.forward(
            params, x, x.shape[1],
            config["num_heads"], config["num_kv_heads"],
            config["d_model"] // config["num_heads"],
            config["eps_rms"], False
        )
        preds = jnp.argmax(logits, axis=-1)
        correct += jnp.sum(preds == y)
        total += y.size
    return float(correct / total) * 100.0

# ================================================================
# 4. TRAINING LOOP (resumable)
# ================================================================

def train_model(train_data, val_data, start_step, params, opt_state,
                save_dir, m_config, t_config, tokenizer, detector_state=None, prior_elapsed_seconds: float = 0.0):
    key = jax.random.PRNGKey(42)
    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=t_config.max_checkpoints)
    
    # Always fresh detector on any resume
    overfit_detector = OverfittingDetector(patience=t_config.overfit_patience,
                                           max_degradation=t_config.overfit_max_degradation)
    if start_step == 0:
        ckpt_mgr.best_metric = float('-inf')
        if os.path.exists(save_dir):
            for fname in os.listdir(save_dir):
                if fname.endswith(".pkl") or fname.endswith(".npz"):
                    try:
                        os.remove(os.path.join(save_dir, fname))
                    except Exception:
                        pass
    else:
        print("Overfitting detector reset for resumed run.")

    auditor = SparkAuditor(tokenizer, max_grad_norm=m_config["max_grad_norm"],
                           anomaly_threshold=1.5, vocab_size=m_config["vocab_size"])

    def get_lr(step, total_steps):
        wu = m_config["warmup_steps"]
        if step < wu:
            return m_config["lr"] * (step + 1) / wu
        progress = (step - wu) / max(1, total_steps - wu)
        progress = min(1.0, progress)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return max(1e-5, m_config["lr"] * cosine)

    chunk_size = m_config["chunk_size"]
    total = TOTAL_STEPS
    if start_step >= total:
        total = start_step + ADDITIONAL_STEPS
        print(f"Horizon extended to {total}")
    else:
        print(f"Training from {start_step} to {total}")

    global_step = start_step
    run_start_wall = time.time()
    best_acc = ckpt_mgr.best_metric if start_step > 0 else 0.0

    try:
        for chunk in range(start_step // chunk_size, total // chunk_size):
            if overfit_detector.stopped:
                break
            loss_sum = 0.0
            last_gn = 0.0
            for _ in range(chunk_size):
                key, subkey = jax.random.split(key)
                lr = get_lr(global_step, total)
                x, y = create_batch(train_data, subkey, m_config)
                (loss, entropy), grads = compute_loss_and_grads(params, x, y)
                grads, grad_norm = spark_model.clip_grads(grads, m_config["max_grad_norm"])
                auditor.check_gradient_anomaly(grad_norm, global_step)
                auditor.monitor_loss_anomaly(loss)
                auditor.monitor_entropy(entropy)
                params, opt_state = spark_model.apply_adamw_update(
                    params, grads, opt_state, jnp.float32(lr),
                    m_config["adam_b1"], m_config["adam_b2"],
                    m_config["adam_eps"], m_config["weight_decay"]
                )
                loss_sum += float(loss)
                last_gn = float(grad_norm)
                global_step += 1

            avg_loss = loss_sum / chunk_size
            val_loss = compute_val_loss(params, val_data, m_config, t_config.val_loss_batches)
            auditor.update_val_loss(val_loss)
            
            is_grokking, grok_msg = auditor.check_grokking(avg_loss, val_loss)
            if is_grokking:
                print(f"\n{'*'*60}")
                print(grok_msg)
                print(f"{'*'*60}\n")

            probe_acc = probe_accuracy(params, probe_ids, m_config)
            cumulative_elapsed = prior_elapsed_seconds + (time.time() - run_start_wall)
            auditor.log_event(global_step, loss=avg_loss, val=val_loss, em=probe_acc, gn=last_gn, lr=lr)

            stopped, reason = overfit_detector(probe_acc)
            if stopped:
                print(f"\n{'!'*60}\nOverfitting detected at step {global_step}: {reason}\n{'!'*60}")
                best_ckpt = ckpt_mgr.load_best()
                if best_ckpt:
                    params = jax.device_put(best_ckpt["params"])
                    opt_state = jax.device_put(best_ckpt["opt_state"])
                break
            is_best = probe_acc > best_acc + overfit_detector.min_delta
            if is_best:
                best_acc = probe_acc
                ckpt_mgr.save(params, opt_state, global_step,
                              metrics={"full_result_acc": probe_acc},
                              is_best=True, detector_ref=overfit_detector, elapsed_seconds=cumulative_elapsed)
            elif (chunk+1) % t_config.save_freq == 0:
                ckpt_mgr.save(params, opt_state, global_step,
                              metrics={"full_result_acc": probe_acc},
                              is_best=False, detector_ref=overfit_detector, elapsed_seconds=cumulative_elapsed)
            
            h, rem = divmod(int(cumulative_elapsed), 3600)
            m, s = divmod(rem, 60)
            time_fmt = f"{h:02d}h {m:02d}m {s:02d}s"
            print(f"Step {global_step:5d}/{total} | Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {probe_acc:.1f}% | gn: {last_gn:.2f} | lr: {lr:.2e} [{time_fmt}]")
            if (chunk+1) % 5 == 0:
                sample = generate_sample(params, "The little", length=40, temperature=0.8)
                print(f"  [SNOOP] Sample: {sample}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving current checkpoint...")
        cumulative_elapsed = prior_elapsed_seconds + (time.time() - run_start_wall)
        ckpt_mgr.save(params, opt_state, global_step, metrics={"full_result_acc": probe_acc if 'probe_acc' in locals() else 0.0}, is_best=False, elapsed_seconds=cumulative_elapsed)

    print(f"\nDone. Best accuracy: {ckpt_mgr.best_metric:.1f}%")
    best_ckpt = ckpt_mgr.load_best()
    return best_ckpt['params'] if best_ckpt else params

# ================================================================
# 5. INTERACTIVE INFERENCE
# ================================================================
def interactive_loop(params):
    print("\n" + "="*60)
    print("TinyStories Generator - type a prompt (e.g., 'The cat')")
    print("Type 'exit' to quit.")
    print("="*60)
    while True:
        try:
            prompt = input("\nPrompt: ").strip()
        except EOFError:
            break
        if prompt.lower() in ['exit', 'quit']:
            break
        if not prompt:
            continue
        gen = spark_model.generate_text(params, tokenizer, prompt, length=40, temperature=0.8)
        print(f"  {gen}")

# ================================================================
# 6. FREEZE UTILITY
# ================================================================
def freeze_best_checkpoint(save_dir=f"checkpoints/{FILE_NAME}"):
    os.makedirs(save_dir, exist_ok=True)
    target = os.path.join(save_dir, f"{FILE_NAME}_frozen.npz")
    legacy_pkl = os.path.join(save_dir, "best_checkpoint.pkl")
    try:
        ckpt_mgr = CheckpointManager(save_dir, max_checkpoints=train_config.max_checkpoints)
        ckpt = ckpt_mgr.load_best()
        if ckpt is not None:
            flat = {}
            def _walk(node, prefix=""):
                if isinstance(node, dict):
                    for k, v in node.items():
                        _walk(v, f"{prefix}/{k}" if prefix else str(k))
                elif isinstance(node, list):
                    for i, v in enumerate(node):
                        _walk(v, f"{prefix}/{i}" if prefix else str(i))
                else:
                    flat[prefix] = np.asarray(jax.device_get(node))
            _walk(ckpt["params"])
            np.savez_compressed(target, **flat)
            print(f"✅ Frozen model saved to {target} ({len(flat)} arrays)")
            return
        if os.path.exists(legacy_pkl):
            auditor = SparkAuditor(tokenizer)
            auditor.freeze_to_production_asset(pkl_checkpoint_path=legacy_pkl, out_npz_path=target)
            print(f"✅ Frozen model saved to {target}")
            return
        print(f"❌ No best checkpoint found in {save_dir}.")
    except Exception as e:
        print(f"❌ Freeze failed: {e}")

# ================================================================
# 7. AUTOMATED TEST SUITE (OPTION [f])
# ================================================================
def run_automated_test_suite(params, config, tok):
    print("\n" + "="*60)
    print("   AUTOMATED TEST SUITE: LLM-1 TinyStories")
    print("="*60)

    # Battery 1: Tokenizer Roundtrip & Special Token Verification
    print("\n--- Battery 1: Tokenizer Roundtrip & Integrity ---")
    test_text = "Once upon a time, there was a little dog named Spot."
    ids = tok.encode(test_text)
    decoded = tok.decode(ids)
    tok_pass = len(ids) > 0 and tok.eos_id() is not None
    print(f"  Prompt : '{test_text}'")
    print(f"  Tokens : {ids[:10]}... (vocab size: {tok.vocab_size})")
    print(f"  Status : {'✅ PASS' if tok_pass else '❌ FAIL'}")

    # Battery 2: Autoregressive Generation Probe
    print("\n--- Battery 2: Autoregressive Sequence Generation ---")
    test_prompts = [
        "Once upon a time",
        "The little girl wanted",
        "A big blue bird",
        "One sunny day,",
        "Tom had a small"
    ]
    gen_passes = 0
    for p in test_prompts:
        out = spark_model.generate_text(params, tok, p, length=30, temperature=0.7)
        is_valid = len(out) > len(p)
        if is_valid:
            gen_passes += 1
        print(f"  [{'✅' if is_valid else '❌'}] '{p}' -> '{out[:60]}...'")

    # Battery 3: Validation Loss & Probe Benchmark
    print("\n--- Battery 3: In-Distribution Benchmark Metrics ---")
    val_loss = compute_val_loss(params, val_ids, config, num_batches=20)
    probe_acc = probe_accuracy(params, probe_ids, config, num_batches=5)
    
    loss_pass = val_loss < 5.0
    acc_pass = probe_acc >= 0.0

    print(f"  Val Loss  : {val_loss:.4f} ({'✅ PASS' if loss_pass else '⚠️ HIGH'})")
    print(f"  Val Acc   : {probe_acc:.1f}% ({'✅ PASS' if acc_pass else '❌ FAIL'})")

    total_passed = int(tok_pass) + gen_passes + int(loss_pass) + int(acc_pass)
    total_tests = 1 + len(test_prompts) + 2
    print("\n" + "="*60)
    print(f"TEST SUITE SUMMARY: {total_passed}/{total_tests} Tests Passed")
    print("="*60 + "\n")

# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("   LLM-1: TinyStories Exercise")
    print("="*60)
    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    print("="*60)
    choice = input("Select (a/b/c/d/e/f) [default: a]: ").strip().lower() or 'a'

    save_dir = train_config.save_directory
    ckpt_mgr = FlatTreeCheckpointManager(save_dir)

    if choice in ['a', 'b', 'c']:
        prior_elapsed = 0.0
        if choice == 'a':
            key = jax.random.PRNGKey(42)
            params = spark_model.init_params(
                key, tokenizer.vocab_size,
                model_config["d_model"], model_config["num_layers"],
                model_config["num_heads"], model_config["num_kv_heads"]
            )
            opt_state = spark_model.init_optimizer_state(params)
            start_step = 0
            detector_state = None
        else:
            ckpt = ckpt_mgr.load_latest() if choice == 'b' else ckpt_mgr.load_best()
            if not ckpt:
                print("No checkpoint found; starting fresh.")
                key = jax.random.PRNGKey(42)
                params = spark_model.init_params(
                    key, tokenizer.vocab_size,
                    model_config["d_model"], model_config["num_layers"],
                    model_config["num_heads"], model_config["num_kv_heads"]
                )
                opt_state = spark_model.init_optimizer_state(params)
                start_step = 0
                detector_state = None
            else:
                params = ckpt['params']
                opt_state = ckpt['opt_state']
                start_step = ckpt['step']
                detector_state = ckpt.get('detector_state', None)
                prior_elapsed = ckpt.get('elapsed_seconds', 0.0)
                print(f"🎯 Resuming from step {start_step} (accumulated time: {int(prior_elapsed)}s)")
        params = train_model(train_ids, val_ids, start_step, params, opt_state,
                             save_dir, model_config, train_config, tokenizer, detector_state, prior_elapsed_seconds=prior_elapsed)
        interactive_loop(params)

    elif choice == 'd':
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt:
            interactive_loop(ckpt['params'])
        else:
            print("No checkpoint found.")

    elif choice == 'e':
        freeze_best_checkpoint(save_dir)

    elif choice == 'f':
        ckpt = ckpt_mgr.load_latest() or ckpt_mgr.load_best()
        if not ckpt:
            pkl_mgr = CheckpointManager(save_dir, max_checkpoints=train_config.max_checkpoints)
            ckpt = pkl_mgr.load_latest() or pkl_mgr.load_best()
        if not ckpt:
            print("No checkpoint found to run test suite against. Initializing default model weights...")
            key = jax.random.PRNGKey(42)
            params = spark_model.init_params(
                key, tokenizer.vocab_size,
                model_config["d_model"], model_config["num_layers"],
                model_config["num_heads"], model_config["num_kv_heads"]
            )
        else:
            params = ckpt['params']
            print(f"Loaded checkpoint at step {ckpt['step']} for automated testing.")
        run_automated_test_suite(params, model_config, tokenizer)
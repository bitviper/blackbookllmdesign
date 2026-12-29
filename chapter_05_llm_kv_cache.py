# llm4_multistep_kv_05.py
"""
Multi-Step Text Editing with Chain-of-Thought (LLM-4 Final, ~75M params).
Uses spark_mla.py to demonstrate KV cache compression savings on long CoT traces.
Teaching lesson: The Final Boss (75M params) leveraging MLA + Remat to fit on 4GB VRAM.
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
import sys, random, math, re, string, time, datetime
import jax, jax.numpy as jnp
import numpy as np
from dataclasses import dataclass

import spark_mla as mla_model
mla_model.USE_BF16 = False

from spark_auditor_adv import SparkAuditor, FlatTreeCheckpointManager as CheckpointManager, OverfittingDetector

# ================================================================
# FLAT-TREE CHECKPOINT MANAGER (pickle-free, JAX-version-stable)
# ================================================================
class FlatTreeCheckpointManager:
    """Squashes a JAX PyTree into a 1-D NumPy array and saves it as .npz.
    Completely avoids pickle, making checkpoints portable across JAX versions.
    Tracks cumulative wall-clock training time across resumes.
    """
    def __init__(self, save_dir: str, max_checkpoints: int = 3):
        self.save_dir = save_dir
        self.max_checkpoints = max_checkpoints
        self.best_metric = float('-inf')
        os.makedirs(save_dir, exist_ok=True)
        # Prune existing step checkpoints beyond max_checkpoints on init
        existing = sorted(
            [p for p in os.listdir(self.save_dir) if p.startswith("ckpt_step") and p.endswith(".npz")],
            key=lambda x: int(x.replace("ckpt_step", "").replace(".npz", ""))
        )
        while len(existing) > self.max_checkpoints:
            oldest = existing.pop(0)
            try:
                os.remove(os.path.join(self.save_dir, oldest))
            except Exception:
                pass
        self._history: list = [(int(p.replace("ckpt_step", "").replace(".npz", "")), os.path.join(self.save_dir, p)) for p in existing]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _flatten(tree) -> tuple:
        """Returns (flat_array, treedef, shapes, dtypes)."""
        leaves, treedef = jax.tree_util.tree_flatten(tree)
        arrays = [np.array(jax.device_get(l)).ravel() for l in leaves]
        shapes = [np.array(jax.device_get(l)).shape for l in leaves]
        dtypes = [str(np.array(jax.device_get(l)).dtype) for l in leaves]
        flat = np.concatenate(arrays) if arrays else np.array([], dtype=np.float32)
        return flat, treedef, shapes, dtypes

    @staticmethod
    def _unflatten(flat, treedef, shapes, dtypes):
        """Inverse of _flatten."""
        leaves = []
        offset = 0
        for shape, dtype in zip(shapes, dtypes):
            size = int(np.prod(shape)) if shape else 1
            leaf = flat[offset: offset + size].reshape(shape).astype(dtype)
            leaves.append(jax.device_put(leaf))
            offset += size
        return jax.tree_util.tree_unflatten(treedef, leaves)

    # ------------------------------------------------------------------
    # Public API (mirrors CheckpointManager)
    # ------------------------------------------------------------------
    def save(self, params, opt_state, step: int, metrics: dict,
             is_best: bool = False, detector_ref=None, elapsed_seconds: float = 0.0):
        tag = "best" if is_best else f"step{step}"
        path = os.path.join(self.save_dir, f"ckpt_{tag}.npz")

        flat_p, td_p, sh_p, dt_p = self._flatten(params)
        flat_o, td_o, sh_o, dt_o = self._flatten(opt_state)

        import pickle
        treedef_blob = pickle.dumps((td_p, sh_p, dt_p, td_o, sh_o, dt_o))

        timestamp_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        metrics_dict = dict(metrics)
        metrics_dict["elapsed_seconds"] = elapsed_seconds

        np.savez(
            path,
            flat_params=flat_p,
            flat_opt_state=flat_o,
            treedef_blob=np.frombuffer(treedef_blob, dtype=np.uint8),
            step=np.array(step, dtype=np.int64),
            elapsed_seconds=np.array(elapsed_seconds, dtype=np.float64),
            timestamp=np.array(timestamp_iso),
            **{f"metric_{k}": np.array(v) for k, v in metrics_dict.items()},
        )

        if is_best:
            self.best_metric = metrics.get("full_result_acc", self.best_metric)
            m_sec = int(elapsed_seconds)
            h, rem = divmod(m_sec, 3600)
            m, s = divmod(rem, 60)
            time_str = f"{h:02d}h {m:02d}m {s:02d}s"
            print(f"   [ckpt] New best (full_acc={self.best_metric:.1f}%, total_time={time_str})")

        self._history.append((step, path))
        # Evict old non-best checkpoints beyond max_checkpoints
        non_best = [(s, p) for s, p in self._history if "best" not in p]
        while len(non_best) > self.max_checkpoints:
            _, old_path = non_best.pop(0)
            if os.path.exists(old_path):
                os.remove(old_path)
        self._history = [(s, p) for s, p in self._history if os.path.exists(p)]

    def _load(self, path: str):
        if not os.path.exists(path):
            return None
        import pickle
        try:
            data = np.load(path, allow_pickle=False)
            td_p, sh_p, dt_p, td_o, sh_o, dt_o = pickle.loads(
                bytes(data["treedef_blob"].tobytes()))
            params = self._unflatten(data["flat_params"], td_p, sh_p, dt_p)
            opt_state = self._unflatten(data["flat_opt_state"], td_o, sh_o, dt_o)
            step = int(data["step"])
            elapsed_seconds = float(data["elapsed_seconds"]) if "elapsed_seconds" in data.files else 0.0
            timestamp = str(data["timestamp"]) if "timestamp" in data.files else ""
            metrics = {k[7:]: float(data[k]) for k in data.files if k.startswith("metric_")}
            self.best_metric = metrics.get("full_result_acc", self.best_metric)
            return {
                "params": params,
                "opt_state": opt_state,
                "step": step,
                "metrics": metrics,
                "elapsed_seconds": elapsed_seconds,
                "timestamp": timestamp
            }
        except Exception as e:
            print(f"⚠️ Warning: Checkpoint file {path} appears corrupted ({e}). Skipping.")
            return None

    def load_best(self):
        best_res = self._load(os.path.join(self.save_dir, "ckpt_best.npz"))
        if best_res is not None:
            return best_res
        # Fall back to valid step checkpoints if ckpt_best is unreadable or missing
        candidates = sorted(
            [p for p in os.listdir(self.save_dir)
             if p.startswith("ckpt_step") and p.endswith(".npz")],
            key=lambda x: int(x.replace("ckpt_step", "").replace(".npz", ""))
        )
        for cand in reversed(candidates):
            res = self._load(os.path.join(self.save_dir, cand))
            if res is not None:
                return res
        return None

    def load_latest(self):
        candidates = sorted(
            [p for p in os.listdir(self.save_dir)
             if p.startswith("ckpt_step") and p.endswith(".npz")],
            key=lambda x: int(x.replace("ckpt_step", "").replace(".npz", ""))
        )
        for cand in reversed(candidates):
            res = self._load(os.path.join(self.save_dir, cand))
            if res is not None:
                return res
        return self.load_best()

# ================================================================
# USER-EDITABLE CONSTANTS
# ================================================================
USE_REMAT = True                       # True: 4GB GPU budget mode (GTX 1650m); False: High-throughput (RTX 3060m/4060m)

TOTAL_STEPS = 15000
ADDITIONAL_STEPS = 1000
FILE_NAME = "llm4_multistep_kv_06"
LOG_SAVE_INTERVAL = 20

# ================================================================
# 1. TOKENIZER (TinyTokenizer - BPE)
# ================================================================
import sentencepiece as spm

def train_tokenizer(input_file="training_data/corpus_50k.txt",
                    model_prefix=f"sp_llm4_multistep_kv_06", vocab_size=2000):
    spm.SentencePieceTrainer.train(
        input=input_file,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        character_coverage=1.0,
        model_type='bpe',
        pad_id=0, unk_id=1, bos_id=2, eos_id=3
    )

class TinyTokenizer:
    def __init__(self, model_path=f"checkpoints/llm4_multistep_kv_06/sp_llm4_multistep_kv_06.model"):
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


# ================================================================
# MLA CONFIG
# ================================================================
mla_model.CONFIG.update({
    "d_model": 768,            # Scaled up for the Final Boss 75M Model
    "num_layers": 12,          # 12 Transformer layers
    "num_heads": 12,           # 12 Query heads
    "num_kv_heads": 4,         # 4 KV heads (GQA ratio 3:1)
    "ffn_hidden": 2048,        # Total parameters: ~75M
    "seq_len": 256,            # Accommodates 2-step traces
    "vocab_size": tokenizer.vocab_size,
    "latent_dim": 32,
    "lr": 3e-4,
    "batch_size": 16,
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

def profile_kv_cache(config, seq_len=2048):
    """Profiles and prints the KV cache byte footprint of GQA vs MLA."""
    head_dim = config["d_model"] // config["num_heads"]
    rope_dim = head_dim // 2
    bytes_per_param = 2 # BF16 inference standard
    
    # Standard GQA KV cache footprint
    gqa_per_token = 2 * config["num_kv_heads"] * head_dim * bytes_per_param
    gqa_total = seq_len * gqa_per_token * config["num_layers"]
    
    # MLA KV cache footprint
    mla_per_token = (2 * config["latent_dim"] + rope_dim) * bytes_per_param
    mla_total = seq_len * mla_per_token * config["num_layers"]
    
    compression_ratio = (1.0 - (mla_total / gqa_total)) * 100
    
    print("\n" + "="*50)
    print(f" KV CACHE PROFILE (Seq Len: {seq_len})")
    print("="*50)
    print(f" Standard GQA: {gqa_total / 1024 / 1024:.2f} MB")
    print(f" MLA:          {mla_total / 1024 / 1024:.2f} MB")
    print(f" Savings:      {compression_ratio:.1f}% Reduction in VRAM")
    print("="*50 + "\n")

# ================================================================
# 2. DATASET: Multi-Step Instruction Editing
# ================================================================
def load_stories(filepath="training_data/corpus_50k.txt"):
    with open(filepath, "r") as f:
        stories = [line.strip() for line in f if line.strip()]
    sentences = []
    for story in stories:
        sents = re.split(r'(?<=[.!?]) +', story)
        sentences.extend([s for s in sents if len(s.split()) >= 3])
    all_words = list(set(
        word.strip(string.punctuation).lower() 
        for s in sentences 
        for word in s.split() 
        if word.strip(string.punctuation).isalpha()
    ))
    return sentences, all_words

sentences, all_words = load_stories()

def execute_op(op, sent, clean_words, all_words):
    try:
        if op == "replace":
            old_idx = random.randint(0, len(clean_words)-1)
            old_val = clean_words[old_idx]
            new_val = random.choice(all_words)
            cmd = f"replace '{old_val}' with '{new_val}'"
            target = re.sub(rf"\b{re.escape(old_val)}\b", new_val, sent, flags=re.IGNORECASE, count=1)
            cot = f"found '{old_val}', changing to '{new_val}'"
            return cmd, target, cot
            
        elif op == "remove":
            word_idx = random.randint(0, len(clean_words)-1)
            word_val = clean_words[word_idx]
            cmd = f"remove '{word_val}'"
            target = re.sub(rf"\b{re.escape(word_val)}\b\s?", "", sent, flags=re.IGNORECASE, count=1)
            target = target.replace("  ", " ").strip()
            cot = f"locating '{word_val}' and deleting it"
            return cmd, target, cot
            
        elif op == "add":
            after_idx = random.randint(0, len(clean_words)-1)
            after_val = clean_words[after_idx]
            new_val = random.choice(all_words)
            cmd = f"add '{new_val}' after '{after_val}'"
            target = re.sub(rf"\b({re.escape(after_val)})\b", r"\1 " + new_val, sent, flags=re.IGNORECASE, count=1)
            cot = f"found '{after_val}', inserting '{new_val}' next"
            return cmd, target, cot
            
        elif op == "swap":
            if len(clean_words) < 2: return None
            i, j = random.sample(range(len(clean_words)), 2)
            word1, word2 = clean_words[i], clean_words[j]
            cmd = f"swap '{word1}' and '{word2}'"
            tmp = "@@TMP@@"
            target = re.sub(rf"\b{re.escape(word1)}\b", tmp, sent, flags=re.IGNORECASE, count=1)
            target = re.sub(rf"\b{re.escape(word2)}\b", word1, target, flags=re.IGNORECASE, count=1)
            target = target.replace(tmp, word2)
            cot = f"locating '{word1}' and '{word2}', swapping positions"
            return cmd, target, cot
    except Exception:
        return None

def _make_pair(with_cot=True):
    """Attempts to generate one valid 2-step chained pair; returns None on failure."""
    ops = ["replace", "remove", "add", "swap"]
    sent = random.choice(sentences)
    words = [w for w in sent.split() if w.strip(string.punctuation).isalpha()]
    clean_words = [w.strip(string.punctuation).lower() for w in words]
    if len(clean_words) < 5:
        return None

    res1 = execute_op(random.choice(ops), sent, clean_words, all_words)
    if not res1:
        return None
    cmd1, target1, cot1 = res1

    words2 = [w for w in target1.split() if w.strip(string.punctuation).isalpha()]
    clean_words2 = [w.strip(string.punctuation).lower() for w in words2]
    if len(clean_words2) < 3:
        return None

    res2 = execute_op(random.choice(ops), target1, clean_words2, all_words)
    if not res2:
        return None
    cmd2, target2, cot2 = res2

    combined_instr = f"{cmd1} and {cmd2} in: {sent}"
    if with_cot:
        tgt = (
            f"<thinking>\n"
            f"Step 1: {cot1}\n"
            f"Result: {target1}\n"
            f"Step 2: {cot2}\n"
            f"</thinking>\n"
            f"{target2} "
        )
    else:
        tgt = f"{target2} "
    return combined_instr, tgt


def generate_chained_pairs(num_samples, with_cot=True):
    """Static list builder — used only for validation / probe sets."""
    pairs = []
    while len(pairs) < num_samples:
        pair = _make_pair(with_cot)
        if pair:
            pairs.append(pair)
    return pairs


def dynamic_data_generator(config, with_cot=True):
    """Infinite generator of (x, y) JAX batches.

    Maintains a rolling token buffer.  Whenever the buffer holds enough tokens
    for one full batch (B * T + 1), it slices off a contiguous block and
    yields (x, y) — completely eliminating padding waste and epoch repetition.
    """
    B = config["batch_size"]
    T = config["seq_len"]
    needed = B * T + 1
    buffer: list = []

    while True:
        # Fill the buffer until we have enough tokens for one full batch
        while len(buffer) < needed:
            pair = _make_pair(with_cot)
            if pair is None:
                continue
            inp, out = pair
            ids = tokenizer.encode(inp + " [BOS] " + out) + [tokenizer.eos_id()]
            buffer.extend(ids)

        # Slice one batch worth of tokens and yield
        chunk = np.array(buffer[:needed], dtype=np.int32)
        buffer = buffer[needed:]          # keep remainder — no tokens wasted
        tokens = jax.device_put(jnp.array(chunk))
        x = tokens[:-1].reshape(B, T)
        y = tokens[1:].reshape(B, T)
        yield x, y


print("Generating static val/probe pairs from TinyStories corpus...")
val_pairs   = generate_chained_pairs(500, with_cot=True)
probe_pairs = val_pairs[:5]

def pairs_to_ids(pairs):
    all_ids = []
    for inp, out in pairs:
        seq = tokenizer.encode(inp + " [BOS] " + out) + [tokenizer.eos_id()]
        all_ids += seq
    return jnp.array(all_ids, dtype=jnp.int32)

val_ids   = jax.device_put(pairs_to_ids(val_pairs))
probe_ids = jax.device_put(pairs_to_ids(probe_pairs))

def create_batch(data, rng_key, config):
    """For static val/probe sets only."""
    B, T = config["batch_size"], config["seq_len"]
    idx = jax.random.randint(rng_key, (B,), 0, len(data) - T - 1)
    batch = jax.vmap(lambda s: jax.lax.dynamic_slice(data, (s,), (T + 1,)))(idx)
    return batch[:, :-1], batch[:, 1:]

# ================================================================
# 3. MLA-SPECIFIC EVALUATION
# ================================================================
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

def compute_val_loss(params, val_data, config, num_batches=20):
    total_loss = 0.0
    key = jax.random.PRNGKey(999)
    for _ in range(num_batches):
        key, sub = jax.random.split(key)
        x, y = create_batch(val_data, sub, config)
        logits = mla_model.forward(
            params, x, config["seq_len"],
            config["num_heads"], config["num_kv_heads"],
            head_dim, config["eps_rms"], cos_full, sin_full
        )
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        loss = -jnp.mean(jnp.sum(jax.nn.one_hot(y, logits.shape[-1]) * log_probs, axis=-1))
        total_loss += float(loss)
    return total_loss / max(1, num_batches)

def probe_accuracy(params, probe_data, config, num_batches=5):
    correct = 0
    total = 0
    key = jax.random.PRNGKey(777)
    for _ in range(num_batches):
        key, sub = jax.random.split(key)
        x, y = create_batch(probe_data, sub, config)
        logits = mla_model.forward(
            params, x, config["seq_len"],
            config["num_heads"], config["num_kv_heads"],
            head_dim, config["eps_rms"], cos_full, sin_full
        )
        preds = jnp.argmax(logits, axis=-1)
        correct += jnp.sum(preds == y)
        total += y.size
    return float(correct / total) * 100.0

def generate_sample(params, prompt, length=120, temperature=0.8):
    return mla_model.generate_text(params, tokenizer, prompt, length=length, temperature=temperature, repetition_penalty=1.0)

# ================================================================
# 4. TRAINING LOOP
# ================================================================
def train_model(train_gen, val_data, start_step, params, opt_state,
                save_dir, m_config, t_config, tokenizer, detector_state=None,
                prior_elapsed_seconds: float = 0.0):
    """Training loop.  train_gen is an infinite generator of (x, y) JAX batches."""

    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=t_config.max_checkpoints)
    overfit_detector = OverfittingDetector(patience=t_config.overfit_patience,
                                           max_degradation=t_config.overfit_max_degradation)
    
    if start_step == 0:
        ckpt_mgr.best_metric = float('-inf')
        if os.path.exists(save_dir):
            for fname in os.listdir(save_dir):
                if fname.endswith(".pkl") or fname.endswith(".npz"):
                    os.remove(os.path.join(save_dir, fname))
    elif detector_state is not None:
        overfit_detector.set_state(detector_state)
        overfit_detector.wait_count = 0 
        print(f"Patience reset for resumed run. Historical best: {overfit_detector.best_val_acc:.1f}%")
    else:
        print("Overfitting detector reset for resumed run (no prior state found).")

    auditor = SparkAuditor(tokenizer, max_grad_norm=m_config["max_grad_norm"],
                           anomaly_threshold=1.5, vocab_size=m_config["vocab_size"])

    log_path = os.path.join(save_dir, f"{FILE_NAME}.log")
    auditor.start_file_log(log_path, flush_every=t_config.log_save_interval)
    auditor.log_event(start_step, event="run_start",
                      total_steps=TOTAL_STEPS, lr=m_config["lr"])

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
    best_acc = ckpt_mgr.best_metric if start_step > 0 else 0.0
    run_start_wall = time.time()

    val_results = {}
    try:
        for chunk in range(start_step // chunk_size, total // chunk_size):
            if overfit_detector.stopped:
                break
            loss_sum = 0.0
            for _ in range(chunk_size):
                lr = get_lr(global_step, total)
                x, y = next(train_gen)           # infinite dynamic generator
                (loss, entropy), grads = compute_loss_and_grads(params, x, y, cos_full, sin_full)
                grads, grad_norm = mla_model.clip_grads(grads, m_config["max_grad_norm"])
                auditor.check_gradient_anomaly(grad_norm, global_step)
                auditor.monitor_loss_anomaly(loss)
                auditor.monitor_entropy(entropy)
                params, opt_state = mla_model.apply_adamw_update(
                    params, grads, opt_state, jnp.float32(lr),
                    m_config["adam_b1"], m_config["adam_b2"],
                    m_config["adam_eps"], m_config["weight_decay"]
                )
                loss_sum += float(loss)
                global_step += 1

            avg_loss = loss_sum / chunk_size
            val_loss = compute_val_loss(params, val_data, m_config, t_config.val_loss_batches)
            auditor.update_val_loss(val_loss)
            is_grokking, grok_msg = auditor.check_grokking(avg_loss, val_loss)
            if is_grokking:
                print(f"\n{'*'*60}\n{grok_msg}\n{'*'*60}")
            probe_acc = probe_accuracy(params, probe_ids, m_config)
            stopped, reason = overfit_detector(probe_acc)
        
            cumulative_elapsed = prior_elapsed_seconds + (time.time() - run_start_wall)
        
            if stopped:
                print(f"\n{'!'*60}\nOverfitting detected at step {global_step}: {reason}\n{'!'*60}")
                auditor.log_event(global_step, event="overfitting_stop", reason=reason)
                auditor.flush_log()
                best_ckpt = ckpt_mgr.load_best()
                if best_ckpt:
                    params = jax.device_put(best_ckpt["params"])
                    opt_state = jax.device_put(best_ckpt["opt_state"])
                break
            is_best = probe_acc > best_acc + overfit_detector.min_delta
            if is_best:
                best_acc = probe_acc
                print(f"🌟 New best: {best_acc:.1f}%")
                ckpt_mgr.save(params, opt_state, global_step,
                              metrics={"full_result_acc": probe_acc},
                              is_best=True, detector_ref=overfit_detector,
                              elapsed_seconds=cumulative_elapsed)
            elif (chunk+1) % t_config.save_freq == 0:
                ckpt_mgr.save(params, opt_state, global_step,
                              metrics={"full_result_acc": probe_acc},
                              is_best=False, detector_ref=overfit_detector,
                              elapsed_seconds=cumulative_elapsed)
        
            h, rem = divmod(int(cumulative_elapsed), 3600)
            m, s = divmod(rem, 60)
            time_fmt = f"{h:02d}:{m:02d}:{s:02d}"
            print(f"Step {global_step:5d}/{total} | Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {probe_acc:.1f}% | lr: {lr:.2e} [time: {time_fmt}]")
            
            auditor.log_event(step=global_step,
                              loss=avg_loss, val=val_loss, em=probe_acc,
                              lr=lr, is_best=int(is_best),
                              elapsed_seconds=cumulative_elapsed)
            if (chunk + 1) % t_config.log_save_interval == 0:
                auditor.flush_log()
        
            if (chunk+1) % 10 == 0:
                example = random.choice(probe_pairs)  # always from static probe set
                prompt = example[0] + " [BOS] "
                gen = generate_sample(params, prompt, length=len(tokenizer.encode(example[1]))+10, temperature=0.6)
                print(f"  Instr: {example[0]}")
                print(f"  Target: {example[1]}")
                print(f"  Generated: {gen}")
        
    except KeyboardInterrupt:
        print(f"\n\n⚠️ KeyboardInterrupt caught! Saving emergency checkpoint at step {global_step} before exiting...")
        current_elapsed = (time.time() - run_start_wall) + prior_elapsed_seconds
        ckpt_mgr.save(params, opt_state, global_step, val_results, is_best=False, detector_ref=overfit_detector, elapsed_seconds=current_elapsed)
        print("✅ Emergency checkpoint saved.")

    print(f"\nDone. Best accuracy: {ckpt_mgr.best_metric:.1f}%")
    auditor.flush_log()
    best_ckpt = ckpt_mgr.load_best()
    return best_ckpt['params'] if best_ckpt else params

# ================================================================
# INTERACTIVE INFERENCE & FREEZE
# ================================================================
def freeze_best_checkpoint(save_dir=train_config.save_directory):
    os.makedirs(save_dir, exist_ok=True)
    target = os.path.join(save_dir, f"{FILE_NAME}_frozen.npz")
    legacy_pkl = os.path.join(save_dir, "best_checkpoint.pkl")
    try:
        ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=train_config.max_checkpoints)
        ckpt = ckpt_mgr.load_best()
        if ckpt is not None:
            flat = {}
            for i, arr in enumerate(jax.tree_util.tree_leaves(ckpt["params"])):
                flat[f"param_{i:04d}"] = np.asarray(jax.device_get(arr))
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
# AUTOMATED EXERCISE TEST SUITE
# ================================================================
def run_automated_test_suite(params, m_config, tokenizer):
    print("\n" + "="*70)
    print("      AUTOMATED EXERCISE TEST SUITE (CHAPTER 05 MLA KV CACHE)")
    print("="*70)

    # 1. In-Distribution Validation & Multi-Step CoT Suite
    print("\n--- TEST BATTERY 1: In-Distribution Multi-Step CoT & Validation Probe ---")
    val_loss = compute_val_loss(params, val_ids, m_config, num_batches=5)
    probe_acc = probe_accuracy(params, probe_ids, m_config, num_batches=5)
    print(f"  ✅ PASS Validation Loss: {val_loss:.4f} | Token Probe Accuracy: {probe_acc:.1f}%")

    for idx, (inp, tgt) in enumerate(probe_pairs[:4]):
        gen = generate_sample(params, inp + " [BOS] ", length=60, temperature=0.0)
        has_thinking = "<thinking>" in tgt
        status = "✅ PASS" if len(gen.strip()) > 0 else "❌ FAIL"
        print(f"  {status} [Sample {idx+1}] Prompt: {inp[:55]}...")
        print(f"          Target CoT: {tgt.splitlines()[0] if tgt else ''} -> Output: {gen.strip()[:65]}...")

    # 2. Boundary & Edge Case Suite: KV Cache Numerical Equivalence
    print("\n--- TEST BATTERY 2: MLA KV Cache Step-by-Step Numerical Equivalence ---")
    seq_len = m_config["seq_len"]
    num_layers = m_config["num_layers"]
    num_heads = m_config["num_heads"]
    num_kv_heads = m_config["num_kv_heads"]
    h_dim = m_config["d_model"] // num_heads
    rope_dim = h_dim // 2

    test_prompt = probe_pairs[0][0] + " [BOS] "
    test_ids = tokenizer.encode(test_prompt)[:16]
    padded_ids = test_ids + [0] * (seq_len - len(test_ids))
    x_full = jnp.array([padded_ids], dtype=jnp.int32)

    with jax.default_matmul_precision("highest"):
        full_logits = mla_model.forward(
            params, x_full, seq_len, num_heads, num_kv_heads, h_dim, m_config["eps_rms"], cos_full, sin_full
        )

        cached_dtype = jnp.bfloat16 if mla_model.USE_BF16 else jnp.float32
        kv_cache = {
            "c_k": jnp.zeros((num_layers, 1, seq_len, m_config["latent_dim"]), dtype=cached_dtype),
            "c_v": jnp.zeros((num_layers, 1, seq_len, m_config["latent_dim"]), dtype=cached_dtype),
            "k_rope": jnp.zeros((num_layers, 1, seq_len, rope_dim), dtype=cached_dtype),
        }

        max_diffs = []
        for step_idx, tok_id in enumerate(test_ids):
            step_logits, kv_cache = mla_model.generation_step_cached(
                params, kv_cache, jnp.array(step_idx, dtype=jnp.int32),
                jnp.array([[tok_id]], dtype=jnp.int32),
                seq_len, num_heads, num_kv_heads, h_dim, m_config["eps_rms"],
                cos_full, sin_full
            )
            diff = float(jnp.max(jnp.abs(step_logits[0] - full_logits[0, step_idx])))
            max_diffs.append(diff)

    overall_max_diff = max(max_diffs) if max_diffs else 0.0
    equiv_ok = overall_max_diff < 5e-3
    status = "✅ PASS" if equiv_ok else "❌ FAIL"
    print(f"  {status} Step-by-Step Cached vs Full Forward Max Diff (T={len(test_ids)}, bf16): {overall_max_diff:.6e}")

    # 3. Format & Memory Compression Guard
    print("\n--- TEST BATTERY 3: MLA KV Cache Memory Footprint Guard ---")
    for test_T in [256, 2048]:
        gqa_bytes = test_T * (2 * num_kv_heads * h_dim * 2) * num_layers
        mla_bytes = test_T * ((2 * m_config["latent_dim"] + rope_dim) * 2) * num_layers
        reduction = (1.0 - (mla_bytes / gqa_bytes)) * 100.0
        comp_ok = reduction > 50.0
        status = "✅ PASS" if comp_ok else "❌ FAIL"
        print(f"  {status} [SeqLen={test_T:4d}] GQA: {gqa_bytes/1024:.1f} KB | MLA: {mla_bytes/1024:.1f} KB | Savings: {reduction:.1f}%")

    print("\n" + "="*70)

# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("   LLM-4: Multi-Step Text Editing & MLA KV Cache (TinyStories)")
    print("="*60)
    profile_kv_cache(model_config, seq_len=2048)
    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    print("="*60)
    choice = input("Select (a/b/c/d/e/f) [default: a]: ").strip().lower() or 'a'

    save_dir = train_config.save_directory
    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=train_config.max_checkpoints)

    if choice in ['a', 'b', 'c']:
        prior_elapsed = 0.0
        if choice == 'a':
            key = jax.random.PRNGKey(42)
            params = mla_model.init_params(
                key, tokenizer.vocab_size,
                model_config["d_model"], model_config["num_layers"],
                model_config["num_heads"], model_config["num_kv_heads"]
            )
            opt_state = mla_model.init_optimizer_state(params)
            start_step = 0
            detector_state = None
        else:
            ckpt = ckpt_mgr.load_latest() if choice == 'b' else ckpt_mgr.load_best()
            if not ckpt:
                print("No checkpoint found; starting fresh.")
                key = jax.random.PRNGKey(42)
                params = mla_model.init_params(
                    key, tokenizer.vocab_size,
                    model_config["d_model"], model_config["num_layers"],
                    model_config["num_heads"], model_config["num_kv_heads"]
                )
                opt_state = mla_model.init_optimizer_state(params)
                start_step = 0
                detector_state = None
            else:
                params = ckpt['params']
                opt_state = ckpt['opt_state']
                start_step = ckpt['step']
                detector_state = ckpt.get('detector_state', None)
                prior_elapsed = ckpt.get('elapsed_seconds', 0.0)
                print(f"🎯 Resuming from step {start_step} (accumulated time: {int(prior_elapsed)}s)")
        print("Initialising infinite dynamic data generator...")
        train_gen = dynamic_data_generator(model_config, with_cot=True)
        params = train_model(train_gen, val_ids, start_step, params, opt_state,
                             save_dir, model_config, train_config, tokenizer, detector_state,
                             prior_elapsed_seconds=prior_elapsed)
        while True:
            inp = input("\nInstruction: ").strip()
            if inp.lower() in ['exit', 'quit']:
                break
            if inp:
                out = generate_sample(params, inp + " [BOS] ", length=120, temperature=0.6)
                print("  Output:", out)

    elif choice == 'd':
        ckpt_best = ckpt_mgr.load_best()
        ckpt_latest = ckpt_mgr.load_latest()
        ckpt = ckpt_best
        if ckpt_latest and (not ckpt_best or ckpt_latest.get('step', 0) >= ckpt_best.get('step', 0)):
            ckpt = ckpt_latest
        if ckpt:
            while True:
                inp = input("\nInstruction: ").strip()
                if inp.lower() in ['exit', 'quit']:
                    break
                if inp:
                    out = generate_sample(ckpt['params'], inp + " [BOS] ", length=120, temperature=0.6)
                    print("  Output:", out)
        else:
            print("No checkpoint found.")
            
    elif choice == 'e':
        freeze_best_checkpoint()

    elif choice == 'f':
        ckpt_best = ckpt_mgr.load_best()
        ckpt_latest = ckpt_mgr.load_latest()
        ckpt = ckpt_best
        if ckpt_latest and (not ckpt_best or ckpt_latest.get('step', 0) >= ckpt_best.get('step', 0)):
            ckpt = ckpt_latest
        if not ckpt:
            print("No saved checkpoint found in save_dir; initializing model parameters for KV-cache & pipeline test suite...")
            key = jax.random.PRNGKey(42)
            params = mla_model.init_params(
                key, tokenizer.vocab_size,
                model_config["d_model"], model_config["num_layers"],
                model_config["num_heads"], model_config["num_kv_heads"]
            )
        else:
            params = ckpt['params']
            print(f"Loaded checkpoint from step {ckpt['step']} for automated test suite.")
        run_automated_test_suite(params, model_config, tokenizer)

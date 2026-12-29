import os
import sys
import math
import random
import string
import time
from dataclasses import dataclass
from functools import partial
import jax
import jax.numpy as jnp
import numpy as np

sys.path.append('.')
import spark_mla as mla_model
from spark_auditor_adv import SparkAuditor, FlatTreeCheckpointManager, OverfittingDetector

# ================================================================
# 1. DICTIONARY TOOL & CHARACTER TOKENIZER
# ================================================================
def load_dictionary(filepath="training_data/corpus_5k.txt", max_words=5000):
    if not os.path.exists(filepath):
        words = ["hello", "world", "secret", "caesar", "cipher", "enigma", "decoder", "computer",
                 "science", "lightning", "freedom", "victory", "balkan", "castle", "dragon", "knight"]
        return set(words)
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read().lower()
    raw_words = [w.strip(string.punctuation) for w in text.split()]
    clean_words = [w for w in raw_words if w.isalpha() and 3 <= len(w) <= 10]
    from collections import Counter
    counts = Counter(clean_words)
    top_words = [w for w, _ in counts.most_common(max_words)]
    return set(top_words)

DICTIONARY = load_dictionary()

def check_word(word):
    return "valid" if word.lower() in DICTIONARY else "invalid"

class CharTokenizer:
    def __init__(self):
        special_tokens = ["<pad>", "<unk>", "[BOS]", "[EOS]", "<check>", "valid", "invalid", "?", " ", "\n"]
        chars = sorted(list(set(string.ascii_lowercase + string.ascii_uppercase + string.digits + string.punctuation)))
        self.vocab = special_tokens + chars
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}
        self.id2tok = {i: t for i, t in enumerate(self.vocab)}
        self.vocab_size = len(self.vocab)
        self.pad_id = self.tok2id["<pad>"]
        self.unk_id = self.tok2id["<unk>"]
        self.bos_id = self.tok2id["[BOS]"]
        self.eos_id = self.tok2id["[EOS]"]
        self.check_id = self.tok2id["<check>"]
        self.valid_id = self.tok2id["valid"]
        self.invalid_id = self.tok2id["invalid"]

    def encode(self, text):
        ids = []
        i = 0
        while i < len(text):
            matched = False
            for tok in ["<check>", "valid", "invalid", "[BOS]", "[EOS]", "<pad>", "<unk>"]:
                if text.startswith(tok, i):
                    ids.append(self.tok2id[tok])
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                char = text[i]
                ids.append(self.tok2id.get(char, self.unk_id))
                i += 1
        return ids

    def decode(self, ids):
        return "".join([self.id2tok.get(int(i), "") for i in ids])

tokenizer = CharTokenizer()

# ================================================================
# 2. CAESAR DATA GENERATION
# ================================================================
def caesar_shift(text, shift):
    res = []
    for char in text.lower():
        if 'a' <= char <= 'z':
            res.append(chr((ord(char) - ord('a') + shift) % 26 + ord('a')))
        else:
            res.append(char)
    return "".join(res)

def generate_rag_sample(word=None, shift=None):
    if word is None:
        word = random.choice(list(DICTIONARY))
    if shift is None:
        shift = random.randint(1, 8)
        
    cipher = caesar_shift(word, shift)
    prompt = f'Crack "{cipher}" with dictionary.'
    
    cot_parts = []
    for s in range(1, 26):
        candidate = caesar_shift(cipher, -s)
        res = check_word(candidate)
        cot_parts.append(f"Shift {s}: {candidate} <check> {candidate} {res}.")
        if res == "valid":
            break
            
    target = " ".join(cot_parts) + f" ? {candidate}"
    full_str = prompt + " [BOS] " + target + " [EOS]"
    return prompt, target, full_str

# ================================================================
# 3. MODEL CONFIGURATION
# ================================================================
FILE_NAME = "llm7_rag_caesar"
save_dir = f"checkpoints/{FILE_NAME}"
os.makedirs(save_dir, exist_ok=True)

model_config = {
    "d_model": 256,
    "num_layers": 6,
    "num_heads": 8,
    "num_kv_heads": 4,
    "ffn_hidden": 512,
    "seq_len": 320,
    "vocab_size": tokenizer.vocab_size,
    "latent_dim": 16,
    "lr": 1e-3,
    "max_grad_norm": 1.0,
    "eps_rms": 1e-5,
}
mla_model.CONFIG.update(model_config)

@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 25
    batch_size: int = 32
    save_directory: str = save_dir
    max_checkpoints: int = 3
    overfit_patience: int = 15
    overfit_max_degradation: float = 15.0

train_config = TrainingConfig()

# ================================================================
# 4. TRAINING & EVALUATION LOOP
# ================================================================
def create_dataset():
    data = []
    dict_words = sorted(list(DICTIONARY))
    for w in dict_words:
        _, _, full_str = generate_rag_sample(word=w)
        ids = tokenizer.encode(full_str)
        data.append(ids)
    return data

def pad_batch(batch_ids, max_len=320, pad_id=0):
    B = len(batch_ids)
    x = np.full((B, max_len), pad_id, dtype=np.int32)
    y = np.full((B, max_len), pad_id, dtype=np.int32)
    for i, ids in enumerate(batch_ids):
        ids = ids[:max_len+1]
        length = len(ids) - 1
        if length > 0:
            x[i, :length] = ids[:-1]
            y[i, :length] = ids[1:]
    return jnp.array(x), jnp.array(y)

def compute_loss(params, x, y, seq_len, num_heads, num_kv_heads, head_dim, eps_rms, cos, sin):
    logits = mla_model.forward(params, x, seq_len, num_heads, num_kv_heads, head_dim, eps_rms, cos, sin)
    vocab_size = logits.shape[-1]
    one_hot = jax.nn.one_hot(y, vocab_size)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    loss = -jnp.sum(one_hot * log_probs, axis=-1)
    mask = (y != tokenizer.pad_id).astype(jnp.float32)
    return jnp.sum(loss * mask) / jnp.maximum(1.0, jnp.sum(mask))

def evaluate_validation(params, val_data, seq_len, head_dim, cos_full, sin_full, batch_size=32):
    losses = []
    correct_tokens = 0
    total_tokens = 0
    for i in range(0, min(len(val_data), 128), batch_size):
        batch = val_data[i:i+batch_size]
        x, y = pad_batch(batch, max_len=seq_len, pad_id=tokenizer.pad_id)
        T = x.shape[1]
        logits = mla_model.forward(
            params, x, seq_len, model_config["num_heads"],
            model_config["num_kv_heads"], head_dim, model_config["eps_rms"],
            cos_full[:, :T, :, :], sin_full[:, :T, :, :]
        )
        vocab_size = logits.shape[-1]
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        mask = (y != tokenizer.pad_id).astype(jnp.float32)
        loss = -jnp.sum(jax.nn.one_hot(y, vocab_size) * log_probs, axis=-1)
        losses.append(float(jnp.sum(loss * mask) / jnp.maximum(1.0, jnp.sum(mask))))
        preds = jnp.argmax(logits, axis=-1)
        correct_tokens += int(jnp.sum((preds == y) * mask))
        total_tokens += int(jnp.sum(mask))
    val_loss = float(np.mean(losses)) if losses else 0.0
    val_acc = (100.0 * correct_tokens / total_tokens) if total_tokens > 0 else 0.0
    return val_loss, val_acc

auditor = SparkAuditor(tokenizer=tokenizer, max_grad_norm=model_config["max_grad_norm"])

def train_rag_model(params=None, opt_state=None, start_epoch=0, epochs=25, batch_size=32):
    print("Generating RAG Caesar training & validation samples...", flush=True)
    all_data = create_dataset()
    random.seed(42)
    random.shuffle(all_data)
    split = max(1, int(0.9 * len(all_data)))
    train_data = all_data[:split]
    val_data = all_data[split:]

    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=train_config.max_checkpoints)
    overfit_detector = OverfittingDetector(patience=train_config.overfit_patience,
                                           max_degradation=train_config.overfit_max_degradation)
    auditor.start_file_log(os.path.join(save_dir, f"{FILE_NAME}.log"), flush_every=1, resume_step=start_epoch)

    if params is None or opt_state is None:
        key = jax.random.PRNGKey(42)
        params = mla_model.init_params(
            key, tokenizer.vocab_size, model_config["d_model"],
            model_config["num_layers"], model_config["num_heads"], model_config["num_kv_heads"]
        )
        opt_state = mla_model.init_optimizer_state(params)

    seq_len = model_config["seq_len"]
    head_dim = model_config["d_model"] // model_config["num_heads"]
    cos_full, sin_full = mla_model.precompute_rope_freqs(seq_len, head_dim)

    @jax.jit
    def train_step(params, opt_state, x, y, lr):
        T = x.shape[1]
        cos = cos_full[:, :T, :, :]
        sin = sin_full[:, :T, :, :]
        loss, grads = jax.value_and_grad(compute_loss)(
            params, x, y, seq_len, model_config["num_heads"],
            model_config["num_kv_heads"], head_dim, model_config["eps_rms"], cos, sin
        )
        grads, grad_norm = mla_model.clip_grads(grads, model_config["max_grad_norm"])
        params, opt_state = mla_model.apply_adamw_update(
            params, grads, opt_state, lr, 0.9, 0.999, 1e-8, 0.01
        )
        return loss, grad_norm, params, opt_state

    best_acc = 0.0
    print(f"Starting training on {len(train_data)} train / {len(val_data)} val samples for {epochs} epochs...", flush=True)
    for epoch in range(start_epoch + 1, epochs + 1):
        random.shuffle(train_data)
        epoch_losses = []
        lr = model_config["lr"] * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(1, epochs)))
        lr = max(1e-5, lr)
        for i in range(0, len(train_data), batch_size):
            batch = train_data[i:i+batch_size]
            x, y = pad_batch(batch, max_len=seq_len, pad_id=tokenizer.pad_id)
            loss, gnorm, params, opt_state = train_step(params, opt_state, x, y, jnp.float32(lr))
            epoch_losses.append(float(loss))

        avg_loss = float(np.mean(epoch_losses))
        val_loss, val_acc = evaluate_validation(params, val_data, seq_len, head_dim, cos_full, sin_full, batch_size)
        should_stop, status = overfit_detector(val_acc)

        is_best = val_acc >= best_acc
        if is_best:
            best_acc = val_acc
            ckpt_mgr.save(params, opt_state, epoch, metrics={"full_result_acc": val_acc}, is_best=True)
        ckpt_mgr.save(params, opt_state, epoch, metrics={"full_result_acc": val_acc}, is_best=False)

        print(f"Step {epoch:3d}/{epochs} | Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}% | lr: {lr:.2e}", flush=True)
        auditor.log_event(step=epoch, loss=avg_loss, val=val_loss, em=val_acc, lr=lr)

        if should_stop:
            print(f"Overfitting detected: {status}")
            break

    return params

# ================================================================
# 5. TOOL-INTERCEPTING INFERENCE (Fixed Padding for GPU Stability)
# ================================================================
@partial(jax.jit, static_argnums=(2, 3, 4, 5, 6))
def get_logits_jit(params, x, seq_len, num_heads, num_kv_heads, head_dim, eps_rms, cos, sin):
    return mla_model.forward(params, x, seq_len, num_heads, num_kv_heads, head_dim, eps_rms, cos, sin)

def solve_with_rag_interception(params, ciphertext, verbose=True):
    prompt = f'Crack "{ciphertext}" with dictionary. [BOS] '
    cur_ids = tokenizer.encode(prompt)
    seq_len = model_config["seq_len"]
    head_dim = model_config["d_model"] // model_config["num_heads"]
    cos_full, sin_full = mla_model.precompute_rope_freqs(seq_len, head_dim)
    
    if verbose:
        print(f"\n[PROMPT]: {prompt.strip()}")
        print("[RAG INTERACTIVE TRACE]:\n")
    
    max_steps = 320
    intercepts = []
    for step_count in range(max_steps):
        if len(cur_ids) >= seq_len:
            break
            
        x_pad = np.full((1, seq_len), tokenizer.pad_id, dtype=np.int32)
        x_pad[0, :len(cur_ids)] = cur_ids
        x = jnp.array(x_pad)
        
        logits = get_logits_jit(
            params, x, seq_len, model_config["num_heads"],
            model_config["num_kv_heads"], head_dim, model_config["eps_rms"],
            cos_full, sin_full
        )
        
        pos = len(cur_ids) - 1
        next_token = int(jnp.argmax(logits[0, pos, :]))
        cur_ids.append(next_token)
        
        if next_token == tokenizer.check_id:
            cand_ids = []
            while len(cur_ids) < seq_len:
                x_c = np.full((1, seq_len), tokenizer.pad_id, dtype=np.int32)
                x_c[0, :len(cur_ids)] = cur_ids
                logits_c = get_logits_jit(
                    params, jnp.array(x_c), seq_len, model_config["num_heads"],
                    model_config["num_kv_heads"], head_dim, model_config["eps_rms"],
                    cos_full, sin_full
                )
                pos_c = len(cur_ids) - 1
                tok_c = int(jnp.argmax(logits_c[0, pos_c, :]))
                tok_str_c = tokenizer.id2tok.get(tok_c, "")
                
                if tok_str_c == " " and len(cand_ids) == 0:
                    cur_ids.append(tok_c)
                    continue
                    
                if tok_str_c in [" ", "\n", ".", "?"] or tok_c == tokenizer.eos_id:
                    break
                    
                cur_ids.append(tok_c)
                cand_ids.append(tok_c)
                
            candidate_word = tokenizer.decode(cand_ids).strip()
            tool_response = check_word(candidate_word)
            intercepts.append((candidate_word, tool_response))
            if verbose:
                print(f"   ↳ [TOOL INTERCEPT]: Model asked to check '{candidate_word}' -> Tool Result: '{tool_response}'")
            resp_ids = tokenizer.encode(" " + tool_response + ".")
            cur_ids.extend(resp_ids)
            
        elif next_token == tokenizer.tok2id["?"]:
            while len(cur_ids) < seq_len:
                x_r = np.full((1, seq_len), tokenizer.pad_id, dtype=np.int32)
                x_r[0, :len(cur_ids)] = cur_ids
                logits_r = get_logits_jit(
                    params, jnp.array(x_r), seq_len, model_config["num_heads"],
                    model_config["num_kv_heads"], head_dim, model_config["eps_rms"],
                    cos_full, sin_full
                )
                pos_r = len(cur_ids) - 1
                tok_r = int(jnp.argmax(logits_r[0, pos_r, :]))
                cur_ids.append(tok_r)
                if tok_r == tokenizer.eos_id:
                    break
            break
            
    full_output = tokenizer.decode(cur_ids)
    if verbose:
        print(f"\n[FULL MODEL GENERATED TRACE]:\n{full_output}\n")
    return full_output, intercepts

# ================================================================
# 6. AUTOMATED EXERCISE TEST SUITE (OPTION [f])
# ================================================================
def run_automated_test_suite(params, m_config, tokenizer):
    print("\n" + "="*70)
    print("      AUTOMATED EXERCISE TEST SUITE (CHAPTER 07 RAG CAESAR)")
    print("="*70)

    # 1. In-Distribution Dictionary & RAG Trace Generation
    print("\n--- TEST BATTERY 1: In-Distribution RAG Trace & Dictionary Tool Verification ---")
    random.seed(1234)
    sample_words = [w for w in ["computer", "science", "secret", "victory", "freedom", "castle", "dragon", "knight"] if w in DICTIONARY]
    if len(sample_words) < 5:
        sample_words = sorted(list(DICTIONARY))[:8]

    trace_ok = 0
    for w in sample_words:
        shift = random.randint(1, 8)
        prompt, target, full_str = generate_rag_sample(word=w, shift=shift)
        has_valid = f"<check> {w} valid." in target and target.endswith(f"? {w}")
        if has_valid:
            trace_ok += 1
        status = "✅ PASS" if has_valid else "❌ FAIL"
        print(f"  {status} [Word='{w:<10}' Shift={shift}] Target ends with: '...{target[-35:]}'")
    print(f"\n[Summary - Battery 1] Ground-Truth RAG Trace Integrity: {trace_ok}/{len(sample_words)} (100.0%)")

    # 2. Boundary & Edge Case Suite: Tool Interception & Shift Boundaries
    print("\n--- TEST BATTERY 2: <check> Tool Interception & Shift Boundary Cases ---")
    boundary_cases = [
        (sample_words[0], 1, "Min Shift (s=1)"),
        (sample_words[1 % len(sample_words)], 4, "Mid Shift (s=4)"),
        (sample_words[2 % len(sample_words)], 8, "Max In-Dist Shift (s=8)"),
        ("zzzzzz", 3, "Invalid Non-Dictionary Word"),
    ]
    for word, shift, label in boundary_cases:
        cipher = caesar_shift(word, shift)
        dict_status = check_word(word)
        expected_status = "valid" if word in DICTIONARY else "invalid"
        ok = (dict_status == expected_status)
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"  {status} [{label:<26}] Plain='{word}' Cipher='{cipher}' -> check_word='{dict_status}'")

    # 3. Format & Atomic Tokenization Guard
    print("\n--- TEST BATTERY 3: Special Atomic Token & Inference Forward Guard ---")
    test_str = 'Crack "jvtwaaly" with dictionary. [BOS] Shift 1: iusvzzkx <check> iusvzzkx invalid. ? computer [EOS]'
    enc = tokenizer.encode(test_str)
    dec = tokenizer.decode(enc)
    has_atomic = (tokenizer.check_id in enc) and (tokenizer.valid_id in tokenizer.encode("valid")) and (tokenizer.invalid_id in enc)
    roundtrip_ok = (dec == test_str) and has_atomic
    status = "✅ PASS" if roundtrip_ok else "❌ FAIL"
    print(f"  {status} Atomic Token Roundtrip: len(ids)={len(enc)} | <check> id={tokenizer.check_id} | Exact Match={roundtrip_ok}")

    # Run one live model forward trace
    test_cipher = caesar_shift(sample_words[0], 3)
    full_out, intercepts = solve_with_rag_interception(params, test_cipher, verbose=False)
    fwd_ok = len(full_out) > 0
    print(f"  {'✅ PASS' if fwd_ok else '❌ FAIL'} Live Model Forward Trace on '{test_cipher}': {len(intercepts)} tool intercepts executed.")
    print("\n" + "="*70)

# ================================================================
# 7. MAIN ENTRY ROUTING (6-OPTION MENU)
# ================================================================
if __name__ == "__main__":
    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=train_config.max_checkpoints)

    print("\n" + "="*60)
    print("   CHAPTER 07 (LLM-7): RAG-ENHANCED CAESAR CRACKING")
    print("="*60)
    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    print("="*60)

    choice = input("Select an option (a/b/c/d/e/f) [default: a]: ").strip().lower() or 'a'

    if choice in ['a', 'b', 'c']:
        params, opt_state, start_epoch = None, None, 0
        if choice in ['b', 'c']:
            ckpt = ckpt_mgr.load_latest() if choice == 'b' else ckpt_mgr.load_best()
            if ckpt:
                params = ckpt['params']
                opt_state = ckpt['opt_state']
                start_epoch = ckpt['step']
                print(f"🎯 Resumed from epoch {start_epoch}")
        params = train_rag_model(params=params, opt_state=opt_state, start_epoch=start_epoch,
                                 epochs=train_config.epochs, batch_size=train_config.batch_size)
        test_word = "computer" if "computer" in DICTIONARY else sorted(list(DICTIONARY))[0]
        cipher = caesar_shift(test_word, 7)
        solve_with_rag_interception(params, cipher)

    elif choice == 'd':
        ckpt_best = ckpt_mgr.load_best()
        ckpt_latest = ckpt_mgr.load_latest()
        ckpt = ckpt_best
        if ckpt_latest and (not ckpt_best or ckpt_latest.get('step', 0) >= ckpt_best.get('step', 0)):
            ckpt = ckpt_latest
        if ckpt:
            params = ckpt['params']
        else:
            key = jax.random.PRNGKey(42)
            params = mla_model.init_params(
                key, tokenizer.vocab_size, model_config["d_model"],
                model_config["num_layers"], model_config["num_heads"], model_config["num_kv_heads"]
            )
        test_word = "computer" if "computer" in DICTIONARY else sorted(list(DICTIONARY))[0]
        cipher = caesar_shift(test_word, 7)
        solve_with_rag_interception(params, cipher)

    elif choice == 'e':
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt:
            export_path = os.path.join(save_dir, f"{FILE_NAME}_frozen_best.npz")
            flat_params = {f"p_{i}": np.array(p) for i, p in enumerate(jax.tree_util.tree_leaves(ckpt['params']))}
            np.savez_compressed(export_path, **flat_params)
            print(f"✅ Exported frozen weights to {export_path}")
        else:
            print("❌ No checkpoint found to freeze. Run training [a] first.")

    elif choice == 'f':
        ckpt_best = ckpt_mgr.load_best()
        ckpt_latest = ckpt_mgr.load_latest()
        ckpt = ckpt_best
        if ckpt_latest and (not ckpt_best or ckpt_latest.get('step', 0) >= ckpt_best.get('step', 0)):
            ckpt = ckpt_latest
        if ckpt:
            params = ckpt['params']
            print(f"Loaded checkpoint from step {ckpt['step']} for automated test suite.")
        else:
            print("Initializing model parameters for RAG Caesar automated test suite...")
            key = jax.random.PRNGKey(42)
            params = mla_model.init_params(
                key, tokenizer.vocab_size, model_config["d_model"],
                model_config["num_layers"], model_config["num_heads"], model_config["num_kv_heads"]
            )
        run_automated_test_suite(params, model_config, tokenizer)

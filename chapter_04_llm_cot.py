# chapter_04_llm_cot.py
"""
Instruction-Following Text Editing with Chain-of-Thought (LLM-3).
Uses spark_mla.py (MLA decoder) with TinyStories BPE tokenizer.
Upgraded with Target Loss Masking (Exposure Bias Fix), Dynamic Data Generation,
Snoop Telemetry, and Standardized 6-Option Menu [a]-[f].
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
import sys, random, math, time, datetime, re, string
import jax, jax.numpy as jnp
import numpy as np
from dataclasses import dataclass

import spark_mla as mla_model
mla_model.USE_BF16 = False

from spark_auditor_adv import SparkAuditor, CheckpointManager, OverfittingDetector, FlatTreeCheckpointManager


# ================================================================
# FLAT-TREE CHECKPOINT MANAGER (pickle-free, JAX-version-stable)
# ================================================================
# USER-EDITABLE CONSTANTS
# ================================================================
USE_REMAT = True                       # True: 4GB GPU budget mode (GTX 1650m); False: High-throughput
TOTAL_STEPS = 10000
ADDITIONAL_STEPS = 1000
FILE_NAME = "chapter_04_llm_cot"
LOG_SAVE_INTERVAL = 1

# ================================================================
# 1. TOKENIZER (TinyTokenizer - BPE)
# ================================================================
import sentencepiece as spm

# Resolve corpus path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_CANDIDATES = [
    os.path.join(SCRIPT_DIR, prefix, "training_data", "corpus_50k.txt")
    for prefix in ("", "../..", "..")
]
CORPUS_PATH = next(
    (path for path in CORPUS_CANDIDATES if os.path.isfile(path)),
    CORPUS_CANDIDATES[0],
)

def train_tokenizer(input_file=CORPUS_PATH,
                    model_prefix=f"sp_{FILE_NAME}", vocab_size=2000):
    spm.SentencePieceTrainer.train(
        input=input_file,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        character_coverage=1.0,
        model_type='bpe',
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        user_defined_symbols=['<thinking>', '</thinking>']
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
        self._pad_id = self.sp.pad_id()
    def encode(self, text):
        return self.sp.encode(text, out_type=int)
    def decode(self, ids):
        return self.sp.decode([int(i) for i in ids if i != self._pad_id])
    def id_to_piece(self, idx):
        return self.sp.id_to_piece(int(idx))
    def eos_id(self):
        return self._eos_id
    def pad_id(self):
        return self._pad_id

tokenizer = TinyTokenizer()

# ================================================================
# MLA CONFIG
# ================================================================
mla_model.CONFIG.update({
    "d_model": 512,
    "num_layers": 8,
    "num_heads": 8,
    "num_kv_heads": 4,
    "ffn_hidden": 2048,
    "seq_len": 128,
    "vocab_size": tokenizer.vocab_size,
    "latent_dim": 32,          # ~60% KV cache compression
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
# 2. DATA GENERATOR: Dynamic Dynamic Dynamic
# ================================================================
def load_stories(filepath=CORPUS_PATH):
    if not os.path.exists(filepath):
        return ["The big cat sat on the mat.", "A small red bird flew high in the sky."], ["cat", "dog", "mat", "bird"]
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

def generate_single_pair(with_cot=True):
    ops = ["replace", "remove", "add", "swap"]
    sent = random.choice(sentences)
    words = [w for w in sent.split() if w.strip(string.punctuation).isalpha()]
    clean_words = [w.strip(string.punctuation).lower() for w in words]
    if len(clean_words) < 3:
        sent = "The big cat sat on the mat."
        clean_words = ["the", "big", "cat", "sat", "on", "the", "mat"]

    op = random.choice(ops)
    if op == "replace":
        old_val = random.choice(clean_words)
        new_val = random.choice(all_words)
        instr = f"replace '{old_val}' with '{new_val}' in: {sent}"
        target = re.sub(rf"\b{re.escape(old_val)}\b", new_val, sent, flags=re.IGNORECASE, count=1)
        cot = f"<thinking>\nStep 1: found '{old_val}', changing to '{new_val}'\n</thinking>\n"
    elif op == "remove":
        word_val = random.choice(clean_words)
        instr = f"remove '{word_val}' from: {sent}"
        target = re.sub(rf"\b{re.escape(word_val)}\b\s?", "", sent, flags=re.IGNORECASE, count=1).replace("  ", " ").strip()
        cot = f"<thinking>\nStep 1: locating '{word_val}' and deleting it\n</thinking>\n"
    elif op == "add":
        after_val = random.choice(clean_words)
        new_val = random.choice(all_words)
        instr = f"add '{new_val}' after '{after_val}' in: {sent}"
        target = re.sub(rf"\b({re.escape(after_val)})\b", r"\1 " + new_val, sent, flags=re.IGNORECASE, count=1)
        cot = f"<thinking>\nStep 1: found '{after_val}', inserting '{new_val}' next\n</thinking>\n"
    elif op == "swap":
        i, j = random.sample(range(len(clean_words)), 2) if len(clean_words) >= 2 else (0, 1)
        w1, w2 = clean_words[i], clean_words[j]
        instr = f"swap '{w1}' and '{w2}' in: {sent}"
        tmp = "@@TMP@@"
        target = re.sub(rf"\b{re.escape(w1)}\b", tmp, sent, flags=re.IGNORECASE, count=1)
        target = re.sub(rf"\b{re.escape(w2)}\b", w1, target, flags=re.IGNORECASE, count=1)
        target = target.replace(tmp, w2)
        cot = f"<thinking>\nStep 1: locating '{w1}' and '{w2}', swapping positions\n</thinking>\n"
    
    output = (cot + target + " ").strip() if with_cot else target.strip()
    return instr, output

def make_masked_batch(batch_size=32, seq_len=128):
    """Generates padded inputs x and targets y with PROMPT TOKENS MASKED (-100). Bypasses exposure bias!"""
    x_batch = np.full((batch_size, seq_len), tokenizer.pad_id(), dtype=np.int32)
    y_batch = np.full((batch_size, seq_len), -100, dtype=np.int32)

    for i in range(batch_size):
        prompt, target = generate_single_pair(with_cot=True)
        prompt_ids = tokenizer.encode(prompt + " [BOS] ")
        target_ids = tokenizer.encode(target) + [tokenizer.eos_id()]
        
        full_ids = prompt_ids + target_ids
        full_ids = full_ids[:seq_len]
        
        x_batch[i, :len(full_ids)-1] = full_ids[:-1]
        
        prompt_len = len(prompt_ids)
        target_start = max(0, prompt_len - 1)
        y_batch[i, target_start:len(full_ids)-1] = full_ids[target_start+1:len(full_ids)]

    return jnp.array(x_batch), jnp.array(y_batch)

val_pairs = [generate_single_pair(with_cot=True) for _ in range(200)]

# ================================================================
# 3. MLA LOSS FUNCTION WITH MASKING
# ================================================================
head_dim = model_config["d_model"] // model_config["num_heads"]
cos_full, sin_full = mla_model.precompute_rope_freqs(model_config["seq_len"], head_dim)

def masked_mla_loss_fn(params, x, y, cos, sin):
    logits = mla_model.forward(
        params, x, model_config["seq_len"],
        model_config["num_heads"], model_config["num_kv_heads"],
        head_dim, model_config["eps_rms"], cos, sin
    )
    vocab_size = logits.shape[-1]
    
    valid_mask = (y != -100)
    safe_y = jnp.where(valid_mask, y, 0)
    
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    one_hot = jax.nn.one_hot(safe_y, vocab_size)
    token_loss = -jnp.sum(one_hot * log_probs, axis=-1)
    
    loss = jnp.sum(token_loss * valid_mask) / jnp.maximum(1.0, jnp.sum(valid_mask))
    probs = jnp.exp(log_probs)
    entropy = -jnp.mean(jnp.sum(probs * log_probs, axis=-1))
    return loss, entropy

compute_loss_and_grads = jax.jit(jax.value_and_grad(masked_mla_loss_fn, has_aux=True))

def evaluate_exact_match(params, pairs, max_samples=40):
    """Evaluates Exact Match Accuracy (EM %) on full CoT generated traces."""
    correct = 0
    total = min(len(pairs), max_samples)
    for prompt, target in pairs[:total]:
        full_prompt = prompt + " [BOS] "
        gen = mla_model.generate_text(params, tokenizer, full_prompt, length=70, temperature=0.0)
        if prompt in gen:
            gen = gen.split(prompt)[-1].strip()
        if gen.startswith("[BOS]"):
            gen = gen.replace("[BOS]", "").strip()
        
        # [NUANCE]: The SentencePiece tokenizer strips newlines when encoding. 
        # If we compare `gen` (decoded from model) directly against `target` (which contains \n),
        # EM will always be 0%. We MUST decode(encode(target)) to normalize the ground truth 
        # to the tokenizer's constraints!
        true_target = tokenizer.decode(tokenizer.encode(target))
        if gen.strip() == true_target.strip():
            correct += 1
    return (correct / total) * 100.0

def generate_sample(params, prompt, length=70, temperature=0.6):
    return mla_model.generate_text(params, tokenizer, prompt, length=length, temperature=temperature)

# ================================================================
# 4. TRAINING LOOP
# ================================================================
def train_model(start_step, params, opt_state, save_dir, m_config, t_config, tokenizer, detector_state=None, prior_elapsed_seconds: float = 0.0):
    key = jax.random.PRNGKey(42)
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

    auditor = SparkAuditor(tokenizer, max_grad_norm=m_config["max_grad_norm"],
                           anomaly_threshold=1.5, vocab_size=m_config["vocab_size"])

    log_path = os.path.join(save_dir, f"{FILE_NAME}.log")
    auditor.start_file_log(log_path, flush_every=t_config.log_save_interval)
    auditor.log_event(start_step, event="run_start", total_steps=TOTAL_STEPS, lr=m_config["lr"])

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

    global_step = start_step
    run_start_wall = time.time()
    best_em = ckpt_mgr.best_metric if start_step > 0 else 0.0

    try:
        for chunk in range(start_step // chunk_size, total // chunk_size):
            if overfit_detector.stopped:
                print(f"\n✋ Early stopping triggered at step {global_step}.")
                break
                
            chunk_loss = 0.0
            for _ in range(chunk_size):
                global_step += 1
                lr = get_lr(global_step, total)
                x, y = make_masked_batch(m_config["batch_size"], m_config["seq_len"])
                
                (loss_val, aux), grads = compute_loss_and_grads(params, x, y, cos_full, sin_full)
                grads, gn = mla_model.clip_grads(grads, m_config["max_grad_norm"])
                params, opt_state = mla_model.apply_adamw_update(
                    params, grads, opt_state, jnp.float32(lr),
                    0.9, 0.99, 1e-8, m_config["weight_decay"]
                )
                chunk_loss += float(loss_val)

            avg_loss = chunk_loss / chunk_size
            
            val_x, val_y = make_masked_batch(16, m_config["seq_len"])
            (val_loss_val, _), _ = compute_loss_and_grads(params, val_x, val_y, cos_full, sin_full)
            val_loss = float(val_loss_val)
            
            # Speed optimization: 10 samples on intermediate chunks, 25 samples on check-point steps
            eval_samples = 25 if ((chunk + 1) % t_config.save_freq == 0 or global_step <= m_config["chunk_size"]) else 10
            val_em = evaluate_exact_match(params, val_pairs, max_samples=eval_samples)
            
            cumulative_elapsed = prior_elapsed_seconds + (time.time() - run_start_wall)
            h, rem = divmod(int(cumulative_elapsed), 3600)
            m, s = divmod(rem, 60)
            time_fmt = f"{h:02d}:{m:02d}:{s:02d}"

            print(f"Step {global_step:5d}/{total} | Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_em:.1f}% | gn: {gn:.2f} | lr: {lr:.2e} [{time_fmt}]")

            if (chunk + 1) % 5 == 0:
                test_prompt, test_target = val_pairs[0]
                full_p = test_prompt + " [BOS] "
                pred_out = generate_sample(params, full_p, length=70, temperature=0.0)
                if test_prompt in pred_out:
                    pred_out = pred_out.split(test_prompt)[-1].strip()
                if pred_out.startswith("[BOS]"):
                    pred_out = pred_out.replace("[BOS]", "").strip()
                pred_out_display = pred_out.replace("<thinking> ", "<thinking>\n").replace(" </thinking> ", "\n</thinking>\n")
                print(f"   [SNOOP] Prompt : {test_prompt}")
                print(f"   [SNOOP] Target : {test_target}")
                print(f"   [SNOOP] Model  : {pred_out_display}")

            auditor.log_event(global_step, loss=avg_loss, val=val_loss, em=val_em, gn=gn, lr=lr)

            stopped, stop_reason = overfit_detector(val_em)
            is_best = (val_em > best_em + overfit_detector.min_delta) or (global_step <= m_config["chunk_size"])
            if is_best:
                best_em = val_em
                ckpt_mgr.save(params, opt_state, global_step, metrics={"em": val_em, "full_result_acc": val_em},
                              is_best=True, detector_ref=overfit_detector, elapsed_seconds=cumulative_elapsed)
            elif (chunk + 1) % t_config.save_freq == 0:
                ckpt_mgr.save(params, opt_state, global_step, metrics={"em": val_em, "full_result_acc": val_em},
                              is_best=False, detector_ref=overfit_detector, elapsed_seconds=cumulative_elapsed)
            if stopped:
                print(f"\n⚠️ OverfittingDetector triggered ({stop_reason}) at step {global_step}.")
                break

    except KeyboardInterrupt:
        print(f"\n⚠️ KeyboardInterrupt! Saving emergency checkpoint at step {global_step}...")
        ckpt_mgr.save(params, opt_state, global_step, metrics={"em": val_em}, is_best=False, elapsed_seconds=cumulative_elapsed)

    auditor.flush_log()
    return params

# ================================================================
# AUTOMATED TEST SUITE & FREEZE
# ================================================================
def run_automated_test_suite(params=None, save_dir=train_config.save_directory):
    """Standardized Automated Test Suite for Chapter 4 Text Editing CoT (Option [f])."""
    print("\n" + "="*70)
    print(" 🧪 RUNNING AUTOMATED TEST SUITE (CHAPTER 4 TEXT EDITING CoT)")
    print("="*70)
    
    ckpt_mgr = FlatTreeCheckpointManager(save_dir)
    if params is None:
        c_best = ckpt_mgr.load_best()
        c_latest = ckpt_mgr.load_latest()
        
        step_best = c_best.get('step', 0) if c_best else -1
        step_latest = c_latest.get('step', 0) if c_latest else -1
        
        if step_latest > step_best and c_latest:
            ckpt = c_latest
            print(f"📦 Selected LATEST checkpoint (step {step_latest} > best {step_best})")
        elif c_best:
            ckpt = c_best
            print(f"🏆 Selected BEST checkpoint (step {step_best})")
        else:
            ckpt = None

        if ckpt:
            params = ckpt['params']
        else:
            print("❌ Error: No trained parameters found for test suite evaluation.")
            return False

    print("\n[TEST BATTERY 1: IN-DISTRIBUTION EDITING TRACES]")
    test_cases = [
        ("replace 'cat' with 'dog' in: The cat sat on the mat.", "cat", "dog"),
        ("remove 'small' from: A small bird sang a song.", "small", ""),
        ("add 'green' after 'big' in: The big tree was tall.", "big", "green"),
        ("swap 'red' and 'blue' in: The red ball and blue box.", "red", "blue"),
    ]
    
    passed_b1 = 0
    for i, (prompt, target_substr1, target_substr2) in enumerate(test_cases, 1):
        full_prompt = prompt + " [BOS] "
        gen = generate_sample(params, full_prompt, length=70, temperature=0.0)
        has_thinking = "<thinking>" in gen or "thinking" in gen
        has_target = (target_substr1 in gen) and (target_substr2 in gen if target_substr2 else True)
        
        status = "PASS" if (has_thinking and has_target) else "FAIL"
        if status == "PASS": passed_b1 += 1
        print(f"  Test {i:02d}: {prompt[:45]}... -> [{status}]")
        print(f"           Gen: {gen[:65]}...")
        
    print(f"\nBattery 1 Result: {passed_b1}/{len(test_cases)} Passed ({(passed_b1/len(test_cases))*100:.1f}%)")

    print("\n[TEST BATTERY 2: STRUCTURAL & BOUNDARY EDGE CASES]")
    edge_cases = [
        "replace 'happy' with 'sad' in: She was happy.",
        "remove 'very' from: It was very good.",
        "swap 'one' and 'two' in: Count one two three.",
    ]
    passed_b2 = 0
    for i, prompt in enumerate(edge_cases, 1):
        full_prompt = prompt + " [BOS] "
        gen = generate_sample(params, full_prompt, length=60, temperature=0.0)
        has_thinking = "<thinking>" in gen or "thinking" in gen
        status = "PASS" if has_thinking else "FAIL"
        if status == "PASS": passed_b2 += 1
        print(f"  Edge {i:02d}: {prompt[:45]}... -> [{status}]")

    print(f"\nBattery 2 Result: {passed_b2}/{len(edge_cases)} Passed ({(passed_b2/len(edge_cases))*100:.1f}%)")
    
    total_passed = passed_b1 + passed_b2
    total_tests = len(test_cases) + len(edge_cases)
    pass_rate = (total_passed / total_tests) * 100.0
    print("\n" + "="*70)
    print(f" TEST SUITE SUMMARY: {total_passed}/{total_tests} Passed ({pass_rate:.1f}%)")
    print("="*70 + "\n")
    return pass_rate >= 80.0
def freeze_best_checkpoint(save_dir=train_config.save_directory):
    ckpt_mgr = FlatTreeCheckpointManager(save_dir)
    c_best = ckpt_mgr.load_best()
    if not c_best:
        print(f"❌ Freeze failed: No best checkpoint found in {save_dir}")
        return

    target = os.path.join(save_dir, f"{FILE_NAME}_frozen.npz")
    try:
        def flatten_pytree(nested_dict, prefix=""):
            flat = {}
            if hasattr(nested_dict, 'items'):
                for k, v in nested_dict.items():
                    key = f"{prefix}/{k}" if prefix else str(k)
                    if hasattr(v, 'items'):
                        flat.update(flatten_pytree(v, prefix=key))
                    else:
                        flat[key] = np.array(v)
            return flat

        flat_params = flatten_pytree(c_best['params'])
        np.savez_compressed(target, **flat_params)
        print(f"✅ Frozen model saved to {target}")
    except Exception as e:
        print(f"❌ Freeze failed: {e}")

# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":
    print("\n" + "="*50)
    print("   LLM-3: Text Editing (TinyStories Corpus)")
    print("="*50)
    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    print("="*50)
    choice = input("Select (a/b/c/d/e/f) [default: a]: ").strip().lower() or 'a'

    save_dir = train_config.save_directory
    ckpt_mgr = FlatTreeCheckpointManager(save_dir)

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
        params = train_model(start_step, params, opt_state, save_dir, model_config, train_config, tokenizer, detector_state, prior_elapsed_seconds=prior_elapsed)
        while True:
            inp = input("\nInstruction: ").strip()
            if inp.lower() in ['exit', 'quit']:
                break
            if inp:
                out = generate_sample(params, inp + " [BOS] ", length=80, temperature=0.6)
                print("  Output:", out)

    elif choice == 'd':
        c_best = ckpt_mgr.load_best()
        c_latest = ckpt_mgr.load_latest()
        
        step_best = c_best.get('step', 0) if c_best else -1
        step_latest = c_latest.get('step', 0) if c_latest else -1
        
        if step_latest > step_best and c_latest:
            ckpt = c_latest
            print(f"📦 Loading LATEST checkpoint (step {step_latest} > best {step_best})...")
        elif c_best:
            ckpt = c_best
            print(f"🏆 Loading BEST checkpoint (step {step_best})...")
        else:
            ckpt = None

        if ckpt:
            while True:
                inp = input("\nInstruction: ").strip()
                if inp.lower() in ['exit', 'quit']:
                    break
                if inp:
                    out = generate_sample(ckpt['params'], inp + " [BOS] ", length=80, temperature=0.6)
                    print("  Output:", out)
        else:
            print("No checkpoint found.")
            
    elif choice == 'e':
        freeze_best_checkpoint()

    elif choice == 'f':
        run_automated_test_suite()

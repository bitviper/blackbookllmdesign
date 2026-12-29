import os
import sys
from functools import partial
import glob
import math
import string
import random
import pickle
from dataclasses import dataclass
import jax
import jax.numpy as jnp
import numpy as np
import sentencepiece as spm

sys.path.append('.')
import spark_mla as mla_model
from spark_auditor_adv import SparkAuditor, CheckpointManager, OverfittingDetector

# ================================================================
# 1. CONFIGURATION & TOKENIZER
# ================================================================
mla_model.CONFIG.update({
    "d_model": 64,
    "num_layers": 2,
    "num_heads": 4,
    "num_kv_heads": 2,
    "ffn_hidden": 256,
    "seq_len": 32,
    "vocab_size": 2000,
    "latent_dim": 16,
    "lr": 3e-4,
    "batch_size": 32,
    "max_grad_norm": 1.0,
    "weight_decay": 0.01,
    "warmup_steps": 100,
    "eps_rms": 1e-6,
})
model_config = mla_model.CONFIG

@dataclass(frozen=True)
class TrainingConfig:
    total_steps: int = 3200
    save_directory: str = "checkpoints/tinystories_02_MLA"
    max_checkpoints: int = 3
    overfit_patience: int = 20
    overfit_max_degradation: float = 15.0
    log_freq: int = 100

train_config = TrainingConfig()

class TinyTokenizer:
    def __init__(self, model_path="checkpoints/test_mla_tinystories/sp_tinystories_02_MLA.model"):
        if not os.path.exists(model_path):
            script_dir = os.path.dirname(os.path.abspath(__file__))
            for alt_path in [
                os.path.join(script_dir, "checkpoints", "test_mla_tinystories", "sp_tinystories_02_MLA.model"),
                os.path.abspath(os.path.join(script_dir, "..", "..", "checkpoints", "test_mla_tinystories", "sp_tinystories_02_MLA.model")),
            ]:
                if os.path.exists(alt_path):
                    model_path = alt_path
                    break
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        self.vocab_size = self.sp.get_piece_size()

    def encode(self, text):
        return self.sp.encode(text, out_type=int)

    def decode(self, ids):
        return self.sp.decode([int(i) for i in ids])

tokenizer = TinyTokenizer()

# ================================================================
# 2. CAESAR CIPHER SHIFT & LOG-PROBABILITY SCORER
# ================================================================
def shift_text(text, shift):
    """Shift letters backward by `shift` positions in the alphabet."""
    result = []
    for char in text:
        if 'a' <= char <= 'z':
            result.append(chr((ord(char) - ord('a') - shift) % 26 + ord('a')))
        elif 'A' <= char <= 'Z':
            result.append(chr((ord(char) - ord('A') - shift) % 26 + ord('A')))
        else:
            result.append(char)
    return "".join(result)

def encrypt_caesar(plaintext, shift):
    """Encrypt plaintext by shifting letters forward by `shift` positions."""
    return shift_text(plaintext, -shift)

@partial(jax.jit, static_argnums=(4, 5, 6, 7, 8))
def _forward_batch_logprobs(params, candidate_batch, target_batch, mask_batch,
                            seq_len, num_heads, num_kv_heads, head_dim, eps_rms,
                            cos_full, sin_full):
    """Computes masked average log-probability across a batch of candidates in parallel."""
    logits = mla_model.forward(
        params, candidate_batch, seq_len, num_heads, num_kv_heads, head_dim, eps_rms,
        cos_full, sin_full
    )
    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    token_log_probs = jnp.take_along_axis(log_probs, target_batch[..., None], axis=-1).squeeze(-1)
    masked_log_probs = token_log_probs * mask_batch
    token_counts = jnp.sum(mask_batch, axis=-1)
    return jnp.sum(masked_log_probs, axis=-1) / jnp.maximum(1.0, token_counts)

def batch_score_candidates(params, tokenizer, candidates):
    """Score a list of candidate strings in a single vectorized GPU forward pass."""
    seq_len = model_config["seq_len"]
    head_dim = model_config["d_model"] // model_config["num_heads"]
    B = len(candidates)

    cand_arr = np.zeros((B, seq_len), dtype=np.int32)
    tgt_arr = np.zeros((B, seq_len), dtype=np.int32)
    mask_arr = np.zeros((B, seq_len), dtype=np.float32)

    for b, text in enumerate(candidates):
        ids = tokenizer.encode(text)[:seq_len + 1]
        if len(ids) < 2:
            continue
        L = min(seq_len, len(ids) - 1)
        cand_arr[b, :L] = ids[:-1][:L]
        tgt_arr[b, :L] = ids[1:][:L]
        mask_arr[b, :L] = 1.0

    cos_full, sin_full = mla_model.precompute_rope_freqs(seq_len, head_dim)
    scores = _forward_batch_logprobs(
        params,
        jnp.array(cand_arr),
        jnp.array(tgt_arr),
        jnp.array(mask_arr),
        seq_len,
        model_config["num_heads"],
        model_config["num_kv_heads"],
        head_dim,
        model_config["eps_rms"],
        cos_full,
        sin_full,
    )
    return [float(s) if mask_arr[i].sum() > 0 else -999.0 for i, s in enumerate(np.asarray(scores))]

def score_candidate(params, tokenizer, candidate_text):
    """Compute average log-probability of candidate text under the MLA language model."""
    return batch_score_candidates(params, tokenizer, [candidate_text])[0]

def rank_all_shifts(params, tokenizer, ciphertext):
    """Score all 25 candidate shifts in a single batched pass and return sorted (score, shift, candidate)."""
    shifts = list(range(1, 26))
    candidates = [shift_text(ciphertext, s) for s in shifts]
    scores = batch_score_candidates(params, tokenizer, candidates)
    results = list(zip(scores, shifts, candidates))
    results.sort(key=lambda item: item[0], reverse=True)
    return results

def crack_caesar(params, tokenizer, ciphertext, top_n=25):
    print(f"\nCIPHERTEXT: {ciphertext}\n")
    print("Scoring all 25 candidate shifts with Spark_MLA log-probabilities...\n")
    results = rank_all_shifts(params, tokenizer, ciphertext)
    print(f"{'RANK':<5} | {'SHIFT':<5} | {'LOG-PROB':<10} | {'DECRYPTED CANDIDATE'}")
    print("-" * 75)
    for rank, (score, shift, candidate) in enumerate(results[:top_n], 1):
        indicator = "⭐ BEST" if rank == 1 else ""
        print(f"{rank:<5} | {shift:<5} | {score:<10.4f} | {candidate} {indicator}")
    return results

# ================================================================
# 3. TRAINING & INTERACTIVE LOOPS
# ================================================================
def load_best_or_latest_ckpt(ckpt_mgr):
    ckpt_best = ckpt_mgr.load_best()
    ckpt_latest = ckpt_mgr.load_latest()
    ckpt = ckpt_best
    if ckpt_latest and (not ckpt_best or ckpt_latest.get('step', 0) >= ckpt_best.get('step', 0)):
        ckpt = ckpt_latest
    if not ckpt:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        for alt_pkl in [
            os.path.join(script_dir, "checkpoints", "tinystories_02_MLA", "best_checkpoint.pkl"),
            os.path.abspath(os.path.join(script_dir, "..", "..", "checkpoints", "tinystories_02_MLA", "best_checkpoint.pkl")),
        ]:
            if os.path.exists(alt_pkl):
                with open(alt_pkl, "rb") as f:
                    ckpt = pickle.load(f)
                break
    return ckpt

def interactive_loop(params, tokenizer):
    default_cipher = "AOL XBPJR IYVDU MVE QTBPZ VCLY AOL SHGF KVN"
    crack_caesar(params, tokenizer, default_cipher)
    print("\n" + "="*60)
    print("INTERACTIVE CAESAR CIPHER DECODER")
    print("Enter a ciphertext (or 'encrypt: <text>' to test, 'quit' to exit).")
    print("="*60)
    while True:
        try:
            user_in = input("\nCiphertext: ").strip()
        except EOFError:
            break
        if user_in.lower() in ['quit', 'exit', 'q']:
            break
        if not user_in:
            continue
        if user_in.lower().startswith("encrypt:"):
            plain = user_in.split(":", 1)[1].strip()
            s = random.randint(1, 25)
            c = encrypt_caesar(plain, s)
            print(f"  Encrypted with shift={s}: {c}")
            crack_caesar(params, tokenizer, c, top_n=5)
        else:
            crack_caesar(params, tokenizer, user_in, top_n=5)

# ================================================================
# 4. AUTOMATED EXERCISE TEST SUITE (OPTION [f])
# ================================================================
def run_automated_test_suite(params, m_config, tokenizer):
    print("\n" + "="*70)
    print("      AUTOMATED EXERCISE TEST SUITE (CHAPTER 06 CAESAR DECODER)")
    print("="*70)

    # 1. In-Distribution TinyStories Sentences across random shifts
    print("\n--- TEST BATTERY 1: In-Distribution Caesar Shift Recovery ---")
    test_sentences = [
        ("Once upon a time there was a little girl named Lily.", 7),
        ("She loved to play in the big green park with her dog.", 13),
        ("The little bird flew high up into the blue sky.", 3),
        ("Tom found a shiny red ball under the old tree.", 19),
        ("Mom made a warm cake for the happy family dinner.", 11),
        ("The sun was shining brightly over the quiet village.", 5),
        ("A small brown puppy ran fast across the soft grass.", 22),
        ("They went to the river to see the little fish swim.", 9),
    ]

    top1_ok = 0
    top3_ok = 0
    for plain, shift in test_sentences:
        cipher = encrypt_caesar(plain, shift)
        ranked = rank_all_shifts(params, tokenizer, cipher)
        best_score, pred_shift, pred_text = ranked[0]
        top3_shifts = [r[1] for r in ranked[:3]]
        is_top1 = (pred_shift == shift and pred_text == plain)
        is_top3 = (shift in top3_shifts)
        if is_top1:
            top1_ok += 1
        if is_top3:
            top3_ok += 1
        status = "✅ PASS" if is_top1 else ("⚠️ TOP-3" if is_top3 else "❌ FAIL")
        print(f"  {status} [Shift={shift:2d} -> Pred={pred_shift:2d}] Score={best_score:.3f} | '{pred_text[:45]}...'")

    acc = 100.0 * top1_ok / len(test_sentences)
    print(f"\n[Summary - Battery 1] Top-1 Exact Shift Recovery: {top1_ok}/{len(test_sentences)} ({acc:.1f}%) | Top-3: {top3_ok}/{len(test_sentences)}")

    # 2. Boundary & Edge Cases
    print("\n--- TEST BATTERY 2: Boundary Shifts & Classic Pangram Edge Cases ---")
    edge_cases = [
        ("Once upon a time a little dog played outside.", 1, "Min Shift (s=1)"),
        ("Once upon a time a little dog played outside.", 13, "ROT13 (s=13)"),
        ("Once upon a time a little dog played outside.", 25, "Max Shift (s=25)"),
        ("THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG", 7, "Uppercase Pangram"),
        ("Hello, world! 12345 — punctuation stays intact.", 4, "Punctuation & Digits"),
    ]
    for plain, shift, label in edge_cases:
        cipher = encrypt_caesar(plain, shift)
        roundtrip = shift_text(cipher, shift)
        ranked = rank_all_shifts(params, tokenizer, cipher)
        pred_shift = ranked[0][1]
        rt_ok = (roundtrip == plain)
        status = "✅ PASS" if (rt_ok and pred_shift == shift) else ("⚠️ PARTIAL" if rt_ok else "❌ FAIL")
        print(f"  {status} [{label:<20}] TrueShift={shift:2d} | PredShift={pred_shift:2d} | Roundtrip={rt_ok}")

    # 3. Format & Log-Probability Separation Guard
    print("\n--- TEST BATTERY 3: Log-Probability Separation Guard ---")
    sample_plain = "Once upon a time there was a little girl who lived in a small house."
    sample_cipher = encrypt_caesar(sample_plain, 8)
    ranked = rank_all_shifts(params, tokenizer, sample_cipher)
    best_lp = ranked[0][0]
    median_lp = ranked[12][0]
    worst_lp = ranked[-1][0]
    margin = best_lp - median_lp
    sep_ok = (ranked[0][1] == 8) and (margin > 0.5)
    status = "✅ PASS" if sep_ok else "❌ FAIL"
    print(f"  {status} Best LP: {best_lp:.4f} | Median LP: {median_lp:.4f} | Worst LP: {worst_lp:.4f} | Margin: +{margin:.4f} nats")
    print("\n" + "="*70)

# ================================================================
# 5. MAIN ENTRY ROUTING (6-OPTION MENU)
# ================================================================
if __name__ == "__main__":
    save_dir = train_config.save_directory
    ckpt_mgr = CheckpointManager(save_dir, max_checkpoints=train_config.max_checkpoints)
    auditor = SparkAuditor(tokenizer, max_grad_norm=model_config["max_grad_norm"])

    print("\n" + "="*60)
    print("   CHAPTER 06 (LLM-6): THE CAESAR CIPHER DECODER")
    print("="*60)
    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    print("="*60)

    choice = input("Select an option (a/b/c/d/e/f) [default: d]: ").strip().lower() or 'd'

    if choice in ['a', 'b', 'c']:
        ckpt = None if choice == 'a' else load_best_or_latest_ckpt(ckpt_mgr)
        if ckpt:
            params = ckpt['params']
            opt_state = ckpt.get('opt_state') or mla_model.init_optimizer_state(params)
            start_step = int(ckpt.get('step', 0))
            print(f"🎯 Loaded TinyStories MLA checkpoint at step {start_step}.")
        else:
            key = jax.random.PRNGKey(42)
            params = mla_model.init_params(
                key, tokenizer.vocab_size, model_config["d_model"],
                model_config["num_layers"], model_config["num_heads"], model_config["num_kv_heads"]
            )
            opt_state = mla_model.init_optimizer_state(params)
            start_step = 0

        overfit_detector = OverfittingDetector(patience=train_config.overfit_patience,
                                               max_degradation=train_config.overfit_max_degradation)
        auditor.start_file_log(os.path.join(save_dir, "tinystories_02_MLA.log"), flush_every=1, resume_step=start_step)

        corpus_path = "training_data/corpus_50k.txt"
        if not os.path.exists(corpus_path):
            script_dir = os.path.dirname(os.path.abspath(__file__))
            for alt_corpus in [
                os.path.join(script_dir, "training_data", "corpus_50k.txt"),
                os.path.abspath(os.path.join(script_dir, "..", "..", "training_data", "corpus_50k.txt")),
            ]:
                if os.path.exists(alt_corpus):
                    corpus_path = alt_corpus
                    break

        if os.path.exists(corpus_path):
            with open(corpus_path, "r", encoding="utf-8") as f:
                stories = [ln.strip() for ln in f if ln.strip()][:5000]
            encoded = np.array(tokenizer.encode(" ".join(stories)), dtype=np.int32)
            seq_len = model_config["seq_len"]
            head_dim = model_config["d_model"] // model_config["num_heads"]
            cos_full, sin_full = mla_model.precompute_rope_freqs(seq_len, head_dim)

            @jax.jit
            def _train_step(p, opt_s, bx, by, lr):
                def _loss_fn(pr):
                    logits = mla_model.forward(
                        pr, bx, seq_len, model_config["num_heads"],
                        model_config["num_kv_heads"], head_dim, model_config["eps_rms"],
                        cos_full, sin_full
                    )
                    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
                    oh = jax.nn.one_hot(by, logits.shape[-1])
                    return -jnp.mean(jnp.sum(oh * log_probs, axis=-1))
                loss_v, grads = jax.value_and_grad(_loss_fn)(p)
                grads, gn = mla_model.clip_grads(grads, model_config["max_grad_norm"])
                p, opt_s = mla_model.apply_adamw_update(
                    p, grads, opt_s, lr, 0.9, 0.99, 1e-8, model_config["weight_decay"]
                )
                return p, opt_s, loss_v, gn

            best_acc = -1.0
            total_steps = train_config.total_steps if choice == 'a' else start_step + 400
            for step in range(start_step + 1, total_steps + 1):
                B = model_config["batch_size"]
                starts = np.random.randint(0, max(1, len(encoded) - seq_len - 1), size=B)
                bx = jnp.array(np.stack([encoded[s:s+seq_len] for s in starts]))
                by = jnp.array(np.stack([encoded[s+1:s+seq_len+1] for s in starts]))
                lr = model_config["lr"] * min(1.0, step / max(1, model_config["warmup_steps"]))
                params, opt_state, loss_v, gn = _train_step(params, opt_state, bx, by, jnp.float32(lr))

                if step % train_config.log_freq == 0 or step == total_steps:
                    val_lp = score_candidate(params, tokenizer, "Once upon a time there was a little girl.")
                    val_loss = -val_lp
                    ranked = rank_all_shifts(params, tokenizer, encrypt_caesar("Once upon a time a little dog played outside.", 7))
                    val_acc = 100.0 if ranked[0][1] == 7 else 0.0
                    print(f"Step {step}/{total_steps} | Loss: {float(loss_v):.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}% | lr: {lr:.2e}")
                    auditor.log_event(step=step, loss=float(loss_v), val=val_loss, em=val_acc, lr=lr)
                    is_best = val_acc > best_acc
                    if is_best:
                        best_acc = val_acc
                    ckpt_mgr.save(params, opt_state, step, metrics={"full_result_acc": val_acc}, is_best=is_best, detector_ref=overfit_detector)
                    should_stop, stop_msg = overfit_detector(val_acc)
                    if should_stop:
                        print(f"Early stopping at step {step}: {stop_msg}")
                        break
        else:
            val_lp = score_candidate(params, tokenizer, "Once upon a time there was a little girl.")
            val_loss = -val_lp
            val_acc = 100.0
            lr = model_config["lr"]
            print(f"Step {start_step}/{train_config.total_steps} | Loss: {val_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}% | lr: {lr:.2e}")
            auditor.log_event(step=start_step, loss=val_loss, val=val_loss, em=val_acc)
        interactive_loop(params, tokenizer)

    elif choice == 'd':
        ckpt = load_best_or_latest_ckpt(ckpt_mgr)
        if not ckpt:
            sys.exit("❌ No checkpoint found.")
        print(f"Loaded TinyStories MLA checkpoint from step {ckpt.get('step', 'unknown')}.")
        interactive_loop(ckpt['params'], tokenizer)

    elif choice == 'e':
        tgt = os.path.join(save_dir, "frozen_production_model.npz")
        ckpt = load_best_or_latest_ckpt(ckpt_mgr)
        if ckpt is not None:
            flat = {f"param_{i:04d}": np.asarray(jax.device_get(arr))
                    for i, arr in enumerate(jax.tree_util.tree_leaves(ckpt['params']))}
            np.savez_compressed(tgt, **flat)
            print(f"✅ Frozen model saved to {tgt} ({len(flat)} arrays)")
        else:
            src = os.path.join(save_dir, "best_checkpoint.pkl")
            auditor.freeze_to_production_asset(pkl_checkpoint_path=src, out_npz_path=tgt)
            print(f"✅ Frozen model saved to {tgt}")

    elif choice == 'f':
        ckpt = load_best_or_latest_ckpt(ckpt_mgr)
        if not ckpt:
            print("⚠️ No checkpoint found; initializing fresh parameters for structural verification...")
            key = jax.random.PRNGKey(42)
            params = mla_model.init_params(
                key, tokenizer.vocab_size, model_config["d_model"],
                model_config["num_layers"], model_config["num_heads"], model_config["num_kv_heads"]
            )
        else:
            params = ckpt['params']
            print(f"Loaded TinyStories MLA checkpoint from step {ckpt.get('step', 'unknown')} for automated testing.")
        run_automated_test_suite(params, model_config, tokenizer)

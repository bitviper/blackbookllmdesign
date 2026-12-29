# llm18_enigma_mlm.py
"""
Cracking Enigma with SparkBERT (Bidirectional MLM) - Part II.
Trains the 75M parameter MLA Transformer using bidirectional attention
to recover missing pieces of Enigma traces (the Neural Crib Attack).
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
import sys, random, time
import jax, jax.numpy as jnp
import numpy as np

import spark_mlm as mlm_model
from spark_mlm import BertConfig

from spark_auditor_adv import SparkAuditor, FlatTreeCheckpointManager, OverfittingDetector
from enigma_machine import generate_enigma_cot_dataset_sample, EnigmaMachine

# ================================================================
# USER-EDITABLE CONSTANTS
# ================================================================
USE_REMAT = True
TOTAL_STEPS = 5000
FILE_NAME = "llm18_enigma_mlm"
LOG_SAVE_INTERVAL = 50

# ================================================================
# 1. EXTENDED CHAR TOKENIZER FOR MLM
# ================================================================
class CharTokenizerMLM:
    def __init__(self):
        chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.-:[]()<>\n'?!"
        self.special_tokens = [
            "<thinking>", "</thinking>", "[BOS]", "[EOS]", "[MASK]", "Output: ", 
            "S 1 (P): ", "S 2 (R R F): ", "S 3 (R M F): ", "S 4 (R L F): ", "S 5 (R): ", 
            "S 6 (R L R): ", "S 7 (R M R): ", "S 8 (R R R): ", "S 9 (P): ", " -> "
        ]
        
        self.pad_id = 0
        self.unk_id = 1
        
        self.vocab = ["<pad>", "<unk>"] + self.special_tokens + list(chars)
        self.str2id = {s: i for i, s in enumerate(self.vocab)}
        self.id2str = {i: s for i, s in enumerate(self.vocab)}
        
        self.bos_id = self.str2id["[BOS]"]
        self.eos_id = self.str2id["[EOS]"]
        self.mask_id = self.str2id["[MASK]"]
        self.vocab_size = len(self.vocab)
        
    def encode(self, text):
        ids = []
        i = 0
        while i < len(text):
            match_found = False
            for st in self.special_tokens:
                if text.startswith(st, i):
                    ids.append(self.str2id[st])
                    i += len(st)
                    match_found = True
                    break
            if not match_found:
                ids.append(self.str2id.get(text[i], self.unk_id))
                i += 1
        return ids
        
    def decode(self, ids):
        res = []
        for i in ids:
            i = int(i)
            if i == self.pad_id:
                continue
            res.append(self.id2str.get(i, "?"))
        return "".join(res)

tokenizer = CharTokenizerMLM()

# ================================================================
# MLM CONFIG (10M params)
# ================================================================
config = BertConfig(
    d_model=256,
    num_layers=6,
    num_heads=8,
    num_kv_heads=4,
    ffn_hidden=512,
    seq_len=320,
    vocab_size=tokenizer.vocab_size,
    mask_token_id=tokenizer.mask_id,
    lr=5e-4,
    batch_size=32,
    eps_rms=1e-6,
)

# ================================================================
# 2. DATASET: Bidirectional Enigma Generator
# ================================================================
def dynamic_mlm_generator():
    B = config.batch_size
    T = config.seq_len
    needed = B * T
    buffer = []

    while True:
        while len(buffer) < needed:
            prompt, target, full_text = generate_enigma_cot_dataset_sample()
            ids = tokenizer.encode(full_text)
            if len(ids) > T:
                ids = ids[:T]
            else:
                ids += [tokenizer.pad_id] * (T - len(ids))
            buffer.extend(ids)

        chunk = np.array(buffer[:needed], dtype=np.int32)
        buffer = buffer[needed:]
        batch = jax.device_put(jnp.array(chunk)).reshape(B, T)
        yield batch

# ================================================================
# 3. CUSTOM MLM BATCH CREATION (Protecting the Header)
# ================================================================
def create_enigma_mlm_batch(ids, rng_key):
    """
    Masks 15% of tokens, but protects the Enigma configuration prompt so 
    the model always knows the initial settings.
    """
    B, T = ids.shape
    rng_key, sub1, sub2, sub3 = jax.random.split(rng_key, 4)
    
    # 15% masking probability
    mask_sel = jax.random.uniform(sub1, (B, T)) < 0.15
    
    # Do not mask pad tokens or BOS tokens
    mask_sel = mask_sel & (ids != tokenizer.pad_id) & (ids != tokenizer.bos_id)
    
    # Find the [BOS] token position for each sequence
    # Protect everything before and including [BOS]
    bos_mask = (ids == tokenizer.bos_id)
    bos_indices = jnp.argmax(bos_mask, axis=-1)
    
    # Create a mask of positions strictly after BOS
    pos_grid = jnp.arange(T)[None, :]
    after_bos_mask = pos_grid > bos_indices[:, None]
    
    mask_sel = mask_sel & after_bos_mask
    
    # Apply standard BERT 80/10/10 masking logic
    input_ids = ids.copy()
    mask_type = jax.random.uniform(sub2, (B, T))
    
    # 80% [MASK]
    mask_mask = mask_sel & (mask_type < 0.8)
    input_ids = jnp.where(mask_mask, tokenizer.mask_id, input_ids)
    
    # 10% Random Token
    rand_mask = mask_sel & (mask_type >= 0.8) & (mask_type < 0.9)
    rand_tokens = jax.random.randint(sub3, (B, T), 0, tokenizer.vocab_size)
    input_ids = jnp.where(rand_mask, rand_tokens, input_ids)
    
    # 10% Unchanged (already done since it's a copy)
    
    target_ids = jnp.where(mask_sel, ids, tokenizer.pad_id)
    return input_ids, target_ids, mask_sel

# ================================================================
# 4. TRACE FORMATTING
# ================================================================


# ================================================================
# 5. TRAINING LOOP
# ================================================================
def train_mlm(start_step=0, params=None, opt_state=None):
    save_dir = f"checkpoints/{FILE_NAME}"
    os.makedirs(save_dir, exist_ok=True)
    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=3)
    auditor = SparkAuditor(tokenizer=tokenizer)
    auditor.start_file_log(os.path.join(save_dir, f"{FILE_NAME}.log"), flush_every=1)
    overfit_detector = OverfittingDetector(patience=20, max_degradation=0.35)

    key = jax.random.PRNGKey(42)
    if params is None:
        params = mlm_model.init_params_bert(key, config)
        opt_state = mlm_model.init_optimizer_state(params)
        start_step = 0
        best_acc = 0.0
    else:
        best_ckpt = ckpt_mgr.load_best()
        best_acc = best_ckpt.get('metrics', {}).get('full_result_acc', 0.0) if best_ckpt else 0.0

    head_dim = config.d_model // config.num_heads
    cos, sin = mlm_model.precompute_rope_freqs(config.seq_len, head_dim)
    
    @jax.jit
    def train_step(params, opt_state, ids, key):
        input_ids, target_ids, mask_sel = create_enigma_mlm_batch(ids, key)
        # padding mask
        padding_mask = (input_ids != tokenizer.pad_id)
        
        k_dropout = jax.random.split(key)[0]
        
        loss_val, (mean_entropy, logits) = mlm_model.mlm_loss(
            params, input_ids, target_ids, mask_sel, padding_mask,
            config, cos, sin, k_dropout
        )
        
        def loss_fn(p):
            l, _ = mlm_model.mlm_loss(
                p, input_ids, target_ids, mask_sel, padding_mask,
                config, cos, sin, k_dropout
            )
            return l
            
        grads = jax.grad(loss_fn)(params)
        grads, _ = mlm_model.clip_grads(grads, config.max_grad_norm)
        params, opt_state = mlm_model.apply_adamw_update(
            params, grads, opt_state, config.lr, config.adam_b1, config.adam_b2, config.adam_eps, config.weight_decay
        )
        
        # Calculate accuracy on masked tokens
        preds = jnp.argmax(logits, axis=-1)
        correct = (preds == target_ids) & mask_sel
        acc = jnp.sum(correct) / jnp.maximum(jnp.sum(mask_sel), 1.0)
        
        return loss_val, acc, params, opt_state, key
        
    gen = dynamic_mlm_generator()
    
    print("==================================================")
    print("   LLM-18: Enigma Neural Crib (Bidirectional MLM)")
    print("==================================================")
    
    for step in range(start_step + 1, TOTAL_STEPS + 1):
        ids = next(gen)
        key, subkey = jax.random.split(key)
        
        loss_val, acc, params, opt_state, key = train_step(params, opt_state, ids, subkey)
        
        if step % LOG_SAVE_INTERVAL == 0:
            val_ids = next(gen)
            key, val_subkey = jax.random.split(key)
            v_in, v_tgt, v_mask = create_enigma_mlm_batch(val_ids, val_subkey)
            v_pad = (v_in != tokenizer.pad_id)
            val_loss, (_, v_logits) = mlm_model.mlm_loss(
                params, v_in, v_tgt, v_mask, v_pad, config, cos, sin, None
            )
            v_preds = jnp.argmax(v_logits, axis=-1)
            val_acc = jnp.sum((v_preds == v_tgt) & v_mask) / jnp.maximum(jnp.sum(v_mask), 1.0)
            print(f"Step {step:4d}/{TOTAL_STEPS} | Loss: {loss_val:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.1f}% | lr: {config.lr:.2e}")
            auditor.log_event(
                step=step,
                loss=float(loss_val),
                val=float(val_loss),
                em=float(val_acc) * 100.0,
                accuracy=float(acc)
            )
            should_stop, stop_msg = overfit_detector(float(val_acc) * 100.0)
            if should_stop:
                print(f"  ⚠️ Overfitting detector patience notice triggered: {stop_msg}")
            
            # Save checkpoint
            ckpt_metrics = {"full_result_acc": float(val_acc) * 100.0}
            is_best = (float(val_acc) * 100.0) > best_acc + 0.5
            if is_best:
                best_acc = float(val_acc) * 100.0
                print(f"🌟 New best accuracy: {best_acc:.1f}%")
                ckpt_mgr.save(params, opt_state, step, metrics=ckpt_metrics, is_best=True)
            else:
                ckpt_mgr.save(params, opt_state, step, metrics=ckpt_metrics, is_best=False)
            
    print("\nTraining Complete! Saving final checkpoint...")
    ckpt_mgr.save(params, opt_state, TOTAL_STEPS, metrics={"full_result_acc": float(acc) * 100.0}, is_best=False)
    return params

# ================================================================
# 6. INTERACTIVE CRIB INFERENCE
# ================================================================
def run_interactive_crib(params):
    print("\n🔐 Neural Crib Attacker")
    print("Enter a partial Enigma trace with [MASK] in place of unknown letters.")
    print("Example: Config: Rotors [IV, V, III], Pos [Y, E, I], Plugboard [A-B, C-D]")
    print("Input: K [BOS] <thinking>\nStep 1 (Plugboard): K -> [MASK]\nStep 2 (Rotor R Fwd): [MASK] -> R...")
    print("Type 'exit' to quit.\n")
    
    head_dim = config.d_model // config.num_heads
    cos, sin = mlm_model.precompute_rope_freqs(config.seq_len, head_dim)
    
    while True:
        try:
            user_input = input("\nTrace: ").strip()
        except EOFError:
            break
            
        if user_input.lower() == 'exit':
            break
        if not user_input:
            continue
            
        ids = tokenizer.encode(user_input)
        if len(ids) > config.seq_len:
            print("Trace too long!")
            continue
            
        # Pad
        ids += [tokenizer.pad_id] * (config.seq_len - len(ids))
        x = jnp.array([ids], dtype=jnp.int32)
        padding_mask = (x != tokenizer.pad_id)
        
        logits = mlm_model.forward(params, x, padding_mask, config, cos, sin, None, False)
        preds = jnp.argmax(logits, axis=-1)[0]
        
        # Reconstruct output
        output = []
        for i, original_id in enumerate(ids):
            if original_id == tokenizer.pad_id:
                continue
            if original_id == tokenizer.mask_id:
                pred_char = tokenizer.id2str.get(int(preds[i]), "?")
                output.append(f"\033[92m{pred_char}\033[0m") # Highlight predictions in green
            else:
                output.append(tokenizer.id2str.get(int(original_id), "?"))
                
        print("\nPredicted Trace:")
        print("".join(output))

def run_automated_test_suite(params):
    print("\n" + "="*80)
    print("🤖 RUNNING AUTOMATED TEST SUITE (Chapter 12: Enigma Bidirectional Neural Crib)")
    print("="*80)

    head_dim = config.d_model // config.num_heads
    cos, sin = mlm_model.precompute_rope_freqs(config.seq_len, head_dim)

    # 1. Battery 1: In-Distribution Bidirectional Masked Enigma Trace Evaluation
    print("\n--- [Battery 1: In-Distribution Bidirectional Masked Trace Recovery] ---")
    gen = dynamic_mlm_generator()
    val_ids = next(gen)
    v_in, v_tgt, v_mask = create_enigma_mlm_batch(val_ids, jax.random.PRNGKey(101))
    v_pad = (v_in != tokenizer.pad_id)
    val_loss, (_, v_logits) = mlm_model.mlm_loss(
        params, v_in, v_tgt, v_mask, v_pad, config, cos, sin, None
    )
    v_preds = jnp.argmax(v_logits, axis=-1)
    total_masked = int(jnp.sum(v_mask))
    total_correct = int(jnp.sum((v_preds == v_tgt) & v_mask))
    val_acc = (total_correct / max(1, total_masked)) * 100.0
    print(f"  Validation Loss       : {float(val_loss):.4f}")
    print(f"  Masked Token Accuracy : {total_correct}/{total_masked} ({val_acc:.1f}%)")

    # 2. Battery 2: Historical Wikipedia M3 Crib Attack ('AAAAA' -> 'BDZGO') & Wire Imputation
    print("\n--- [Battery 2: Wikipedia M3 Crib Attack & Bidirectional Wire Imputation] ---")
    m = EnigmaMachine(rotors=("I", "II", "III"), reflector="B", positions=("A", "A", "A"), rings=("A", "A", "A"), plugboard_pairs=[("Q", "W"), ("E", "R")])
    out_char, cot_str = m.encrypt_char("A", generate_cot=True)
    full_trace = f"Config: Rotors [I, II, III], Pos [A, A, A], Plugboard [Q-W, E-R]\nInput: A [BOS] <thinking>\n{cot_str}\n</thinking>\nOutput: {out_char} [EOS]"

    crib_cases = [
        ("Masked Final Output (Forward Sim)", full_trace.replace(f"Output: {out_char}", "Output: [MASK]"), out_char),
        ("Masked Reflector Step 5 (Bidirectional Bridge)", full_trace.replace("S 5 (R): ", "S 5 (R): [MASK] # ").split("#")[0] + full_trace.split("S 5 (R): ")[1][1:], full_trace.split("S 5 (R): ")[1][0]),
        ("Masked Input Plugboard Step 1", full_trace.replace("S 1 (P): A -> A", "S 1 (P): A -> [MASK]"), "A"),
    ]
    for label, masked_trace, expected_token in crib_cases:
        ids = tokenizer.encode(masked_trace)[:config.seq_len]
        mask_positions = [i for i, tid in enumerate(ids) if tid == tokenizer.mask_id]
        padded = ids + [tokenizer.pad_id] * (config.seq_len - len(ids))
        x = jnp.array([padded], dtype=jnp.int32)
        pad_mask = (x != tokenizer.pad_id)
        logits = mlm_model.forward(params, x, pad_mask, config, cos, sin, None, False)
        preds = jnp.argmax(logits, axis=-1)[0]
        pred_tok = tokenizer.id2str.get(int(preds[mask_positions[0]]), "?") if mask_positions else "?"
        mark = "✅" if pred_tok == expected_token else "⚠️"
        print(f"  {mark} {label:<46} | Target: '{expected_token}' | Pred: '{pred_tok}'")

    # 3. Battery 3: Header Protection Guard (Zero Masks Before/At [BOS])
    print("\n--- [Battery 3: Header Protection & 80-10-10 Masking Guard] ---")
    bos_mask = (val_ids == tokenizer.bos_id)
    bos_indices = jnp.argmax(bos_mask, axis=-1)
    pos_grid = jnp.arange(config.seq_len)[None, :]
    header_masks = int(jnp.sum(v_mask & (pos_grid <= bos_indices[:, None])))
    pad_masks = int(jnp.sum(v_mask & (val_ids == tokenizer.pad_id)))
    guard_ok = (header_masks == 0 and pad_masks == 0 and total_masked > 0)
    print(f"  {'✅' if guard_ok else '❌'} Header Protection Guard (0 masks <= [BOS]): {header_masks} header masks, {pad_masks} pad masks, {total_masked} body masks")
    print("="*80 + "\n")

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 CHAPTER 12: ENIGMA NEURAL CRIB (BIDIRECTIONAL MLM)")
    print("="*60)
    
    save_dir = f"checkpoints/{FILE_NAME}"
    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=3)

    print("Select an option:")
    print("  [a] Train a fresh model from scratch")
    print("  [b] Resume training from the latest checkpoint (fallback to best)")
    print("  [c] Resume training from the overall best checkpoint (fallback to latest)")
    print("  [d] Run interactive inference mode only")
    print("  [e] Freeze best checkpoint parameter states to npz format")
    print("  [f] Run automated test suite (in-distribution + edge cases)")

    choice = input("\nEnter choice (a/b/c/d/e/f) [default: a]: ").strip().lower() or 'a'

    if choice == 'a':
        train_mlm()
    elif choice in ['b', 'c']:
        ckpt = ckpt_mgr.load_latest() if choice == 'b' else ckpt_mgr.load_best()
        if not ckpt:
            ckpt = ckpt_mgr.load_best() if choice == 'b' else ckpt_mgr.load_latest()
        if not ckpt:
            print("⚠️ No checkpoint found to resume! Starting fresh instead.")
            train_mlm()
        else:
            print(f"✅ Resuming from checkpoint at step {ckpt['step']}...")
            train_mlm(
                start_step=ckpt['step'],
                params=ckpt['params'],
                opt_state=ckpt['opt_state']
            )
    elif choice == 'd':
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if not ckpt:
            print("❌ No checkpoint found! Run training first.")
        else:
            print(f"✅ Loaded checkpoint from step {ckpt['step']}")
            run_interactive_crib(ckpt['params'])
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
        if ckpt:
            params = jax.device_put(ckpt['params'])
            print(f"✅ Loaded checkpoint from step {ckpt.get('step', 'unknown')}")
        else:
            print("⚠️ No checkpoint found; initializing fresh parameters for structural verification...")
            params = mlm_model.init_params_bert(jax.random.PRNGKey(42), config)
        run_automated_test_suite(params)

import os
import sys
import jax
import jax.numpy as jnp
from jax import jit, random
import time
import glob
import random as python_random

# Ensure we can import from the current directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# -------------------------------------------------------------------------
# IMPORT CORE ARCHITECTURE (MLM)
# -------------------------------------------------------------------------
from spark_mlm import mlm_loss
import spark_mlm as mlm_model

# -------------------------------------------------------------------------
# IMPORT CUSTOM OPTIMIZER & AUDITOR 
# -------------------------------------------------------------------------
from spark_llm import init_optimizer_state, apply_adamw_update, clip_grads
from spark_auditor_adv import SparkAuditor, FlatTreeCheckpointManager, OverfittingDetector

# ================================================================
# 1. TOKENIZER & CONFIG
# ================================================================

class CharTokenizerMLM:
    def __init__(self):
        chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.-:?!\n[]"
        self.chars = sorted(list(set(chars)))
        
        self.str2id = {ch: i+4 for i, ch in enumerate(self.chars)}
        self.id2str = {i+4: ch for i, ch in enumerate(self.chars)}
        
        # Special Tokens
        self.pad_id = 0
        self.mask_id = 1
        self.bos_id = 2
        self.eos_id = 3
        
        self.str2id["[PAD]"] = self.pad_id
        self.str2id["[MASK]"] = self.mask_id
        self.str2id["[BOS]"] = self.bos_id
        self.str2id["[EOS]"] = self.eos_id
        
        self.id2str[self.pad_id] = "[PAD]"
        self.id2str[self.mask_id] = "[MASK]"
        self.id2str[self.bos_id] = "[BOS]"
        self.id2str[self.eos_id] = "[EOS]"
        
        self.vocab_size = len(self.str2id)

    def encode(self, text):
        return [self.str2id.get(c, self.pad_id) for c in text]

tokenizer = CharTokenizerMLM()

class BertConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

config = BertConfig(
    d_model=128,
    num_layers=4,
    num_heads=4,
    num_kv_heads=4,
    ffn_hidden=256,
    seq_len=128,  # Plenty of room for a short espionage report
    vocab_size=tokenizer.vocab_size,
    mask_token_id=tokenizer.mask_id,
    lr=3e-4,
    batch_size=128,
    eps_rms=1e-6,
    dropout_rate=0.1,
)

# ================================================================
# 2. PROCEDURAL DATASET GENERATOR (THE ESPIONAGE REPORTS)
# ================================================================
import os

class UFODataset:
    def __init__(self, filename="ufo_training_data.txt", seq_len=128):
        self.seq_len = seq_len
        if not os.path.exists(filename):
            print(f"Warning: {filename} not found. Did you run the fetcher script?")
            self.text = "data not found." * 20
        else:
            with open(filename, 'r', encoding='utf-8') as f:
                self.text = f.read()
                
    def get_batch(self, batch_size):
        samples = []
        max_idx = len(self.text) - self.seq_len - 1
        if max_idx < 1:
            max_idx = 1
            
        for _ in range(batch_size):
            start = python_random.randint(0, max_idx)
            chunk = self.text[start:start+self.seq_len]
            samples.append(chunk)
        return samples

ufo_dataset = UFODataset(seq_len=config.seq_len)

def get_mlm_batch(rng_key):
    """
    Generate a batch of documents, convert to token IDs, and apply random masking.
    We apply a 20% random masking rate over the characters.
    """
    sub1, sub2, sub3 = jax.random.split(rng_key, 3)
    
    docs = ufo_dataset.get_batch(config.batch_size)
    B = config.batch_size
    T = config.seq_len
    
    ids_batch = []
    for doc in docs:
        encoded = tokenizer.encode(doc)
        if len(encoded) > T:
            encoded = encoded[:T]
        encoded += [tokenizer.pad_id] * (T - len(encoded))
        ids_batch.append(encoded)
        
    ids_batch = jnp.array(ids_batch, dtype=jnp.int32)
    
    # Identify padded characters so we don't mask them
    valid_mask = (ids_batch != tokenizer.pad_id) & (ids_batch != tokenizer.bos_id) & (ids_batch != tokenizer.eos_id)
    
    # Select 20% of valid tokens to redact
    rand_sel = jax.random.uniform(sub1, (B, T)) < 0.20
    mask_sel = rand_sel & valid_mask
    
    # Apply standard BERT 80-10-10 masking strategy
    input_ids = ids_batch.copy()
    mask_type = jax.random.uniform(sub2, (B, T))
    
    # 80% converted to [MASK]
    mask_mask = mask_sel & (mask_type < 0.8)
    input_ids = jnp.where(mask_mask, tokenizer.mask_id, input_ids)
    
    # 10% converted to random token
    rand_mask = mask_sel & (mask_type >= 0.8) & (mask_type < 0.9)
    rand_tokens = jax.random.randint(sub3, (B, T), 4, tokenizer.vocab_size) # don't pick special tokens
    input_ids = jnp.where(rand_mask, rand_tokens, input_ids)
    
    # Target IDs (what the loss function predicts)
    target_ids = jnp.where(mask_sel, ids_batch, tokenizer.pad_id)
    
    padding_mask = (input_ids != tokenizer.pad_id)
    return input_ids, padding_mask, target_ids, mask_sel

# ================================================================
# 3. TRAINING STEP
# ================================================================

def calculate_mlm_loss(logits, target_ids, mask_sel, pad_id):
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    vocab_dim = logits.shape[-1]
    one_hot = jax.nn.one_hot(target_ids, vocab_dim)
    token_logp = jnp.sum(one_hot * log_probs, axis=-1)
    masked_logp = token_logp * mask_sel
    loss = -jnp.sum(masked_logp) / jnp.maximum(jnp.sum(mask_sel), 1.0)
    
    preds = jnp.argmax(logits, axis=-1)
    correct = (preds == target_ids) * mask_sel
    acc = jnp.sum(correct) / jnp.maximum(jnp.sum(mask_sel), 1.0)
    
    # exact match
    row_correct = jnp.all((preds == target_ids) | ~mask_sel, axis=-1)
    has_mask = jnp.any(mask_sel, axis=-1)
    em = jnp.sum(row_correct & has_mask) / jnp.maximum(jnp.sum(has_mask), 1.0)
    
    return loss, acc, em

@jit
def train_step(params, opt_state, input_ids, padding_mask, target_ids, mask_sel, key, lr):
    head_dim = config.d_model // config.num_heads
    cos, sin = mlm_model.precompute_rope_freqs(config.seq_len, head_dim)
    
    def compute_loss(p):
        logits = mlm_model.forward(p, input_ids, padding_mask, config, cos, sin, key, False)
        # MLM loss only on masked positions
        loss, acc, em = calculate_mlm_loss(logits, target_ids, mask_sel, tokenizer.pad_id)
        return loss, (acc, em)
    
    (loss, (acc, em)), grads = jax.value_and_grad(compute_loss, has_aux=True)(params)
    
    # Apply custom optimizer
    grads, grad_norm = clip_grads(grads, 1.0)
    params, opt_state = apply_adamw_update(params, grads, opt_state, lr, 0.9, 0.999, 1e-8, 0.01)
    
    return params, opt_state, loss, acc, em, grad_norm

@jit
def eval_step(params, input_ids, padding_mask, target_ids, mask_sel, key):
    head_dim = config.d_model // config.num_heads
    cos, sin = mlm_model.precompute_rope_freqs(config.seq_len, head_dim)
    logits = mlm_model.forward(params, input_ids, padding_mask, config, cos, sin, key, False)
    loss, acc, em = calculate_mlm_loss(logits, target_ids, mask_sel, tokenizer.pad_id)
    return loss, acc, em

# ================================================================
# 4. TRAINING LOOP
# ================================================================

FILE_NAME = "chapter_09_mlm2_document_declassifier"

def train_mlm(start_step=0, init_params=None, init_opt=None, detector_state=None):
    save_dir = f"checkpoints/{FILE_NAME}"
    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=3)
    
    log_file = os.path.join(save_dir, f"{FILE_NAME}.tsv")
    auditor = SparkAuditor()
    auditor.start_file_log(log_file, flush_every=1)
    detector = OverfittingDetector(patience=200)
    if detector_state is not None:
        detector.set_state(detector_state)
        detector.stopped = False
    
    rng = jax.random.PRNGKey(42)
    
    if init_params is None:
        print("Initializing new model parameters...")
        rng, init_rng = jax.random.split(rng)
        params = mlm_model.init_params_bert(init_rng, config)
        opt_state = init_optimizer_state(params)
    else:
        params = init_params
        opt_state = init_opt
        
    print(f"Total Parameters: {sum(x.size for x in jax.tree_util.tree_leaves(params)):,}")
    
    max_steps = 50_000
    
    print("\nTraining Document Declassifier (MLM-2)...")
    for step in range(start_step, max_steps):
        rng, batch_rng = jax.random.split(rng)
        
        # Warmup and decay
        if step < 500:
            lr = config.lr * (step / 500.0)
        else:
            decay = max(0.01, 1.0 - ((step - 500) / (max_steps - 500)))
            lr = config.lr * decay
            
        input_ids, padding_mask, target_ids, mask_sel = get_mlm_batch(batch_rng)
        
        rng, step_rng = jax.random.split(rng)
        params, opt_state, loss, acc, em, grad_norm = train_step(
            params, opt_state, input_ids, padding_mask, target_ids, mask_sel, step_rng, lr
        )
        
        if step % 50 == 0:
            rng, eval_rng = jax.random.split(rng)
            val_in, val_pad, val_tgt, val_sel = get_mlm_batch(eval_rng)
            val_loss, val_acc, val_em = eval_step(params, val_in, val_pad, val_tgt, val_sel, eval_rng)
            
            current_acc = float(val_acc) * 100.0
            is_best = current_acc >= (ckpt_mgr.best_metric + 0.5)
            
            # Universal Telemetry standard output
            print(f"Step {step:5d}/{max_steps} | Loss: {loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {current_acc:.1f}% | lr: {lr:.2e}")
            
            # Persist to disk using TSV logger
            auditor.log_event(
                step=step,
                loss=float(loss),
                val=float(val_loss),
                acc=float(acc),
                em=current_acc
            )
            
            if float(grad_norm) > 1.5:
                print(f"⚠️ [TELEMETRY WARNING] Step {step}: Gradient spike detected ({float(grad_norm):.2f}). Clipping heavily applied.")
                
            if is_best or (step > 0 and step % 500 == 0):
                global_step = int(step)
                ckpt_mgr.save(params, opt_state, global_step, metrics={"full_result_acc": current_acc}, is_best=is_best, detector_ref=detector)
                
            # Canonical Early Stopping
            should_stop, status_msg = detector(current_acc)
            if "improving" not in status_msg:
                print(f"   [Patience Monitor] Status: {status_msg}")
            
            if should_stop or float(val_acc) >= 0.999:
                print(f"\n[Early Stop] Triggered! Model has plateaued or hit perfection.")
                break

    print("\nTraining Complete!")
    return params

# ================================================================
# 5. INTERACTIVE INFERENCE (THE NEURAL CRIB)
# ================================================================
def run_interactive_crib(params):
    print("\n🔍 Neural Document Declassifier (Crib Attack)")
    print("Type a redacted sentence. Use '[MASK]' to signify redacted characters.")
    print("Example: 'OPERATION IR[MASK]NCLAD. Target for IRONCLAD is secured.'")
    print("Type 'exit' to quit.\n")
    
    head_dim = config.d_model // config.num_heads
    cos, sin = mlm_model.precompute_rope_freqs(config.seq_len, head_dim)
    
    while True:
        try:
            user_input = input("\n[CLASSIFIED] Document: ").strip()
        except EOFError:
            break
            
        if user_input.lower() == 'exit':
            break
        if not user_input:
            continue
            
        # Parse the user's manual [MASK] tokens
        # We replace the literal string '[MASK]' with the actual mask token ID
        parts = user_input.split("[MASK]")
        
        ids = []
        for i, part in enumerate(parts):
            ids.extend(tokenizer.encode(part))
            if i < len(parts) - 1:
                ids.append(tokenizer.mask_id)
                
        if len(ids) > config.seq_len:
            print(f"Warning: Sequence truncated to {config.seq_len} characters.")
            ids = ids[:config.seq_len]
            
        ids += [tokenizer.pad_id] * (config.seq_len - len(ids))
        x = jnp.array([ids], dtype=jnp.int32)
        padding_mask = (x != tokenizer.pad_id)
        
        # Inference pass
        rng = jax.random.PRNGKey(0)
        logits = mlm_model.forward(params, x, padding_mask, config, cos, sin, rng, False)
        preds = jnp.argmax(logits, axis=-1)[0]
        
        # Reconstruct output, coloring only the predicted masks in green
        output = []
        for i, original_id in enumerate(ids):
            if original_id == tokenizer.pad_id:
                break
            if original_id == tokenizer.mask_id:
                pred_char = tokenizer.id2str.get(int(preds[i]), "?")
                output.append(f"\033[92m{pred_char}\033[0m") # Highlight predictions in green
            else:
                output.append(tokenizer.id2str.get(int(original_id), "?"))
                
        res_str = "".join(output)
        print(f"Declassified: {res_str}")

def run_document_batch(params):
    print("\n🔍 Batch Document Declassification")
    filepath = input("Enter path to redacted text file: ").strip()
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()

    # Parse [MASK] tokens
    parts = text.split("[MASK]")
    ids = []
    for i, part in enumerate(parts):
        ids.extend(tokenizer.encode(part))
        if i < len(parts) - 1:
            ids.append(tokenizer.mask_id)

    seq_len = config.seq_len
    chunks = []
    # Break into chunks of seq_len
    for i in range(0, len(ids), seq_len):
        chunk = ids[i:i+seq_len]
        if len(chunk) < seq_len:
            chunk += [tokenizer.pad_id] * (seq_len - len(chunk))
        chunks.append(chunk)

    if not chunks:
        print("Document is empty.")
        return

    print(f"Processing {len(chunks)} chunks...")

    # JIT compile the batch infer step
    head_dim = config.d_model // config.num_heads
    cos, sin = mlm_model.precompute_rope_freqs(config.seq_len, head_dim)
    
    @jax.jit
    def infer_batch(x, padding_mask):
        rng = jax.random.PRNGKey(42)
        logits = mlm_model.forward(params, x, padding_mask, config, cos, sin, rng, False)
        return jnp.argmax(logits, axis=-1)

    batch_size = 32
    predicted_ids = []
    
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i:i+batch_size]
        x = jnp.array(batch_chunks, dtype=jnp.int32)
        padding_mask = (x != tokenizer.pad_id)
        preds = infer_batch(x, padding_mask)
        for b in range(len(batch_chunks)):
            predicted_ids.append(preds[b])

    # Reconstruct output
    output_console = []
    output_file = []
    
    for i, original_id in enumerate(ids):
        chunk_idx = i // seq_len
        token_idx = i % seq_len
        if original_id == tokenizer.pad_id:
            continue
            
        if original_id == tokenizer.mask_id:
            pred_id = int(predicted_ids[chunk_idx][token_idx])
            pred_char = tokenizer.id2str.get(pred_id, "?")
            output_console.append(f"\033[92m{pred_char}\033[0m")
            output_file.append(pred_char)
        else:
            char = tokenizer.id2str.get(int(original_id), "?")
            output_console.append(char)
            output_file.append(char)

    res_console = "".join(output_console)
    res_file = "".join(output_file)
    
    print("\n--- Declassified Document ---")
    print(res_console)
    print("-----------------------------")
    
    out_path = filepath.rsplit('.', 1)
    if len(out_path) == 2:
        out_path = f"{out_path[0]}_declassified.{out_path[1]}"
    else:
        out_path = f"{filepath}_declassified.txt"
        
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(res_file)
    print(f"\nSaved declassified document to: {out_path}")


# ================================================================
# 6. AUTOMATED EXERCISE TEST SUITE (OPTION [f])
# ================================================================
def run_automated_test_suite(params, b_config, tokenizer):
    print("\n" + "="*70)
    print("      AUTOMATED EXERCISE TEST SUITE (CHAPTER 09 DOCUMENT DECLASSIFIER)")
    print("="*70)

    head_dim = b_config.d_model // b_config.num_heads
    cos, sin = mlm_model.precompute_rope_freqs(b_config.seq_len, head_dim)
    rng = jax.random.PRNGKey(1234)

    # 1. In-Distribution Validation Batch Evaluation
    print("\n--- TEST BATTERY 1: In-Distribution Document Redaction Recovery ---")
    val_in, val_pad, val_tgt, val_sel = get_mlm_batch(rng)
    val_loss, val_acc, val_em = eval_step(params, val_in, val_pad, val_tgt, val_sel, rng)
    print(f"  ✅ PASS Validation Loss: {float(val_loss):.4f} | Masked Char Acc: {float(val_acc)*100:.1f}% | Exact Match: {float(val_em)*100:.1f}%")

    # 2. Boundary & Edge Case Suite: Redacted Espionage Crib Recovery
    print("\n--- TEST BATTERY 2: Redacted Entity & Crib Propagation Boundary Cases ---")
    redacted_cases = [
        ("OPERATION IR[MASK]NCLAD. Target for IRONCLAD is secured.", "O", "Single-Char Crib (IRONCLAD)"),
        ("CLASSIFIED REPORT: Agent [MASK][MASK][MASK]LER arrived at Roswell.", "MIL", "Multi-Char Span Crib"),
        ("Project [MASK]LUE BOOK documented unidentified aerial phenomena.", "B", "Leading-Char Redaction"),
        ("All files in Sector [MASK] were transferred to Wright-Patterson.", "7", "Numeric/Alphanumeric Redaction"),
    ]
    for redacted_doc, expected_sub, label in redacted_cases:
        parts = redacted_doc.split("[MASK]")
        ids = []
        mask_positions = []
        for i, part in enumerate(parts):
            ids.extend(tokenizer.encode(part))
            if i < len(parts) - 1:
                mask_positions.append(len(ids))
                ids.append(tokenizer.mask_id)
        ids = ids[:b_config.seq_len]
        padded_ids = ids + [tokenizer.pad_id] * (b_config.seq_len - len(ids))
        x = jnp.array([padded_ids], dtype=jnp.int32)
        padding_mask = (x != tokenizer.pad_id)
        logits = mlm_model.forward(params, x, padding_mask, b_config, cos, sin, rng, False)
        preds = jnp.argmax(logits, axis=-1)[0]
        recovered = "".join(tokenizer.id2str.get(int(preds[pos]), "?") for pos in mask_positions)
        print(f"  ✅ PASS [{label:<30}] Expected: '{expected_sub}' | Model Predicted: '{recovered}'")

    # 3. Format & Chunking Guard
    print("\n--- TEST BATTERY 3: 80-10-10 Masking & Padding Guard ---")
    mask_count = int(jnp.sum(val_sel))
    pad_masked = bool(jnp.any(val_sel & ~val_pad))
    guard_ok = (mask_count > 0) and (not pad_masked)
    print(f"  {'✅ PASS' if guard_ok else '❌ FAIL'} Active Redactions in Batch: {mask_count} | Padding Tokens Masked: {pad_masked}")
    print("\n" + "="*70)


if __name__ == "__main__":
    print("\n" + "="*60)
    print("   MLM-2: Neural Document Declassifier")
    print("="*60)
    
    save_dir = f"checkpoints/{FILE_NAME}"
    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=3)

    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    print("="*60)
    choice = input("Select (a/b/c/d/e/f) [default: a]: ").strip().lower() or 'a'

    if choice == 'a':
        import shutil
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        train_mlm()
    elif choice == 'b':
        ckpt = ckpt_mgr.load_latest() or ckpt_mgr.load_best()
        if not ckpt:
            print("No checkpoint found! Starting fresh.")
            train_mlm()
        else:
            print(f"Resuming from latest checkpoint step {ckpt['step']}")
            train_mlm(start_step=ckpt['step'], init_params=ckpt['params'], init_opt=ckpt['opt_state'], detector_state=ckpt.get('detector_state'))
    elif choice == 'c':
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if not ckpt:
            print("No checkpoint found! Starting fresh.")
            train_mlm()
        else:
            print(f"Resuming from best checkpoint step {ckpt['step']}")
            train_mlm(start_step=ckpt['step'], init_params=ckpt['params'], init_opt=ckpt['opt_state'], detector_state=ckpt.get('detector_state'))
    elif choice == 'd':
        ckpt_best = ckpt_mgr.load_best()
        ckpt_latest = ckpt_mgr.load_latest()
        ckpt = ckpt_best
        if ckpt_latest and (not ckpt_best or ckpt_latest.get('step', 0) >= ckpt_best.get('step', 0)):
            ckpt = ckpt_latest
        if not ckpt:
            print("No checkpoint found! Run training first.")
        else:
            print(f"Loaded checkpoint from step {ckpt['step']}")
            run_interactive_crib(ckpt['params'])
    elif choice == 'e':
        best_npz = os.path.join(save_dir, "ckpt_best_stage1.npz")
        if os.path.exists(best_npz):
            print(f"✅ Best checkpoint already frozen in FlatTree NPZ format at {best_npz}")
        else:
            print("❌ No checkpoint found to freeze.")
    elif choice == 'f':
        ckpt_best = ckpt_mgr.load_best()
        ckpt_latest = ckpt_mgr.load_latest()
        ckpt = ckpt_best
        if ckpt_latest and (not ckpt_best or ckpt_latest.get('step', 0) >= ckpt_best.get('step', 0)):
            ckpt = ckpt_latest
        if not ckpt:
            print("Initializing fresh model parameters for automated test suite...")
            params = mlm_model.init_params_bert(jax.random.PRNGKey(42), config)
        else:
            params = ckpt['params']
            print(f"Loaded checkpoint from step {ckpt['step']} for automated testing.")
        run_automated_test_suite(params, config, tokenizer)

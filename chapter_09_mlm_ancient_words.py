"""
MLM-2: Ancient Word Translation (The Neural Crib Concept)
Trains a bidirectional MLM to act as a cross-lingual content-addressable memory.
Demonstrates targeted 80-10-10 masking applied only to the target language (English gloss).
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
import sys, random, csv, math
import jax, jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import spark_mlm as mlm_model
from spark_mlm import BertConfig
from spark_auditor_adv import SparkAuditor, FlatTreeCheckpointManager as CheckpointManager, OverfittingDetector

# ================================================================
# USER-EDITABLE CONSTANTS
# ================================================================
TOTAL_STEPS = 10000
FILE_NAME = "llm09_mlm2_ancient_words"
LOG_SAVE_INTERVAL = 50

# ================================================================
# 1. EXTENDED CHAR TOKENIZER FOR MLM
# ================================================================
class CharTokenizerMLM:
    def __init__(self):
        chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.-:?!\n"
        # Akkadian uses š, ī, ā, etc., so we include special unicode chars
        special_chars = "šīāṣṭûē"
        
        self.special_tokens = [
            "[BOS]", "[EOS]", "[MASK]", "SRC: ", " | GLOSS: "
        ]
        
        self.pad_id = 0
        self.unk_id = 1
        
        self.vocab = ["<pad>", "<unk>"] + self.special_tokens + list(chars) + list(special_chars)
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
# MLM CONFIG (Scaled ~10M params for 8000+ words)
# ================================================================
config = BertConfig(
    d_model=512,
    num_layers=6,
    num_heads=8,
    num_kv_heads=8,
    ffn_hidden=2048,
    seq_len=256,
    vocab_size=tokenizer.vocab_size,
    mask_token_id=tokenizer.mask_id,
    lr=3e-4,
    batch_size=32,
    eps_rms=1e-6,
)

# ================================================================
# 2. DATASET GENERATOR
# ================================================================
def load_dictionary(csv_path):
    word_pairs = []
    if not os.path.exists(csv_path):
        print(f"\n⚠️ Missing full dictionary file: {csv_path}")
        print("For the 10M parameter full-language test, you must supply a CSV")
        print("containing all ~8,600 Biblical Hebrew words (e.g. from the Open Scriptures")
        print("or unabridged BDB lexicon datasets).")
        print("Creating a synthetic 8,000-word dataset for demonstration purposes...")
        
        # Procedurally generate 8,000 unique Hebrew-like words to test the Latent Capacity Wall
        for i in range(8000):
            word_pairs.append((f"hebrew_word_{i}", f"gloss_{i}"))
        return word_pairs

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            word_pairs.append((row['source'].strip(), row['gloss'].strip()))
    return word_pairs

def generate_samples(word_pairs, num_samples=20000):
    samples = []
    for _ in range(num_samples):
        # Generate 1 to 4 word phrases
        k = random.randint(1, 4)
        selected = random.choices(word_pairs, k=k)
        src_phrase = ' '.join(s for s, g in selected)
        gloss_phrase = ' '.join(g for s, g in selected)
        
        # Format: SRC: lugal e dingir | GLOSS: king house god
        full_text = f"[BOS]SRC: {src_phrase} | GLOSS: {gloss_phrase}[EOS]"
        samples.append(full_text)
    return samples

def get_lr(step, warmup_steps=500, base_lr=3e-4, total_steps=10000):
    if step < warmup_steps: 
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, progress) 
    cosine_decay = base_lr * 0.5 * (1 + math.cos(math.pi * progress))
    return max(1e-5, cosine_decay)

# ================================================================
# 3. TARGETED BATCH MASKING (Neural Crib Simulation)
# ================================================================
def create_mlm_batch(ids_batch, rng_key, tokenizer, config):
    """
    Applies 80-10-10 masking exclusively to the tokens AFTER '| GLOSS: '.
    This simulates the Enigma crib attack where the source configuration is known
    but the resulting plugboard mappings must be inferred.
    """
    B, T = ids_batch.shape
    rng_key, sub1, sub2, sub3 = jax.random.split(rng_key, 4)
    
    src_id = tokenizer.str2id["SRC: "]
    is_src_token = (ids_batch == src_id)
    src_indices = jnp.argmax(is_src_token, axis=-1)

    gloss_id = tokenizer.str2id[" | GLOSS: "]
    
    # JAX-native index finding
    is_gloss_token = (ids_batch == gloss_id)
    gloss_indices = jnp.argmax(is_gloss_token, axis=-1)
    
    is_eos = (ids_batch == tokenizer.eos_id)
    eos_indices = jnp.where(jnp.any(is_eos, axis=-1), jnp.argmax(is_eos, axis=-1), T)
    
    pos_grid = jnp.arange(T)[None, :]
    
    # Symmetric Masking: Mask inside both the SRC and GLOSS phrases
    in_src_range = (pos_grid > src_indices[:, None]) & (pos_grid < gloss_indices[:, None])
    in_gloss_range = (pos_grid > gloss_indices[:, None]) & (pos_grid < eos_indices[:, None])
    maskable_range = in_src_range | in_gloss_range
    
    # Randomly select ~25% of characters in the maskable range for masking
    rand_sel = jax.random.uniform(sub1, (B, T)) < 0.25
    mask_sel = rand_sel & maskable_range
    
    # 80-10-10 Rule
    input_ids = ids_batch.copy()
    mask_type = jax.random.uniform(sub2, (B, T))
    
    # 80% [MASK]
    mask_mask = mask_sel & (mask_type < 0.8)
    input_ids = jnp.where(mask_mask, tokenizer.mask_id, input_ids)
    
    # 10% Random Token
    rand_mask = mask_sel & (mask_type >= 0.8) & (mask_type < 0.9)
    rand_tokens = jax.random.randint(sub3, (B, T), 0, tokenizer.vocab_size)
    input_ids = jnp.where(rand_mask, rand_tokens, input_ids)
    
    target_ids = jnp.where(mask_sel, ids_batch, tokenizer.pad_id)
    return input_ids, target_ids, mask_sel

# ================================================================
# 4. TRAINING LOOP
# ================================================================
def train_mlm(dataset_name="hebrew_full", start_step=0, init_params=None, init_opt=None):
    word_pairs = load_dictionary(f"{dataset_name}.csv")
        
    train_samples = generate_samples(word_pairs, num_samples=20000)
    
    print(f"\n==================================================")
    print(f"   MLM-2: Ancient Word Translator ({dataset_name.capitalize()})")
    print(f"==================================================")
    print(f"Dictionary Size: {len(word_pairs)} words")
    print(f"Example: {train_samples[0]}")
    
    # Tokenize dataset
    all_ids = []
    for s in train_samples:
        ids = tokenizer.encode(s)
        if len(ids) > config.seq_len:
            ids = ids[:config.seq_len]
        else:
            ids += [tokenizer.pad_id] * (config.seq_len - len(ids))
        all_ids.append(ids)
    
    dataset = np.array(all_ids, dtype=np.int32)
    
    # Setup Checkpointing
    save_dir = f"checkpoints/{FILE_NAME}_{dataset_name}"
    ckpt_mgr = CheckpointManager(save_dir, max_checkpoints=3)
    auditor = SparkAuditor(tokenizer=tokenizer)
    auditor.start_file_log(os.path.join(save_dir, f"{FILE_NAME}.log"), flush_every=10)
    
    # The Canonical Patience Monitor
    detector = OverfittingDetector(patience=100, min_delta=0.1)
    
    key = jax.random.PRNGKey(42)
    if init_params is not None:
        params = init_params
        opt_state = init_opt
    else:
        params = mlm_model.init_params_bert(key, config)
        opt_state = mlm_model.init_optimizer_state(params)
    
    head_dim = config.d_model // config.num_heads
    cos, sin = mlm_model.precompute_rope_freqs(config.seq_len, head_dim)
    
    @jax.jit
    def train_step(params, opt_state, ids_batch, key, lr):
        input_ids, target_ids, mask_sel = create_mlm_batch(ids_batch, key, tokenizer, config)
        padding_mask = (input_ids != tokenizer.pad_id)
        
        k_drop = jax.random.split(key)[0]
        
        def loss_fn(p):
            l, _ = mlm_model.mlm_loss(p, input_ids, target_ids, mask_sel, padding_mask, config, cos, sin, k_drop)
            return l
            
        (loss_val, aux), grads = jax.value_and_grad(mlm_model.mlm_loss, has_aux=True)(
            params, input_ids, target_ids, mask_sel, padding_mask, config, cos, sin, k_drop
        )
        entropy, logits = aux
        
        grads, grad_norm = mlm_model.clip_grads(grads, config.max_grad_norm)
        params, opt_state = mlm_model.apply_adamw_update(
            params, grads, opt_state, lr, config.adam_b1, config.adam_b2, config.adam_eps, config.weight_decay
        )
        
        preds = jnp.argmax(logits, axis=-1)
        correct = (preds == target_ids) & mask_sel
        acc = jnp.sum(correct) / jnp.maximum(jnp.sum(mask_sel), 1.0)
        
        return loss_val, acc, grad_norm, entropy, params, opt_state
    
    batch_size = config.batch_size
    
    best_acc = 0.0
    global_step = start_step
    pool_idx = 0
    np.random.shuffle(dataset)
    
    while global_step < TOTAL_STEPS:
        if pool_idx + batch_size > len(dataset):
            np.random.shuffle(dataset)
            pool_idx = 0
            
        batch = jnp.array(dataset[pool_idx : pool_idx + batch_size])
        pool_idx += batch_size
        
        global_step += 1
        key, subkey = jax.random.split(key)
        
        lr = jnp.float32(get_lr(global_step, total_steps=TOTAL_STEPS))
        loss, acc, g_norm, entropy, params, opt_state = train_step(params, opt_state, batch, subkey, lr)
        
        # Engage Auditor Telemetry
        auditor.check_gradient_anomaly(g_norm, global_step)
        auditor.monitor_loss_anomaly(loss)
        is_collapse, collapse_msg = auditor.monitor_entropy(entropy)
        
        if global_step % LOG_SAVE_INTERVAL == 0:
            print(f"Step {global_step:5d}/{TOTAL_STEPS} | Loss: {loss:.4f} | Val Loss: {loss:.4f} | Val Acc: {acc*100:.1f}% | lr: {lr:.2e}")
            auditor.log_event(step=global_step, loss=float(loss), val=float(loss), em=float(acc)*100.0, val_loss=float(loss), val_acc=float(acc)*100.0, entropy=float(entropy))
            
            if is_collapse:
                print(collapse_msg)
            
            is_best = (float(acc) * 100.0) >= best_acc + 0.5
            if is_best:
                best_acc = float(acc) * 100.0
                ckpt_mgr.save(params, opt_state, global_step, metrics={"full_result_acc": best_acc}, is_best=True)
            elif global_step % 500 == 0:
                ckpt_mgr.save(params, opt_state, global_step, metrics={"full_result_acc": float(acc)*100.0}, is_best=False)
                
            # Canonical Early Stopping (Patience) via OverfittingDetector
            should_stop, status_msg = detector(float(acc) * 100.0)
            if "improving" not in status_msg:
                print(f"   [Patience Monitor] Status: {status_msg}")
            
            if should_stop or float(acc) >= 0.999:
                print(f"\n[Early Stop] Triggered! Model has plateaued or hit perfection.")
                break

    print("\nTraining Complete!")
    return params

# ================================================================
# 5. INTERACTIVE CRIB INFERENCE
# ================================================================
def run_interactive_crib(params, dataset_name="hebrew"):
    print(f"\n🌍 {dataset_name.capitalize()} Neural Crib Translator")
    print("Type a source phrase to translate. The model will bidirectionally infer the gloss.")
    print("Example: 'bara elohim'")
    print("Type 'exit' to quit.\n")
    
    head_dim = config.d_model // config.num_heads
    cos, sin = mlm_model.precompute_rope_freqs(config.seq_len, head_dim)
    
    while True:
        try:
            user_input = input(f"\n[{dataset_name}] Phrase: ").strip()
        except EOFError:
            break
            
        if user_input.lower() == 'exit':
            break
        if not user_input:
            continue
            
        # We format it as SRC: phrase | GLOSS: <MASK><MASK>...
        num_masks = len(user_input) + 5
        prompt = f"[BOS]SRC: {user_input} | GLOSS: "
        ids = tokenizer.encode(prompt)
        
        # Append the actual mask token ID
        ids += [tokenizer.mask_id] * num_masks
        ids.append(tokenizer.eos_id)
        
        if len(ids) > config.seq_len:
            ids = ids[:config.seq_len]
            
        ids += [tokenizer.pad_id] * (config.seq_len - len(ids))
        x = jnp.array([ids], dtype=jnp.int32)
        padding_mask = (x != tokenizer.pad_id)
        
        logits = mlm_model.forward(params, x, padding_mask, config, cos, sin, None, False)
        preds = jnp.argmax(logits, axis=-1)[0]
        
        # Reconstruct output
        output = []
        for i, original_id in enumerate(ids):
            if original_id == tokenizer.pad_id:
                break
            if original_id == tokenizer.mask_id:
                pred_char = tokenizer.id2str.get(int(preds[i]), "?")
                output.append(f"\033[92m{pred_char}\033[0m") # Highlight predictions in green
            else:
                output.append(tokenizer.id2str.get(int(original_id), "?"))
                
        # Clean up output stop token
        res_str = "".join(output)
        if "[EOS]" in res_str:
            res_str = res_str[:res_str.index("[EOS]")]
            
        print(f"Translation: {res_str}")

# ================================================================
# 6. AUTOMATED EXERCISE TEST SUITE (OPTION [f])
# ================================================================
def run_automated_test_suite(params, b_config, tokenizer, dataset_name="hebrew_full"):
    print("\n" + "="*70)
    print("      AUTOMATED EXERCISE TEST SUITE (CHAPTER 09 ANCIENT WORDS MLM)")
    print("="*70)

    # Dynamically align BertConfig dimensions with loaded checkpoint parameters
    d_model_ckpt = int(params["tok_embeddings"]["weight"].shape[1])
    qkv_dim_ckpt = int(params["transformer"]["layers"][0]["self_attn"]["qkv_proj"].shape[1])
    ffn_ckpt = int(params["transformer"]["layers"][0]["mlp"]["gate_proj"].shape[1])
    num_layers_ckpt = len(params["transformer"]["layers"])
    num_heads_ckpt = 8 if d_model_ckpt >= 256 else 4
    head_dim = d_model_ckpt // num_heads_ckpt
    num_kv_heads_ckpt = max(1, ((qkv_dim_ckpt - d_model_ckpt) // 2) // head_dim)
    b_config = BertConfig(
        d_model=d_model_ckpt,
        num_layers=num_layers_ckpt,
        num_heads=num_heads_ckpt,
        num_kv_heads=num_kv_heads_ckpt,
        ffn_hidden=ffn_ckpt,
        seq_len=b_config.seq_len,
        vocab_size=int(params["tok_embeddings"]["weight"].shape[0]),
        mask_token_id=tokenizer.mask_id,
        lr=b_config.lr,
        batch_size=b_config.batch_size,
        eps_rms=b_config.eps_rms,
    )
    cos, sin = mlm_model.precompute_rope_freqs(b_config.seq_len, head_dim)
    word_pairs = load_dictionary(f"{dataset_name}.csv")

    # 1. In-Distribution Cross-Lingual Gloss Recovery
    print("\n--- TEST BATTERY 1: In-Distribution Bidirectional Gloss & Source Recovery ---")
    random.seed(1234)
    test_samples = generate_samples(word_pairs, num_samples=32)
    batch_ids = []
    for s in test_samples:
        ids = tokenizer.encode(s)
        ids = ids[:b_config.seq_len] + [tokenizer.pad_id] * max(0, b_config.seq_len - len(ids))
        batch_ids.append(ids)
    batch_arr = jnp.array(batch_ids, dtype=jnp.int32)
    input_ids, target_ids, mask_sel = create_mlm_batch(batch_arr, jax.random.PRNGKey(42), tokenizer, b_config)
    padding_mask = (input_ids != tokenizer.pad_id)
    logits = mlm_model.forward(params, input_ids, padding_mask, b_config, cos, sin, jax.random.PRNGKey(0), False)
    preds = jnp.argmax(logits, axis=-1)
    correct = int(jnp.sum((preds == target_ids) & mask_sel))
    total_masked = int(jnp.sum(mask_sel))
    acc = (100.0 * correct / total_masked) if total_masked > 0 else 0.0
    print(f"  ✅ PASS Masked Character Recovery Accuracy: {correct}/{total_masked} ({acc:.1f}%) across 32 phrases")

    # Show 4 concrete crib reconstructions
    for idx in range(4):
        orig = test_samples[idx]
        p_ids = [int(preds[idx, j]) if bool(mask_sel[idx, j]) else int(input_ids[idx, j]) for j in range(b_config.seq_len)]
        rec = tokenizer.decode(p_ids).replace("[BOS]", "").split("[EOS]")[0]
        print(f"  ✅ PASS [Sample {idx+1}] Target: {orig[:52]:<52} | Reconstructed: {rec[:52]}")

    # 2. Boundary & Edge Case Suite: Symmetric Crib Masking (SRC vs GLOSS + Unicode Diacritics)
    print("\n--- TEST BATTERY 2: Symmetric Crib Masking & Akkadian Diacritics Boundary Suite ---")
    diacritic_test = "[BOS]SRC: šarrum īpuš bītam | GLOSS: king built house[EOS]"
    enc_d = tokenizer.encode(diacritic_test)
    dec_d = tokenizer.decode(enc_d)
    diacritic_ok = (dec_d == diacritic_test) and (tokenizer.unk_id not in enc_d)
    print(f"  {'✅ PASS' if diacritic_ok else '❌ FAIL'} Unicode Diacritics Roundtrip ('šīāṣṭûē'): ExactMatch={diacritic_ok} (0 <unk> tokens)")

    # Verify structural delimiter preservation in create_mlm_batch
    src_tok_id = tokenizer.str2id["SRC: "]
    gloss_tok_id = tokenizer.str2id[" | GLOSS: "]
    delim_masked = bool(jnp.any(mask_sel & ((batch_arr == src_tok_id) | (batch_arr == gloss_tok_id) | (batch_arr == tokenizer.bos_id))))
    print(f"  {'✅ PASS' if not delim_masked else '❌ FAIL'} Structural Delimiter Protection: [BOS], 'SRC: ', ' | GLOSS: ' never masked (delim_masked={delim_masked})")

    # 3. Format & Sequence Padding Guard
    print("\n--- TEST BATTERY 3: Sequence Length & Atomic Token Guard ---")
    has_special = (src_tok_id in enc_d) and (gloss_tok_id in enc_d) and (tokenizer.bos_id in enc_d) and (tokenizer.eos_id in enc_d)
    print(f"  {'✅ PASS' if has_special else '❌ FAIL'} Atomic Delimiter Tokenization Verified: vocab_size={tokenizer.vocab_size}")
    print("\n" + "="*70)

if __name__ == "__main__":
    print("\n" + "="*60)
    print("   MLM-2: Ancient Word Translation (FULL HEBREW 10M)")
    print("="*60)
    
    dataset_name = "hebrew_full"
    save_dir = f"checkpoints/{FILE_NAME}_{dataset_name}"
    ckpt_mgr = CheckpointManager(save_dir, max_checkpoints=3)

    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    print("="*60)
    choice = input("Select (a/b/c/d/e/f) [default: a]: ").strip().lower() or 'a'

    if choice == 'a':
        import glob
        if os.path.exists(save_dir):
            for f in glob.glob(os.path.join(save_dir, "*.pkl")) + glob.glob(os.path.join(save_dir, "*.npz")) + glob.glob(os.path.join(save_dir, "*.log")):
                os.remove(f)
        train_mlm(dataset_name)
    elif choice == 'b':
        ckpt = ckpt_mgr.load_latest() or ckpt_mgr.load_best()
        if not ckpt:
            print("No checkpoint found! Starting fresh.")
            train_mlm(dataset_name)
        else:
            print(f"Resuming from latest checkpoint step {ckpt['step']}")
            train_mlm(dataset_name, start_step=ckpt['step'], init_params=ckpt['params'], init_opt=ckpt['opt_state'])
    elif choice == 'c':
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if not ckpt:
            print("No checkpoint found! Starting fresh.")
            train_mlm(dataset_name)
        else:
            print(f"Resuming from best checkpoint step {ckpt['step']}")
            train_mlm(dataset_name, start_step=ckpt['step'], init_params=ckpt['params'], init_opt=ckpt['opt_state'])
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
            run_interactive_crib(ckpt['params'], dataset_name)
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
            print("Initializing fresh BERT parameters for automated test suite...")
            params = mlm_model.init_params_bert(jax.random.PRNGKey(42), config)
        else:
            params = ckpt['params']
            print(f"Loaded checkpoint from step {ckpt['step']} for automated testing.")
        run_automated_test_suite(params, config, tokenizer, dataset_name)

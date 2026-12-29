import random
import os
import time
import jax
import jax.numpy as jnp
import numpy as np
import optax

# -------------------------------------------------------------------------
# IMPORT DATA CURATOR
# -------------------------------------------------------------------------
from chapter_15b_data_curator import tokenizer, generate_contract_batch

from spark_llm import init_optimizer_state, apply_adamw_update, clip_grads
from spark_auditor_adv import SparkAuditor
from spark_auditor_adv import FlatTreeCheckpointManager
from spark_auditor_adv import OverfittingDetector

# -------------------------------------------------------------------------
# 1. CONFIGURATION (SCALED FOR LONG-FORM CONTRACTS)
# -------------------------------------------------------------------------
class Config:
    def __init__(self):
        self.vocab_size = len(tokenizer.vocab)
        self.d_model = 128
        self.num_heads = 4
        self.max_enc_len = 64
        self.max_dec_len = 160
        self.enc_layers = 4
        self.dec_layers = 4
        self.memory_slots = 32
        self.memory_dim = 128

config = Config()

# -------------------------------------------------------------------------
# 2. HYBRID MODEL ARCHITECTURE (SwiGLU, RMSNorm)
# -------------------------------------------------------------------------
def init_linear(key, in_dim, out_dim):
    return jax.random.normal(key, (in_dim, out_dim)) * (1.0 / jnp.sqrt(in_dim))

def init_hybrid_model(key):
    keys = jax.random.split(key, 20)
    params = {}
    
    # Embeddings
    params["w_token"] = jax.random.normal(keys[0], (config.vocab_size, config.d_model)) * 0.02
    params["w_pos_enc"] = jax.random.normal(keys[1], (config.max_enc_len, config.d_model)) * 0.02
    params["w_pos_dec"] = jax.random.normal(keys[2], (config.max_dec_len, config.d_model)) * 0.02
    
    # 1. Encoder (Bidirectional Self-Attention)
    params["enc_layers"] = []
    for i in range(config.enc_layers):
        lk = jax.random.split(keys[3+i], 10)
        layer = {
            "rms_self": jnp.ones(config.d_model),
            "self_wq": init_linear(lk[0], config.d_model, config.d_model),
            "self_wk": init_linear(lk[1], config.d_model, config.d_model),
            "self_wv": init_linear(lk[2], config.d_model, config.d_model),
            "self_wo": init_linear(lk[3], config.d_model, config.d_model),
            "rms_ff": jnp.ones(config.d_model),
            "ff_gate": init_linear(lk[4], config.d_model, config.d_model * 4),
            "ff_up": init_linear(lk[5], config.d_model, config.d_model * 4),
            "ff_down": init_linear(lk[6], config.d_model * 4, config.d_model)
        }
        params["enc_layers"].append(layer)

    # 2. Latent Memory Slots (The Bottleneck)
    params["latent_slots"] = jax.random.normal(keys[10], (config.memory_slots, config.memory_dim)) * 1.0 # High variance initialization!
    params["slot_rms"] = jnp.ones(config.memory_dim)
    params["enc_wq"] = init_linear(keys[11], config.memory_dim, config.d_model)
    params["enc_wk"] = init_linear(keys[12], config.d_model, config.d_model)
    params["enc_wv"] = init_linear(keys[13], config.d_model, config.d_model)
    params["enc_wo"] = init_linear(keys[14], config.d_model, config.memory_dim)
    
    # 3. Decoder (Causal)
    params["dec_layers"] = []
    for i in range(config.dec_layers):
        lk = jax.random.split(keys[15+i], 15)
        layer = {
            "rms_self": jnp.ones(config.d_model),
            "self_wq": init_linear(lk[0], config.d_model, config.d_model),
            "self_wk": init_linear(lk[1], config.d_model, config.d_model),
            "self_wv": init_linear(lk[2], config.d_model, config.d_model),
            "self_wo": init_linear(lk[3], config.d_model, config.d_model),
            
            "rms_cross": jnp.ones(config.d_model),
            "cross_wq": init_linear(lk[4], config.d_model, config.d_model),
            "cross_wk": init_linear(lk[5], config.memory_dim, config.d_model),
            "cross_wv": init_linear(lk[6], config.memory_dim, config.d_model),
            "cross_wo": init_linear(lk[7], config.d_model, config.d_model),
            
            "rms_ff": jnp.ones(config.d_model),
            "ff_gate": init_linear(lk[8], config.d_model, config.d_model * 4),
            "ff_up": init_linear(lk[9], config.d_model, config.d_model * 4),
            "ff_down": init_linear(lk[10], config.d_model * 4, config.d_model)
        }
        params["dec_layers"].append(layer)
        
    params["rms_out"] = jnp.ones(config.d_model)
    params["w_out"] = init_linear(keys[19], config.d_model, config.vocab_size)
    params["b_out"] = jnp.zeros(config.vocab_size)
    
    return params

def rms_norm(x, weight, eps=1e-5):
    variance = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
    return x * jax.lax.rsqrt(variance + eps) * weight

def apply_swiglu(x, gate_w, up_w, down_w):
    gate = jnp.dot(x, gate_w)
    up = jnp.dot(x, up_w)
    silu = gate / (1.0 + jnp.exp(-gate))
    return jnp.dot(silu * up, down_w)

def multi_head_attention(q, k, v, num_heads, mask=None, mask_type="pad"):
    B, L_q, D = q.shape
    _, L_k, _ = k.shape
    head_dim = D // num_heads
    
    q = q.reshape(B, L_q, num_heads, head_dim).transpose(0, 2, 1, 3)
    k = k.reshape(B, L_k, num_heads, head_dim).transpose(0, 2, 1, 3)
    v = v.reshape(B, L_k, num_heads, head_dim).transpose(0, 2, 1, 3)
    
    scores = jnp.matmul(q, k.transpose(0, 1, 3, 2)) / jnp.sqrt(head_dim)
    
    if mask is not None:
        if mask_type == "pad":
            # mask shape: (B, 1, L_k) or (B, L_q, L_k)
            scores = jnp.where(mask[:, None, ...], -1e9, scores)
        elif mask_type == "causal":
            # mask shape: (1, L_q, L_k)
            scores = jnp.where(mask[:, None, ...], scores, -1e9)
            
    probs = jax.nn.softmax(scores, axis=-1)
    out = jnp.matmul(probs, v)
    return out.transpose(0, 2, 1, 3).reshape(B, L_q, D)

def hybrid_forward(params, enc_inputs, dec_inputs, dec_targets=None, dec_masks=None):
    B, T_enc = enc_inputs.shape
    H = config.num_heads
    
    # --- 1. ENCODER ---
    enc_x = params["w_token"][enc_inputs] + params["w_pos_enc"][jnp.arange(T_enc)]
    
    enc_pad_mask = (enc_inputs == tokenizer.pad_id)
    enc_self_mask = enc_pad_mask[:, None, :] | enc_pad_mask[:, :, None]
    
    for layer in params["enc_layers"]:
        normed = rms_norm(enc_x, layer["rms_self"])
        q_self = jnp.dot(normed, layer["self_wq"])
        k_self = jnp.dot(normed, layer["self_wk"])
        v_self = jnp.dot(normed, layer["self_wv"])
        attn_self = multi_head_attention(q_self, k_self, v_self, H, enc_self_mask, "pad")
        enc_x = enc_x + jnp.dot(attn_self, layer["self_wo"])
        
        normed = rms_norm(enc_x, layer["rms_ff"])
        enc_x = enc_x + apply_swiglu(normed, layer["ff_gate"], layer["ff_up"], layer["ff_down"])
        
    normed_enc = enc_x 
    
    # --- 2. LATENT BOTTLENECK ---
    slots = jnp.broadcast_to(params["latent_slots"][None], (B, config.memory_slots, config.memory_dim))
    enc_cross_mask = enc_pad_mask[:, None, :]
    
    for _ in range(4):
        normed_slots = rms_norm(slots, params["slot_rms"])
        q_enc = jnp.dot(normed_slots, params["enc_wq"]) + params["latent_slots"][None]
        k_enc = jnp.dot(normed_enc, params["enc_wk"])        
        v_enc = jnp.dot(normed_enc, params["enc_wv"])        
        attn_enc = multi_head_attention(q_enc, k_enc, v_enc, H, enc_cross_mask, "pad")
        slots = slots + jnp.dot(attn_enc, params["enc_wo"])
        
    updated_slots = rms_norm(slots, params["slot_rms"]) + params["latent_slots"][None]

    # --- 3. DECODER ---
    _, T_dec = dec_inputs.shape
    dec_x = params["w_token"][dec_inputs] + params["w_pos_dec"][jnp.arange(T_dec)]
    
    idxs = jnp.arange(T_dec)
    causal_mask = (idxs[:, None] >= idxs[None, :])[None, :, :]
    
    for layer in params["dec_layers"]:
        normed = rms_norm(dec_x, layer["rms_self"])
        q_self = jnp.dot(normed, layer["self_wq"])
        k_self = jnp.dot(normed, layer["self_wk"])
        v_self = jnp.dot(normed, layer["self_wv"])
        attn_self = multi_head_attention(q_self, k_self, v_self, H, causal_mask, "causal")
        dec_x = dec_x + jnp.dot(attn_self, layer["self_wo"])
        
        normed = rms_norm(dec_x, layer["rms_cross"])
        q_cross = jnp.dot(normed, layer["cross_wq"])
        k_cross = jnp.dot(updated_slots, layer["cross_wk"])
        v_cross = jnp.dot(updated_slots, layer["cross_wv"])
        attn_cross = multi_head_attention(q_cross, k_cross, v_cross, H, mask=None)
        dec_x = dec_x + jnp.dot(attn_cross, layer["cross_wo"])
        
        normed = rms_norm(dec_x, layer["rms_ff"])
        dec_x = dec_x + apply_swiglu(normed, layer["ff_gate"], layer["ff_up"], layer["ff_down"])
        
    dec_x = rms_norm(dec_x, params["rms_out"])
    logits = jnp.dot(dec_x, params["w_out"]) + params["b_out"]
    
    if dec_targets is None:
        return logits, {"latent_memory_slots": updated_slots, "logits": logits}

    # Loss computation
    one_hot = jax.nn.one_hot(dec_targets, config.vocab_size)
    token_losses = optax.softmax_cross_entropy(logits, one_hot)
    
    masked_losses = token_losses * dec_masks
    loss = jnp.sum(masked_losses) / jnp.maximum(1.0, jnp.sum(dec_masks))
    
    return loss, {"latent_memory_slots": updated_slots, "logits": logits}

# -------------------------------------------------------------------------
# 3. TRAINING LOOP
# -------------------------------------------------------------------------
@jax.jit
def train_step(params, opt_state, enc_in, dec_in, dec_out, dec_masks, lr):
    grad_fn = jax.value_and_grad(hybrid_forward, has_aux=True)
    (loss, aux), grads = grad_fn(params, enc_in, dec_in, dec_out, dec_masks)
    
    grads, grad_norm = clip_grads(grads, max_norm=10.0)
    params, opt_state = apply_adamw_update(params, grads, opt_state, lr, 0.9, 0.999, 1e-8, weight_decay=0.02)
    
    return params, opt_state, loss, grad_norm, grads

def train_hybrid_model(ckpt_mgr, resume_mode=None):
    print("Initializing Long-Form Latent Encoder-Decoder...")
    
    params = init_hybrid_model(jax.random.PRNGKey(42))
    opt_state = init_optimizer_state(params)
    
    start_step = 0
    if resume_mode:
        print(f"Searching for {resume_mode} checkpoint to resume...")
        if resume_mode == "best":
            ckpt_data = ckpt_mgr.load_best()
        else:
            ckpt_data = ckpt_mgr.load_latest()
            
        if ckpt_data is not None:
            params = ckpt_data['params']
            opt_state = ckpt_data['opt_state']
            start_step = ckpt_data['step']
            print(f"✅ Resuming from step {start_step} (Best Match: {ckpt_mgr.best_metric * 100:.1f}%)")
        else:
            print("⚠️ No valid checkpoint found. Starting from scratch.")

    auditor = SparkAuditor()
    auditor.start_file_log(os.path.join(ckpt_mgr.save_dir, "chapter_15b.log"), flush_every=10, resume_step=start_step if resume_mode and start_step > 0 else None)
    
    detector = OverfittingDetector(patience=200, min_delta=0.0)
    
    total_steps = 100000
    peak_lr = 3e-4
    
    print("\nTraining Phase Started...")
    start_time = time.time()
    
    for step in range(start_step, total_steps):
        # 1. Generate batch dynamically
        enc_in, dec_in, dec_out, dec_masks = generate_contract_batch(16, config.max_enc_len, config.max_dec_len)
        
        # 2. Train Step
        current_lr = peak_lr # Constant LR for this simple task
        params, opt_state, loss, grad_norm, grads = train_step(params, opt_state, enc_in, dec_in, dec_out, dec_masks, current_lr)
        
        # 3. Validation & Logging
        if (step + 1) % 100 == 0:
            val_enc, val_dec_in, val_dec_out, val_dec_mask = generate_contract_batch(32, config.max_enc_len, config.max_dec_len)
            val_loss, val_aux = hybrid_forward(params, val_enc, val_dec_in, val_dec_out, val_dec_mask)
            
            val_preds = jnp.argmax(val_aux["logits"], axis=-1)
            
            exact_matches = 0
            for i in range(32):
                if jnp.array_equal(val_preds[i][val_dec_mask[i] > 0], val_dec_out[i][val_dec_mask[i] > 0]):
                    exact_matches += 1
                    
            em_acc = exact_matches / 32.0
            
            # Standardized terminal output
            elapsed = time.strftime("%H:%M:%S", time.gmtime(time.time() - start_time))
            print(f"Step {step+1:5d}/{total_steps} | Loss: {float(loss):.4f} | Val Loss: {float(val_loss):.4f} | Val Acc: {em_acc*100:05.1f}% | lr: {current_lr:.2e} | gn: {grad_norm:.2f} | [{elapsed}]")
            
            auditor.log_event(
                step=step+1, loss=float(loss), val=float(val_loss), em=em_acc * 100.0,
                lr=current_lr, gn=float(grad_norm)
            )
            
            ckpt_metrics = {"em_acc": em_acc, "full_result_acc": em_acc}
            is_best = em_acc > ckpt_mgr.best_metric
            if is_best:
                ckpt_mgr.save(params, opt_state, step+1, metrics=ckpt_metrics, is_best=True, elapsed_seconds=time.time() - start_time)
            elif (step + 1) % 500 == 0:
                ckpt_mgr.save(params, opt_state, step+1, metrics=ckpt_metrics, is_best=False, elapsed_seconds=time.time() - start_time)
                
            stop, _ = detector(em_acc * 100.0)
            if stop:
                break

    auditor.flush_log()
    print("\nTraining complete.")
    return jax.device_put(ckpt_mgr.load_best()['params'])

def run_auditor_eval(params):
    print("\n" + "="*70)
    print("🕵️  THE LONG-FORM CONTRACT EXTRACTOR - AUTOREGRESSIVE GENERATION")
    print("="*70)
    
    val_enc, _, val_dec_out, _ = generate_contract_batch(2, config.max_enc_len, config.max_dec_len)
    
    @jax.jit
    def infer_step(enc_in, dec_in):
        dummy_targets = jnp.zeros_like(dec_in)
        dummy_masks = jnp.zeros_like(dec_in, dtype=jnp.float32)
        _, aux = hybrid_forward(params, enc_in, dec_in, dummy_targets, dummy_masks)
        return aux["logits"]
        
    dec_seqs = np.full((2, config.max_dec_len), tokenizer.pad_id, dtype=np.int32)
    dec_seqs[:, 0] = tokenizer.sep_id
    
    print("Generating tokens autoregressively...\n")
    for step in range(config.max_dec_len - 1):
        logits = infer_step(val_enc, jnp.array(dec_seqs))
        next_tokens = np.argmax(logits[:, step, :], axis=-1)
        dec_seqs[:, step + 1] = next_tokens
        
        if np.all((dec_seqs == tokenizer.eos_id).any(axis=-1)):
            break
            
    for i in range(2):
        raw_in = tokenizer.decode(val_enc[i]).strip()
        raw_target = tokenizer.decode(val_dec_out[i]).replace(" .", ".").replace(" ,", ",")
        
        pred_ids = dec_seqs[i].tolist()
        if tokenizer.eos_id in pred_ids:
            pred_ids = pred_ids[1:pred_ids.index(tokenizer.eos_id)]
            
        raw_pred = tokenizer.decode(pred_ids).replace(" .", ".").replace(" ,", ",")
        
        print(f"\n[SAMPLE {i+1}]")
        print(f"RAW INPUT (Encoder):\n{raw_in}\n")
        print(f"TARGET CONTRACT:\n{raw_target}\n")
        print(f"MODEL GENERATED CONTRACT:\n{raw_pred}\n")
        print("-" * 70)

def run_automated_test_suite(params):
    print("\n" + "="*80)
    print("🤖 RUNNING AUTOMATED TEST SUITE (Chapter 15b: Long-Form Legal Contract Extractor)")
    print("="*80)

    # 1. Battery 1: In-Distribution 160-Token Legal Contract Extraction
    print("\n--- [Battery 1: In-Distribution 160-Token Legal Contract Extraction] ---")
    val_enc, val_dec_in, val_dec_out, val_dec_mask = generate_contract_batch(32, config.max_enc_len, config.max_dec_len)
    val_loss, val_aux = hybrid_forward(params, val_enc, val_dec_in, val_dec_out, val_dec_mask)
    val_preds = jnp.argmax(val_aux["logits"], axis=-1)
    exact_matches = 0
    total_toks = 0
    correct_toks = 0
    for i in range(32):
        m = val_dec_mask[i] > 0
        total_toks += int(jnp.sum(m))
        correct_toks += int(jnp.sum(val_preds[i][m] == val_dec_out[i][m]))
        if jnp.array_equal(val_preds[i][m], val_dec_out[i][m]):
            exact_matches += 1
    em_acc = (exact_matches / 32.0) * 100.0
    tok_acc = (correct_toks / max(1, total_toks)) * 100.0
    print(f"  Validation Loss (N=32)           : {float(val_loss):.4f}")
    print(f"  Token-Level Contract Accuracy    : {correct_toks}/{total_toks} ({tok_acc:.1f}%)")
    print(f"  Full 160-Token Contract EM       : {exact_matches}/32 ({em_acc:.1f}%)")

    # 2. Battery 2: Autoregressive Multi-Clause Contract Generation
    print("\n--- [Battery 2: Autoregressive Multi-Clause Contract Generation] ---")
    run_auditor_eval(params)

    # 3. Battery 3: 32-Slot Latent Memory Bottleneck & Sequence Boundary Guard
    print("\n--- [Battery 3: 32-Slot Latent Memory Bottleneck & Sequence Boundary Guard] ---")
    slots_shape = val_aux["latent_memory_slots"].shape
    slots_ok = (slots_shape == (32, config.memory_slots, config.memory_dim))
    logits_ok = (val_aux["logits"].shape == (32, config.max_dec_len, config.vocab_size))
    print(f"  {'✅' if slots_ok else '❌'} Latent Memory Bottleneck Shape: {slots_shape} (Expected: (32, 32, 128))")
    print(f"  {'✅' if logits_ok else '❌'} Decoder Output Logits Shape  : {val_aux['logits'].shape} (Expected: (32, 160, {config.vocab_size}))")
    print("="*80 + "\n")

def main():
    print("\n" + "="*70)
    print("🚀 CHAPTER 21b: LATENT FORM FILLER (LONG-FORM LEGAL CONTRACTS)")
    print("="*70)
    
    save_dir = "checkpoints/chapter15b_contract_extractor"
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
        params = train_hybrid_model(ckpt_mgr)
        run_auditor_eval(params)
    elif choice == 'b':
        params = train_hybrid_model(ckpt_mgr, resume_mode="latest")
        run_auditor_eval(params)
    elif choice == 'c':
        params = train_hybrid_model(ckpt_mgr, resume_mode="best")
        run_auditor_eval(params)
    elif choice == 'd':
        ckpt_data = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt_data:
            run_auditor_eval(jax.device_put(ckpt_data['params']))
        else:
            print("❌ No checkpoint found! Train the model first.")
    elif choice == 'e':
        ckpt_data = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt_data:
            export_path = os.path.join(save_dir, "chapter15b_contract_extractor_frozen_best.npz")
            flat_params = {}
            for i, p in enumerate(jax.tree_util.tree_leaves(ckpt_data['params'])):
                flat_params[f"p_{i}"] = np.array(p)
            np.savez_compressed(export_path, **flat_params)
            print(f"✅ Exported frozen weights to {export_path}")
        else:
            print("❌ No checkpoint found to freeze.")
    elif choice == 'f':
        candidates = [ckpt_mgr.load_best(), ckpt_mgr.load_latest()]
        ckpt = max(filter(None, candidates), key=lambda item: item['step'], default=None)
        if ckpt is None:
            raise SystemExit("No checkpoint available for evaluation.")
        print(f"Loaded checkpoint from step {ckpt['step']}")
        params = jax.device_put(ckpt['params'])
        random.seed(1234)
        run_automated_test_suite(params)

if __name__ == "__main__":
    main()

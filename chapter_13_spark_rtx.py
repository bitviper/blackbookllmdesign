"""
Chapter 13: The Spark RTX Local Engine
------------------------------------------------
This script implements a Hybrid Causal Architecture with a rigid, 
hardcoded memory layout.
1. Encoder (Memory Write): A Cross-Attention Memory Bank compresses the static 
   cryptographic constraints into a fixed O(1) latent prefix.
2. Decoder (Causal Generation): An autoregressive decoder cross-attends to 
   the latent prefix step-by-step to unravel the Enigma configuration.
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import jax
import jax.numpy as jnp
import optax
import numpy as np
import math
import random
import time
from spark_auditor_adv import SparkAuditor, FlatTreeCheckpointManager, OverfittingDetector, compute_grad_telemetry, print_vital_layer_norms
from spark_llm import init_optimizer_state, apply_adamw_update, clip_grads
from enigma_machine import EnigmaMachine, ALPHABET
jax.config.update('jax_default_matmul_precision', 'bfloat16')

# ==============================================================================
# 1. CONFIGURATION & TOKENIZER (RTX 3060 Mobile Edition)
# ==============================================================================
class HybridConfig:
    vocab_size = 64
    d_model = 512          
    num_heads = 8          
    num_enc_layers = 6     
    num_layers = 5         
    ffn_hidden = 1024      
    memory_slots = 64
    memory_dim = 128
    max_enc_len = 256
    max_dec_len = 8        

    # --- THE AMPERE UPGRADE ---
    batch_size = 64        # Perfectly tiles the 6GB VRAM on the 3060.
    
    # --- PRESERVING THE SUPERPOSITION ---
    learning_rate = 3e-5 #1e-4 #1e-5   # Hardcoded exact decayed LR for fast convergence
    total_steps = 2_000_000
    max_grad_norm = 50.0   

config = HybridConfig()

class Tokenizer:
    def __init__(self):
        chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 :|,\n"
        special_tokens = ["<PAD>", "<BOS>", "<EOS>", "<SEP>"]
        self.vocab = special_tokens + list(chars)
        self.str2id = {s: i for i, s in enumerate(self.vocab)}
        self.id2str = {i: s for i, s in enumerate(self.vocab)}
        
        self.pad_id = self.str2id["<PAD>"]
        self.bos_id = self.str2id["<BOS>"]
        self.eos_id = self.str2id["<EOS>"]
        self.sep_id = self.str2id["<SEP>"]

    def encode(self, text):
        return [self.str2id.get(c, self.str2id["<PAD>"]) for c in text]

    def decode(self, ids):
        return "".join([self.id2str.get(int(i), "") for i in ids if i not in [self.pad_id, self.bos_id, self.eos_id, self.sep_id]])

tokenizer = Tokenizer()
config.vocab_size = len(tokenizer.vocab)

# ==============================================================================
# 2. ENCODER-DECODER DATA GENERATOR
# ==============================================================================
ROTOR_NAMES = ["I", "II", "III", "IV", "V"]

def generate_hybrid_enigma_batch(batch_size, curriculum_stage=1):
    """
    Restores the full 3-rotor Enigma configuration through a Curriculum.
    """
    enc_inputs, dec_inputs, dec_targets, dec_masks = [], [], [], []
    
    for _ in range(batch_size):
        if curriculum_stage == 1:
            rotor_ids = [1, 2, 3]
            rotor_names = ["I", "II", "III"]
            pos_chars = ["A", "A", random.choice(ALPHABET)]
            strict_mask = [0, 0, 0, 0, 0, 1]
        elif curriculum_stage == 2:
            rotor_ids = [1, 2, 3]
            rotor_names = ["I", "II", "III"]
            pos_chars = ["A", random.choice(ALPHABET), random.choice(ALPHABET)]
            strict_mask = [0, 0, 0, 0, 1, 1]
        elif curriculum_stage == 3:
            rotor_ids = [1, 2, 3]
            rotor_names = ["I", "II", "III"]
            pos_chars = [random.choice(ALPHABET) for _ in range(3)]
            strict_mask = [0, 0, 0, 1, 1, 1]
        else:
            rotor_ids = random.sample([1, 2, 3, 4, 5], 3)
            rotor_names = [ROTOR_NAMES[i - 1] for i in rotor_ids]
            pos_chars = [random.choice(ALPHABET) for _ in range(3)]
            strict_mask = [1, 1, 1, 1, 1, 1]
        
        machine = EnigmaMachine(
            rotors=rotor_names,
            reflector="B",
            positions=pos_chars,
        )
        
        plaintext = "".join(random.choices(ALPHABET, k=25))
        ciphertext = machine.encrypt_text(plaintext)
        
        crib_pairs = [f"C:{c} P:{p}" for c, p in zip(ciphertext, plaintext)]
        intercept = " | ".join(crib_pairs)
        
        solution = f"{rotor_ids[0]}{rotor_ids[1]}{rotor_ids[2]}{pos_chars[0]}{pos_chars[1]}{pos_chars[2]}"
        
        enc_seq = tokenizer.encode(intercept)
        enc_seq = enc_seq[:config.max_enc_len] + [tokenizer.pad_id] * max(0, config.max_enc_len - len(enc_seq))
        
        dec_seq = [tokenizer.sep_id] + tokenizer.encode(solution) + [tokenizer.eos_id]
        dec_in = dec_seq[:-1]
        dec_out = dec_seq[1:]
        
        dec_mask = strict_mask + [0] # EOS is index 6
        
        dec_in = dec_in[:config.max_dec_len] + [tokenizer.pad_id] * max(0, config.max_dec_len - len(dec_in))
        dec_out = dec_out[:config.max_dec_len] + [tokenizer.pad_id] * max(0, config.max_dec_len - len(dec_out))
        dec_mask = dec_mask[:config.max_dec_len] + [0] * max(0, config.max_dec_len - len(dec_mask))
        
        enc_inputs.append(enc_seq)
        dec_inputs.append(dec_in)
        dec_targets.append(dec_out)
        dec_masks.append(dec_mask)
        
    return np.array(enc_inputs, dtype=np.int32), np.array(dec_inputs, dtype=np.int32), np.array(dec_targets, dtype=np.int32), np.array(dec_masks, dtype=np.int32)

# ==============================================================================
# 3. HYBRID ARCHITECTURE (JAX)
# ==============================================================================
def init_hybrid_params(key):
    keys = jax.random.split(key, 12)
    scale = 1.0 / math.sqrt(config.d_model)
    mem_scale = 1.0 / math.sqrt(config.memory_dim)
    
    params = {
        "w_token": jax.random.normal(keys[0], (config.vocab_size, config.d_model)) * scale,
        "w_pos_enc": jax.random.normal(keys[1], (config.max_enc_len, config.d_model)) * scale,
        "w_pos_dec": jax.random.normal(keys[2], (config.max_dec_len, config.d_model)) * scale,
        
        "latent_slots": jax.random.normal(keys[3], (config.memory_slots, config.memory_dim)),
        "enc_wq": jax.random.normal(keys[4], (config.memory_dim, config.memory_dim)) * mem_scale,
        "enc_wk": jax.random.normal(keys[5], (config.d_model, config.memory_dim)) * scale,
        "enc_wv": jax.random.normal(keys[6], (config.d_model, config.memory_dim)) * scale,
        "enc_wo": jax.random.normal(keys[7], (config.memory_dim, config.memory_dim)) * mem_scale,
        "slot_rms": jnp.ones((config.memory_dim,)),
        
        "enc_layers": [],
        "dec_layers": []
    }
    
    # ---------------------------------------------------------
    # THE HARDCODED AUXILIARY HEADS (Partitioned memory)
    # R1: 18, R2: 18, R3: 16, P1: 4, P2: 4, P3: 4
    # ---------------------------------------------------------
    aux_keys = jax.random.split(keys[11], 6)
    mem_dim = config.memory_dim
    
    params.update({
            "w_aux_r1": jax.random.normal(aux_keys[0], (18 * mem_dim, config.vocab_size)) * (1.0 / math.sqrt(18 * mem_dim)),
            "w_aux_r2": jax.random.normal(aux_keys[1], (18 * mem_dim, config.vocab_size)) * (1.0 / math.sqrt(18 * mem_dim)),
            "w_aux_r3": jax.random.normal(aux_keys[2], (16 * mem_dim, config.vocab_size)) * (1.0 / math.sqrt(16 * mem_dim)),
            "w_aux_p1": jax.random.normal(aux_keys[3], (4 * mem_dim, config.vocab_size)) * (1.0 / math.sqrt(4 * mem_dim)),
            "w_aux_p2": jax.random.normal(aux_keys[4], (4 * mem_dim, config.vocab_size)) * (1.0 / math.sqrt(4 * mem_dim)),
            "w_aux_p3": jax.random.normal(aux_keys[5], (4 * mem_dim, config.vocab_size)) * (1.0 / math.sqrt(4 * mem_dim)),
        })
    
    # Encoder Layers
    enc_layer_key = keys[10]
    for _ in range(config.num_enc_layers):
        l_keys = jax.random.split(enc_layer_key, 7)  
        layer = {
            "self_wq": jax.random.normal(l_keys[0], (config.d_model, config.d_model)) * scale,
            "self_wk": jax.random.normal(l_keys[1], (config.d_model, config.d_model)) * scale,
            "self_wv": jax.random.normal(l_keys[2], (config.d_model, config.d_model)) * scale,
            "self_wo": jax.random.normal(l_keys[3], (config.d_model, config.d_model)) * scale,
            "rms_self": jnp.ones((config.d_model,)),
            
            "ff_gate": jax.random.normal(l_keys[4], (config.d_model, config.ffn_hidden)) * scale,
            "ff_up":   jax.random.normal(l_keys[5], (config.d_model, config.ffn_hidden)) * scale,
            "ff_down": jax.random.normal(l_keys[6], (config.ffn_hidden, config.d_model)) * (1.0 / math.sqrt(config.ffn_hidden)),
            "rms_ff": jnp.ones((config.d_model,)),
        }
        params["enc_layers"].append(layer)
        enc_layer_key = l_keys[1]
        
    # Decoder Layers
    layer_key = keys[8]
    for _ in range(config.num_layers):
        l_keys = jax.random.split(layer_key, 11)  
        layer = {
            "self_wq": jax.random.normal(l_keys[0], (config.d_model, config.d_model)) * scale,
            "self_wk": jax.random.normal(l_keys[1], (config.d_model, config.d_model)) * scale,
            "self_wv": jax.random.normal(l_keys[2], (config.d_model, config.d_model)) * scale,
            "self_wo": jax.random.normal(l_keys[3], (config.d_model, config.d_model)) * scale,
            "rms_self": jnp.ones((config.d_model,)),
            
            "cross_wq": jax.random.normal(l_keys[4], (config.d_model, config.memory_dim)) * scale,
            "cross_wk": jax.random.normal(l_keys[5], (config.memory_dim, config.memory_dim)) * mem_scale,
            "cross_wv": jax.random.normal(l_keys[6], (config.memory_dim, config.memory_dim)) * mem_scale,
            "cross_wo": jax.random.normal(l_keys[7], (config.memory_dim, config.d_model)) * mem_scale,
            "rms_cross": jnp.ones((config.d_model,)),
            
            "ff_gate": jax.random.normal(l_keys[8],  (config.d_model, config.ffn_hidden)) * scale,
            "ff_up":   jax.random.normal(l_keys[9],  (config.d_model, config.ffn_hidden)) * scale,
            "ff_down": jax.random.normal(l_keys[10], (config.ffn_hidden, config.d_model)) * (1.0 / math.sqrt(config.ffn_hidden)),
            "rms_ff": jnp.ones((config.d_model,)),
        }
        params["dec_layers"].append(layer)
        layer_key = l_keys[1]
        
    params["w_out"] = jax.random.normal(keys[9], (config.d_model, config.vocab_size)) * scale
    params["b_out"] = jnp.zeros((config.vocab_size,))
    params["rms_out"] = jnp.ones((config.d_model,))
    return params

def rms_norm(x, scale, eps=1e-6):
    x_fp32 = x.astype(jnp.float32)
    rms = jnp.sqrt(jnp.mean(x_fp32 ** 2, axis=-1, keepdims=True) + eps)
    return (x_fp32 / rms).astype(x.dtype) * scale

def apply_swiglu(x, w_gate, w_up, w_down):
    gate = jax.nn.silu(jnp.dot(x, w_gate))
    up = jnp.dot(x, w_up)
    return jnp.dot(gate * up, w_down)

def multi_head_attention(q_in, k_in, v_in, num_heads, mask=None, mask_type="pad"):
    B, T_q, D = q_in.shape
    _, T_k, _ = k_in.shape
    Dh = D // num_heads
    
    q = q_in.reshape(B, T_q, num_heads, Dh).transpose((0, 2, 1, 3))
    k = k_in.reshape(B, T_k, num_heads, Dh).transpose((0, 2, 3, 1))
    v = v_in.reshape(B, T_k, num_heads, Dh).transpose((0, 2, 1, 3))
    
    scores = jnp.matmul(q, k) / math.sqrt(Dh)
    
    if mask is not None:
        expanded_mask = jnp.expand_dims(mask, axis=1)
        if mask_type == "pad":
            scores = jnp.where(expanded_mask, -1e9, scores)
        elif mask_type == "causal":
            scores = jnp.where(expanded_mask, scores, -1e9)
            
    attn = jax.nn.softmax(scores, axis=-1)
    out = jnp.matmul(attn, v)
    
    out = out.transpose((0, 2, 1, 3)).reshape(B, T_q, D)
    return out

def hybrid_forward(params, enc_inputs, dec_inputs, dec_targets, dec_masks):
    B, T_enc = enc_inputs.shape
    _, T_dec = dec_inputs.shape
    H = config.num_heads
    
    # ---------------------------------------------------------
    # PHASE 1: THE ENCODER
    # ---------------------------------------------------------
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
    
    # ---------------------------------------------------------
    # PHASE 1.5: THE LATENT BOTTLENECK
    # ---------------------------------------------------------
    slots = jnp.broadcast_to(params["latent_slots"][None], (B, config.memory_slots, config.memory_dim))
    enc_cross_mask = (enc_inputs == tokenizer.pad_id)[:, None, :]
    
    for _ in range(4):
        normed_slots = rms_norm(slots, params["slot_rms"])
        
        q_enc = jnp.dot(normed_slots, params["enc_wq"]) + params["latent_slots"][None]
        k_enc = jnp.dot(normed_enc, params["enc_wk"])        
        v_enc = jnp.dot(normed_enc, params["enc_wv"])        
        
        attn_enc = multi_head_attention(q_enc, k_enc, v_enc, H, enc_cross_mask, "pad")
        slots = slots + jnp.dot(attn_enc, params["enc_wo"])
        
    updated_slots = rms_norm(slots, params["slot_rms"]) + params["latent_slots"][None]
    
    # ---------------------------------------------------------
    # PHASE 2: THE CAUSAL DECODER
    # ---------------------------------------------------------
    dec_x = params["w_token"][dec_inputs] + params["w_pos_dec"][jnp.arange(T_dec)]
    
    idxs = jnp.arange(T_dec)
    causal_mask = idxs[:, None] >= idxs[None, :]
    causal_mask = causal_mask[None, :, :]
    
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
    
    logits = logits.astype(jnp.float32)
    
    loss_mask = (dec_targets != tokenizer.pad_id)
    safe_targets = jnp.where(loss_mask, dec_targets, 0)
    token_losses = optax.softmax_cross_entropy_with_integer_labels(logits=logits, labels=safe_targets)
    
    weights = jnp.where(dec_masks > 0, 10.0, 1.0)
    weighted_losses = token_losses * weights * loss_mask
    
    main_loss = jnp.sum(weighted_losses) / jnp.maximum(jnp.sum(loss_mask), 1.0)
    
   # ---------------------------------------------------------
    # PHASE 3: AUXILIARY LOSS HEAD (The Hardcoded Partitions)
    # ---------------------------------------------------------
    # Physically slice the 64 slots into their rigid, dedicated blocks
    slots_r1 = updated_slots[:, 0:18, :].reshape(B, -1)
    slots_r2 = updated_slots[:, 18:36, :].reshape(B, -1)
    slots_r3 = updated_slots[:, 36:52, :].reshape(B, -1)
    slots_p1 = updated_slots[:, 52:56, :].reshape(B, -1)
    slots_p2 = updated_slots[:, 56:60, :].reshape(B, -1)
    slots_p3 = updated_slots[:, 60:64, :].reshape(B, -1)
    
# Predict each variable strictly from its trapped partition (NO BIAS)
    logits_r1 = jnp.dot(slots_r1, params["w_aux_r1"])
    logits_r2 = jnp.dot(slots_r2, params["w_aux_r2"])
    logits_r3 = jnp.dot(slots_r3, params["w_aux_r3"])
    logits_p1 = jnp.dot(slots_p1, params["w_aux_p1"])
    logits_p2 = jnp.dot(slots_p2, params["w_aux_p2"])
    logits_p3 = jnp.dot(slots_p3, params["w_aux_p3"])
    
    logits_aux = jnp.stack([logits_r1, logits_r2, logits_r3, logits_p1, logits_p2, logits_p3], axis=1)
    logits_aux = logits_aux.astype(jnp.float32)
    
    aux_targets = dec_targets[:, 0:6]
    aux_token_losses = optax.softmax_cross_entropy_with_integer_labels(logits=logits_aux, labels=aux_targets)
    
    # CRITICAL FIX: Ignore dec_masks. Force 1.0 weight on ALL 6 hardcoded 
    # variables so the network rigidly maps them even during Stage 1 & 2.
    aux_weights = jnp.ones_like(aux_targets, dtype=jnp.float32)
    
    aux_loss = jnp.sum(aux_token_losses * aux_weights) / jnp.maximum(jnp.sum(aux_weights), 1.0)
    
    total_loss = main_loss + 2.0 * aux_loss
    
    return total_loss, {"latent_memory_slots": updated_slots, "logits": logits}

# ==============================================================================
# 4. TRAINING LOOP
# ==============================================================================
def train_hybrid_model(ckpt_mgr, resume_mode=None):
    print("Initializing Latent Encoder-Decoder (Hardcoded Edition)...")
    key = jax.random.PRNGKey(42)
    
    WEIGHT_DECAY = 0.035 #0.01
    
    global_step = 0
    if resume_mode in ["best", "latest"]:
        print(f"Searching for {resume_mode} checkpoint to resume...")
        if resume_mode == "best":
            ckpt = ckpt_mgr.load_best()
        else:
            ckpt = ckpt_mgr.load_latest()
            
        if ckpt is not None:
            params = ckpt['params']
            opt_state = ckpt['opt_state']
            if isinstance(opt_state, tuple):
                print("🔄 Detected old Optax state in checkpoint. Initializing fresh custom optimizer state.")
                opt_state = init_optimizer_state(params)
            global_step = ckpt.get('step', 0)
            curriculum_stage = ckpt.get('metrics', {}).get('stage', None)
            
            print(f"🔥 Injecting Warm Restart: Overriding custom schedule back to step 0")
            stage_step = 0  
            
            if curriculum_stage is None:
                legacy_em = ckpt.get('metrics', {}).get('em_acc', 0.0)
                if legacy_em > 0.80:
                    curriculum_stage = 2
                    print("⚠️ Inferred curriculum_stage=2 from legacy checkpoint (EM > 0.80). Resetting best_metric for new stage.")
                    ckpt_mgr.best_metric = 0.0
                else:
                    curriculum_stage = 1
                    
            print(f"✅ Resuming from step {global_step} (Checkpoint Accuracy: {ckpt.get('metrics', {}).get('em_acc', 0.0) * 100:.1f}% | Global Best: {ckpt_mgr.best_metric * 100:.1f}%) | Stage {curriculum_stage}")
        else:
            print("⚠️ No checkpoint found! Starting from scratch.")
            params = init_hybrid_params(key)
            opt_state = init_optimizer_state(params)
            curriculum_stage = 1
            stage_step = 0
    else:
        params = init_hybrid_params(key)
        opt_state = init_optimizer_state(params)
        curriculum_stage = 1
        stage_step = 0
    
    auditor = SparkAuditor(tokenizer=tokenizer, vocab_size=config.vocab_size, max_grad_norm=config.max_grad_norm)
    auditor.start_file_log(os.path.join(ckpt_mgr.save_dir, "chapter_20_hybrid_hardcoded.log"), flush_every=10, resume_step=global_step if resume_mode and global_step > 0 else None)
    overfit_detector = OverfittingDetector(patience=50, max_degradation=0.50)
    
    @jax.jit
    def train_step(params, opt_state, enc_in, dec_in, dec_out, dec_mask, lr):
        loss_val, grads = jax.value_and_grad(hybrid_forward, has_aux=True)(params, enc_in, dec_in, dec_out, dec_mask)
        loss, aux = loss_val
        grads, grad_norm = clip_grads(grads, config.max_grad_norm)
        params, opt_state = apply_adamw_update(
            params, grads, opt_state, lr=lr, b1=0.9, b2=0.98, eps=1e-8, weight_decay=WEIGHT_DECAY
        )
        return params, opt_state, loss, aux["latent_memory_slots"], grads, grad_norm

    val_enc, val_dec_in, val_dec_out, val_dec_mask = generate_hybrid_enigma_batch(100, curriculum_stage)  

    start_step = global_step
    start_time = time.time()
    
    for step in range(start_step, config.total_steps):
        decay_steps = 1000000
        if stage_step < 1000:
            current_lr = 1e-5 + (config.learning_rate - 1e-5) * (stage_step / 1000)
        else:
            decay_ratio = min(1.0, (stage_step - 1000) / decay_steps)
            current_lr = 1e-6 + 0.5 * (config.learning_rate - 1e-6) * (1 + math.cos(math.pi * decay_ratio))

        enc_in, dec_in, dec_out, dec_mask = generate_hybrid_enigma_batch(config.batch_size, curriculum_stage)
        params, opt_state, loss, latent_slots, grads, grad_norm = train_step(params, opt_state, enc_in, dec_in, dec_out, dec_mask, current_lr)
        
        if (step + 1) % 100 == 0:
            val_loss, val_aux = hybrid_forward(params, val_enc, val_dec_in, val_dec_out, val_dec_mask)
            
            val_logits = val_aux["logits"]
            val_preds = jnp.argmax(val_logits, axis=-1)
            loss_mask = (val_dec_out != tokenizer.pad_id)
            correct = (val_preds == val_dec_out)
            
            seq_correct = jnp.all(correct | ~loss_mask, axis=-1)
            em_acc = float(jnp.mean(seq_correct))
            
            valid_rotors = jnp.array(tokenizer.encode("12345"))
            valid_pos = jnp.array(tokenizer.encode(ALPHABET))
            
            r_valid = jnp.isin(val_preds[:, 0:3], valid_rotors)
            p_valid = jnp.isin(val_preds[:, 3:6], valid_pos)
            eos_valid = val_preds[:, 6] == tokenizer.eos_id
            
            is_valid_format = jnp.all(r_valid, axis=-1) & jnp.all(p_valid, axis=-1) & eos_valid
            format_acc = float(jnp.mean(is_valid_format))
            
            is_best = em_acc > ckpt_mgr.best_metric
            is_periodic = (step + 1) % 1000 == 0
            current_metrics = {"full_result_acc": em_acc, "em_acc": em_acc, "stage": curriculum_stage, "stage_step": stage_step}
            
            # if em_acc > 0.80 and curriculum_stage < 4:
            #     print("\n💾 [SYSTEM] Committing milestone weights to disk before curriculum upgrade...")
            #     ckpt_mgr.save(params, opt_state, step+1, metrics=current_metrics, is_best=True, elapsed_seconds=time.time() - start_time)
                
            #     old_stage = curriculum_stage
            #     curriculum_stage += 1
            #     print(f"🎉 CURRICULUM UPGRADE: Stage {old_stage} → Stage {curriculum_stage}!")
            #     print(f"   EM hit {em_acc*100:.1f}% on Stage {old_stage}. Resetting best_metric for new difficulty.\n")
                
            #     ckpt_mgr.best_metric = 0.0
            #     val_enc, val_dec_in, val_dec_out, val_dec_mask = generate_hybrid_enigma_batch(100, curriculum_stage)
                
            #     val_loss, val_aux = hybrid_forward(params, val_enc, val_dec_in, val_dec_out, val_dec_mask)
            #     val_preds = jnp.argmax(val_aux["logits"], axis=-1)
            #     loss_mask = (val_dec_out != tokenizer.pad_id)
            #     correct = (val_preds == val_dec_out)
            #     seq_correct = jnp.all(correct | ~loss_mask, axis=-1)
            #     em_acc = float(jnp.mean(seq_correct))
                
            #     r_valid = jnp.isin(val_preds[:, 0:3], valid_rotors)
            #     p_valid = jnp.isin(val_preds[:, 3:6], valid_pos)
            #     eos_valid = val_preds[:, 6] == tokenizer.eos_id
            #     format_acc = float(jnp.mean(jnp.all(r_valid, axis=-1) & jnp.all(p_valid, axis=-1) & eos_valid))
                
            #     opt_state = init_optimizer_state(params)
            #     stage_step = 0  
                
            #     is_best = em_acc > ckpt_mgr.best_metric
            #     current_metrics = {"full_result_acc": em_acc, "em_acc": em_acc, "stage": curriculum_stage, "stage_step": stage_step}
            if em_acc > 0.80 and curriculum_stage < 4:
                print("\n💾 [SYSTEM] Committing milestone weights to disk before curriculum upgrade...")
                ckpt_mgr.save(params, opt_state, step+1, metrics=current_metrics, is_best=True, elapsed_seconds=time.time() - start_time)
                
                old_stage = curriculum_stage
                curriculum_stage += 1
                print(f"🎉 CURRICULUM UPGRADE: Stage {old_stage} → Stage {curriculum_stage}!")
                print(f"   EM hit {em_acc*100:.1f}% on Stage {old_stage}. Resetting best_metric for new difficulty.\n")
                
                ckpt_mgr.best_metric = 0.0
                val_enc, val_dec_in, val_dec_out, val_dec_mask = generate_hybrid_enigma_batch(100, curriculum_stage)
                
                val_loss, val_aux = hybrid_forward(params, val_enc, val_dec_in, val_dec_out, val_dec_mask)
                val_preds = jnp.argmax(val_aux["logits"], axis=-1)
                loss_mask = (val_dec_out != tokenizer.pad_id)
                correct = (val_preds == val_dec_out)
                seq_correct = jnp.all(correct | ~loss_mask, axis=-1)
                em_acc = float(jnp.mean(seq_correct))
                
                r_valid = jnp.isin(val_preds[:, 0:3], valid_rotors)
                p_valid = jnp.isin(val_preds[:, 3:6], valid_pos)
                eos_valid = val_preds[:, 6] == tokenizer.eos_id
                format_acc = float(jnp.mean(jnp.all(r_valid, axis=-1) & jnp.all(p_valid, axis=-1) & eos_valid))
                
                opt_state = init_optimizer_state(params)
                stage_step = 0  
                
                # CRITICAL FIX: Do NOT evaluate `is_best` here. Force it to False so the 
                # checkpoint manager doesn't overwrite the milestone we just saved above!
                is_best = False 
                is_periodic = False
                
                current_metrics = {"full_result_acc": em_acc, "em_acc": em_acc, "stage": curriculum_stage, "stage_step": stage_step}
            print(f"Step {step+1:6d}/{config.total_steps} | Loss: {float(loss):.4f} | Val Loss: {float(val_loss):.4f} | Val Acc: {em_acc*100:.1f}% | Format Acc: {format_acc*100:.1f}% | Stage: {curriculum_stage} | lr: {current_lr:.2e}")
            auditor.log_chunk(
                chunk_idx=(step+1)//100, step=step+1, total_steps=config.total_steps,
                train_loss=float(loss), val_loss=float(val_loss), format_acc=format_acc, em_acc=em_acc,
                params=params, lr=current_lr, grads=grads, updates=grads, opt_state=opt_state,
                stage=curriculum_stage
            )
            auditor.log_event(
                step=step+1, 
                loss=float(loss), 
                val=float(val_loss), 
                em=em_acc * 100.0
            )
            should_stop, stop_msg = overfit_detector(em_acc * 100.0)
            if should_stop:
                print(f"  ⚠️ Overfitting detector patience notice triggered: {stop_msg}")
            
            grad_stats = compute_grad_telemetry(grads)
            print_vital_layer_norms(grad_stats["layer_norms"], step+1)
            
            if is_best:
                ckpt_mgr.save(params, opt_state, step+1, metrics=current_metrics, is_best=True, elapsed_seconds=time.time() - start_time)
            
            if is_periodic:
                ckpt_mgr.save(params, opt_state, step+1, metrics=current_metrics, is_best=False, elapsed_seconds=time.time() - start_time)
                
            if (step + 1) % 10000 == 0:
                auditor.log_activation_histogram("latent_slots", latent_slots)
                auditor.log_gradient_histogram("enc_wq", grads["enc_wq"])
                auditor.log_gradient_histogram("w_out", grads["w_out"])
                # Log one of the hardcoded gradients to track flow
                auditor.log_gradient_histogram("w_aux_r1", grads["w_aux_r1"])

                slots_np = np.array(jax.device_get(latent_slots))
                targets_np = np.array(jax.device_get(dec_out))
                auditor.run_memory_wiretap(slots_np, targets_np, step+1)

            if (step + 1) % 2000 == 0:
                print(auditor.diagnose_bottleneck(grads=grads))

        stage_step += 1

    print("\nTraining complete.")
    return ckpt_mgr.load_best()['params']

def run_cryptanalyst(params, num_tests=200):
    print("\n" + "="*50)
    print(f"🕵️  THE HYBRID CRYPTANALYST - {num_tests} TESTS")
    print("="*50)
    
    val_enc, val_dec_in, val_dec_out, val_dec_mask = generate_hybrid_enigma_batch(num_tests, 4) 
    val_loss, val_aux = hybrid_forward(params, val_enc, val_dec_in, val_dec_out, val_dec_mask)
    
    val_logits = val_aux["logits"]
    val_preds = jnp.argmax(val_logits, axis=-1)
    loss_mask = (val_dec_out != tokenizer.pad_id)
    correct = (val_preds == val_dec_out)
    seq_correct = jnp.all(correct | ~loss_mask, axis=-1)
    em_acc = float(jnp.mean(seq_correct)) * 100.0
    
    print(f"Teacher-Forced Exact Match on {num_tests} dynamic samples: {em_acc:.1f}%")

def run_automated_test_suite(params):
    print("\n" + "="*80)
    print("🤖 RUNNING AUTOMATED TEST SUITE (Chapter 13: Spark RTX Hybrid Cryptanalyst)")
    print("="*80)

    # 1. Battery 1: In-Distribution Curriculum Stage Evaluation (Stages 1 to 4)
    print("\n--- [Battery 1: In-Distribution Curriculum Stage Cryptanalysis] ---")
    valid_rotors = jnp.array(tokenizer.encode("12345"))
    valid_pos = jnp.array(tokenizer.encode(ALPHABET))
    for stg in [1, 2, 3, 4]:
        v_enc, v_dec_in, v_dec_out, v_dec_mask = generate_hybrid_enigma_batch(50, curriculum_stage=stg)
        v_loss, v_aux = hybrid_forward(params, v_enc, v_dec_in, v_dec_out, v_dec_mask)
        v_preds = jnp.argmax(v_aux["logits"], axis=-1)
        loss_mask = (v_dec_out != tokenizer.pad_id)
        seq_correct = jnp.all((v_preds == v_dec_out) | ~loss_mask, axis=-1)
        em_acc = float(jnp.mean(seq_correct)) * 100.0
        r_valid = jnp.isin(v_preds[:, 0:3], valid_rotors)
        p_valid = jnp.isin(v_preds[:, 3:6], valid_pos)
        eos_valid = v_preds[:, 6] == tokenizer.eos_id
        fmt_acc = float(jnp.mean(jnp.all(r_valid, axis=-1) & jnp.all(p_valid, axis=-1) & eos_valid)) * 100.0
        print(f"  Stage {stg} (N=50) | Val Loss: {float(v_loss):.4f} | Exact Match: {em_acc:5.1f}% | Valid 6-Token Format: {fmt_acc:5.1f}%")

    # 2. Battery 2: Boundary Intercepts & Autoregressive vs Teacher-Forced Decoding
    print("\n--- [Battery 2: Boundary Rotor/Position Intercepts] ---")
    v_enc, v_dec_in, v_dec_out, v_dec_mask = generate_hybrid_enigma_batch(4, curriculum_stage=1)
    _, v_aux = hybrid_forward(params, v_enc, v_dec_in, v_dec_out, v_dec_mask)
    v_preds = jnp.argmax(v_aux["logits"], axis=-1)
    for i in range(4):
        tgt_str = tokenizer.decode(v_dec_out[i, :6])
        pred_str = tokenizer.decode(v_preds[i, :6])
        mark = "✅" if pred_str == tgt_str else "⚠️"
        print(f"  {mark} Intercept #{i+1} | Target Config: '{tgt_str}' | Predicted Config: '{pred_str}'")

    # 3. Battery 3: Hardcoded Auxiliary Slot Partitioning Guard (18+18+16+4+4+4 = 64 Slots)
    print("\n--- [Battery 3: O(1) Latent Memory Bank & Hardcoded Partition Guard] ---")
    latent_slots = v_aux["latent_memory_slots"]
    expected_shape = (4, config.memory_slots, config.memory_dim)
    shape_ok = (latent_slots.shape == expected_shape)
    partition_sum = 18 + 18 + 16 + 4 + 4 + 4
    aux_shapes_ok = (
        params["w_aux_r1"].shape == (18 * config.memory_dim, config.vocab_size) and
        params["w_aux_r2"].shape == (18 * config.memory_dim, config.vocab_size) and
        params["w_aux_r3"].shape == (16 * config.memory_dim, config.vocab_size) and
        params["w_aux_p1"].shape == (4 * config.memory_dim, config.vocab_size) and
        partition_sum == config.memory_slots
    )
    print(f"  {'✅' if shape_ok else '❌'} O(1) Latent Bottleneck Shape: {latent_slots.shape} (Expected: {expected_shape})")
    print(f"  {'✅' if aux_shapes_ok else '❌'} Hardcoded Auxiliary Slot Partitions (18+18+16+4+4+4={partition_sum}): {'VERIFIED' if aux_shapes_ok else 'FAILED'}")
    print("="*80 + "\n")

def main():
    print("\n" + "="*60)
    print("🚀 CHAPTER 13: THE SPARK RTX LOCAL ENGINE (HYBRID CAUSAL)")
    print("="*60)
    
    save_dir = "checkpoints/chapter13_spark_rtx"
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
        params = train_hybrid_model(ckpt_mgr, resume_mode=None)
        run_cryptanalyst(params)
    elif choice == 'b':
        params = train_hybrid_model(ckpt_mgr, resume_mode="latest")
        run_cryptanalyst(params)
    elif choice == 'c':
        params = train_hybrid_model(ckpt_mgr, resume_mode="best")
        run_cryptanalyst(params)
    elif choice == 'd':
        print("\nLoading best checkpoint...")
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt is None:
            print("⚠️ No checkpoint found! Please train the model first.")
        else:
            print(f"✅ Loaded checkpoint (Step {ckpt.get('step', 0)}, Match: {ckpt.get('metrics', {}).get('em_acc', 0.0)*100:.1f}%)")
            run_cryptanalyst(ckpt['params'])
    elif choice == 'e':
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt is not None:
            export_path = os.path.join(save_dir, "chapter13_spark_rtx_frozen_best.npz")
            flat_params = {}
            for i, p in enumerate(jax.tree_util.tree_leaves(ckpt['params'])):
                flat_params[f"p_{i}"] = np.array(p)
            np.savez_compressed(export_path, **flat_params)
            print(f"✅ Exported frozen weights to {export_path}")
        else:
            print("❌ No checkpoint found to freeze.")
    elif choice == 'f':
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt is not None:
            params = jax.device_put(ckpt['params'])
            print(f"✅ Loaded checkpoint (Step {ckpt.get('step', 0)})")
        else:
            print("⚠️ No checkpoint found; initializing fresh parameters for structural verification...")
            params = init_hybrid_params(jax.random.PRNGKey(42))
        run_automated_test_suite(params)
    else:
        print("Invalid choice. Exiting.")

if __name__ == "__main__":
    main()
"""
Chapter 21: The Narrative Form Filler (Information Extraction)
--------------------------------------------------------------
This script demonstrates the Hybrid Latent Encoder-Decoder solving 
a complex unstructured-to-structured Information Extraction task.
"""

import jax
import jax.numpy as jnp
import optax
import numpy as np
import math
import random
import os
import time
from spark_auditor_adv import SparkAuditor, FlatTreeCheckpointManager, OverfittingDetector
from spark_llm import init_optimizer_state, apply_adamw_update, clip_grads

# ==============================================================================
# 1. CONFIGURATION & TOKENIZER
# ==============================================================================
class HybridConfig:
    vocab_size = 100       # Dynamically set by Tokenizer
    d_model = 128
    num_heads = 4
    num_enc_layers = 4
    num_dec_layers = 4
    ffn_hidden = 512
    memory_slots = 16
    memory_dim = 128
    max_enc_len = 48
    max_dec_len = 64
    batch_size = 32
    learning_rate = 3e-4   # High peak LR because small model
    total_steps = 50_000
    max_grad_norm = 10.0

config = HybridConfig()

class Tokenizer:
    def __init__(self):
        # Static scaffolding for the target
        self.static_words = [
            "The", "patient,", "is", "a", "-year-old", "individual", "born", "in", ".",
            "They", "were", "admitted", "to", "room", "for", "observation.",
            "The", "primary", "symptom", "reported", "is", ",", "and", "they", "are", 
            "currently", "under", "the", "care", "of", "Dr.",
            "Medical", "records", "indicate", "an", "allergy", "to",
            # Input mini-phrase contexts
            "patient", "age", "dr", "attending", "allergic"
        ]
        
        # The possible variable data points (expanded massively to prevent overfitting)
        self.names = ["Sarah", "Washington", "John", "Lincoln", "Adams", "Jefferson", "Madison", "Monroe", "Jackson", "Polk"]
        self.ages = [str(i) for i in range(20, 70, 5)] # 10 ages
        self.dobs = [str(i) for i in range(1950, 2000, 5)] # 10 dobs
        self.rooms = [str(i) for i in range(101, 111)] # 10 rooms
        self.symptoms = ["Fever", "Cough", "Nausea", "Fatigue", "Pain", "Dizziness", "Chills"]
        self.allergies = ["Penicillin", "Peanuts", "Latex", "Aspirin", "Dairy", "Pollen"]
        
        # Delimiters and flags
        self.flags = ["|", "N/A"]
        
        self.special_tokens = ["<PAD>", "<BOS>", "<EOS>", "<SEP>"]
        
        # Deduplicate the vocab and build dictionaries
        vocab_set = set(self.static_words + self.names + self.ages + self.dobs + 
                        self.rooms + self.symptoms + self.allergies + self.flags + self.special_tokens)
        self.vocab = sorted(list(vocab_set))
        self.str2id = {s: i for i, s in enumerate(self.vocab)}
        self.id2str = {i: s for i, s in enumerate(self.vocab)}
        
        self.pad_id = self.str2id["<PAD>"]
        self.bos_id = self.str2id["<BOS>"]
        self.eos_id = self.str2id["<EOS>"]
        self.sep_id = self.str2id["<SEP>"]

    def encode(self, words):
        return [self.str2id.get(w, self.pad_id) for w in words]

    def decode(self, ids):
        return " ".join([self.id2str.get(int(i), "") for i in ids if i not in [self.pad_id, self.bos_id, self.eos_id, self.sep_id]])

tokenizer = Tokenizer()
config.vocab_size = len(tokenizer.vocab)

# ==============================================================================
# 2. ENCODER-DECODER DATA GENERATOR
# ==============================================================================
def generate_form_batch(batch_size):
    enc_inputs, dec_inputs, dec_targets, dec_masks = [], [], [], []
    
    for _ in range(batch_size):
        # 1. Sample Data
        name = random.choice(tokenizer.names)
        age = random.choice(tokenizer.ages)
        dob = random.choice(tokenizer.dobs)
        room = random.choice(tokenizer.rooms)
        symptom = random.choice(tokenizer.symptoms)
        doctor = random.choice(tokenizer.names) # Draw from names to create ambiguity!
        allergy = random.choice(tokenizer.allergies)
        
        data_dict = {
            "name": name, "age": age, "dob": dob, "room": room, 
            "symptom": symptom, "doctor": doctor, "allergy": allergy
        }
        
        # 2. Randomly drop 1 or 2 fields
        num_drop = random.choice([0, 1, 2])
        keys = list(data_dict.keys())
        if num_drop > 0:
            dropped_keys = random.sample(keys, num_drop)
            for k in dropped_keys:
                data_dict[k] = "N/A"
        
        # 3. Build shuffled contextual input string
        # We must wrap the variables in minimal context so the Encoder can disambiguate them
        context_phrases = []
        if data_dict["name"] != "N/A": context_phrases.append(["patient", "is", data_dict["name"]])
        if data_dict["age"] != "N/A": context_phrases.append(["age", "is", data_dict["age"]])
        if data_dict["dob"] != "N/A": context_phrases.append(["born", "in", data_dict["dob"]])
        if data_dict["room"] != "N/A": context_phrases.append(["room", "is", data_dict["room"]])
        if data_dict["symptom"] != "N/A": context_phrases.append(["symptom", "is", data_dict["symptom"]])
        if data_dict["doctor"] != "N/A": context_phrases.append(["dr", data_dict["doctor"], "is", "attending"])
        if data_dict["allergy"] != "N/A": context_phrases.append(["allergic", "to", data_dict["allergy"]])
        
        random.shuffle(context_phrases)
        
        input_words = []
        for i, phrase in enumerate(context_phrases):
            input_words.extend(phrase)
            if i < len(context_phrases) - 1:
                input_words.append("|")
                
        # 4. Build rigid target paragraph
        target_words = [
            "The", "patient,", data_dict["name"], ",", "is", "a", data_dict["age"], "-year-old", "individual", "born", "in", data_dict["dob"], ".",
            "They", "were", "admitted", "to", "room", data_dict["room"], "for", "observation.",
            "The", "primary", "symptom", "reported", "is", data_dict["symptom"], ",", "and", "they", "are", "currently", "under", "the", "care", "of", "Dr.", data_dict["doctor"], ".",
            "Medical", "records", "indicate", "an", "allergy", "to", data_dict["allergy"], "."
        ]
        
        # 5. Encode Inputs and Targets
        enc_seq = tokenizer.encode(input_words)
        enc_seq = enc_seq[:config.max_enc_len] + [tokenizer.pad_id] * max(0, config.max_enc_len - len(enc_seq))
        
        dec_seq = [tokenizer.sep_id] + tokenizer.encode(target_words) + [tokenizer.eos_id]
        dec_in = dec_seq[:-1]
        dec_out = dec_seq[1:]
        
        # Strict target mask: Over-weight the dynamic variables to prevent gradient starvation
        dec_mask = []
        for word in target_words + ["<EOS>"]: 
            if word in tokenizer.names + tokenizer.ages + tokenizer.dobs + tokenizer.rooms + tokenizer.symptoms + tokenizer.allergies + tokenizer.flags:
                dec_mask.append(10) # Multiply gradient by 10
            else:
                dec_mask.append(0.5)  # Reduce static scaffolding gradient so the variables dominate the loss
                
        dec_in = dec_in[:config.max_dec_len] + [tokenizer.pad_id] * max(0, config.max_dec_len - len(dec_in))
        dec_out = dec_out[:config.max_dec_len] + [tokenizer.pad_id] * max(0, config.max_dec_len - len(dec_out))
        dec_mask = dec_mask[:config.max_dec_len] + [0] * max(0, config.max_dec_len - len(dec_mask))
        
        enc_inputs.append(enc_seq)
        dec_inputs.append(dec_in)
        dec_targets.append(dec_out)
        dec_masks.append(dec_mask)
        
    return jnp.array(enc_inputs, dtype=jnp.int32), jnp.array(dec_inputs, dtype=jnp.int32), jnp.array(dec_targets, dtype=jnp.int32), jnp.array(dec_masks, dtype=jnp.float32)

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
        
        # Aux Head for 7 Variables: [Name, Age, DOB, Room, Symptom, Doctor, Allergy]
        "w_aux": jax.random.normal(keys[11], (config.memory_slots * config.memory_dim, 7, config.vocab_size)) * (1.0 / math.sqrt(config.memory_slots * config.memory_dim)),
        "b_aux": jnp.zeros((7, config.vocab_size)),
        
        "enc_layers": [],
        "dec_layers": []
    }
    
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
        
    layer_key = keys[8]
    for _ in range(config.num_dec_layers):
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
    rms = jnp.sqrt(jnp.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return (x / rms) * scale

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
    return out.transpose((0, 2, 1, 3)).reshape(B, T_q, D)

def hybrid_forward(params, enc_inputs, dec_inputs, dec_targets, dec_masks):
    B, T_enc = enc_inputs.shape
    _, T_dec = dec_inputs.shape
    H = config.num_heads
    
    # 1. ENCODER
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
    
    # 2. LATENT BOTTLENECK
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
    
    # 3. DECODER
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
    
    loss_mask = (dec_targets != tokenizer.pad_id)
    safe_targets = jnp.where(loss_mask, dec_targets, 0)
    token_losses = optax.softmax_cross_entropy_with_integer_labels(logits=logits, labels=safe_targets)
    
    # Weighted by dec_masks
    weighted_losses = token_losses * dec_masks * loss_mask
    main_loss = jnp.sum(weighted_losses) / jnp.maximum(jnp.sum(loss_mask), 1.0)
    
    # 4. AUXILIARY LOSS HEAD
    flat_slots = updated_slots.reshape(B, -1)
    logits_aux = jnp.tensordot(flat_slots, params["w_aux"], axes=1) + params["b_aux"]
    
    # Fixed target indices in the narrative scaffold
    # Name=2, Age=6, DOB=11, Room=18, Symptom=26, Doctor=37, Allergy=45
    target_idx = jnp.array([2, 6, 11, 18, 26, 37, 45])
    aux_targets = dec_targets[:, target_idx]
    aux_weights = dec_masks[:, target_idx]
    
    aux_token_losses = optax.softmax_cross_entropy_with_integer_labels(logits=logits_aux, labels=aux_targets)
    aux_loss = jnp.sum(aux_token_losses * aux_weights) / jnp.maximum(jnp.sum(aux_weights), 1.0)
    
    total_loss = main_loss + aux_loss
    return total_loss, {"latent_memory_slots": updated_slots, "logits": logits}

# ==============================================================================
# 4. TRAINING LOOP
# ==============================================================================
def train_hybrid_model(ckpt_mgr, resume_mode=None):
    print("Initializing Form Filler (Hybrid Architecture)...")
    key = jax.random.PRNGKey(42)
    params = init_hybrid_params(key)
    opt_state = init_optimizer_state(params)
    start_step = 0
    if resume_mode in ["best", "latest"]:
        ckpt = ckpt_mgr.load_best() if resume_mode == "best" else ckpt_mgr.load_latest()
        if not ckpt:
            ckpt = ckpt_mgr.load_latest() if resume_mode == "best" else ckpt_mgr.load_best()
        if ckpt:
            params = ckpt["params"]
            opt_state = ckpt.get("opt_state", opt_state)
            start_step = int(ckpt.get("step", 0))
            print(f"✅ Resuming from step {start_step}")
    
    auditor = SparkAuditor(tokenizer=tokenizer, vocab_size=config.vocab_size, max_grad_norm=config.max_grad_norm)
    auditor.start_file_log(os.path.join(ckpt_mgr.save_dir, "chapter_15_form.log"), flush_every=10)
    overfit_detector = OverfittingDetector(patience=50, max_degradation=0.35)
    
    @jax.jit
    def train_step(params, opt_state, enc_in, dec_in, dec_out, dec_mask, lr):
        loss_val, grads = jax.value_and_grad(hybrid_forward, has_aux=True)(params, enc_in, dec_in, dec_out, dec_mask)
        loss, aux = loss_val
        grads, grad_norm = clip_grads(grads, config.max_grad_norm)
        params, opt_state = apply_adamw_update(
            params, grads, opt_state, lr=lr, b1=0.9, b2=0.98, eps=1e-8, weight_decay=0.01
        )
        return params, opt_state, loss, aux["latent_memory_slots"], grads, grad_norm

    val_enc, val_dec_in, val_dec_out, val_dec_mask = generate_form_batch(100)
    start_time = time.time()
    
    for step in range(config.total_steps):
        # SGDR Cosine Decay
        decay_ratio = min(1.0, step / config.total_steps)
        current_lr = 1e-6 + 0.5 * (config.learning_rate - 1e-6) * (1 + math.cos(math.pi * decay_ratio))

        enc_in, dec_in, dec_out, dec_mask = generate_form_batch(config.batch_size)
        params, opt_state, loss, latent_slots, grads, grad_norm = train_step(params, opt_state, enc_in, dec_in, dec_out, dec_mask, current_lr)
        
        if (step + 1) % 100 == 0:
            val_loss, val_aux = hybrid_forward(params, val_enc, val_dec_in, val_dec_out, val_dec_mask)
            
            val_logits = val_aux["logits"]
            val_preds = jnp.argmax(val_logits, axis=-1)
            loss_mask = (val_dec_out != tokenizer.pad_id)
            correct = (val_preds == val_dec_out)
            seq_correct = jnp.all(correct | ~loss_mask, axis=-1)
            em_acc = float(jnp.mean(seq_correct))
            
            print(f"Step {step+1:5d}/{config.total_steps} | Loss: {float(loss):.4f} | Val Loss: {float(val_loss):.4f} | Val Acc: {em_acc*100:.1f}% | lr: {current_lr:.2e}")
            auditor.log_event(step=step+1, loss=float(loss), val=float(val_loss), em=em_acc*100.0)
            should_stop, stop_msg = overfit_detector(em_acc * 100.0)
            if should_stop:
                print(f"  ⚠️ Overfitting detector patience notice triggered: {stop_msg}")
            auditor.log_chunk(
                chunk_idx=(step+1)//100, step=step+1, total_steps=config.total_steps,
                train_loss=float(loss), val_loss=float(val_loss), format_acc=em_acc, em_acc=em_acc,
                params=params, lr=current_lr, grads=grads, updates=grads, opt_state=opt_state
            )
            
            ckpt_metrics = {"em_acc": em_acc, "full_result_acc": em_acc}
            is_best = em_acc > ckpt_mgr.best_metric
            if is_best:
                ckpt_mgr.save(params, opt_state, step+1, metrics=ckpt_metrics, is_best=True, elapsed_seconds=time.time() - start_time)
            elif (step + 1) % 500 == 0:
                ckpt_mgr.save(params, opt_state, step+1, metrics=ckpt_metrics, is_best=False, elapsed_seconds=time.time() - start_time)

    print("\nTraining complete.")
    return ckpt_mgr.load_best()['params']

def run_auditor_eval(params):
    print("\n" + "="*70)
    print("🕵️  THE HYBRID DATA EXTRACTOR - AUTOREGRESSIVE GENERATION")
    print("="*70)
    
    val_enc, _, val_dec_out, _ = generate_form_batch(3)
    
    @jax.jit
    def infer_step(enc_in, dec_in):
        dummy_targets = jnp.zeros_like(dec_in)
        dummy_masks = jnp.zeros_like(dec_in, dtype=jnp.float32)
        _, aux = hybrid_forward(params, enc_in, dec_in, dummy_targets, dummy_masks)
        return aux["logits"]
        
    # Setup autoregressive generation buffer
    dec_seqs = np.full((3, config.max_dec_len), tokenizer.pad_id, dtype=np.int32)
    dec_seqs[:, 0] = tokenizer.sep_id
    
    print("Generating tokens autoregressively...")
    for step in range(config.max_dec_len - 1):
        logits = infer_step(val_enc, jnp.array(dec_seqs))
        next_tokens = np.argmax(logits[:, step, :], axis=-1)
        dec_seqs[:, step + 1] = next_tokens
        
        # Stop early if all sequences have generated EOS
        if np.all((dec_seqs == tokenizer.eos_id).any(axis=-1)):
            break
            
    for i in range(3):
        raw_in = tokenizer.decode(val_enc[i]).strip()
        raw_target = tokenizer.decode(val_dec_out[i]).replace(" .", ".").replace(" ,", ",")
        
        # Trim the model output at the EOS token to prevent the garbage tail
        pred_ids = dec_seqs[i].tolist()
        if tokenizer.eos_id in pred_ids:
            pred_ids = pred_ids[1:pred_ids.index(tokenizer.eos_id)] # Skip SEP
            
        raw_pred = tokenizer.decode(pred_ids).replace(" .", ".").replace(" ,", ",")
        
        print(f"\n[SAMPLE {i+1}]")
        print(f"RAW INPUT (Encoder)   : {raw_in}")
        print(f"TARGET NARRATIVE      : {raw_target}")
        print(f"MODEL GENERATED OUTPUT: {raw_pred}")

def run_automated_test_suite(params):
    print("\n" + "="*80)
    print("🤖 RUNNING AUTOMATED TEST SUITE (Chapter 15: Narrative Form Filler)")
    print("="*80)

    # 1. Battery 1: In-Distribution 7-Variable Clinical Narrative Extraction
    print("\n--- [Battery 1: In-Distribution 7-Variable Clinical Narrative Extraction] ---")
    val_enc, val_dec_in, val_dec_out, val_dec_mask = generate_form_batch(100)
    val_loss, val_aux = hybrid_forward(params, val_enc, val_dec_in, val_dec_out, val_dec_mask)
    val_preds = jnp.argmax(val_aux["logits"], axis=-1)
    loss_mask = (val_dec_out != tokenizer.pad_id)
    seq_correct = jnp.all((val_preds == val_dec_out) | ~loss_mask, axis=-1)
    em_acc = float(jnp.mean(seq_correct)) * 100.0
    target_idx = jnp.array([2, 6, 11, 18, 26, 37, 45])
    var_acc = float(jnp.mean(val_preds[:, target_idx] == val_dec_out[:, target_idx])) * 100.0
    slots = val_aux["latent_memory_slots"].reshape(val_enc.shape[0], -1)
    field_logits = jnp.tensordot(slots, params["w_aux"], axes=1) + params["b_aux"]
    field_hits = jnp.argmax(field_logits, axis=-1) == val_dec_out[:, target_idx]
    print(f"  Auxiliary head accuracy: {float(jnp.mean(field_hits)):.1%}")
    print(f"  Auxiliary seven-field exact match: {float(jnp.mean(jnp.all(field_hits, axis=1))):.1%}")
    print(f"  Validation Loss (N=100)          : {float(val_loss):.4f}")
    print(f"  7-Field Variable Slot Accuracy   : {var_acc:.1f}% (Name, Age, DOB, Room, Symptom, Doctor, Allergy)")
    print(f"  Full 47-Token Narrative Exact Match: {em_acc:.1f}%")

    # 2. Battery 2: Autoregressive Generation & Missing Field ('N/A') Disambiguation
    print("\n--- [Battery 2: Autoregressive Generation & Missing Field ('N/A') Handling] ---")
    run_auditor_eval(params)

    # 3. Battery 3: 16-Slot Latent Bottleneck & 10x Variable Masking Guard
    print("\n--- [Battery 3: 16-Slot Latent Bottleneck & 10x Variable Weighting Guard] ---")
    slots_shape = val_aux["latent_memory_slots"].shape
    slots_ok = (slots_shape == (100, config.memory_slots, config.memory_dim))
    var_weights = val_dec_mask[:, target_idx]
    weights_ok = bool(jnp.all(var_weights == 10.0))
    print(f"  {'✅' if slots_ok else '❌'} Latent Memory Bottleneck Shape: {slots_shape} (Expected: (100, 16, 128))")
    print(f"  {'✅' if weights_ok else '❌'} 10.0x Dynamic Variable Gradient Multiplier at indices [2,6,11,18,26,37,45]: {'VERIFIED' if weights_ok else 'FAILED'}")
    print("="*80 + "\n")

def main():
    print("\n" + "="*70)
    print("🚀 CHAPTER 15: LATENT FORM FILLER (INFORMATION EXTRACTION)")
    print("="*70)
    
    save_dir = "checkpoints/chapter15_form_filler"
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
        run_auditor_eval(params)
    elif choice == 'b':
        params = train_hybrid_model(ckpt_mgr, resume_mode="latest")
        run_auditor_eval(params)
    elif choice == 'c':
        params = train_hybrid_model(ckpt_mgr, resume_mode="best")
        run_auditor_eval(params)
    elif choice == 'd':
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt:
            run_auditor_eval(ckpt['params'])
        else:
            print("❌ No checkpoint found.")
    elif choice == 'e':
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt:
            export_path = os.path.join(save_dir, "chapter15_form_filler_frozen_best.npz")
            flat_params = {}
            for i, p in enumerate(jax.tree_util.tree_leaves(ckpt['params'])):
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

"""
Chapter 21: Test-Time Compute and the Visible Scratchpad
--------------------------------------------------------
This architecture scales compute over time (sequence length) rather than space (layers).
It integrates Multi-Head Latent Attention (MLA) into the Decoder to prevent KV-cache
OOM crashes, allowing the model to unroll a step-by-step cryptographic trace before 
outputting the final answer.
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
# 1. CONFIGURATION & TOKENIZER (Test-Time Compute Edition)
# ==============================================================================
class HybridConfig:
    vocab_size = 70         # Expanded for CoT tokens
    d_model = 512          
    num_heads = 8          
    num_enc_layers = 6     
    num_layers = 8          # The 8-Layer Bruiser
    ffn_hidden = 1024      
    
    # MLA Configuration
    num_kv_heads = 2
    latent_dim = 16
    
    # 80 Total Slots: 64 Storage + 16 Compute Scratchpad
    memory_slots = 80 
    memory_dim = 128
    
    max_enc_len = 256
    # Stage 1 traces top out at ~362 tokens; 1024 was wasting 87% of attention memory.
    # Bump to 640 when advancing to Stage 2, 920 for Stage 3, 1024 for Stage 4.
    max_dec_len = 1024      # Initialized for Stage 1
    
    batch_size = 8       # Increased from 6 — attention mem savings from dec_len=400 give headroom
    learning_rate = 5e-5 #1.5e-4 #3e-5   
    total_steps = 150_000   
    max_grad_norm = 5.0    # Tightened from 50: Stage 3+ had gn spikes of 40+ causing loss explosion

config = HybridConfig()

# Maximum decoder sequence length needed per curriculum stage.
# True Chain-of-Thought traces are extremely long because they explicitly unroll the Enigma algorithm.
# We limit the Bombe search space to 6 hypotheses to prevent OOM on 8GB GPUs.
STAGE_DEC_LENS = {1: 1024, 2: 2048, 3: 3072, 4: 3072}

# Peak LR scales down as the task gets harder.
# Stage 1/2 can afford aggressive LR; Stage 3/4 need gentle updates.
STAGE_LR_SCALE = {1: 1.0, 2: 0.8, 3: 0.5, 4: 0.3}

STAGE_BATCH_SIZE = {1: 8, 2: 2, 3: 1, 4: 1}

class Tokenizer:
    def __init__(self):
        chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 :|,\n-></!=[]"
        special_tokens = ["<PAD>", "<BOS>", "<EOS>", "<SEP>", "<think>", "</think>", "FAIL", "MATCH"]
        self.vocab = special_tokens + list(chars)
        self.str2id = {s: i for i, s in enumerate(self.vocab)}
        self.id2str = {i: s for i, s in enumerate(self.vocab)}
        
        self.pad_id = self.str2id["<PAD>"]
        self.bos_id = self.str2id["<BOS>"]
        self.eos_id = self.str2id["<EOS>"]
        self.sep_id = self.str2id["<SEP>"]

    def encode(self, text):
        ids = []
        i = 0
        while i < len(text):
            match_found = False
            for token in ["<think>", "</think>", "FAIL", "MATCH"]:
                if text.startswith(token, i):
                    ids.append(self.str2id[token])
                    i += len(token)
                    match_found = True
                    break
            if not match_found:
                ids.append(self.str2id.get(text[i], self.str2id["<PAD>"]))
                i += 1
        return ids

    def decode(self, ids):
        return "".join([self.id2str.get(int(i), "") for i in ids if i not in [self.pad_id, self.bos_id, self.sep_id]])

tokenizer = Tokenizer()
config.vocab_size = len(tokenizer.vocab)

# ==============================================================================
# 2. ROTARY EMBEDDINGS (RoPE) FOR MLA
# ==============================================================================
def precompute_rope_freqs(seq_len, dim, theta=10000.0):
    freqs = 1.0 / (theta ** (jnp.arange(0, dim, 2)[: (dim // 2)].astype(jnp.float32) / dim))
    t = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(t, freqs)
    cos = jnp.cos(freqs)
    sin = jnp.sin(freqs)
    cos = jnp.repeat(cos, 2, axis=-1)[None, :, None, :]
    sin = jnp.repeat(sin, 2, axis=-1)[None, :, None, :]
    return cos, sin

def apply_rope(x, cos, sin):
    x_fp32 = x.astype(jnp.float32)
    x1 = x_fp32[..., 0::2]
    x2 = x_fp32[..., 1::2]
    x_rotated = jnp.stack([-x2, x1], axis=-1).reshape(x_fp32.shape)
    return (x_fp32 * cos + x_rotated * sin).astype(x.dtype)


# ==============================================================================
# 3. TURING BOMBE DATASET GENERATOR
# ==============================================================================
def generate_hybrid_enigma_batch(batch_size, curriculum_stage=1):
    enc_inputs, dec_inputs, dec_targets, dec_masks = [], [], [], []
    
    for _ in range(batch_size):
        if curriculum_stage == 1:
            rotor_ids = [1, 2, 3]
            rotor_names = ["I", "II", "III"]
            pos_chars = ["A", "A", random.choice(ALPHABET)]
        elif curriculum_stage == 2:
            rotor_ids = [1, 2, 3]
            rotor_names = ["I", "II", "III"]
            pos_chars = ["A", random.choice(ALPHABET), random.choice(ALPHABET)]
        elif curriculum_stage == 3:
            rotor_ids = [1, 2, 3]
            rotor_names = ["I", "II", "III"]
            pos_chars = [random.choice(ALPHABET) for _ in range(3)]
        else:
            rotor_ids = random.sample([1, 2, 3, 4, 5], 3)
            rotor_names = [["I", "II", "III", "IV", "V"][i - 1] for i in rotor_ids]
            pos_chars = [random.choice(ALPHABET) for _ in range(3)]
        
        machine = EnigmaMachine(rotors=rotor_names, reflector="B", positions=pos_chars)
        plaintext = "".join(random.choices(ALPHABET, k=25))
        ciphertext = machine.encrypt_text(plaintext)
        
        crib_pairs = [f"C:{c} P:{p}" for c, p in zip(ciphertext, plaintext)]
        intercept = " | ".join(crib_pairs)
        
        # --- The Sequential Bombe Trace (True Test-Time Compute) ---
        trace = "<think> "
        
        def append_search_trace(target_pos_idx):
            search_trace = ""
            
            # To prevent GPU memory exhaustion from massive traces, we bound the Bombe's 
            # search space to 6 hypotheses per rotor (the true answer + 5 random wrong ones).
            # This teaches the model the exact same mathematical simulation logic, but
            # keeps the context length short enough to fit in standard VRAM.
            true_char = pos_chars[target_pos_idx]
            wrong_chars = [c for c in ALPHABET if c != true_char]
            search_space = random.sample(wrong_chars, 5) + [true_char]
            random.shuffle(search_space)
            
            for guess_char in search_space:
                guess_positions = list(pos_chars)
                guess_positions[target_pos_idx] = guess_char
                
                # Simulate the decryption of the plaintext to verify the hypothesis
                test_machine = EnigmaMachine(rotors=rotor_names, reflector="B", positions=guess_positions)
                
                search_trace += f"P{target_pos_idx+1}:{guess_char} "
                
                is_match = True
                for k, p_char in enumerate(plaintext):
                    c_true = ciphertext[k]
                    test_machine.step_rotors()
                    
                    # Unroll the permutation for this character
                    c = p_char
                    c = test_machine.plugboard.swap(c)
                    cot = f"{k+1}:{c}"
                    
                    c = test_machine.right_rotor.forward(c)
                    cot += f">{c}"
                    if test_machine.middle_rotor:
                        c = test_machine.middle_rotor.forward(c)
                        cot += f">{c}"
                    if test_machine.left_rotor:
                        c = test_machine.left_rotor.forward(c)
                        cot += f">{c}"
                        
                    c = test_machine.reflector.reflect(c)
                    cot += f">{c}"
                    
                    if test_machine.left_rotor:
                        c = test_machine.left_rotor.backward(c)
                        cot += f">{c}"
                    if test_machine.middle_rotor:
                        c = test_machine.middle_rotor.backward(c)
                        cot += f">{c}"
                        
                    c = test_machine.right_rotor.backward(c)
                    cot += f">{c}"
                    
                    c = test_machine.plugboard.swap(c)
                    cot += f">{c}"
                    
                    if c == c_true:
                        search_trace += f"{cot}={c_true} "
                    else:
                        search_trace += f"{cot}!{c_true} FAIL | "
                        is_match = False
                        break
                        
                if is_match:
                    search_trace += "MATCH | "
                    break
            return search_trace
        
        # 1. Search for Position 3 (Fast Rotor)
        trace += append_search_trace(2)
                
        # 2. Search for Position 2 (Middle Rotor) - Stage 2+
        if curriculum_stage > 1:
            trace += append_search_trace(1)
                    
        # 3. Search for Position 1 (Slow Rotor) - Stage 3+
        if curriculum_stage > 2:
            trace += append_search_trace(0)

        # 4. Rotors - Stage 4
        if curriculum_stage > 3:
            trace += f"R:{rotor_ids[0]}{rotor_ids[1]}{rotor_ids[2]}->MATCH | "
            
        trace += "</think> "
        
        solution = f"{rotor_ids[0]}{rotor_ids[1]}{rotor_ids[2]}{pos_chars[0]}{pos_chars[1]}{pos_chars[2]}"
        full_target_str = trace + solution
        
        enc_seq = tokenizer.encode(intercept)
        enc_seq = enc_seq[:config.max_enc_len] + [tokenizer.pad_id] * max(0, config.max_enc_len - len(enc_seq))
        
        dec_seq = [tokenizer.sep_id] + tokenizer.encode(full_target_str) + [tokenizer.eos_id]
        dec_in = dec_seq[:-1]
        dec_out = dec_seq[1:]
        
        # Dynamic weighting: Defeating the Class Imbalance Trap
        dec_mask = [0.0] * len(dec_out)
        answer_start = len(dec_out) - 7

        for i in range(len(dec_out)):
            if i >= answer_start:
                dec_mask[i] = 10.0
            else:
                token_str = tokenizer.id2str.get(dec_out[i], "")
                if token_str == "MATCH":
                    # Reduced from 25.0 → 3.0.  25x caused MATCH-spam collapse in Stage 3+
                    # because the model sees 3 MATCHes per trace and the gradient swamps
                    # the "stop MATCHing" signal.  3x still teaches the cipher logic.
                    dec_mask[i] = 3.0
                elif token_str == "FAIL":
                    # Search backward for the most recent verdict (MATCH or FAIL).
                    # If the last verdict was MATCH, this is the first FAIL in a new
                    # position search — the hardest transition to learn.  Boost to 5x
                    # so the gradient competes with the MATCH signal.
                    found_match_before = False
                    for j in range(i - 1, -1, -1):
                        prev_verdict = tokenizer.id2str.get(dec_out[j], "")
                        if prev_verdict == "MATCH":
                            found_match_before = True
                            break
                        elif prev_verdict == "FAIL":
                            break
                    dec_mask[i] = 5.0 if found_match_before else 1.0
                else:
                    dec_mask[i] = 0.5

            
        dec_in = dec_in[:config.max_dec_len] + [tokenizer.pad_id] * max(0, config.max_dec_len - len(dec_in))
        dec_out = dec_out[:config.max_dec_len] + [tokenizer.pad_id] * max(0, config.max_dec_len - len(dec_out))
        dec_mask = dec_mask[:config.max_dec_len] + [0.0] * max(0, config.max_dec_len - len(dec_mask))
        
        enc_inputs.append(enc_seq)
        dec_inputs.append(dec_in)
        dec_targets.append(dec_out)
        dec_masks.append(dec_mask)
        
    return np.array(enc_inputs, dtype=np.int32), np.array(dec_inputs, dtype=np.int32), np.array(dec_targets, dtype=np.int32), np.array(dec_masks, dtype=jnp.float32)

# ==============================================================================
# 4. TRAINING LOOP
# ==============================================================================
def train_hybrid_model(ckpt_mgr, resume_mode=None):
    print("Initializing Test-Time Compute Decoder (MLA + Gated Workspace Edition)...")
    key = jax.random.PRNGKey(42)
    WEIGHT_DECAY = 0.035
    
    global_step = 0
    if resume_mode in ["best", "latest"]:
        ckpt = ckpt_mgr.load_best() if resume_mode == "best" else ckpt_mgr.load_latest()
        if ckpt is not None:
            params = ckpt['params']
            opt_state = ckpt.get('opt_state', init_optimizer_state(params))
            global_step = ckpt.get('step', 0)
            curriculum_stage = ckpt.get('metrics', {}).get('stage', 1)
            stage_step = ckpt.get('metrics', {}).get('stage_step', 0)
            
            # Synchronize the configuration with the loaded curriculum stage
            config.batch_size = STAGE_BATCH_SIZE.get(curriculum_stage, 8)
            config.max_dec_len = STAGE_DEC_LENS.get(curriculum_stage, 1024)
            lr_scale = STAGE_LR_SCALE.get(curriculum_stage, 1.0)
            config.learning_rate = 5e-5 * lr_scale
            
            print(f"\n🚀 RESUMING FROM STAGE {curriculum_stage} (step {global_step})")
            print(f"   [cfg] batch_size:  {config.batch_size}")
            print(f"   [cfg] max_dec_len: {config.max_dec_len}")
            print(f"   [cfg] peak_lr:     {config.learning_rate:.1e}\n")

    else:
        params = init_hybrid_params(key)
        opt_state = init_optimizer_state(params)
        curriculum_stage, stage_step = 1, 0
    
    clear_streak = 0
    
    auditor = SparkAuditor(tokenizer=tokenizer, vocab_size=config.vocab_size, max_grad_norm=config.max_grad_norm)
    auditor.start_file_log(os.path.join(ckpt_mgr.save_dir, "run_log.tsv"), flush_every=10)
    overfit_detector = OverfittingDetector(patience=50, max_degradation=0.50)
    
    @jax.jit
    def accumulate_step(params, accum_grads, accum_loss, enc_in, dec_in, dec_out, dec_mask):
        loss_val, grads = jax.value_and_grad(hybrid_forward, has_aux=True)(params, enc_in, dec_in, dec_out, dec_mask)
        loss, aux = loss_val
        new_accum_grads = jax.tree_util.tree_map(lambda a, g: a + g, accum_grads, grads)
        return new_accum_grads, accum_loss + loss, aux["latent_memory_slots"]

    @jax.jit
    def apply_accumulated_update(params, opt_state, accum_grads, accum_loss, accum_steps, lr):
        avg_grads = jax.tree_util.tree_map(lambda g: g / accum_steps, accum_grads)
        avg_loss = accum_loss / accum_steps
        grads, grad_norm = clip_grads(avg_grads, config.max_grad_norm)
        params, opt_state = apply_adamw_update(params, grads, opt_state, lr=lr, b1=0.9, b2=0.98, eps=1e-8, weight_decay=WEIGHT_DECAY)
        zero_accum_grads = jax.tree_util.tree_map(jnp.zeros_like, accum_grads)
        return params, opt_state, avg_loss, grads, grad_norm, zero_accum_grads

    @jax.jit
    def val_step(params, enc_in, dec_in, dec_out, dec_mask):
        return hybrid_forward(params, enc_in, dec_in, dec_out, dec_mask)

    print(f"Generating static validation pool for Stage {curriculum_stage}...")
    VAL_SAMPLES = 40
    eval_batches = max(1, VAL_SAMPLES // config.batch_size)
    val_pool = [generate_hybrid_enigma_batch(config.batch_size, curriculum_stage) for _ in range(eval_batches)]
    start_time = time.time()
    
    accum_grads = jax.tree_util.tree_map(jnp.zeros_like, params)
    
    for step in range(global_step, config.total_steps):
        # Decay over 60k steps per stage to give the model a longer runway for harder stages
        decay_steps = 60_000 
        if stage_step < 1000:
            current_lr = 1e-5 + (config.learning_rate - 1e-5) * (stage_step / 1000)
        else:
            decay_ratio = min(1.0, (stage_step - 1000) / max(1, decay_steps - 1000))
            current_lr = 1e-6 + 0.5 * (config.learning_rate - 1e-6) * (1 + math.cos(math.pi * decay_ratio))

        accum_steps = max(1, 8 // config.batch_size)
        accum_loss = 0.0
        
        for _ in range(accum_steps):
            enc_in, dec_in, dec_out, dec_mask = generate_hybrid_enigma_batch(config.batch_size, curriculum_stage)
            accum_grads, accum_loss, latent_slots = accumulate_step(params, accum_grads, accum_loss, enc_in, dec_in, dec_out, dec_mask)
            
        params, opt_state, loss, grads, grad_norm, accum_grads = apply_accumulated_update(params, opt_state, accum_grads, accum_loss, accum_steps, current_lr)
        
        if (step + 1) % 100 == 0:   
            val_losses = []
            answer_em_accs = []
            em_accs = []
            format_accs = []
            
            for v_enc, v_dec_in, v_dec_out, v_dec_mask in val_pool:
                val_loss, val_aux = val_step(params, v_enc, v_dec_in, v_dec_out, v_dec_mask)
                val_preds = jnp.argmax(val_aux["logits"], axis=-1)
                
                # The 10.0 weight acts strictly as a marker for the 7 answer tokens
                is_answer = (v_dec_mask == 10.0)
                is_valid_token = (v_dec_mask > 0.0)
    
                # --- PRIMARY METRIC: Answer-Only Exact Match (6 final tokens) ---
                answer_correct = (val_preds == v_dec_out) | ~is_answer
                answer_em_acc = float(jnp.mean(jnp.all(answer_correct, axis=-1)))
                answer_em_accs.append(answer_em_acc)
    
                # --- SECONDARY METRIC: Critical Trace Exact Match (Weight >= 1.0) ---
                # Breaking the circle: `is_valid_token` is too strict (gets stuck on 0.1 weight punctuation noise).
                # `answer_em_acc` is too loose (Teacher Forcing Illusion).
                # We must check all logical tokens (FAIL, MATCH, answer) which have weight >= 1.0.
                is_critical_token = (v_dec_mask >= 1.0)
                correct_critical = (val_preds == v_dec_out) | ~is_critical_token
                em_acc = float(jnp.mean(jnp.all(correct_critical, axis=-1)))
                em_accs.append(em_acc)
    
                # Format Accuracy: Slice out only the answer block to check syntax
                # Use reshape(-1, 7) instead of (B, 7) — if a sequence is at a stage boundary
                # and its trace was longer than max_dec_len it may have 0 answer tokens.
                n_answer = int(jnp.sum(is_answer))
                if n_answer > 0 and n_answer % 7 == 0:
                    answer_preds = val_preds[is_answer].reshape(-1, 7)
                    valid_rotors = jnp.array(tokenizer.encode("12345"))
                    valid_pos = jnp.array(tokenizer.encode(ALPHABET))
                    r_valid = jnp.isin(answer_preds[:, 0:3], valid_rotors)
                    p_valid = jnp.isin(answer_preds[:, 3:6], valid_pos)
                    eos_valid = answer_preds[:, 6] == tokenizer.eos_id
                    format_acc = float(jnp.mean(jnp.all(r_valid, axis=-1) & jnp.all(p_valid, axis=-1) & eos_valid))
                else:
                    format_acc = 0.0
                format_accs.append(format_acc)
                val_losses.append(float(val_loss))
                
            val_loss = sum(val_losses) / len(val_losses)
            answer_em_acc = sum(answer_em_accs) / len(answer_em_accs)
            em_acc = sum(em_accs) / len(em_accs)
            format_acc = sum(format_accs) / len(format_accs)

            is_best = em_acc > ckpt_mgr.best_metric
            current_metrics = {"full_result_acc": em_acc, "em_acc": em_acc, "answer_em_acc": answer_em_acc, "stage": curriculum_stage, "stage_step": stage_step}
            
            # ==================================================================
            # CURRICULUM ADVANCEMENT & CHECKPOINTING
            # ==================================================================
            # Prevent "Teacher Forcing Illusion": Must master the FULL trace, not just the answer.
            if em_acc > 0.80:
                clear_streak += 1
            else:
                clear_streak = 0

            if clear_streak >= 3 and curriculum_stage < 4:
                auditor.info(f"\n🎉 STAGE {curriculum_stage} CLEARED! (3 Consecutive Hits). Advancing to next stage...")
                
                curriculum_stage += 1
                current_metrics["stage"] = curriculum_stage
                current_metrics["stage_step"] = 0
                
                ckpt_mgr.save(params, opt_state, step+1, metrics=current_metrics, is_best=True, elapsed_seconds=time.time() - start_time)
                
                ckpt_mgr.best_metric = 0.0
                clear_streak = 0

                # Shrink batch size for longer traces; JAX recompiles automatically.
                new_batch_size = STAGE_BATCH_SIZE.get(int(curriculum_stage), 8)
                if new_batch_size != config.batch_size:
                    auditor.info(f"   [cfg] batch_size: {config.batch_size} → {new_batch_size} (Stage {curriculum_stage})")
                    config.batch_size = new_batch_size

                # Expand max_dec_len for longer traces; JAX recompiles automatically.
                new_dec_len = STAGE_DEC_LENS.get(int(curriculum_stage), 1024)
                if new_dec_len != config.max_dec_len:
                    auditor.info(f"   [cfg] max_dec_len: {config.max_dec_len} → {new_dec_len} (Stage {curriculum_stage})")
                    config.max_dec_len = new_dec_len
                
                # Scale peak LR down for harder stages. Keep opt_state (Adam moments)
                # so the optimizer doesn't cold-start into a much harder distribution.
                lr_scale = STAGE_LR_SCALE.get(int(curriculum_stage), 0.3)
                config.learning_rate = 1.5e-4 * lr_scale
                auditor.info(f"   [cfg] peak lr: {config.learning_rate:.1e} (Stage {curriculum_stage})")
                
                print(f"Generating static validation pool for Stage {curriculum_stage}...")
                eval_batches = max(1, VAL_SAMPLES // config.batch_size)
                val_pool = [generate_hybrid_enigma_batch(config.batch_size, curriculum_stage) for _ in range(eval_batches)]
                # Do NOT reset opt_state — preserved Adam moments prevent cold-start explosion
                stage_step = 0
            elif is_best: 
                ckpt_mgr.save(params, opt_state, step+1, metrics=current_metrics, is_best=True)
            
            # Save periodic step checkpoint every 1,000 steps to prevent data loss
            if (step + 1) % 1_000 == 0:
                ckpt_mgr.save(params, opt_state, step+1, metrics=current_metrics, is_best=False)
            
            print(f"Step {step+1:5d}/{config.total_steps} | Loss: {loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {em_acc*100:.1f}% | lr: {current_lr:.2e}{' 🌟 best' if is_best else ''}")
            auditor.log_event(step=step+1, loss=float(loss), val=float(val_loss), em=float(em_acc*100))
            should_stop, stop_msg = overfit_detector(em_acc * 100.0)
            if should_stop:
                print(f"  ⚠️ Overfitting detector patience notice triggered: {stop_msg}")
            
            auditor.log_chunk(
                chunk_idx=(step+1)//100, step=step+1, total_steps=config.total_steps,
                train_loss=float(loss), val_loss=float(val_loss), format_acc=format_acc, em_acc=em_acc,
                params=params, lr=current_lr, grads=grads, updates=grads, opt_state=opt_state, stage=curriculum_stage
            )
            
            if (step + 1) % 1_000 == 0:
            # ==================================================================
            # WIRETAP & TELEMETRY HOOK (Split Frequency for Speed)
            # ==================================================================
            # 1. Text Decode: Every 100 steps (Fast)
                print(f"\n================ WIRETAP (Step {step+1}) ================")
                print(f"  Stage={curriculum_stage} | AnswerEM={answer_em_acc*100:.1f}% | TraceEM={em_acc*100:.1f}% | Fmt={format_acc*100:.1f}%")
                print(f"  TARGET: {tokenizer.decode(v_dec_out[0].tolist())}")
                print(f"  PRED:   {tokenizer.decode(val_preds[0].tolist())}")
                print("=========================================================\n")
            
            # 2. Charts & Norms: Every 10,000 steps (Heavy I/O)
            if (step + 1) % 10_000 == 0:
                print(f"\n📊 [10k Step Checkpoint] Run 'python3 chapter_20_causal_mla_2_plot.py' to view the learning curves!")
                
                print("\n--- Vital Layer Norms ---")
                layer_norms = compute_grad_telemetry(grads)["layer_norms"]
                print_vital_layer_norms(layer_norms, step+1)
                print("=========================================================\n")
                
        stage_step += 1
    return ckpt_mgr.load_best()['params']


# ==============================================================================
# 5. MLA HYBRID ARCHITECTURE (JAX)
# ==============================================================================
def init_hybrid_params(key):
    keys = jax.random.split(key, 60)
    scale = 1.0 / math.sqrt(config.d_model)
    mem_scale = 1.0 / math.sqrt(config.memory_dim)
    head_dim = config.d_model // config.num_heads
    rope_dim = head_dim // 2
    content_dim = head_dim - rope_dim
    
    params = {
        "w_token": jax.random.normal(keys[0], (config.vocab_size, config.d_model)) * scale,
        "w_pos_enc": jax.random.normal(keys[1], (config.max_enc_len, config.d_model)) * scale,
        "latent_slots": jax.random.normal(keys[3], (config.memory_slots, config.memory_dim)),
        "slot_rms": jnp.ones((config.memory_dim,)),
        "enc_layers": [],
        "dec_layers": []
    }
    
    # ---------------------------------------------------------
    # PARTITIONED ENCODER CROSS-ATTENTION (Storage + Compute)
    # ---------------------------------------------------------
    partitions = [("r1", 18), ("r2", 18), ("r3", 16), ("p1", 4), ("p2", 4), ("p3", 4), ("compute", 16)]
    key_idx = 10
    for name, size in partitions:
        params[f"enc_wq_{name}"] = jax.random.normal(keys[key_idx], (config.memory_dim, config.memory_dim)) * mem_scale
        params[f"enc_wk_{name}"] = jax.random.normal(keys[key_idx+1], (config.d_model, config.memory_dim)) * scale
        params[f"enc_wv_{name}"] = jax.random.normal(keys[key_idx+2], (config.d_model, config.memory_dim)) * scale
        params[f"enc_wo_{name}"] = jax.random.normal(keys[key_idx+3], (config.memory_dim, config.memory_dim)) * mem_scale
        key_idx += 4

    # BIAS-FREE AUXILIARY HEADS
    aux_keys = jax.random.split(keys[35], 6)
    mem_dim = config.memory_dim
    params.update({
        "w_aux_r1": jax.random.normal(aux_keys[0], (18 * mem_dim, config.vocab_size)) * (1.0 / math.sqrt(18 * mem_dim)),
        "w_aux_r2": jax.random.normal(aux_keys[1], (18 * mem_dim, config.vocab_size)) * (1.0 / math.sqrt(18 * mem_dim)),
        "w_aux_r3": jax.random.normal(aux_keys[2], (16 * mem_dim, config.vocab_size)) * (1.0 / math.sqrt(16 * mem_dim)),
        "w_aux_p1": jax.random.normal(aux_keys[3], (4 * mem_dim, config.vocab_size)) * (1.0 / math.sqrt(4 * mem_dim)),
        "w_aux_p2": jax.random.normal(aux_keys[4], (4 * mem_dim, config.vocab_size)) * (1.0 / math.sqrt(4 * mem_dim)),
        "w_aux_p3": jax.random.normal(aux_keys[5], (4 * mem_dim, config.vocab_size)) * (1.0 / math.sqrt(4 * mem_dim)),
    })
    
    # Init Encoder Layers (Standard MHA)
    enc_layer_key = keys[42]
    for _ in range(config.num_enc_layers):
        l_keys = jax.random.split(enc_layer_key, 8)  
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
        enc_layer_key = l_keys[7]
        
    # Init Decoder Layers (MLA + Gated Workspace Edition)
    layer_key = keys[45]
    for _ in range(config.num_layers):
        l_keys = jax.random.split(layer_key, 20)  
        layer = {
            # MLA Self-Attention
            "mla_q_proj": jax.random.normal(l_keys[0], (config.d_model, config.num_heads * head_dim)) * scale,
            "mla_o_proj": jax.random.normal(l_keys[1], (config.d_model, config.d_model)) * scale,
            "mla_w_ck":   jax.random.normal(l_keys[2], (config.d_model, config.latent_dim)) * scale,
            "mla_w_cv":   jax.random.normal(l_keys[3], (config.d_model, config.latent_dim)) * scale,
            "mla_w_uk":   jax.random.normal(l_keys[4], (config.latent_dim, config.num_kv_heads * content_dim)) * scale,
            "mla_w_uv":   jax.random.normal(l_keys[5], (config.latent_dim, config.num_kv_heads * head_dim)) * scale,
            "mla_w_rope": jax.random.normal(l_keys[6], (config.d_model, rope_dim)) * scale,
            "rms_self": jnp.ones((config.d_model,)),
            
            # Gated Workspace Cross-Attention
            "cross_wq_store": jax.random.normal(l_keys[7], (config.d_model, config.memory_dim)) * scale,
            "cross_wk_store": jax.random.normal(l_keys[8], (config.memory_dim, config.memory_dim)) * mem_scale,
            "cross_wv_store": jax.random.normal(l_keys[9], (config.memory_dim, config.memory_dim)) * mem_scale,
            "cross_wo_store": jax.random.normal(l_keys[10], (config.memory_dim, config.d_model)) * mem_scale,
            
            "cross_wq_comp": jax.random.normal(l_keys[11], (config.d_model, config.memory_dim)) * scale,
            "cross_wk_comp": jax.random.normal(l_keys[12], (config.memory_dim, config.memory_dim)) * mem_scale,
            "cross_wv_comp": jax.random.normal(l_keys[13], (config.memory_dim, config.memory_dim)) * mem_scale,
            "cross_wo_comp": jax.random.normal(l_keys[14], (config.memory_dim, config.d_model)) * mem_scale,
            
            "gate_w": jax.random.normal(l_keys[15], (config.d_model, 1)) * scale,
            "rms_cross": jnp.ones((config.d_model,)),
            
            # FFN
            "ff_gate": jax.random.normal(l_keys[16], (config.d_model, config.ffn_hidden)) * scale,
            "ff_up":   jax.random.normal(l_keys[17], (config.d_model, config.ffn_hidden)) * scale,
            "ff_down": jax.random.normal(l_keys[18], (config.ffn_hidden, config.d_model)) * (1.0 / math.sqrt(config.ffn_hidden)),
            "rms_ff": jnp.ones((config.d_model,)),
        }
        params["dec_layers"].append(layer)
        layer_key = l_keys[19]
        
    params["w_out"] = jax.random.normal(keys[49], (config.d_model, config.vocab_size)) * scale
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

def multi_head_attention_mha(q_in, k_in, v_in, num_heads, mask=None, mask_type="pad"):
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
    head_dim = config.d_model // config.num_heads
    rope_dim = head_dim // 2
    content_dim = head_dim - rope_dim
    
    # ----------------- PHASE 1: ENCODER -----------------
    enc_x = params["w_token"][enc_inputs] + params["w_pos_enc"][jnp.arange(T_enc)]
    enc_pad_mask = (enc_inputs == tokenizer.pad_id)
    enc_self_mask = enc_pad_mask[:, None, :] | enc_pad_mask[:, :, None]
    
    for layer in params["enc_layers"]:
        normed = rms_norm(enc_x, layer["rms_self"])
        q_self = jnp.dot(normed, layer["self_wq"])
        k_self = jnp.dot(normed, layer["self_wk"])
        v_self = jnp.dot(normed, layer["self_wv"])
        attn_self = multi_head_attention_mha(q_self, k_self, v_self, H, enc_self_mask, "pad")
        enc_x = enc_x + jnp.dot(attn_self, layer["self_wo"])
        normed = rms_norm(enc_x, layer["rms_ff"])
        enc_x = enc_x + apply_swiglu(normed, layer["ff_gate"], layer["ff_up"], layer["ff_down"])
        
    # ----------------- PHASE 1.5: MEMORY BOTTLENECK -----------------
    slots = jnp.broadcast_to(params["latent_slots"][None], (B, config.memory_slots, config.memory_dim))
    enc_cross_mask = (enc_inputs == tokenizer.pad_id)[:, None, :]
    
    partition_specs = [
        ("r1", 0, 18), ("r2", 18, 36), ("r3", 36, 52),
        ("p1", 52, 56), ("p2", 56, 60), ("p3", 60, 64),
        ("compute", 64, 80)
    ]
    
    updated_partitions = []
    for name, start, end in partition_specs:
        part_slots = slots[:, start:end, :]
        part_latent = params["latent_slots"][start:end][None, :, :]
        
        # Hoist redundant K/V projections out of the recurrent loop!
        k_enc = jnp.dot(enc_x, params[f"enc_wk_{name}"])        
        v_enc = jnp.dot(enc_x, params[f"enc_wv_{name}"])        
        
        for _ in range(4):
            normed_slots = rms_norm(part_slots, params["slot_rms"])
            q_enc = jnp.dot(normed_slots, params[f"enc_wq_{name}"]) + part_latent
            attn_enc = multi_head_attention_mha(q_enc, k_enc, v_enc, H, enc_cross_mask, "pad")
            part_slots = part_slots + jnp.dot(attn_enc, params[f"enc_wo_{name}"])
        updated_part = rms_norm(part_slots, params["slot_rms"]) + part_latent
        updated_partitions.append(updated_part)
        
    updated_slots = jnp.concatenate(updated_partitions, axis=1) 
    updated_storage = updated_slots[:, 0:64, :]
    updated_compute = updated_slots[:, 64:80, :]

    # ----------------- PHASE 2: MLA DECODER -----------------
    dec_x = params["w_token"][dec_inputs]
    cos_full, sin_full = precompute_rope_freqs(T_dec, head_dim)
    
    cos_q = cos_full[:, :T_dec, :, :]
    sin_q = sin_full[:, :T_dec, :, :]
    cos_kr = cos_full[:, :T_dec, :, :rope_dim]
    sin_kr = sin_full[:, :T_dec, :, :rope_dim]
    
    idxs = jnp.arange(T_dec)
    causal_mask = (idxs[:, None] >= idxs[None, :])[None, :, :]
    
    for layer in params["dec_layers"]:
        normed = rms_norm(dec_x, layer["rms_self"])
        
        # 1. MLA Q Projection & RoPE
        q = jnp.dot(normed, layer["mla_q_proj"]).reshape(B, T_dec, H, head_dim)
        q = apply_rope(q, cos_q, sin_q)
        
        # 2. MLA Content Compress
        c_k = jnp.dot(normed, layer["mla_w_ck"])
        c_v = jnp.dot(normed, layer["mla_w_cv"])
        
        # 3. MLA RoPE Decoupling
        k_rope = jnp.dot(normed, layer["mla_w_rope"])[:, :, None, :]
        k_rope = apply_rope(k_rope, cos_kr, sin_kr).squeeze(2)
        
        # 4. MLA Decompress & Concat
        k_content = jnp.dot(c_k, layer["mla_w_uk"]).reshape(B, T_dec, config.num_kv_heads, content_dim)
        v_full = jnp.dot(c_v, layer["mla_w_uv"]).reshape(B, T_dec, config.num_kv_heads, head_dim)
        k_rope_full = jnp.broadcast_to(k_rope[:, :, None, :], (B, T_dec, config.num_kv_heads, rope_dim))
        k_full = jnp.concatenate([k_content, k_rope_full], axis=-1)
        
        k_rep = jnp.repeat(k_full, H // config.num_kv_heads, axis=2)
        v_rep = jnp.repeat(v_full, H // config.num_kv_heads, axis=2)
        
        # MLA Flash-Style Attention
        attn_self = jax.nn.dot_product_attention(query=q, key=k_rep, value=v_rep, mask=causal_mask[None, ...], is_causal=False, implementation='xla')
        dec_x = dec_x + jnp.dot(attn_self.reshape(B, T_dec, config.d_model), layer["mla_o_proj"])
        
        # Gated Workspace Cross-Attention
        normed = rms_norm(dec_x, layer["rms_cross"])
        
        q_store = jnp.dot(normed, layer["cross_wq_store"])
        k_store = jnp.dot(updated_storage, layer["cross_wk_store"])
        v_store = jnp.dot(updated_storage, layer["cross_wv_store"])
        proj_store = jnp.dot(multi_head_attention_mha(q_store, k_store, v_store, H, mask=None), layer["cross_wo_store"])
        
        q_comp = jnp.dot(normed, layer["cross_wq_comp"])
        k_comp = jnp.dot(updated_compute, layer["cross_wk_comp"])
        v_comp = jnp.dot(updated_compute, layer["cross_wv_comp"])
        proj_comp = jnp.dot(multi_head_attention_mha(q_comp, k_comp, v_comp, H, mask=None), layer["cross_wo_comp"])
        
        gate = jax.nn.sigmoid(jnp.dot(normed, layer["gate_w"])) 
        gated_cross = gate * proj_comp + (1.0 - gate) * proj_store
        dec_x = dec_x + gated_cross
        
        normed = rms_norm(dec_x, layer["rms_ff"])
        dec_x = dec_x + apply_swiglu(normed, layer["ff_gate"], layer["ff_up"], layer["ff_down"])
        
    dec_x = rms_norm(dec_x, params["rms_out"])
    logits = jnp.dot(dec_x, params["w_out"]) + params["b_out"]
    
    loss_mask = (dec_targets != tokenizer.pad_id)
    safe_targets = jnp.where(loss_mask, dec_targets, 0)
    token_losses = optax.softmax_cross_entropy_with_integer_labels(logits=logits.astype(jnp.float32), labels=safe_targets)
    
    # # Weight all valid tokens equally for the loss, ignoring the 10.0 marker
    # mask_weights = jnp.where(dec_masks > 0, 1.0, 0.0)
    # main_loss = jnp.sum(token_losses * mask_weights * loss_mask) / jnp.maximum(jnp.sum(loss_mask * mask_weights), 1.0)
    # Use dec_masks directly to preserve the 10.0 weighting on the answer block
    weighted_token_losses = token_losses * dec_masks * loss_mask
    main_loss = jnp.sum(weighted_token_losses) / jnp.maximum(jnp.sum(dec_masks * loss_mask), 1.0)
    
    # ----------------- PHASE 3: AUXILIARY LOSS -----------------
    slots_r1 = updated_slots[:, 0:18, :].reshape(B, -1)
    slots_r2 = updated_slots[:, 18:36, :].reshape(B, -1)
    slots_r3 = updated_slots[:, 36:52, :].reshape(B, -1)
    slots_p1 = updated_slots[:, 52:56, :].reshape(B, -1)
    slots_p2 = updated_slots[:, 56:60, :].reshape(B, -1)
    slots_p3 = updated_slots[:, 60:64, :].reshape(B, -1)
    
    logits_aux = jnp.stack([
        jnp.dot(slots_r1, params["w_aux_r1"]), jnp.dot(slots_r2, params["w_aux_r2"]),
        jnp.dot(slots_r3, params["w_aux_r3"]), jnp.dot(slots_p1, params["w_aux_p1"]),
        jnp.dot(slots_p2, params["w_aux_p2"]), jnp.dot(slots_p3, params["w_aux_p3"])
    ], axis=1).astype(jnp.float32)
    
    # FIX: Dynamically locate the 6 answer tokens using the 10.0 mask marker
    # Find the starting index of the answer block for each sequence in the batch
    answer_starts = jnp.argmax(dec_masks == 10.0, axis=1) 
    
    # Use vmap and dynamic_slice to extract exactly the 6 answer characters
    def extract_answer(target, start):
        return jax.lax.dynamic_slice(target, (start,), (6,))
    
    answer_targets = jax.vmap(extract_answer)(dec_targets, answer_starts)
    
    # Calculate auxiliary loss on the true answer tokens
    aux_loss = jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits=logits_aux, labels=answer_targets))
    
    return main_loss + 2.0 * aux_loss, {"latent_memory_slots": updated_slots, "logits": logits}


def interactive_inference(ckpt_mgr):
    """Autoregressive inference with the visible scratchpad model."""
    print("\n🔮 Interactive Inference Mode (Chapter 15: Visible Scratchpad)")
    print("=" * 60)
    print("  Note: Each token requires a full forward pass (no KV cache).")
    print("  Expect ~1-3 minutes per example depending on stage.\n")

    ckpt = ckpt_mgr.load_best()
    if ckpt is None:
        print("❌ No checkpoint found. Train the model first.")
        return

    params = ckpt['params']
    loaded_stage = int(ckpt.get('metrics', {}).get('stage', 1))
    print(f"   Loaded checkpoint: step={ckpt['step']}, stage={loaded_stage}")

    @jax.jit
    def infer_step(params, enc_in, dec_in):
        dummy_targets = jnp.zeros_like(dec_in)
        dummy_masks = jnp.zeros(dec_in.shape, dtype=jnp.float32)
        _, aux = hybrid_forward(params, enc_in, dec_in, dummy_targets, dummy_masks)
        return aux["logits"]

    while True:
        stage_str = input(f"\nCurriculum stage (1-{loaded_stage}, or 'q' to quit): ").strip()
        if stage_str.lower() == 'q':
            break
        stage = int(stage_str) if stage_str in ['1','2','3','4'] else loaded_stage
        stage = min(stage, loaded_stage)

        config.max_dec_len = STAGE_DEC_LENS.get(stage, 1024)
        max_len = config.max_dec_len

        # Generate a random test case
        enc_in, _, dec_out_gt, _ = generate_hybrid_enigma_batch(1, stage)
        gt_text = tokenizer.decode(dec_out_gt[0].tolist())

        print(f"\n  Generating (max {max_len} tokens, Stage {stage})...")

        # Autoregressive decode — no KV cache, full forward pass per token
        generated = [tokenizer.sep_id]
        enc_jnp = jnp.array(enc_in)

        for _ in range(max_len - 1):
            dec_input = generated + [tokenizer.pad_id] * (max_len - len(generated))
            dec_input = jnp.array([dec_input[:max_len]], dtype=jnp.int32)

            logits = infer_step(params, enc_jnp, dec_input)
            next_token = int(jnp.argmax(logits[0, len(generated) - 1]))
            generated.append(next_token)

            if next_token == tokenizer.eos_id:
                break

            if len(generated) % 50 == 0:
                print(f"    ... {len(generated)}/{max_len} tokens", flush=True)

        # Strip EOS for clean display
        display = [tok for tok in generated if tok != tokenizer.eos_id]
        pred_text = tokenizer.decode(display)

        print(f"\n  TARGET:     {gt_text}")
        print(f"  GENERATED:  {pred_text}")
        print(f"  ({len(generated)} tokens generated)")

        # Compare answer portion (last 6 chars before EOS)
        gt_clean = gt_text.replace('<EOS>', '').strip()
        pred_clean = pred_text.strip()
        gt_answer = gt_clean[-6:] if len(gt_clean) >= 6 else gt_clean
        pred_answer = pred_clean[-6:] if len(pred_clean) >= 6 else pred_clean

        match = "✅ CORRECT" if gt_answer == pred_answer else "❌ WRONG"
        print(f"  ANSWER CHECK: expected={gt_answer} got={pred_answer} {match}")


def run_automated_test_suite(params):
    print("\n" + "="*80)
    print("🤖 RUNNING AUTOMATED TEST SUITE (Chapter 15: Visible Scratchpad & Test-Time Compute)")
    print("="*80)

    config.max_dec_len = STAGE_DEC_LENS[1]
    # 1. Battery 1: In-Distribution Stage 1 Bombe Hypothesis Search Evaluation
    print("\n--- [Battery 1: In-Distribution Bombe Hypothesis Search & Trace Evaluation] ---")
    v_enc, v_dec_in, v_dec_out, v_dec_mask = generate_hybrid_enigma_batch(8, curriculum_stage=1)
    val_loss, val_aux = hybrid_forward(params, v_enc, v_dec_in, v_dec_out, v_dec_mask)
    val_preds = jnp.argmax(val_aux["logits"], axis=-1)
    is_answer = (v_dec_mask == 10.0)
    is_critical = (v_dec_mask >= 1.0)
    answer_em = float(jnp.mean(jnp.all((val_preds == v_dec_out) | ~is_answer, axis=-1))) * 100.0
    trace_em = float(jnp.mean(jnp.all((val_preds == v_dec_out) | ~is_critical, axis=-1))) * 100.0
    crit_tok_acc = float(jnp.sum((val_preds == v_dec_out) & is_critical) / jnp.maximum(1.0, jnp.sum(is_critical))) * 100.0
    print(f"  Stage 1 Validation Loss          : {float(val_loss):.4f}")
    print(f"  Critical Verdict Token Accuracy  : {crit_tok_acc:.1f}% (FAIL / MATCH / 6-char Answer)")
    print(f"  Answer-Only Exact Match (N=8)    : {answer_em:.1f}%")
    print(f"  Full Critical Trace Exact Match  : {trace_em:.1f}%")

    # 2. Battery 2: Boundary Hypothesis Verdicts (FAIL -> MATCH Transition Inspection)
    print("\n--- [Battery 2: Bombe Search Trace & Verdict Inspection] ---")
    for i in range(min(3, v_dec_out.shape[0])):
        gt_str = tokenizer.decode(v_dec_out[i].tolist()).replace("<EOS>", "").strip()
        pr_str = tokenizer.decode(val_preds[i].tolist()).replace("<EOS>", "").strip()
        gt_ans = gt_str[-6:] if len(gt_str) >= 6 else gt_str
        pr_ans = pr_str[-6:] if len(pr_str) >= 6 else pr_str
        has_think = ("<think>" in pr_str and "</think>" in pr_str)
        mark = "✅" if gt_ans == pr_ans else "⚠️"
        print(f"  {mark} Trace #{i+1} | Target Answer: '{gt_ans}' | Pred Answer: '{pr_ans}' | CoT Tags: {'Valid' if has_think else 'Partial'}")

    # 3. Battery 3: 80-Slot Gated Workspace (64 Storage + 16 Compute) & Class-Imbalance Mask Guard
    print("\n--- [Battery 3: 80-Slot Gated Workspace & Class-Imbalance Weighting Guard] ---")
    slots_out = val_aux["latent_memory_slots"]
    slots_ok = (slots_out.shape == (8, 80, 128))
    ans_tokens_per_seq = float(jnp.sum(is_answer) / v_dec_mask.shape[0])
    mask_ok = (6.5 <= ans_tokens_per_seq <= 7.5)
    print(f"  {'✅' if slots_ok else '❌'} Gated Workspace Memory Shape (64 Storage + 16 Compute): {slots_out.shape}")
    print(f"  {'✅' if mask_ok else '❌'} Answer Block 10.0x Weight Marker Guard: avg {ans_tokens_per_seq:.1f} answer tokens/seq")
    stage1_pass = (crit_tok_acc >= 85.0) and slots_ok and mask_ok
    print(f"\n  OVERALL RESULT: {'PASS (Stage 1 Verdict & Architecture Invariants Verified)' if stage1_pass else 'FAIL'}")
    print("="*80 + "\n")


def main():
    print("\n" + "="*60)
    print("🚀 CHAPTER 21: TEST-TIME COMPUTE & THE VISIBLE SCRATCHPAD")
    print("="*60)
    ckpt_mgr = FlatTreeCheckpointManager("checkpoints/chapter15_visible_scratchpad", max_checkpoints=3)

    print("Select an option:")
    print("  [a] Train a fresh model from scratch")
    print("  [b] Resume training from the latest checkpoint (fallback to best)")
    print("  [c] Resume training from the overall best checkpoint (fallback to latest)")
    print("  [d] Run interactive inference mode only")
    print("  [e] Freeze best checkpoint parameter states to npz format")
    print("  [f] Run automated test suite (in-distribution + edge cases)")

    choice = input("\nEnter choice (a/b/c/d/e/f) [default: b]: ").strip().lower() or "b"
    if choice == "a":
        train_hybrid_model(ckpt_mgr, resume_mode=None)
    elif choice == "b":
        train_hybrid_model(ckpt_mgr, resume_mode="latest")
    elif choice == "c":
        train_hybrid_model(ckpt_mgr, resume_mode="best")
    elif choice == "d":
        interactive_inference(ckpt_mgr)
    elif choice == "e":
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt:
            export_path = os.path.join(ckpt_mgr.save_dir, "chapter15_visible_scratchpad_frozen_best.npz")
            flat_params = {}
            for i, p in enumerate(jax.tree_util.tree_leaves(ckpt["params"])):
                flat_params[f"p_{i}"] = np.array(p)
            np.savez_compressed(export_path, **flat_params)
            print(f"✅ Exported frozen weights to {export_path}")
        else:
            print("❌ No checkpoint found to freeze.")
    elif choice == "f":
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt:
            params = jax.device_put(ckpt["params"])
            print(f"✅ Loaded checkpoint from step {ckpt.get('step', 'unknown')}")
        else:
            print("⚠️ No checkpoint found; initializing fresh parameters for structural verification...")
            params = init_hybrid_params(jax.random.PRNGKey(42))
        run_automated_test_suite(params)

if __name__ == "__main__":
    main()
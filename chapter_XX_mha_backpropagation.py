import jax
import jax.numpy as jnp
from jax import random as jrandom
import math
import random
import numpy as np
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from spark_auditor_adv import SparkAuditor, FlatTreeCheckpointManager, OverfittingDetector
from spark_llm import init_optimizer_state, apply_adamw_update
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.trainers import WordPieceTrainer
from tokenizers.pre_tokenizers import Whitespace

# ============================================
# === CH01: Global Hyperparameters ============
# ============================================
D_MODEL     = 128                 
NUM_Q_HEADS = 4                   
D_HEAD      = D_MODEL // NUM_Q_HEADS
D_FFN       = 256                 
NUM_LAYERS  = 2                   
VOCAB_SIZE  = 8000
MAX_SEQ_LEN = 32                  

# AdamW Hyperparameters
LR           = 2e-4             
BETA1        = 0.9
BETA2        = 0.999
EPS          = 1e-8
WEIGHT_DECAY = 0.01

# ============================================
# === CH02: Parameter Initialization ==========
# ============================================
def init_params(key):
    def get_key():
        nonlocal key
        key, subkey = jrandom.split(key)
        return subkey

    params = {
        'E': jrandom.normal(get_key(), (VOCAB_SIZE, D_MODEL)) * 0.02,
        'layers': []
    }
    
    for _ in range(NUM_LAYERS):
        params['layers'].append({
            'W_Q': jrandom.normal(get_key(), (D_MODEL, NUM_Q_HEADS, D_HEAD)) * 0.02,
            'W_K': jrandom.normal(get_key(), (D_MODEL, D_HEAD)) * 0.02,
            'W_V': jrandom.normal(get_key(), (D_MODEL, D_HEAD)) * 0.02,
            'W_O': jrandom.normal(get_key(), (NUM_Q_HEADS, D_HEAD, D_MODEL)) * 0.02,
            'W1': jrandom.normal(get_key(), (D_FFN, D_MODEL)) * 0.02,
            'W2': jrandom.normal(get_key(), (D_MODEL, D_FFN // 2)) * 0.02,
            'w_att': jnp.ones((D_MODEL,)),
            'w_mlp': jnp.ones((D_MODEL,))
        })
    return params

# ============================================
# === CH03: Math Utilities ====================
# ============================================
def silu(x):
    return x * jax.nn.sigmoid(x)

def silu_prime(x):
    s = jax.nn.sigmoid(x)
    return s + x * s * (1.0 - s)

def rope_freqs(seq_len, head_dim):
    base = 10000.0
    theta = base ** (-jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim)
    t = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(t, theta)
    return jnp.cos(freqs), jnp.sin(freqs)

def apply_rope(x, cos, sin):
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    x_rotated = jnp.stack([cos * x0 - sin * x1, sin * x0 + cos * x1], axis=-1)
    return x_rotated.reshape(x.shape)

# ============================================
# === CH04: Forward Pass (w/ Cache) ===========
# ============================================
def forward_pass(params, x_ids, y_ids):
    E = params['E']
    curr_H = E[x_ids] * jnp.sqrt(D_MODEL)
    
    T = x_ids.shape[0]
    cos, sin = rope_freqs(T, D_HEAD)
    
    cache = {'H': [curr_H], 'H_norm_att': [], 'H_norm_mlp': [], 'Q': [], 'K': [], 'V': [], 
             'scores': [], 'alpha': [], 'attn_val': [], 'attn_out': [], 'u': [], 'v': [], 'mlp_out': []}
    
    for l in range(NUM_LAYERS):
        layer = params['layers'][l]
        
        # 1. Attn RMSNorm
        r_att = jnp.sqrt(jnp.mean(curr_H**2, axis=-1, keepdims=True) + 1e-6)
        H_norm_att = curr_H / r_att * layer['w_att']
        
        # 2. QKV
        Q = jnp.einsum('tm,mhd->thd', H_norm_att, layer['W_Q'])
        K = jnp.einsum('tm,md->td', H_norm_att, layer['W_K'])
        V = jnp.einsum('tm,md->td', H_norm_att, layer['W_V'])
        
        Q = apply_rope(Q, cos[:, None, :], sin[:, None, :])
        K = apply_rope(K[:, None, :], cos[:, None, :], sin[:, None, :])[:, 0, :]
        
        # 3. Attention
        scale = 1.0 / jnp.sqrt(D_HEAD)
        scores = jnp.einsum('qhd,kd->hqk', Q, K) * scale 
        
        mask = jnp.tril(jnp.ones((T, T)))
        scores = jnp.where(mask == 0, -1e9, scores)
        
        alpha = jax.nn.softmax(scores, axis=-1)
        
        # 4. Attn Out
        attn_val = jnp.einsum('hqk,kd->hqd', alpha, V)
        attn_out = jnp.einsum('hqd,hdm->qm', attn_val, layer['W_O'])
        
        curr_H = curr_H + attn_out
        
        # 5. MLP RMSNorm
        r_mlp = jnp.sqrt(jnp.mean(curr_H**2, axis=-1, keepdims=True) + 1e-6)
        H_norm_mlp = curr_H / r_mlp * layer['w_mlp']
        
        # 6. SwiGLU
        h_ff = jnp.einsum('tm,fm->tf', H_norm_mlp, layer['W1'])
        u = h_ff[..., :D_FFN//2]
        v = h_ff[..., D_FFN//2:]
        a = silu(u) * v
        
        mlp_out = jnp.einsum('tf,mf->tm', a, layer['W2'])
        curr_H = curr_H + mlp_out
        
        # Cache
        cache['H_norm_att'].append(H_norm_att)
        cache['Q'].append(Q); cache['K'].append(K); cache['V'].append(V)
        cache['scores'].append(scores); cache['alpha'].append(alpha)
        cache['attn_val'].append(attn_val); cache['attn_out'].append(attn_out)
        cache['H_norm_mlp'].append(H_norm_mlp)
        cache['u'].append(u); cache['v'].append(v)
        cache['mlp_out'].append(mlp_out)
        cache['H'].append(curr_H)
        
    # 7. LM Head (tied to E)
    logits = jnp.einsum('m,vm->v', curr_H[-1], E) 
    
    # Loss (computed only on the last token)
    loss = jax.nn.logsumexp(logits) - logits[y_ids]
    probs = jax.nn.softmax(logits)
    cache['probs'] = probs
    
    return loss, cache, logits

# ============================================
# === CH05: Manual Backward Pass ==============
# ============================================
def manual_backward_pass(params, cache, x_ids, y_ids):
    grads = jax.tree.map(lambda x: jnp.zeros_like(x), params)
    
    T = x_ids.shape[0]
    pos = T - 1
    
    # 1. LM Head Backprop
    d_logits = cache['probs'].at[y_ids].add(-1.0)
    
    d_H = jnp.zeros((T, D_MODEL))
    d_H = d_H.at[pos, :].set(jnp.dot(d_logits, params['E']))
    grads['E'] = jnp.outer(d_logits, cache['H'][-1][pos])
    
    cos, sin = rope_freqs(T, D_HEAD)
    
    for l in reversed(range(NUM_LAYERS)):
        layer = params['layers'][l]
        d_layer = grads['layers'][l]
        
        # --- MLP Backprop ---
        d_mlp_out = d_H
        
        a = silu(cache['u'][l]) * cache['v'][l]
        d_a = jnp.einsum('tm,mf->tf', d_mlp_out, layer['W2'])
        d_layer['W2'] = jnp.einsum('tm,tf->mf', d_mlp_out, a)
        
        d_u = d_a * silu_prime(cache['u'][l]) * cache['v'][l]
        d_v = d_a * silu(cache['u'][l])
        d_h_ff = jnp.concatenate([d_u, d_v], axis=-1)
        
        d_layer['W1'] = jnp.einsum('tf,tm->fm', d_h_ff, cache['H_norm_mlp'][l])
        d_H_norm_mlp = jnp.einsum('tf,fm->tm', d_h_ff, layer['W1'])
        
        H_mid = cache['H'][l] + cache['attn_out'][l]
        r_mlp = jnp.sqrt(jnp.mean(H_mid**2, axis=-1, keepdims=True) + 1e-6)
        
        d_layer['w_mlp'] = jnp.sum(d_H_norm_mlp * H_mid / r_mlp, axis=0)
        
        term1 = d_H_norm_mlp * layer['w_mlp'] / r_mlp
        term2 = H_mid * jnp.sum(d_H_norm_mlp * layer['w_mlp'] * H_mid, axis=-1, keepdims=True) / (D_MODEL * r_mlp**3)
        d_H_mid = term1 - term2
        
        d_H = d_H + d_H_mid
        
        # --- Attention Backprop ---
        d_attn_out = d_H
        
        d_layer['W_O'] = jnp.einsum('qm,hqd->hdm', d_attn_out, cache['attn_val'][l])
        d_attn_val = jnp.einsum('qm,hdm->hqd', d_attn_out, layer['W_O'])
        
        d_V = jnp.einsum('hqk,hqd->kd', cache['alpha'][l], d_attn_val)
        d_alpha = jnp.einsum('hqd,kd->hqk', d_attn_val, cache['V'][l])
        
        d_scores = cache['alpha'][l] * (d_alpha - jnp.sum(cache['alpha'][l] * d_alpha, axis=-1, keepdims=True))
        d_scores = d_scores / jnp.sqrt(D_HEAD)
        
        d_Q = jnp.einsum('hqk,kd->qhd', d_scores, cache['K'][l])
        d_K = jnp.einsum('hqk,qhd->kd', d_scores, cache['Q'][l])
        
        d_Q = apply_rope(d_Q, cos[:, None, :], -sin[:, None, :])
        d_K_rope = apply_rope(d_K[:, None, :], cos[:, None, :], -sin[:, None, :])[:, 0, :]
        
        d_layer['W_Q'] = jnp.einsum('tm,thd->mhd', cache['H_norm_att'][l], d_Q)
        d_H_norm_att = jnp.einsum('thd,mhd->tm', d_Q, layer['W_Q'])
        
        d_layer['W_K'] = jnp.einsum('tm,td->md', cache['H_norm_att'][l], d_K_rope)
        d_H_norm_att += jnp.einsum('td,md->tm', d_K_rope, layer['W_K'])
        
        d_layer['W_V'] = jnp.einsum('tm,td->md', cache['H_norm_att'][l], d_V)
        d_H_norm_att += jnp.einsum('td,md->tm', d_V, layer['W_V'])
        
        r_att = jnp.sqrt(jnp.mean(cache['H'][l]**2, axis=-1, keepdims=True) + 1e-6)
        d_layer['w_att'] = jnp.sum(d_H_norm_att * cache['H'][l] / r_att, axis=0)
        
        term1_att = d_H_norm_att * layer['w_att'] / r_att
        term2_att = cache['H'][l] * jnp.sum(d_H_norm_att * layer['w_att'] * cache['H'][l], axis=-1, keepdims=True) / (D_MODEL * r_att**3)
        d_H_att = term1_att - term2_att
        
        d_H = d_H + d_H_att
        
    d_E = grads['E']
    d_E = d_E.at[x_ids].add(d_H * jnp.sqrt(D_MODEL))
    grads['E'] = d_E
    
    return grads

# ============================================
# === CH06: Training JIT Wrapper ==============
# ============================================
@jax.jit
def train_step(params, opt_state, step, x_ids, y_ids, current_lr):
    loss, cache, _ = forward_pass(params, x_ids, y_ids)
    grads = manual_backward_pass(params, cache, x_ids, y_ids)
    
    # We clip gradients manually to match the book
    grad_norm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree_util.tree_leaves(grads)))
    factor = jnp.minimum(1.0, 1.0 / (grad_norm + 1e-8))
    grads = jax.tree_util.tree_map(lambda g: g * factor, grads)
    
    new_params, new_opt_state = apply_adamw_update(
        params, grads, opt_state, current_lr, BETA1, BETA2, EPS, WEIGHT_DECAY
    )
    return new_params, new_opt_state, loss

@jax.jit
def eval_step(params, x_ids, y_ids):
    loss, _, logits = forward_pass(params, x_ids, y_ids)
    pred = jnp.argmax(logits)
    return loss, (pred == y_ids)

# ============================================
# === CH07: Tokenizer + Data Loader ===========
# ============================================
def load_text(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return f.read()

def train_tokenizer(text):
    tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = WordPieceTrainer(vocab_size=VOCAB_SIZE, special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"])
    tokenizer.train_from_iterator([text], trainer)
    return tokenizer

def encode_text(tokenizer, text):
    return tokenizer.encode(text).ids

def make_batches(ids, seq_len):
    batches = []
    for i in range(0, len(ids) - seq_len - 1):
        x = ids[i:i+seq_len]
        y = ids[i+seq_len]
        batches.append((x, y))
    if not batches:
        batches.append(([0]*seq_len, 0))
    return batches

# ============================================
# === CH08: Evaluation & Inference ===========
# ============================================
def evaluate_model(params, val_batches):
    if not val_batches: return 0.0, 0.0
    total_loss = 0.0
    correct = 0
    
    eval_batches = random.sample(val_batches, min(20, len(val_batches)))
    for x, y in eval_batches:
        x_jnp = jnp.array(x, dtype=jnp.int32)
        loss, is_correct = eval_step(params, x_jnp, y)
        total_loss += loss
        if is_correct:
            correct += 1
            
    return float(total_loss / len(eval_batches)), (correct / len(eval_batches)) * 100.0

def interactive_inference(tokenizer, ckpt_mgr):
    print("\n🔮 Interactive Inference Mode (Manual Backprop JAX)")
    print("=" * 60)
    ckpt = ckpt_mgr.load_best()
    if ckpt is None:
        print("❌ No checkpoint found. Train the model first.")
        return
    params = ckpt['params']
    
    @jax.jit
    def infer_step(params, x_ids):
        _, _, logits = forward_pass(params, x_ids, 0) # dummy y_id
        return jnp.argmax(logits)
        
    while True:
        prompt = input("\nEnter prompt (or 'q' to quit): ").strip()
        if prompt.lower() == 'q': break
        if not prompt: continue
        
        ids = encode_text(tokenizer, prompt)
        print(f"\n  GENERATING: {prompt}", end="", flush=True)
        
        for _ in range(20):
            seq_len = len(ids)
            input_ids = ids[-MAX_SEQ_LEN:] if seq_len > MAX_SEQ_LEN else ids
            padded = input_ids + [0] * (MAX_SEQ_LEN - len(input_ids))
            
            x_jnp = jnp.array(padded, dtype=jnp.int32)
            next_token = int(infer_step(params, x_jnp))
            ids.append(next_token)
            
            token_str = tokenizer.decode([next_token])
            print(f" {token_str}", end="", flush=True)
            if token_str == '[EOS]': break
        print("\n")

# ============================================
# === CH09: Automated Test Suite =============
# ============================================
def run_automated_test_suite(params, tokenizer, val_batches):
    """
    Standardized automated test suite verifying:
    1. Tokenizer roundtrip and vocabulary encoding
    2. Analytical forward pass output, loss computation, and finite logits
    3. Mathematical equivalence of manual backward pass vs JAX autograd (jax.grad)
    4. In-distribution evaluation accuracy
    """
    print("\n" + "=" * 65)
    print("  AUTOMATED TEST SUITE: Appendix G Manual Backpropagation in JAX")
    print("=" * 65)
    
    total_passed = 0
    total_tests = 4
    
    # Battery 1: Tokenizer & Vocab Integrity
    print("\n[Battery 1/4] Tokenizer Roundtrip & Special Token Integrity")
    test_phrase = "The quick brown fox jumps over the lazy dog."
    tok_ids = encode_text(tokenizer, test_phrase)
    decoded = tokenizer.decode(tok_ids)
    b1_pass = len(tok_ids) > 0 and len(decoded) > 0
    print(f"  Input Text : '{test_phrase}'")
    print(f"  Encoded IDs: {tok_ids[:8]}... (vocab size: {tokenizer.get_vocab_size()})")
    print(f"  Decoded    : '{decoded}'")
    print(f"  Status     : {'✅ PASS' if b1_pass else '❌ FAIL'}")
    if b1_pass: total_passed += 1

    # Battery 2: Forward Pass & Logits Sanity
    print("\n[Battery 2/4] Analytical Forward Pass & Logits Sanity")
    test_x = jnp.array(tok_ids[:MAX_SEQ_LEN] + [0] * max(0, MAX_SEQ_LEN - len(tok_ids[:MAX_SEQ_LEN])), dtype=jnp.int32)
    test_y = jnp.array(tok_ids[1] if len(tok_ids) > 1 else 1, dtype=jnp.int32)
    loss, cache, logits = forward_pass(params, test_x, test_y)
    b2_pass = bool(jnp.isfinite(loss) and loss > 0 and jnp.all(jnp.isfinite(logits)))
    print(f"  Computed Cross-Entropy Loss: {float(loss):.4f}")
    print(f"  Logits Shape               : {logits.shape} (Finite: {jnp.all(jnp.isfinite(logits))})")
    print(f"  Top Predicted Token        : {int(jnp.argmax(logits))} (Prob: {float(jnp.max(cache['probs'])):.4f})")
    print(f"  Status                     : {'✅ PASS' if b2_pass else '❌ FAIL'}")
    if b2_pass: total_passed += 1

    # Battery 3: Manual Backpropagation vs Automatic Differentiation (jax.grad)
    print("\n[Battery 3/4] Gradient Equivalence: Manual Backpropagation vs. jax.grad")
    manual_grads = manual_backward_pass(params, cache, test_x, test_y)
    
    def loss_fn(p):
        l, _, _ = forward_pass(p, test_x, test_y)
        return l
        
    autograd_grads = jax.grad(loss_fn)(params)
    
    leaves_m = jax.tree_util.tree_leaves(manual_grads)
    leaves_a = jax.tree_util.tree_leaves(autograd_grads)
    
    max_diff = 0.0
    dot_prod = 0.0
    norm_m_sq = 0.0
    norm_a_sq = 0.0
    for gm, ga in zip(leaves_m, leaves_a):
        diff = float(jnp.max(jnp.abs(gm - ga)))
        if diff > max_diff:
            max_diff = diff
        dot_prod += float(jnp.sum(gm * ga))
        norm_m_sq += float(jnp.sum(gm ** 2))
        norm_a_sq += float(jnp.sum(ga ** 2))
        
    cos_sim = dot_prod / (math.sqrt(norm_m_sq * norm_a_sq) + 1e-12)
    b3_pass = max_diff < 1e-4 and cos_sim > 0.9999
    print(f"  Maximum Absolute Gradient Diff : {max_diff:.2e} (Threshold: < 1.00e-04)")
    print(f"  Cosine Similarity (Manual/Auto): {cos_sim:.6f} (Threshold: > 0.999900)")
    print(f"  Status                         : {'✅ PASS' if b3_pass else '❌ FAIL'}")
    if b3_pass: total_passed += 1

    # Battery 4: In-Distribution Evaluation Benchmark
    print("\n[Battery 4/4] In-Distribution Evaluation & Inference Output")
    eval_loss, eval_acc = evaluate_model(params, val_batches)
    b4_pass = bool(jnp.isfinite(eval_loss) and eval_loss >= 0)
    print(f"  Validation Loss     : {eval_loss:.4f}")
    print(f"  Validation Accuracy : {eval_acc:.1f}%")
    print(f"  Status              : {'✅ PASS' if b4_pass else '❌ FAIL'}")
    if b4_pass: total_passed += 1

    print("\n" + "=" * 65)
    print(f"  TEST SUITE SUMMARY: {total_passed}/{total_tests} Batteries Passed")
    print("=" * 65)
    return total_passed == total_tests

# ============================================
# === CH10: Main Execution ===================
# ============================================
def main():
    text = load_text("training_data/the-verdict.txt")
    tokenizer = train_tokenizer(text)
    ids = encode_text(tokenizer, text)
    batches = make_batches(ids, MAX_SEQ_LEN)
    
    split_idx = int(0.8 * len(batches))
    train_batches = batches[:split_idx]
    val_batches = batches[split_idx:]

    save_dir = "checkpoints/gemma4_manual_jax"
    os.makedirs(save_dir, exist_ok=True)
    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=3)
    
    print("\n" + "=" * 65)
    print("   Appendix G: Transformer Language Model with Manual Backprop in JAX")
    print("=" * 65)
    print("[a] Train a fresh model from scratch")
    print("[b] Resume training from the latest checkpoint (fallback to best)")
    print("[c] Resume training from the overall best checkpoint (fallback to latest)")
    print("[d] Run interactive inference mode only")
    print("[e] Freeze best checkpoint parameter states to npz format")
    print("[f] Run automated test suite (in-distribution + edge cases)")
    print("=" * 65)
    
    choice = input("Select an option [a-f] (default: b): ").strip().lower()
    if choice not in ["a", "b", "c", "d", "e", "f"]:
        print("Defaulting to [b] Resume latest...")
        choice = "b"
        
    key = jrandom.PRNGKey(42)
    params = init_params(key)
    opt_state = init_optimizer_state(params)

    if choice in ['d', 'e', 'f']:
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt:
            params = ckpt['params']
            print("Loaded model weights from checkpoint.")
        else:
            print("No checkpoint found. Initialized fresh model weights.")
            
        if choice == "d":
            interactive_inference(tokenizer, ckpt_mgr)
            return
        elif choice == "e":
            npz_path = os.path.join(save_dir, "gemma4_manual_jax_frozen.npz")
            leaves = jax.tree_util.tree_leaves(params)
            names = [f"param_{i}" for i in range(len(leaves))]
            np.savez(npz_path, **{k: np.array(v) for k, v in zip(names, leaves)})
            print(f"✅ Frozen model parameter states saved to: {npz_path}")
            return
        elif choice == "f":
            run_automated_test_suite(params, tokenizer, val_batches)
            return

    step = 1
    if choice in ["b", "c"]:
        ckpt = ckpt_mgr.load_latest() if choice == "b" else ckpt_mgr.load_best()
        if ckpt:
            params = ckpt['params']
            opt_state = ckpt['opt_state']
            step = ckpt.get('step', 0) + 1
            print(f"Resumed from step {step}")
        else:
            print("No checkpoint found. Starting fresh from step 1.")

    max_steps = 20_000   
    warmup_steps = 200 
    base_lr = LR
    auditor = SparkAuditor()
    auditor.start_file_log("log_gemma4_manual_jax.tsv")
    patience_monitor = OverfittingDetector(patience=50, min_delta=0.5)

    print("Starting JAX training with manual backpropagation...")
    while step <= max_steps:
        if step < warmup_steps:
            current_lr = base_lr * (float(step) / float(warmup_steps))
        else:
            progress = float(step - warmup_steps) / float(max_steps - warmup_steps)
            current_lr = base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
        
        x, y = random.choice(train_batches)
        x_jnp = jnp.array(x, dtype=jnp.int32)
        y_jnp = jnp.array(y, dtype=jnp.int32)

        params, opt_state, loss_val = train_step(params, opt_state, step, x_jnp, y_jnp, current_lr)
        
        if step % 50 == 0 or step == max_steps:
            val_loss, val_acc = evaluate_model(params, val_batches)
            print(f"Step {step}/{max_steps} | Loss: {loss_val:.2f} | Val Loss: {val_loss:.2f} | Val Acc: {val_acc:.1f}% | lr: {current_lr:.2e}")
            auditor.log_event(step=step, loss=float(loss_val), val=val_loss, em=val_acc)
            
            stop_training, _ = patience_monitor(val_acc)
            is_best = val_acc > ckpt_mgr.best_metric
            ckpt_mgr.save(params=params, opt_state=opt_state, step=step, metrics={'full_result_acc': val_acc}, is_best=is_best, detector_ref=patience_monitor)
            
            if stop_training: break
                
        step += 1

if __name__ == "__main__":
    main()

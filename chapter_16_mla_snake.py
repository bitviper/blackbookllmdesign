"""
Chapter 16: The Causal Snake AI
------------------------------------------------
This script trains a Causal Multi-Head Latent Attention (MLA) model
to play the classic Snake game on an 8x8 grid. Given a board state
(Head, Body obstacles, and Apple coordinates), it autoregressively
generates a step-by-step spatial Chain-of-Thought trajectory and
the shortest collision-free path to the apple.
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import sys
import math
import time
import random
from collections import deque
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp

import spark_mla as mla_model
from spark_mla import (
    CONFIG,
    init_params,
    init_optimizer_state,
    apply_adamw_update,
    clip_grads,
    precompute_rope_freqs,
    generation_step_cached,
    save_checkpoint,
)
from spark_auditor_adv import (
    SparkAuditor,
    FlatTreeCheckpointManager,
    OverfittingDetector,
)

mla_model.USE_BF16 = False

# ==============================================================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==============================================================================
GRID_SIZE = 8
FILE_NAME = "mla_snake"
CHECKPOINT_DIR = "./checkpoints/mla_snake"

CONFIG.update({
    "d_model": 256,
    "num_heads": 8,
    "num_kv_heads": 2,
    "num_layers": 6,
    "ffn_hidden": 768,
    "latent_dim": 32,
    "batch_size": 32,
    "seq_len": 224,
    "lr": 5e-4,
    "min_lr": 3e-5,
    "warmup_steps": 150,
    "adam_b1": 0.9,
    "adam_b2": 0.98,
    "adam_eps": 1e-8,
    "weight_decay": 0.02,
    "max_grad_norm": 1.0,
    "eps_rms": 1e-6,
    "total_steps": 3200,
    "eval_interval": 200,
})


# ==============================================================================
# 2. CHARACTER-LEVEL + SPECIAL TOKENIZER
# ==============================================================================
class Tokenizer:
    def __init__(self):
        chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 (),:.[];|-><=/"
        self.special_tokens = ["<PAD>", "<BOS>", "<EOS>", "<SEP>"]
        self.vocab = self.special_tokens + list(chars)
        self.str2id = {s: i for i, s in enumerate(self.vocab)}
        self.id2str = {i: s for i, s in enumerate(self.vocab)}

        self.pad_id = self.str2id["<PAD>"]
        self.bos_id = self.str2id["<BOS>"]
        self.eos_id_val = self.str2id["<EOS>"]
        self.sep_id = self.str2id["<SEP>"]
        self.vocab_size = len(self.vocab)

    def encode(self, text):
        return [self.str2id.get(c, self.pad_id) for c in text]

    def decode(self, ids):
        skip = {self.pad_id, self.bos_id, self.eos_id_val, self.sep_id}
        return "".join([self.id2str.get(int(i), "") for i in ids if int(i) not in skip])

    def eos_id(self):
        return self.eos_id_val

    def id_to_piece(self, token_id):
        return self.id2str.get(int(token_id), "?")


tokenizer = Tokenizer()
CONFIG["vocab_size"] = tokenizer.vocab_size


# ==============================================================================
# 3. DETERMINISTIC SNAKE BFS & SPATIAL CHAIN-OF-THOUGHT GENERATOR
# ==============================================================================
MOVES = [
    ("U", -1, 0),
    ("D",  1, 0),
    ("L",  0, -1),
    ("R",  0,  1),
]
MOVE_DELTAS = {m: (dr, dc) for m, dr, dc in MOVES}


def bfs_shortest_safe_path(head, body, apple, grid_size=GRID_SIZE):
    """
    Computes the unique canonical shortest collision-free path from `head`
    to `apple` on an `grid_size x grid_size` board avoiding `body` segments.
    Returns (moves_list, coords_trace) or (None, None) if unreachable.
    """
    blocked = set(body)
    if head in blocked or apple in blocked or head == apple:
        return None, None

    queue = deque([(head, [], [head])])
    visited = {head}

    while queue:
        (r, c), moves, coords = queue.popleft()
        for m, dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            nxt = (nr, nc)
            if 0 <= nr < grid_size and 0 <= nc < grid_size:
                if nxt not in blocked and nxt not in visited:
                    new_moves = moves + [m]
                    new_coords = coords + [nxt]
                    if nxt == apple:
                        return new_moves, new_coords
                    visited.add(nxt)
                    queue.append((nxt, new_moves, new_coords))
    return None, None


def format_snake_prompt(head, body, apple, grid_size=GRID_SIZE):
    body_str = ",".join(f"({r},{c})" for r, c in body)
    return f"Grid: {grid_size}x{grid_size} | Head: ({head[0]},{head[1]}) | Body: [{body_str}] | Apple: ({apple[0]},{apple[1]}) |"


def format_snake_target(moves, coords):
    steps_str = []
    for i, m in enumerate(moves):
        r0, c0 = coords[i]
        r1, c1 = coords[i + 1]
        steps_str.append(f"({r0},{c0})-{m}->({r1},{c1})")
    cot_trace = " ".join(steps_str)
    path_str = " ".join(moves)
    return f" <think> {cot_trace} </think> Path: {path_str}"


def generate_random_snake_episode(rng, min_steps=1, max_steps=6, grid_size=GRID_SIZE):
    """
    Generates a random valid Snake board state (head, connected body, apple)
    with a guaranteed collision-free shortest path of length in [min_steps, max_steps].
    """
    while True:
        hr = rng.randint(0, grid_size - 1)
        hc = rng.randint(0, grid_size - 1)
        head = (hr, hc)

        # Grow a connected snake body of length 2..4 behind the head
        body_len = rng.randint(2, 4)
        body = []
        curr = head
        occupied = {head}
        for _ in range(body_len):
            neighbors = []
            for _, dr, dc in MOVES:
                nr, nc = curr[0] + dr, curr[1] + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size and (nr, nc) not in occupied:
                    neighbors.append((nr, nc))
            if not neighbors:
                break
            nxt = rng.choice(neighbors)
            body.append(nxt)
            occupied.add(nxt)
            curr = nxt

        if len(body) < 2:
            continue

        # Pick an apple position that requires between min_steps and max_steps moves
        ar = rng.randint(0, grid_size - 1)
        ac = rng.randint(0, grid_size - 1)
        apple = (ar, ac)
        if apple in occupied:
            continue

        moves, coords = bfs_shortest_safe_path(head, body, apple, grid_size)
        if moves is not None and min_steps <= len(moves) <= max_steps:
            prompt = format_snake_prompt(head, body, apple, grid_size)
            target = format_snake_target(moves, coords)
            return {
                "head": head,
                "body": body,
                "apple": apple,
                "moves": moves,
                "coords": coords,
                "prompt": prompt,
                "target": target,
                "output": " ".join(moves),
            }


def build_snake_datasets(num_train=6000, num_val=400):
    rng = random.Random(42)
    seen_prompts = set()
    train_samples = []
    val_samples = []

    while len(train_samples) < num_train:
        ep = generate_random_snake_episode(rng, min_steps=1, max_steps=6)
        if ep["prompt"] not in seen_prompts:
            seen_prompts.add(ep["prompt"])
            train_samples.append(ep)

    while len(val_samples) < num_val:
        ep = generate_random_snake_episode(rng, min_steps=1, max_steps=6)
        if ep["prompt"] not in seen_prompts:
            seen_prompts.add(ep["prompt"])
            val_samples.append(ep)

    return train_samples, val_samples


def encode_samples_to_arrays(samples, seq_len):
    N = len(samples)
    x_arr = np.full((N, seq_len), tokenizer.pad_id, dtype=np.int32)
    y_arr = np.full((N, seq_len), tokenizer.pad_id, dtype=np.int32)
    m_arr = np.zeros((N, seq_len), dtype=np.float32)

    for i, s in enumerate(samples):
        p_ids = [tokenizer.bos_id] + tokenizer.encode(s["prompt"])
        t_ids = tokenizer.encode(s["target"]) + [tokenizer.eos_id_val]
        full = (p_ids + t_ids)[:seq_len + 1]
        L = len(full) - 1
        x_arr[i, :L] = full[:-1]
        y_arr[i, :L] = full[1:]

        # Mask out the prompt so cross-entropy focuses 100% on CoT + Path tokens
        t_start = max(0, len(p_ids) - 1)
        t_end = min(L, len(p_ids) - 1 + len(t_ids))
        if t_end > t_start:
            m_arr[i, t_start:t_end] = 1.0

    return x_arr, y_arr, m_arr


print("Generating deterministic Snake BFS + CoT datasets...")
train_samples, val_samples = build_snake_datasets(num_train=6000, num_val=400)
train_x, train_y, train_m = encode_samples_to_arrays(train_samples, CONFIG["seq_len"])
val_x, val_y, val_m = encode_samples_to_arrays(val_samples, CONFIG["seq_len"])


# ==============================================================================
# 4. MLA FORWARD, LOSS, AND CUSTOM OPTIMIZER STEP
# ==============================================================================
def get_lr(step, max_steps=CONFIG["total_steps"], base_lr=CONFIG["lr"],
           min_lr=CONFIG["min_lr"], warmup=CONFIG["warmup_steps"]):
    if step < warmup:
        return base_lr * (step / max(1, warmup))
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def loss_fn(params, bx, by, bm, cos, sin):
    head_dim = CONFIG["d_model"] // CONFIG["num_heads"]
    logits = mla_model.forward(
        params, bx, CONFIG["seq_len"],
        CONFIG["num_heads"], CONFIG["num_kv_heads"],
        head_dim, CONFIG["eps_rms"], cos, sin
    )
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    target_oh = jax.nn.one_hot(by, logits.shape[-1])
    token_loss = -jnp.sum(target_oh * log_probs, axis=-1)
    masked_loss = jnp.sum(token_loss * bm) / jnp.maximum(1.0, jnp.sum(bm))
    return masked_loss


@jax.jit
def train_step(params, opt_state, bx, by, bm, lr, cos, sin):
    loss, grads = jax.value_and_grad(loss_fn)(params, bx, by, bm, cos, sin)
    grads, grad_norm = clip_grads(grads, CONFIG["max_grad_norm"])
    params, opt_state = apply_adamw_update(
        params, grads, opt_state, lr,
        CONFIG["adam_b1"], CONFIG["adam_b2"],
        CONFIG["adam_eps"], CONFIG["weight_decay"]
    )
    return params, opt_state, loss, grad_norm


@jax.jit
def eval_batch_step(params, bx, by, bm, cos, sin):
    head_dim = CONFIG["d_model"] // CONFIG["num_heads"]
    logits = mla_model.forward(
        params, bx, CONFIG["seq_len"],
        CONFIG["num_heads"], CONFIG["num_kv_heads"],
        head_dim, CONFIG["eps_rms"], cos, sin
    )
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    target_oh = jax.nn.one_hot(by, logits.shape[-1])
    token_loss = -jnp.sum(target_oh * log_probs, axis=-1)
    loss = jnp.sum(token_loss * bm) / jnp.maximum(1.0, jnp.sum(bm))

    preds = jnp.argmax(logits, axis=-1)
    correct_tokens = jnp.sum((preds == by) * bm)
    total_tokens = jnp.maximum(1.0, jnp.sum(bm))
    return loss, correct_tokens / total_tokens


# ==============================================================================
# 5. AUTOREGRESSIVE MLA KV-CACHED INFERENCE & VERIFICATION
# ==============================================================================
def generate_greedy_mla(params, prompt_text, max_new_tokens=145):
    seq_len = CONFIG["seq_len"]
    head_dim = CONFIG["d_model"] // CONFIG["num_heads"]
    num_layers = CONFIG["num_layers"]
    num_kv_heads = CONFIG["num_kv_heads"]
    rope_dim = head_dim // 2

    cur_ids = [tokenizer.bos_id] + tokenizer.encode(prompt_text)
    cur_ids = cur_ids[:seq_len - 1]

    kv_cache = {
        "c_k": jnp.zeros((num_layers, 1, seq_len, CONFIG["latent_dim"]), dtype=jnp.float32),
        "c_v": jnp.zeros((num_layers, 1, seq_len, CONFIG["latent_dim"]), dtype=jnp.float32),
        "k_rope": jnp.zeros((num_layers, 1, seq_len, rope_dim), dtype=jnp.float32),
    }
    cos_full, sin_full = precompute_rope_freqs(seq_len, head_dim)

    # Prefill KV-cache with prompt tokens
    for step in range(len(cur_ids) - 1):
        _, kv_cache = generation_step_cached(
            params, kv_cache, jnp.array(step), jnp.array([[cur_ids[step]]]),
            seq_len, CONFIG["num_heads"], num_kv_heads, head_dim, CONFIG["eps_rms"],
            cos_full, sin_full
        )

    prompt_len = len(cur_ids)
    for _ in range(max_new_tokens):
        T = len(cur_ids)
        if T >= seq_len:
            break
        logits, kv_cache = generation_step_cached(
            params, kv_cache, jnp.array(T - 1), jnp.array([[cur_ids[-1]]]),
            seq_len, CONFIG["num_heads"], num_kv_heads, head_dim, CONFIG["eps_rms"],
            cos_full, sin_full
        )
        next_token = int(jnp.argmax(logits[0]))
        if next_token == tokenizer.eos_id_val:
            break
        cur_ids.append(next_token)

    return tokenizer.decode(cur_ids[prompt_len:])


@partial(jax.jit, static_argnums=(5,))
def _generate_batch_kernel(params, buf, prompt_lens, cos, sin, max_new_tokens):
    head_dim = CONFIG["d_model"] // CONFIG["num_heads"]
    seq_len = CONFIG["seq_len"]
    eos_id = tokenizer.eos_id_val
    B = buf.shape[0]
    batch_idx = jnp.arange(B)

    def step_fn(i, state):
        cur_buf, cur_lens, finished = state
        logits = mla_model.forward(
            params, cur_buf, seq_len,
            CONFIG["num_heads"], CONFIG["num_kv_heads"],
            head_dim, CONFIG["eps_rms"], cos, sin
        )
        pos = jnp.clip(cur_lens - 1, 0, seq_len - 1)
        next_tokens = jnp.argmax(logits[batch_idx, pos], axis=-1).astype(jnp.int32)

        is_eos = (next_tokens == eos_id)
        newly_finished = finished | is_eos | (cur_lens >= seq_len)

        write_pos = jnp.clip(cur_lens, 0, seq_len - 1)
        updated_vals = jnp.where(newly_finished, cur_buf[batch_idx, write_pos], next_tokens)
        new_buf = cur_buf.at[batch_idx, write_pos].set(updated_vals)
        new_lens = jnp.where(newly_finished, cur_lens, cur_lens + 1)
        return (new_buf, new_lens, newly_finished)

    init_finished = jnp.zeros((B,), dtype=bool)
    final_buf, final_lens, _ = jax.lax.fori_loop(
        0, max_new_tokens, step_fn, (buf, prompt_lens, init_finished)
    )
    return final_buf, final_lens


def generate_greedy_batch_mla(params, prompts, cos, sin, max_new_tokens=145):
    """
    Batched greedy autoregressive generation across a list of prompts in parallel.
    """
    B = len(prompts)
    seq_len = CONFIG["seq_len"]
    buf = np.full((B, seq_len), tokenizer.pad_id, dtype=np.int32)
    lengths = np.zeros(B, dtype=np.int32)

    for i, p in enumerate(prompts):
        ids = ([tokenizer.bos_id] + tokenizer.encode(p))[:seq_len - 1]
        buf[i, :len(ids)] = ids
        lengths[i] = len(ids)

    prompt_lengths = lengths.copy()
    final_buf, final_lens = _generate_batch_kernel(
        params, jnp.array(buf), jnp.array(lengths), cos, sin, max_new_tokens
    )
    final_buf_np = np.asarray(final_buf)
    final_lens_np = np.asarray(final_lens)

    results = []
    for i in range(B):
        gen_ids = final_buf_np[i, prompt_lengths[i]:final_lens_np[i]].tolist()
        results.append(tokenizer.decode(gen_ids))
    return results


def parse_predicted_moves(gen_text):
    if "Path:" in gen_text:
        after = gen_text.split("Path:")[-1].strip()
    else:
        after = gen_text.strip()
    tokens = after.split()
    return [t for t in tokens if t in MOVE_DELTAS]


def simulate_snake_path(head, body, apple, moves, grid_size=GRID_SIZE):
    """
    Simulates executing `moves` from `head` on the board.
    Returns (reached_apple, collision_free, final_pos).
    """
    blocked = set(body)
    r, c = head
    visited_path = {head}
    for m in moves:
        if m not in MOVE_DELTAS:
            return False, False, (r, c)
        dr, dc = MOVE_DELTAS[m]
        r, c = r + dr, c + dc
        if not (0 <= r < grid_size and 0 <= c < grid_size):
            return False, False, (r, c)
        if (r, c) in blocked or (r, c) in visited_path:
            return False, False, (r, c)
        visited_path.add((r, c))
    return (r, c) == apple, True, (r, c)


def evaluate_validation_metrics(params, cos, sin, num_probe_samples=40):
    B = CONFIG["batch_size"]
    losses = []
    for i in range(0, len(val_x) - B + 1, B):
        bx = jnp.array(val_x[i:i + B])
        by = jnp.array(val_y[i:i + B])
        bm = jnp.array(val_m[i:i + B])
        l, _ = eval_batch_step(params, bx, by, bm, cos, sin)
        losses.append(float(l))
    val_loss = float(np.mean(losses)) if losses else 0.0

    exact_matches = 0
    safe_apple_reaches = 0
    subset = val_samples[:num_probe_samples]
    prompts = [s["prompt"] for s in subset]
    gens = generate_greedy_batch_mla(params, prompts, cos, sin, max_new_tokens=145)
    for s, gen in zip(subset, gens):
        pred_moves = parse_predicted_moves(gen)
        if pred_moves == s["moves"]:
            exact_matches += 1
            safe_apple_reaches += 1
        else:
            reached, safe, _ = simulate_snake_path(s["head"], s["body"], s["apple"], pred_moves)
            if reached and safe and len(pred_moves) == len(s["moves"]):
                safe_apple_reaches += 1

    em_acc = (exact_matches / max(1, len(subset))) * 100.0
    safe_acc = (safe_apple_reaches / max(1, len(subset))) * 100.0
    return val_loss, em_acc, safe_acc


def render_ascii_board(head, body, apple, path_moves=None, grid_size=GRID_SIZE):
    grid = [["." for _ in range(grid_size)] for _ in range(grid_size)]
    if path_moves:
        r, c = head
        for m in path_moves:
            if m in MOVE_DELTAS:
                dr, dc = MOVE_DELTAS[m]
                r, c = r + dr, c + dc
                if 0 <= r < grid_size and 0 <= c < grid_size:
                    grid[r][c] = "*"
    for br, bc in body:
        if 0 <= br < grid_size and 0 <= bc < grid_size:
            grid[br][bc] = "#"
    ar, ac = apple
    if 0 <= ar < grid_size and 0 <= ac < grid_size:
        grid[ar][ac] = "A"
    hr, hc = head
    if 0 <= hr < grid_size and 0 <= hc < grid_size:
        grid[hr][hc] = "H"
    return "\n".join("    " + " ".join(row) for row in grid)


# ==============================================================================
# 6. AUTOMATED TEST SUITE (OPTION [f])
# ==============================================================================
def run_automated_test_suite(ckpt_mgr):
    print("\n" + "=" * 70)
    print("  CHAPTER 16: CAUSAL MLA SNAKE AI — AUTOMATED TEST SUITE")
    print("=" * 70)

    ckpt = ckpt_mgr.load_best()
    if ckpt is None:
        ckpt = ckpt_mgr.load_latest()
    if ckpt is None:
        print("  [ERROR] No checkpoint found in", CHECKPOINT_DIR)
        sys.exit(1)

    params = ckpt["params"]
    step = ckpt.get("step", "unknown")
    print(f"  Loaded checkpoint from step: {step}")

    # Sync model dims dynamically from checkpoint
    emb_w = params["tok_embeddings"]["weight"]
    CONFIG["vocab_size"] = int(emb_w.shape[0])
    CONFIG["d_model"] = int(emb_w.shape[1])
    CONFIG["num_layers"] = len(params["transformer"]["layers"])
    w_ck = params["transformer"]["layers"][0]["mla"]["w_ck"]
    CONFIG["latent_dim"] = int(w_ck.shape[1])

    head_dim = CONFIG["d_model"] // CONFIG["num_heads"]
    cos, sin = precompute_rope_freqs(CONFIG["seq_len"], head_dim)

    # ------------------------------------------------------------------
    # Battery 1: In-Distribution Optimal Safe Path & Collision-Free Acc
    # ------------------------------------------------------------------
    print("\n  [Battery 1/3] In-Distribution Shortest Safe Path Evaluation (n=50)")
    n_eval = 50
    exact_match = 0
    shortest_safe = 0
    collision_free = 0

    eval_subset = val_samples[:n_eval]
    eval_prompts = [s["prompt"] for s in eval_subset]
    eval_gens = generate_greedy_batch_mla(params, eval_prompts, cos, sin, max_new_tokens=145)

    for i, (s, gen) in enumerate(zip(eval_subset, eval_gens)):
        pred_moves = parse_predicted_moves(gen)
        reached, safe, _ = simulate_snake_path(s["head"], s["body"], s["apple"], pred_moves)
        if safe and len(pred_moves) > 0:
            collision_free += 1
        if pred_moves == s["moves"]:
            exact_match += 1
            shortest_safe += 1
        elif reached and safe and len(pred_moves) == len(s["moves"]):
            shortest_safe += 1

        if i < 3:
            print(f"    Sample {i+1}: {s['prompt']}")
            print(f"      Target Path : {' '.join(s['moves'])} | Generated: {' '.join(pred_moves)}")

    em_rate = (exact_match / n_eval) * 100.0
    safe_rate = (shortest_safe / n_eval) * 100.0
    cf_rate = (collision_free / n_eval) * 100.0
    print(f"    -> Canonical Exact Match : {em_rate:.1f}% ({exact_match}/{n_eval})")
    print(f"    -> Optimal Shortest Safe : {safe_rate:.1f}% ({shortest_safe}/{n_eval})")
    print(f"    -> Collision-Free Rate   : {cf_rate:.1f}% ({collision_free}/{n_eval})")

    # ------------------------------------------------------------------
    # Battery 2: Boundary & Self-Body Obstacle Avoidance Edge Cases
    # ------------------------------------------------------------------
    print("\n  [Battery 2/3] Boundary & Obstacle Detour Edge Cases")
    edge_cases = [
        (
            "Direct 1-Step Adjacent Apple",
            (3, 3), [(3, 2), (3, 1)], (3, 4)
        ),
        (
            "Top-Left Corner Wall Hug",
            (0, 2), [(1, 2), (1, 1)], (0, 0)
        ),
        (
            "Body Blocking Direct Horizontal Path (Detour Required)",
            (3, 2), [(3, 3), (4, 3), (4, 2)], (3, 4)
        ),
        (
            "Bottom-Right Boundary Navigation",
            (5, 7), [(5, 6), (6, 6)], (7, 7)
        ),
    ]
    edge_passed = 0
    for name, head, body, apple in edge_cases:
        gt_moves, gt_coords = bfs_shortest_safe_path(head, body, apple)
        prompt = format_snake_prompt(head, body, apple)
        gen = generate_greedy_mla(params, prompt, max_new_tokens=145)
        pred_moves = parse_predicted_moves(gen)
        reached, safe, _ = simulate_snake_path(head, body, apple, pred_moves)
        ok = reached and safe and len(pred_moves) == len(gt_moves)
        if ok:
            edge_passed += 1
        status = "PASS" if ok else "FAIL"
        print(f"    [{status}] {name}: GT={' '.join(gt_moves)} | Pred={' '.join(pred_moves)}")

    edge_rate = (edge_passed / len(edge_cases)) * 100.0
    print(f"    -> Edge Case Pass Rate: {edge_rate:.1f}% ({edge_passed}/{len(edge_cases)})")

    # ------------------------------------------------------------------
    # Battery 3: CoT Scratchpad Syntax & MLA KV-Cache Format Guard
    # ------------------------------------------------------------------
    print("\n  [Battery 3/3] Spatial CoT Scratchpad & MLA KV-Cache Format Guard (n=10)")
    valid_format = 0
    n_fmt = 10
    for s in val_samples[:n_fmt]:
        gen = generate_greedy_mla(params, s["prompt"], max_new_tokens=145)
        pred_moves = parse_predicted_moves(gen)
        has_think = ("<think>" in gen and "</think>" in gen and "Path:" in gen)
        has_valid_moves = len(pred_moves) > 0 and all(m in MOVE_DELTAS for m in pred_moves)
        if has_think and has_valid_moves:
            valid_format += 1

    fmt_rate = (valid_format / n_fmt) * 100.0
    print(f"    -> Valid CoT + Move Format Rate: {fmt_rate:.1f}% ({valid_format}/{n_fmt})")

    print("\n" + "=" * 70)
    overall_pass = (safe_rate >= 80.0 and edge_rate >= 75.0 and fmt_rate >= 90.0)
    if overall_pass:
        print("  OVERALL RESULT: PASS (All 3 Causal MLA Snake Test Batteries Passed)")
        print("=" * 70)
        sys.exit(0)
    else:
        print("  OVERALL RESULT: FAIL (One or more batteries below threshold)")
        print("=" * 70)
        sys.exit(1)


# ==============================================================================
# 7. INTERACTIVE INFERENCE & MAIN 6-OPTION MENU
# ==============================================================================
def run_interactive_inference(params):
    print("\n" + "=" * 60)
    print("  Interactive Snake AI Pathfinding (Press Enter for random board, 'q' to quit)")
    print("=" * 60)
    rng = random.Random()
    while True:
        cmd = input("\nPress Enter to sample a Snake board (or type 'q' to quit): ").strip().lower()
        if cmd in ("q", "quit", "exit"):
            break
        ep = generate_random_snake_episode(rng, min_steps=2, max_steps=6)
        gen = generate_greedy_mla(params, ep["prompt"], max_new_tokens=145)
        pred_moves = parse_predicted_moves(gen)
        reached, safe, _ = simulate_snake_path(ep["head"], ep["body"], ep["apple"], pred_moves)

        print(f"\n  Prompt     : {ep['prompt']}")
        print(f"  Model CoT  : {gen.strip()}")
        print(f"  BFS Ground : {' '.join(ep['moves'])}")
        print(f"  Model Path : {' '.join(pred_moves)} (Reached Apple={reached}, Safe={safe})")
        print("\n  Board Visualization (H=Head, #=Body, A=Apple, *=Model Path):")
        print(render_ascii_board(ep["head"], ep["body"], ep["apple"], pred_moves))


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    auditor = SparkAuditor(
        tokenizer=tokenizer,
        max_grad_norm=CONFIG["max_grad_norm"],
        vocab_size=CONFIG["vocab_size"],
    )
    ckpt_mgr = FlatTreeCheckpointManager(CHECKPOINT_DIR, max_checkpoints=3)
    patience_detector = OverfittingDetector(patience=25, min_delta=0.5)

    print("=" * 65)
    print("  Chapter 16: Spark MLA — Causal Snake AI (Spatial CoT)")
    print(f"  Vocab Size : {CONFIG['vocab_size']} | d_model : {CONFIG['d_model']} | Layers : {CONFIG['num_layers']}")
    print(f"  Latent Dim : {CONFIG['latent_dim']} | Seq Len : {CONFIG['seq_len']} | Batch  : {CONFIG['batch_size']}")
    print("=" * 65)
    print("  [a] Train a fresh model from scratch")
    print("  [b] Resume training from the latest checkpoint (fallback to best)")
    print("  [c] Resume training from the overall best checkpoint (fallback to latest)")
    print("  [d] Run interactive inference mode only")
    print("  [e] Freeze best checkpoint parameter states to npz format")
    print("  [f] Run automated test suite (in-distribution + edge cases)")
    print("=" * 65)

    choice = input("Select an option [a/b/c/d/e/f]: ").strip().lower() or "a"

    if choice == "f":
        run_automated_test_suite(ckpt_mgr)
        return

    key = jax.random.PRNGKey(42)
    key, init_key = jax.random.split(key)
    params = init_params(
        init_key, CONFIG["vocab_size"], CONFIG["d_model"],
        CONFIG["num_layers"], CONFIG["num_heads"], CONFIG["num_kv_heads"]
    )
    opt_state = init_optimizer_state(params)
    start_step = 0
    best_val_loss = float("inf")
    best_val_acc = -1.0

    if choice in ("b", "c", "d", "e"):
        ckpt = ckpt_mgr.load_latest() if choice == "b" else ckpt_mgr.load_best()
        if ckpt is None:
            ckpt = ckpt_mgr.load_best() if choice == "b" else ckpt_mgr.load_latest()
        if ckpt is not None:
            params = ckpt["params"]
            if ckpt.get("opt_state") is not None:
                opt_state = ckpt["opt_state"]
            start_step = int(ckpt.get("step", 0))
            metrics = ckpt.get("metrics", {}) or {}
            best_val_loss = float(metrics.get("val_loss", float("inf")))
            best_val_acc = float(metrics.get("val_acc", -1.0))
            print(f"  [Checkpoint] Loaded state from step {start_step} (val_loss={best_val_loss:.4f}, val_acc={best_val_acc:.1f}%)")
        else:
            print("  [Checkpoint] No existing checkpoint found; starting fresh.")

    if choice == "d":
        run_interactive_inference(params)
        return

    if choice == "e":
        freeze_path = os.path.join(CHECKPOINT_DIR, f"{FILE_NAME}_frozen_best.npz")
        save_checkpoint(params, opt_state, step=start_step, path=freeze_path)
        print(f"  [Freeze] Saved frozen best weights to {freeze_path}")
        return

    log_path = os.path.join(CHECKPOINT_DIR, f"{FILE_NAME}.log")
    auditor.start_file_log(log_path, flush_every=1, resume_step=start_step)

    head_dim = CONFIG["d_model"] // CONFIG["num_heads"]
    cos, sin = precompute_rope_freqs(CONFIG["seq_len"], head_dim)

    print(f"\n  Starting training from step {start_step + 1} to {CONFIG['total_steps']}...")
    rng_np = np.random.default_rng(42 + start_step)
    running_loss = 0.0
    running_count = 0
    N_train = len(train_x)
    B = CONFIG["batch_size"]
    t0 = time.time()

    for step in range(start_step + 1, CONFIG["total_steps"] + 1):
        idx = rng_np.integers(0, N_train, size=B)
        bx = jnp.array(train_x[idx])
        by = jnp.array(train_y[idx])
        bm = jnp.array(train_m[idx])

        lr = get_lr(step)
        params, opt_state, loss, grad_norm = train_step(
            params, opt_state, bx, by, bm, jnp.float32(lr), cos, sin
        )
        running_loss += float(loss)
        running_count += 1

        if step % CONFIG["eval_interval"] == 0 or step == 1 or step == CONFIG["total_steps"]:
            avg_loss = running_loss / max(1, running_count)
            running_loss = 0.0
            running_count = 0

            val_loss, em_acc, safe_acc = evaluate_validation_metrics(params, cos, sin, num_probe_samples=50)
            print(
                f"Step {step}/{CONFIG['total_steps']} | "
                f"Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val Acc: {safe_acc:.1f}% (EM: {em_acc:.1f}%) | lr: {lr:.2e}"
            )

            auditor.log_event(
                step=step,
                loss=avg_loss,
                val=val_loss,
                em=safe_acc,
                lr=lr,
            )
            auditor.flush_log()

            is_best = (safe_acc > best_val_acc) or (safe_acc == best_val_acc and val_loss < best_val_loss)
            if is_best:
                best_val_acc = safe_acc
                best_val_loss = min(best_val_loss, val_loss)
            ckpt_mgr.save(
                params=params,
                opt_state=opt_state,
                step=step,
                metrics={
                    "loss": avg_loss,
                    "val_loss": val_loss,
                    "val_acc": safe_acc,
                    "full_result_acc": safe_acc,
                },
                is_best=is_best,
                detector_ref=patience_detector,
                elapsed_seconds=time.time() - t0,
            )

            # Display one qualitative sample trace
            probe = val_samples[step % len(val_samples)]
            gen_probe = generate_greedy_batch_mla(params, [probe["prompt"]], cos, sin, max_new_tokens=145)[0]
            print(f"  [Probe] Prompt : {probe['prompt']}")
            print(f"  [Probe] Target : {probe['target'].strip()}")
            print(f"  [Probe] Model  : {gen_probe.strip()}")

            should_stop, stop_msg = patience_detector(safe_acc)
            if should_stop:
                print(f"  [Patience] {stop_msg} at step {step}. Stopping early.")
                break

            if safe_acc >= 97.5 and val_loss < 0.04 and step >= 600:
                print(f"  [Converged] Val Acc reached {safe_acc:.1f}% at step {step}. Training complete!")
                break


if __name__ == "__main__":
    main()

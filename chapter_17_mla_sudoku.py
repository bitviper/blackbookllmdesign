"""
Chapter 17: The Chain-of-Thought Sudoku AI
------------------------------------------------
This script trains a Causal Multi-Head Latent Attention (MLA) model
to solve Sudoku puzzles. Instead of outputting the final solved board
in a single forward leap, it autoregressively generates explicit
row/column/subgrid constraint-propagation steps (<think> ... </think>)
before emitting the completed board.
"""

import os
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import sys
import math
import time
import random
import itertools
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
FILE_NAME = "mla_sudoku"
CHECKPOINT_DIR = "./checkpoints/mla_sudoku"

CONFIG.update({
    "d_model": 256,
    "num_heads": 8,
    "num_kv_heads": 2,
    "num_layers": 6,
    "ffn_hidden": 768,
    "latent_dim": 32,
    "batch_size": 32,
    "seq_len": 320,
    "lr": 5e-4,
    "min_lr": 5e-5,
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
        chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 (),:.[];|-><={}/"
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
# 3. DETERMINISTIC SUDOKU SOLVER & CHAIN-OF-THOUGHT GENERATOR
# ==============================================================================
def is_valid_4x4_board(board):
    """Checks whether a 4x4 grid has valid rows, columns, and 2x2 boxes."""
    target = {1, 2, 3, 4}
    for r in range(4):
        if set(board[r]) != target:
            return False
    for c in range(4):
        if {board[r][c] for r in range(4)} != target:
            return False
    for br in (0, 2):
        for bc in (0, 2):
            box = {board[br + dr][bc + dc] for dr in range(2) for dc in range(2)}
            if box != target:
                return False
    return True


def enumerate_all_4x4_sudoku_boards():
    """Enumerates all 288 valid completed 4x4 Sudoku grids deterministically."""
    perms = list(itertools.permutations([1, 2, 3, 4]))
    boards = []
    for r0 in perms:
        for r1 in perms:
            # Check top two 2x2 boxes
            if len({r0[0], r0[1], r1[0], r1[1]}) < 4:
                continue
            if len({r0[2], r0[3], r1[2], r1[3]}) < 4:
                continue
            for r2 in perms:
                if any(r2[c] in (r0[c], r1[c]) for c in range(4)):
                    continue
                for r3 in perms:
                    board = [list(r0), list(r1), list(r2), list(r3)]
                    if is_valid_4x4_board(board):
                        boards.append(board)
    return boards


def get_used_digits(grid, r, c):
    used = set()
    for k in range(4):
        if grid[r][k] != 0:
            used.add(grid[r][k])
        if grid[k][c] != 0:
            used.add(grid[k][c])
    br, bc = (r // 2) * 2, (c // 2) * 2
    for dr in range(2):
        for dc in range(2):
            val = grid[br + dr][bc + dc]
            if val != 0:
                used.add(val)
    return sorted(used)


def solve_with_canonical_cot(puzzle):
    """
    Iteratively solves `puzzle` using naked-single constraint propagation in
    canonical row-major scan order.
    Returns (solved_grid, cot_steps_list) or (None, None) if not uniquely
    solvable via direct naked-single propagation.
    """
    grid = [row[:] for row in puzzle]
    steps = []
    while True:
        empty_cells = [(r, c) for r in range(4) for c in range(4) if grid[r][c] == 0]
        if not empty_cells:
            return grid, steps

        progressed = False
        for r, c in empty_cells:
            used = get_used_digits(grid, r, c)
            if len(used) == 3:
                missing = (set([1, 2, 3, 4]) - set(used)).pop()
                used_str = ",".join(str(d) for d in used)
                steps.append(f"R{r+1}C{c+1}: used {{{used_str}}} -> {missing}")
                grid[r][c] = missing
                progressed = True
                break
        if not progressed:
            return None, None


def format_board_str(grid):
    rows_str = [",".join(str(v) for v in row) for row in grid]
    return "[" + " | ".join(rows_str) + "]"


def format_sudoku_prompt(puzzle):
    return f"Sudoku: {format_board_str(puzzle)} |"


def format_sudoku_target(cot_steps, solved_grid):
    cot_str = "; ".join(cot_steps)
    sol_str = format_board_str(solved_grid)
    return f" <think> {cot_str} </think> Solution: {sol_str}"


def create_sudoku_sample_from_mask(board, mask_coords):
    puzzle = [row[:] for row in board]
    for r, c in mask_coords:
        puzzle[r][c] = 0
    solved, cot_steps = solve_with_canonical_cot(puzzle)
    if solved is None or solved != board:
        return None
    prompt = format_sudoku_prompt(puzzle)
    target = format_sudoku_target(cot_steps, solved)
    return {
        "puzzle": puzzle,
        "solution": solved,
        "cot_steps": cot_steps,
        "prompt": prompt,
        "target": target,
        "output": format_board_str(solved),
    }


def build_sudoku_datasets(num_train=6000, num_val=400):
    all_boards = enumerate_all_4x4_sudoku_boards()
    rng = random.Random(42)
    rng.shuffle(all_boards)

    # Disjoint board split: 240 boards for training, 48 boards for unseen validation
    train_boards = all_boards[:240]
    val_boards = all_boards[240:]

    all_cells = [(r, c) for r in range(4) for c in range(4)]

    def sample_from_boards(boards_pool, count):
        samples = []
        seen = set()
        while len(samples) < count:
            b = rng.choice(boards_pool)
            num_empty = rng.randint(1, 6)
            mask = rng.sample(all_cells, num_empty)
            item = create_sudoku_sample_from_mask(b, mask)
            if item is not None and item["prompt"] not in seen:
                seen.add(item["prompt"])
                samples.append(item)
        return samples

    train_samples = sample_from_boards(train_boards, num_train)
    val_samples = sample_from_boards(val_boards, num_val)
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

        # Mask out the prompt so cross-entropy focuses 100% on CoT + Solution tokens
        t_start = max(0, len(p_ids) - 1)
        t_end = min(L, len(p_ids) - 1 + len(t_ids))
        if t_end > t_start:
            m_arr[i, t_start:t_end] = 1.0

    return x_arr, y_arr, m_arr


print("Generating deterministic Sudoku CoT datasets (disjoint train/val boards)...")
train_samples, val_samples = build_sudoku_datasets(num_train=6000, num_val=400)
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
def generate_greedy_mla(params, prompt_text, max_new_tokens=240):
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


def generate_greedy_batch_mla(params, prompts, cos, sin, max_new_tokens=240):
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


def parse_predicted_board(gen_text):
    """
    Extracts `Solution: [r1 | r2 | r3 | r4]` from `gen_text` into a 4x4 int list,
    or returns None if malformed.
    """
    if "Solution:" not in gen_text:
        return None
    after = gen_text.split("Solution:")[-1].strip()
    if "[" not in after or "]" not in after:
        return None
    inner = after[after.find("[") + 1 : after.find("]")]
    row_strs = [r.strip() for r in inner.split("|")]
    if len(row_strs) != 4:
        return None
    board = []
    for rs in row_strs:
        parts = [p.strip() for p in rs.split(",")]
        if len(parts) != 4:
            return None
        try:
            row = [int(p) for p in parts]
        except ValueError:
            return None
        board.append(row)
    return board


def verify_sudoku_solution(puzzle, pred_board):
    """
    Verifies that `pred_board` is a valid 4x4 Sudoku solution AND respects
    all non-zero clues in `puzzle`.
    """
    if pred_board is None or not is_valid_4x4_board(pred_board):
        return False
    for r in range(4):
        for c in range(4):
            if puzzle[r][c] != 0 and pred_board[r][c] != puzzle[r][c]:
                return False
    return True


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
    cot_matches = 0
    subset = val_samples[:num_probe_samples]
    prompts = [s["prompt"] for s in subset]
    gens = generate_greedy_batch_mla(params, prompts, cos, sin, max_new_tokens=240)
    for s, gen in zip(subset, gens):
        pred_board = parse_predicted_board(gen)
        if pred_board == s["solution"]:
            exact_matches += 1
        if gen.strip() == s["target"].strip():
            cot_matches += 1

    em_acc = (exact_matches / max(1, len(subset))) * 100.0
    cot_acc = (cot_matches / max(1, len(subset))) * 100.0
    return val_loss, em_acc, cot_acc


def render_ascii_sudoku(board):
    if board is None:
        return "    [Malformed Board]"
    lines = ["    +-----+-----+"]
    for r in range(4):
        r_vals = [str(v) if v != 0 else "." for v in board[r]]
        lines.append(f"    | {r_vals[0]} {r_vals[1]} | {r_vals[2]} {r_vals[3]} |")
        if r == 1:
            lines.append("    +-----+-----+")
    lines.append("    +-----+-----+")
    return "\n".join(lines)


# ==============================================================================
# 6. AUTOMATED TEST SUITE (OPTION [f])
# ==============================================================================
def run_automated_test_suite(ckpt_mgr):
    print("\n" + "=" * 70)
    print("  CHAPTER 17: CAUSAL MLA SUDOKU AI (CoT) — AUTOMATED TEST SUITE")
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
    # Battery 1: In-Distribution Unseen Sudoku Board Exact Match (n=50)
    # ------------------------------------------------------------------
    print("\n  [Battery 1/3] Unseen Validation Sudoku Boards Evaluation (n=50)")
    n_eval = 50
    board_em = 0
    full_trace_em = 0
    cell_correct = 0
    cell_total = 0

    eval_subset = val_samples[:n_eval]
    eval_prompts = [s["prompt"] for s in eval_subset]
    eval_gens = generate_greedy_batch_mla(params, eval_prompts, cos, sin, max_new_tokens=240)

    for i, (s, gen) in enumerate(zip(eval_subset, eval_gens)):
        pred_board = parse_predicted_board(gen)
        if pred_board == s["solution"]:
            board_em += 1
        if gen.strip() == s["target"].strip():
            full_trace_em += 1
        if pred_board is not None:
            for r in range(4):
                for c in range(4):
                    if s["puzzle"][r][c] == 0:
                        cell_total += 1
                        if pred_board[r][c] == s["solution"][r][c]:
                            cell_correct += 1
        else:
            for r in range(4):
                for c in range(4):
                    if s["puzzle"][r][c] == 0:
                        cell_total += 1

        if i < 3:
            print(f"    Sample {i+1}: {s['prompt']}")
            print(f"      Gen CoT+Sol: {gen.strip()}")

    em_rate = (board_em / n_eval) * 100.0
    trace_rate = (full_trace_em / n_eval) * 100.0
    cell_rate = (cell_correct / max(1, cell_total)) * 100.0
    print(f"    -> Solved Board Exact Match : {em_rate:.1f}% ({board_em}/{n_eval})")
    print(f"    -> Full CoT Trace Match     : {trace_rate:.1f}% ({full_trace_em}/{n_eval})")
    print(f"    -> Empty Cell Accuracy      : {cell_rate:.1f}% ({cell_correct}/{cell_total})")

    # ------------------------------------------------------------------
    # Battery 2: Boundary & Multi-Constraint Deduction Edge Cases
    # ------------------------------------------------------------------
    print("\n  [Battery 2/3] Boundary & Cascading Constraint Deduction Edge Cases")
    ref_board = [
        [1, 4, 3, 2],
        [2, 3, 1, 4],
        [4, 1, 2, 3],
        [3, 2, 4, 1],
    ]
    edge_masks = [
        ("Single Empty Cell (1 Missing)", [(0, 2)]),
        ("All Four Corners Empty (4 Missing)", [(0, 0), (0, 3), (3, 0), (3, 3)]),
        ("Main Diagonal Empty (4 Missing)", [(0, 0), (1, 1), (2, 2), (3, 3)]),
        ("6-Cell Cascading Multi-Box Deduction", [(0, 1), (0, 2), (1, 0), (2, 3), (3, 1), (3, 2)]),
    ]
    edge_passed = 0
    for name, mask in edge_masks:
        sample = create_sudoku_sample_from_mask(ref_board, mask)
        gen = generate_greedy_mla(params, sample["prompt"], max_new_tokens=240)
        pred_board = parse_predicted_board(gen)
        ok = verify_sudoku_solution(sample["puzzle"], pred_board) and (pred_board == sample["solution"])
        if ok:
            edge_passed += 1
        status = "PASS" if ok else "FAIL"
        print(f"    [{status}] {name}: Pred={format_board_str(pred_board) if pred_board else 'None'}")

    edge_rate = (edge_passed / len(edge_masks)) * 100.0
    print(f"    -> Edge Case Pass Rate: {edge_rate:.1f}% ({edge_passed}/{len(edge_masks)})")

    # ------------------------------------------------------------------
    # Battery 3: Row/Col/Subgrid Mathematical Validity & CoT Format Guard
    # ------------------------------------------------------------------
    print("\n  [Battery 3/3] Sudoku Constraint Satisfaction & MLA KV-Cache Format Guard (n=10)")
    n_fmt = 10
    valid_constraints = 0
    for s in val_samples[:n_fmt]:
        gen = generate_greedy_mla(params, s["prompt"], max_new_tokens=240)
        pred_board = parse_predicted_board(gen)
        has_cot = ("<think>" in gen and "</think>" in gen and "Solution:" in gen and "->" in gen)
        if has_cot and verify_sudoku_solution(s["puzzle"], pred_board):
            valid_constraints += 1

    fmt_rate = (valid_constraints / n_fmt) * 100.0
    print(f"    -> Valid CoT + Latin/Subgrid Constraint Rate: {fmt_rate:.1f}% ({valid_constraints}/{n_fmt})")

    print("\n" + "=" * 70)
    overall_pass = (em_rate >= 85.0 and edge_rate >= 75.0 and fmt_rate >= 85.0)
    if overall_pass:
        print("  OVERALL RESULT: PASS (All 3 Causal MLA Sudoku CoT Test Batteries Passed)")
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
    print("  Interactive Sudoku CoT Solver (Press Enter for unseen puzzle, 'q' to quit)")
    print("=" * 60)
    rng = random.Random()
    while True:
        cmd = input("\nPress Enter to sample an unseen Sudoku puzzle (or 'q' to quit): ").strip().lower()
        if cmd in ("q", "quit", "exit"):
            break
        s = rng.choice(val_samples)
        gen = generate_greedy_mla(params, s["prompt"], max_new_tokens=240)
        pred_board = parse_predicted_board(gen)
        valid = verify_sudoku_solution(s["puzzle"], pred_board)

        print(f"\n  Prompt     : {s['prompt']}")
        print("  Initial Puzzle:")
        print(render_ascii_sudoku(s["puzzle"]))
        print(f"\n  Model CoT  : {gen.strip()}")
        print(f"  Valid Grid : {valid} | Exact Match: {pred_board == s['solution']}")
        print("  Solved Board:")
        print(render_ascii_sudoku(pred_board))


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
    print("  Chapter 17: Spark MLA — Causal Sudoku AI (Chain-of-Thought)")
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

            val_loss, em_acc, cot_acc = evaluate_validation_metrics(params, cos, sin, num_probe_samples=50)
            print(
                f"Step {step}/{CONFIG['total_steps']} | "
                f"Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val Acc: {em_acc:.1f}% (CoT EM: {cot_acc:.1f}%) | lr: {lr:.2e}"
            )

            auditor.log_event(
                step=step,
                loss=avg_loss,
                val=val_loss,
                em=em_acc,
                lr=lr,
            )
            auditor.flush_log()

            is_best = (em_acc > best_val_acc) or (em_acc == best_val_acc and val_loss < best_val_loss)
            if is_best:
                best_val_acc = em_acc
                best_val_loss = min(best_val_loss, val_loss)
            ckpt_mgr.save(
                params=params,
                opt_state=opt_state,
                step=step,
                metrics={
                    "loss": avg_loss,
                    "val_loss": val_loss,
                    "val_acc": em_acc,
                    "full_result_acc": em_acc,
                },
                is_best=is_best,
                detector_ref=patience_detector,
                elapsed_seconds=time.time() - t0,
            )

            # Display one qualitative sample trace
            probe = val_samples[step % len(val_samples)]
            gen_probe = generate_greedy_batch_mla(params, [probe["prompt"]], cos, sin, max_new_tokens=240)[0]
            print(f"  [Probe] Prompt : {probe['prompt']}")
            print(f"  [Probe] Target : {probe['target'].strip()}")
            print(f"  [Probe] Model  : {gen_probe.strip()}")

            should_stop, stop_msg = patience_detector(em_acc)
            if should_stop:
                print(f"  [Patience] {stop_msg} at step {step}. Stopping early.")
                break

            if em_acc >= 97.5 and val_loss < 0.03 and step >= 600:
                print(f"  [Converged] Val Acc reached {em_acc:.1f}% at step {step}. Training complete!")
                break


if __name__ == "__main__":
    main()

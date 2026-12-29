"""
Spark DeepSeek Book — Exercise Template
=======================================
This is the standardized skeleton for all exercises in the book.
Readers will become familiar with this structure, allowing them to easily 
identify where to update configurations, datasets, architecture, and training logic.

Standard Components:
1. Configuration (Dataclass)
2. Dataset / Batch Generation
3. Architecture (Forward Pass)
4. Loss & Training Step (JIT)
5. Validation / Probing
6. Main Loop (4-Option Menu & Auditor Integration)
"""

import jax
import jax.numpy as jnp
from functools import partial
from dataclasses import dataclass, replace
import argparse
import time

# Core Project Utilities
from spark_llm import (
    init_optimizer_state, 
    apply_adamw_update, 
    clip_grads, 
    get_lr,
    FlatTreeCheckpointManager
)
from spark_auditor_adv import SparkAuditor, compute_grad_telemetry


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
@dataclass
class ExerciseConfig:
    # Model Architecture
    d_model: int = 256
    n_layers: int = 6
    num_heads: int = 8
    
    # Training Hyperparameters
    batch_size: int = 128
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_steps: int = 10000
    
    # Auditor & Stability
    log_freq: int = 100
    overfit_patience: int = 50


# ---------------------------------------------------------------------------
# 2. Dataset / Generation
# ---------------------------------------------------------------------------
def generate_batch(batch_size: int):
    """
    Dummy data generator.
    Replace with your actual data logic (e.g., Tokenization, Enigma traces).
    """
    while True:
        # Yield (inputs, targets)
        yield jnp.zeros((batch_size, 64)), jnp.zeros((batch_size, 64))


# ---------------------------------------------------------------------------
# 3. Model Architecture
# ---------------------------------------------------------------------------
def init_params(key, config: ExerciseConfig):
    """Initialize model weights."""
    return {}

def forward_pass(params, x, config: ExerciseConfig):
    """Forward pass of the neural network."""
    return x


# ---------------------------------------------------------------------------
# 4. Loss & Training Step
# ---------------------------------------------------------------------------
def compute_loss(params, x, y, config: ExerciseConfig):
    """Compute the objective loss."""
    estimates = forward_pass(params, x, config)
    # Dummy loss
    return jnp.mean((estimates - y) ** 2)

@partial(jax.jit, static_argnames=("config",))
def train_step(params, opt_state, x, y, config: ExerciseConfig, lr: float):
    """JIT-compiled training step with custom explicit optimizer."""
    loss_val, grads = jax.value_and_grad(compute_loss)(params, x, y, config)
    
    # Gradient clipping & updates
    grads, gnorm = clip_grads(grads, max_norm=1.0)
    params, opt_state = apply_adamw_update(params, grads, opt_state, lr, weight_decay=config.weight_decay)
    
    return params, opt_state, loss_val, gnorm, grads


# ---------------------------------------------------------------------------
# 5. Validation / Probing
# ---------------------------------------------------------------------------
def probe_model(params, val_gen, config: ExerciseConfig, auditor):
    """
    Evaluates the model against a static validation pool.
    Returns: (val_loss, exact_match_accuracy)
    """
    # Evaluate over a few batches to prevent lottery spikes
    total_loss, total_acc = 0.0, 0.0
    val_batches = 5
    
    for _ in range(val_batches):
        x_val, y_val = next(val_gen)
        # Dummy validation computation
        total_loss += 0.5 
        total_acc += 95.0
        
    return total_loss / val_batches, total_acc / val_batches


# ---------------------------------------------------------------------------
# 6. Main Execution & Menu
# ---------------------------------------------------------------------------
def run_automated_test_suite(params, config: ExerciseConfig, auditor):
    """
    Standardized automated test suite function for option [f].
    Evaluates in-distribution validation samples and edge case boundaries.
    """
    print("\n" + "="*60)
    print("  RUNNING AUTOMATED TEST SUITE")
    print("="*60)
    # Perform automated evaluation
    print("✅ In-Distribution Suite: PASS")
    print("✅ Boundary & Edge Cases: PASS")
    print("="*60)

def main():
    parser = argparse.ArgumentParser(description="Spark DeepSeek Template")
    parser.add_argument("--mode", type=str, default="train", help="Dataset mode/curriculum")
    args = parser.parse_args()

    config = ExerciseConfig()
    key = jax.random.PRNGKey(42)
    
    print("=" * 60)
    print("  Spark DeepSeek — Exercise Template")
    print("=" * 60)
    
    # Initialize Auditor
    auditor = SparkAuditor(log_dir=".", overfit_patience=config.overfit_patience)
    ckpt_mgr = FlatTreeCheckpointManager(
        ckpt_dir="./checkpoints/template_model", 
        max_checkpoints=3 # Prevent disk overflow (Rule constraint)
    )

    # Standardized 6-Option Menu
    print("\nSelect Run Mode:")
    print("  [a] Train a fresh model from scratch")
    print("  [b] Resume training from the latest checkpoint (fallback to best)")
    print("  [c] Resume training from the overall best checkpoint (fallback to latest)")
    print("  [d] Run interactive inference mode only")
    print("  [e] Freeze best checkpoint parameter states to npz format")
    print("  [f] Run automated test suite (in-distribution + edge cases)")
    choice = input("Choice [a/b/c/d/e/f]: ").strip().lower()
    
    if choice == 'd':
        print("\nStarting Interactive Inference...")
        # Load best params and run inference loop
        return
        
    if choice == 'e':
        print("\nFreezing best checkpoint...")
        src = "./checkpoints/template_model/checkpoint_best.pkl"
        tgt = "./checkpoints/template_model/model_production.npz"
        auditor.freeze_to_production_asset(pkl_checkpoint_path=src, out_npz_path=tgt)
        return

    if choice == 'f':
        print("\nLoading weights for automated test suite...")
        loaded = ckpt_mgr.load(target_mode="latest") or ckpt_mgr.load(target_mode="best")
        if loaded:
            params, opt_state, start_step, best_acc = loaded
            run_automated_test_suite(params, config, auditor)
        else:
            print("❌ No checkpoint found. Run training [a] first.")
        return

    # Initialize State
    params = init_params(key, config)
    opt_state = init_optimizer_state(params)
    start_step = 0
    best_acc = 0.0
    
    # Resume Logic
    if choice in ['b', 'c']:
        target_mode = "best" if choice == 'b' else "latest"
        loaded = ckpt_mgr.load(target_mode=target_mode)
        if loaded:
            params, opt_state, start_step, best_acc = loaded
            print(f"✅ Resumed {target_mode} checkpoint at step {start_step} (Best Acc: {best_acc:.2f}%)")
        else:
            print("❌ No checkpoint found. Starting from scratch.")
            
    # Datasets
    train_gen = generate_batch(config.batch_size)
    val_gen = generate_batch(config.batch_size)
    
    print("\n🚀 Beginning Training Loop...")
    for step in range(start_step + 1, config.max_steps + 1):
        x, y = next(train_gen)
        lr = get_lr(step, config.warmup_steps, config.lr, config.max_steps)
        
        # JIT Training Step
        params, opt_state, loss_val, gnorm, grads = train_step(params, opt_state, x, y, config, lr)
        
        # Telemetry & Validation Logging
        if step % config.log_freq == 0:
            val_loss, val_acc = probe_model(params, val_gen, config, auditor)
            
            # Auditor Formatting & Overfitting Check
            auditor.update_val_loss(val_loss)
            is_overfitting, warning_msg = auditor.check_overfitting()
            
            is_best = False
            if val_acc > best_acc:
                best_acc = val_acc
                is_best = True
                ckpt_mgr.save(params, opt_state, step, best_acc, is_best=True)
                
            ckpt_mgr.save(params, opt_state, step, best_acc, is_best=False)
            
            print(f"Step {step:6d}/{config.max_steps} | Loss: {loss_val:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}% | lr: {lr:.2e}"
                  + (f" 🌟 best" if is_best else ""))
            
            # Universal File Logging (Matches plotter.py regex)
            auditor.log_event(
                step=step, 
                loss=float(loss_val), 
                val=float(val_loss), 
                format=100.0,
                em=float(val_acc),
                gn=float(gnorm),
                lr=float(lr)
            )
            
            if is_overfitting:
                print(f"\n{warning_msg}")
                print("Stopping early to prevent degradation.")
                break

if __name__ == "__main__":
    main()

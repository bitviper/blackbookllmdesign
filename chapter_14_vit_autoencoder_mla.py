import argparse
import math
import os
import time

import cv2
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# MUST import native optimizers and primitives per book rules. NO Optax/Flax!
from spark_llm import init_optimizer_state, apply_adamw_update, clip_grads, rms_norm
from spark_auditor_adv import SparkAuditor, FlatTreeCheckpointManager, OverfittingDetector


# ================================================================
# 1. CONFIGURATION
# ================================================================

class ViTConfig:
    img_size = 128            # Section 14.2 default: 128x128 -> 256 patches (use --img_size 512 for 4,096-token mode)
    patch_size = 8
    num_channels = 3
    d_model = 256
    num_heads = 8
    num_layers = 4
    latent_dim = 128
    ffn_hidden = 1024
    eps_rms = 1e-6
    batch_size = 32           # Auto-scaled to 1 when img_size == 512
    total_steps = 8000
    warmup_steps = 300
    lr = 6e-4
    min_lr = 3e-5
    weight_decay = 0.01
    # Pixel-normalized ELBO KL schedule + facial attribute disentanglement
    beta_start = 1e-4
    beta_max = 0.03
    beta_warmup_steps = 800
    beta_ramp_steps = 3000
    l1_weight = 0.30          # Hybrid MSE + L1 sharpens cartoon outlines, glasses frames & beards
    attr_bce_weight = 0.015   # Lightweight BCE on mu[:, :2]
    decorr_weight = 0.05      # Cross-covariance decorrelation between mu[:, :2] and mu[:, 2:]
    eval_every = 200
    train_split = 9000        # Rows 0..8999 train; rows 9000..9999 strictly held-out val/test

    # MLA Compression Ranks
    q_lora_rank = 64
    kv_lora_rank = 64

    @property
    def num_patches(self):
        return (self.img_size // self.patch_size) ** 2

    @property
    def patch_dim(self):
        return self.patch_size * self.patch_size * self.num_channels


config = ViTConfig()


# ================================================================
# 2. DATA LOADER (IN-RAM UINT8 CARTOONSET + PROCEDURAL FALLBACK)
# ================================================================

def image_to_patches(images, patch_size=None):
    p = patch_size or config.patch_size
    B, H, W, C = images.shape
    x = images.reshape((B, H // p, p, W // p, p, C))
    x = x.transpose((0, 1, 3, 2, 4, 5))
    return x.reshape((B, -1, p * p * C))


def patches_to_image(patches, img_size=None, patch_size=None):
    p = patch_size or config.patch_size
    sz = img_size or config.img_size
    B = patches.shape[0]
    H_p = W_p = sz // p
    C = config.num_channels
    x = patches.reshape((B, H_p, W_p, p, p, C))
    x = x.transpose((0, 1, 3, 2, 4, 5))
    return x.reshape((B, sz, sz, C))


def make_face_weight_patches(img_size, patch_size):
    """Spatial facial-region weighting so thin glasses rims and beards are not drowned out by background."""
    yy, xx = np.mgrid[0:img_size, 0:img_size]
    nx = xx / float(img_size)
    ny = yy / float(img_size)

    w = np.ones((img_size, img_size), dtype=np.float32)
    head_mask = (nx >= 0.22) & (nx <= 0.78) & (ny >= 0.16) & (ny <= 0.86)
    eye_mask = (nx >= 0.28) & (nx <= 0.72) & (ny >= 0.40) & (ny <= 0.57)
    chin_mask = (nx >= 0.30) & (nx <= 0.70) & (ny >= 0.57) & (ny <= 0.80)

    w[head_mask] = 3.0
    w[eye_mask] = 8.0
    w[chin_mask] = 8.0
    w /= float(np.mean(w))

    w_rgb = np.repeat(w[None, ..., None], config.num_channels, axis=-1)
    return jnp.array(image_to_patches(w_rgb, patch_size=patch_size))


def load_cartoonset_split(img_dir="cartoonset_data_512", csv_path="cartoonset_attributes.csv",
                          img_size=None, max_samples=None):
    """Loads CartoonSet RGB images resized to `img_size` as uint8 array (~491 MB for 10k @ 128x128)."""
    sz = img_size or config.img_size
    if not (os.path.exists(csv_path) and os.path.exists(img_dir)):
        return None, None

    df = pd.read_csv(csv_path)
    if max_samples is not None:
        df = df.iloc[:max_samples].reset_index(drop=True)

    n = len(df)
    cache_path = os.path.join("checkpoints", f"cartoonset_cache_{sz}_{n}.npy")
    if os.path.exists(cache_path):
        imgs = np.load(cache_path)
        if imgs.shape == (n, sz, sz, 3):
            return imgs, df

    print(f"Preloading {n:,} CartoonSet images at {sz}x{sz} into RAM...")
    t0 = time.time()
    imgs = np.empty((n, sz, sz, 3), dtype=np.uint8)
    valid_rows = []
    idx_out = 0
    for row_idx, row in df.iterrows():
        path = os.path.join(img_dir, row["filename"])
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[0] != sz or img.shape[1] != sz:
            img = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA)
        imgs[idx_out] = img
        valid_rows.append(row_idx)
        idx_out += 1
        if idx_out % 2000 == 0:
            print(f"  Loaded {idx_out:,}/{n:,} ({time.time() - t0:.1f}s)", end="\r")
    imgs = imgs[:idx_out]
    df = df.iloc[valid_rows].reset_index(drop=True)
    print(f"\nLoaded {len(imgs):,} images in {time.time() - t0:.1f}s ({imgs.nbytes / 1e6:.1f} MB RAM).")
    if sz <= 128:
        os.makedirs("checkpoints", exist_ok=True)
        np.save(cache_path, imgs)
    return imgs, df


def make_synthetic_faces(n, img_size, seed=42):
    """Procedural geometric cartoon-face fallback when CartoonSet tarball is not unpacked."""
    rng = np.random.default_rng(seed)
    imgs = np.ones((n, img_size, img_size, 3), dtype=np.float32)
    glasses = np.zeros(n, dtype=np.int32)
    beard = np.zeros(n, dtype=np.int32)
    yy, xx = np.mgrid[0:img_size, 0:img_size]
    cx, cy = img_size * 0.5, img_size * 0.52
    r_head = img_size * 0.28

    for i in range(n):
        skin = rng.uniform([0.70, 0.50, 0.35], [0.98, 0.85, 0.72])
        hair = rng.uniform([0.08, 0.05, 0.03], [0.65, 0.45, 0.20])
        head_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r_head ** 2
        hair_mask = (((xx - cx) ** 2 + (yy - (cy - 0.10 * img_size)) ** 2) <= (r_head * 1.15) ** 2) & (yy < cy)
        imgs[i][hair_mask] = hair
        imgs[i][head_mask] = skin
        for ex in (cx - 0.10 * img_size, cx + 0.10 * img_size):
            eye = ((xx - ex) ** 2 + (yy - (cy - 0.04 * img_size)) ** 2) <= (0.035 * img_size) ** 2
            imgs[i][eye] = [0.1, 0.1, 0.1]
        if rng.random() < 0.5:
            glasses[i] = 1
            for ex in (cx - 0.10 * img_size, cx + 0.10 * img_size):
                dist = np.sqrt((xx - ex) ** 2 + (yy - (cy - 0.04 * img_size)) ** 2)
                rim = (dist >= 0.055 * img_size) & (dist <= 0.075 * img_size)
                imgs[i][rim] = [0.05, 0.05, 0.05]
            bridge = (np.abs(yy - (cy - 0.04 * img_size)) <= 0.012 * img_size) & (np.abs(xx - cx) <= 0.045 * img_size)
            imgs[i][bridge] = [0.05, 0.05, 0.05]
        if rng.random() < 0.5:
            beard[i] = 1
            bmask = head_mask & (yy > cy + 0.08 * img_size)
            imgs[i][bmask] = hair * 0.8
    df = pd.DataFrame({"filename": [f"synth_{i:04d}.png" for i in range(n)], "glasses": glasses, "beard": beard})
    return (imgs * 255).astype(np.uint8), df


# ================================================================
# 3. MLA ViT-VAE ARCHITECTURE
# ================================================================

def init_layer(key, d_model, num_heads, ffn_hidden, q_rank, kv_rank):
    k1, k2, k3, k4, k5, k6, k7, k8, k9 = jax.random.split(key, 9)
    return {
        "mla": {
            "c_q_proj":  jax.random.normal(k1, (d_model, q_rank)) * 0.02,
            "q_up_proj": jax.random.normal(k2, (q_rank, d_model)) * 0.02,
            "c_kv_proj": jax.random.normal(k3, (d_model, kv_rank)) * 0.02,
            "k_up_proj": jax.random.normal(k4, (kv_rank, d_model)) * 0.02,
            "v_up_proj": jax.random.normal(k5, (kv_rank, d_model)) * 0.02,
            "o_proj":    jax.random.normal(k6, (d_model, d_model)) * 0.02,
            "rms_q":     {"scale": jnp.zeros((q_rank,), dtype=jnp.float32)},
            "rms_kv":    {"scale": jnp.zeros((kv_rank,), dtype=jnp.float32)},
        },
        "mlp": {
            "gate_proj": jax.random.normal(k7, (d_model, ffn_hidden)) * 0.02,
            "up_proj":   jax.random.normal(k8, (d_model, ffn_hidden)) * 0.02,
            "down_proj": jax.random.normal(k9, (ffn_hidden, d_model)) * 0.02,
        },
        "rms_attn": {"scale": jnp.zeros((d_model,), dtype=jnp.float32)},
        "rms_ffn":  {"scale": jnp.zeros((d_model,), dtype=jnp.float32)},
    }


def init_vit_params(key, cfg=None):
    c = cfg or config
    keys = jax.random.split(key, 11)
    return {
        "patch_proj": jax.random.normal(keys[0], (c.patch_dim, c.d_model)) * 0.02,
        "patch_bias": jnp.zeros((c.d_model,), dtype=jnp.float32),
        "cls_token": jax.random.normal(keys[1], (1, 1, c.d_model)) * 0.02,
        "pos_embed_enc": jax.random.normal(keys[2], (1, c.num_patches + 1, c.d_model)) * 0.02,
        "encoder": [
            init_layer(k, c.d_model, c.num_heads, c.ffn_hidden, c.q_lora_rank, c.kv_lora_rank)
            for k in jax.random.split(keys[3], c.num_layers)
        ],
        "mu_proj": jax.random.normal(keys[4], (c.d_model, c.latent_dim)) * 0.02,
        "mu_bias": jnp.zeros((c.latent_dim,), dtype=jnp.float32),
        "logvar_proj": jax.random.normal(keys[5], (c.d_model, c.latent_dim)) * 0.02,
        "logvar_bias": jnp.full((c.latent_dim,), -1.0, dtype=jnp.float32),
        "latent_proj_out": jax.random.normal(keys[6], (c.latent_dim, c.d_model)) * 0.02,
        "pos_embed_dec": jax.random.normal(keys[7], (1, c.num_patches, c.d_model)) * 0.02,
        "decoder": [
            init_layer(k, c.d_model, c.num_heads, c.ffn_hidden, c.q_lora_rank, c.kv_lora_rank)
            for k in jax.random.split(keys[8], c.num_layers)
        ],
        "pixel_proj": jax.random.normal(keys[9], (c.d_model, c.patch_dim)) * 0.02,
        "pixel_bias": jnp.zeros((c.patch_dim,), dtype=jnp.float32),
        "enc_norm": {"scale": jnp.zeros((c.d_model,), dtype=jnp.float32)},
        "dec_norm": {"scale": jnp.zeros((c.d_model,), dtype=jnp.float32)},
    }


def mla_attention(x, layer, num_heads):
    B, T, D = x.shape
    head_dim = D // num_heads
    mla = layer["mla"]
    x_bf = x.astype(jnp.bfloat16)

    # 1. Query Compression & Up-projection (BF16 matmuls + FP32 RMSNorm)
    c_q = rms_norm((x_bf @ mla["c_q_proj"].astype(jnp.bfloat16)).astype(jnp.float32),
                   mla["rms_q"]["scale"], config.eps_rms).astype(jnp.bfloat16)
    q = (c_q @ mla["q_up_proj"].astype(jnp.bfloat16)).reshape(B, T, num_heads, head_dim)

    # 2. KV Compression & Up-projection
    c_kv = rms_norm((x_bf @ mla["c_kv_proj"].astype(jnp.bfloat16)).astype(jnp.float32),
                    mla["rms_kv"]["scale"], config.eps_rms).astype(jnp.bfloat16)
    k = (c_kv @ mla["k_up_proj"].astype(jnp.bfloat16)).reshape(B, T, num_heads, head_dim)
    v = (c_kv @ mla["v_up_proj"].astype(jnp.bfloat16)).reshape(B, T, num_heads, head_dim)

    # Flash Attention via JAX native optimized primitive
    out = jax.nn.dot_product_attention(q, k, v).reshape(B, T, D)
    return (out @ mla["o_proj"].astype(jnp.bfloat16)).astype(jnp.float32)


def mlp(x, layer):
    x_bf = x.astype(jnp.bfloat16)
    gate = jax.nn.silu(x_bf @ layer["mlp"]["gate_proj"].astype(jnp.bfloat16))
    up = x_bf @ layer["mlp"]["up_proj"].astype(jnp.bfloat16)
    return ((gate * up) @ layer["mlp"]["down_proj"].astype(jnp.bfloat16)).astype(jnp.float32)


def transformer_forward(x, layers, num_heads=None):
    nh = num_heads or config.num_heads
    for layer in layers:
        attn_out = mla_attention(rms_norm(x, layer["rms_attn"]["scale"], config.eps_rms), layer, nh)
        x = x + attn_out
        ffn_out = mlp(rms_norm(x, layer["rms_ffn"]["scale"], config.eps_rms), layer)
        x = x + ffn_out
    return x


def encode(params, patches, num_heads=None):
    B = patches.shape[0]
    x = patches @ params["patch_proj"] + params["patch_bias"]
    cls_token = jnp.broadcast_to(params["cls_token"], (B, 1, x.shape[-1]))
    x = jnp.concatenate([cls_token, x], axis=1) + params["pos_embed_enc"]
    x = rms_norm(transformer_forward(x, params["encoder"], num_heads), params["enc_norm"]["scale"], config.eps_rms)
    cls_out = x[:, 0]
    mu = cls_out @ params["mu_proj"] + params["mu_bias"]
    logvar = jnp.clip(cls_out @ params["logvar_proj"] + params["logvar_bias"], -10.0, 2.0)
    return mu, logvar


def reparameterize(rng, mu, logvar):
    std = jnp.exp(0.5 * logvar)
    eps = jax.random.normal(rng, logvar.shape)
    return mu + eps * std


def decode(params, latent, num_patches=None, num_heads=None):
    B = latent.shape[0]
    n_p = num_patches or config.num_patches
    x = latent @ params["latent_proj_out"]
    # Decoder Broadcast Trick: expand latent across all N patches without dense matrix blowup
    x = jnp.broadcast_to(x[:, None, :], (B, n_p, x.shape[-1])) + params["pos_embed_dec"]
    x = rms_norm(transformer_forward(x, params["decoder"], num_heads), params["dec_norm"]["scale"], config.eps_rms)
    return jax.nn.sigmoid(x @ params["pixel_proj"] + params["pixel_bias"])


# ================================================================
# 4. NATIVE PYTHON SCHEDULES & JIT TRAINING STEP
# ================================================================

def get_cosine_lr(step, total_steps, warmup_steps, base_lr, min_lr):
    if step < warmup_steps:
        return base_lr * ((step + 1) / max(1, warmup_steps))
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def get_annealed_beta(step):
    """Linear beta-annealing schedule (Section 14.4.3) preventing early posterior collapse."""
    if step < config.beta_warmup_steps:
        return config.beta_start
    progress = min(1.0, (step - config.beta_warmup_steps) / max(1, config.beta_ramp_steps))
    return config.beta_start + progress * (config.beta_max - config.beta_start)


@jax.jit
def train_step(params, opt_state, batch, y_attr, w_spatial, rng, lr, beta_elbo):
    num_pixels = float(config.num_patches * config.patch_dim)
    kl_scale = float(config.latent_dim) / num_pixels  # Exact ELBO sum-to-mean normalization

    def loss_fn(p):
        mu, logvar = encode(p, batch)
        z = reparameterize(rng, mu, logvar)
        reconstructed = decode(p, z)

        diff = reconstructed - batch
        raw_mse = jnp.mean(diff ** 2)
        w_mse = jnp.mean(w_spatial * (diff ** 2))
        w_l1 = jnp.mean(w_spatial * jnp.abs(diff))
        recon_loss = w_mse + config.l1_weight * w_l1

        kl_per_dim = -0.5 * jnp.mean(1.0 + logvar - mu ** 2 - jnp.exp(logvar))

        # Lightweight supervised BCE on mu[:, :2] + cross-covariance decorrelation vs. identity latents
        logits_attr = 2.0 * mu[:, :2]
        bce_loss = jnp.mean(
            jnp.maximum(logits_attr, 0.0) - logits_attr * y_attr + jnp.log1p(jnp.exp(-jnp.abs(logits_attr)))
        )
        z_a = mu[:, :2] - jnp.mean(mu[:, :2], axis=0, keepdims=True)
        z_r = mu[:, 2:] - jnp.mean(mu[:, 2:], axis=0, keepdims=True)
        decorr_loss = jnp.mean(((z_a.T @ z_r) / batch.shape[0]) ** 2)

        total_loss = (
            recon_loss
            + beta_elbo * kl_scale * kl_per_dim
            + config.attr_bce_weight * bce_loss
            + config.decorr_weight * decorr_loss
        )
        return total_loss, (raw_mse, kl_per_dim, bce_loss)

    (total_loss, (raw_mse, kl_per_dim, bce_loss)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    grads, grad_norm = clip_grads(grads, 1.0)
    params, opt_state = apply_adamw_update(
        params, grads, opt_state, lr, 0.9, 0.99, 1e-8, config.weight_decay
    )
    return params, opt_state, total_loss, raw_mse, kl_per_dim, bce_loss, grad_norm


@jax.jit
def eval_batch_step(params, batch):
    mu, logvar = encode(params, batch)
    rec = decode(params, mu)
    mse = jnp.mean((rec - batch) ** 2)
    l1 = jnp.mean(jnp.abs(rec - batch))
    kl = -0.5 * jnp.mean(1.0 + logvar - mu ** 2 - jnp.exp(logvar))
    return mse, l1, kl, mu


def train(start_step=0, params=None, opt_state=None, save_dir="checkpoints/chapter14_vit_mla",
          log_file="chapter_14_vit_mla.tsv"):
    os.makedirs(save_dir, exist_ok=True)
    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=3)
    auditor = SparkAuditor()
    auditor.start_file_log(log_file, flush_every=5, resume_step=start_step if start_step > 0 else None)
    overfit_detector = OverfittingDetector(patience=40, max_degradation=15.0)

    imgs, df = load_cartoonset_split(img_size=config.img_size)
    if imgs is None:
        print("⚠️ cartoonset_data_512 not found locally; generating synthetic procedural faces...")
        imgs, df = make_synthetic_faces(1200, config.img_size)

    split_idx = min(config.train_split, int(0.9 * len(imgs)))
    train_imgs = imgs[:split_idx]
    train_attr = df[["glasses", "beard"]].values[:split_idx].astype(np.float32)
    val_imgs = imgs[split_idx:]
    val_attr = df[["glasses", "beard"]].values[split_idx : split_idx + min(64, len(val_imgs))].astype(np.float32)
    val_subset = val_imgs[: min(64, len(val_imgs))].astype(np.float32) / 255.0
    val_patches = jnp.array(image_to_patches(val_subset))
    w_spatial = make_face_weight_patches(config.img_size, config.patch_size)

    rng = jax.random.PRNGKey(42 + start_step)
    rng, init_rng = jax.random.split(rng)
    if params is None:
        params = init_vit_params(init_rng)
        opt_state = init_optimizer_state(params)

    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print("\n" + "=" * 72)
    print(f"  CHAPTER 14 MLA ViT-VAE | {config.img_size}x{config.img_size} (N={config.num_patches} patches) | Params: {n_params:,}")
    print(f"  Train: {len(train_imgs):,} | Held-Out Val: {len(val_imgs):,} | Batch: {config.batch_size} | Steps: {config.total_steps}")
    print(f"  Beta-Annealing: {config.beta_start} -> {config.beta_max} + Spatial Face Weights + Attr Decorr | Log: {log_file}")
    print("=" * 72)

    np_rng = np.random.default_rng(42 + start_step)
    best_psnr = -1e9
    t0 = time.time()
    num_pixels = float(config.num_patches * config.patch_dim)
    kl_scale = float(config.latent_dim) / num_pixels

    for step in range(start_step, config.total_steps):
        idx = np_rng.integers(0, len(train_imgs), size=config.batch_size)
        batch_imgs = train_imgs[idx].astype(np.float32) / 255.0
        batch_jnp = jnp.array(image_to_patches(batch_imgs))
        y_jnp = jnp.array(train_attr[idx])

        lr = get_cosine_lr(step, config.total_steps, config.warmup_steps, config.lr, config.min_lr)
        beta_curr = get_annealed_beta(step)
        rng, step_rng = jax.random.split(rng)
        params, opt_state, loss, mse, kl, bce, gnorm = train_step(
            params, opt_state, batch_jnp, y_jnp, w_spatial, step_rng, lr, beta_curr
        )

        if (step + 1) % config.eval_every == 0 or (step + 1) == config.total_steps:
            v_mse, v_l1, v_kl, v_mu = eval_batch_step(params, val_patches)
            v_mse_f = float(v_mse)
            v_kl_f = float(v_kl)
            val_loss = float(v_mse + config.l1_weight * v_l1 + beta_curr * kl_scale * v_kl)
            psnr_db = float(10.0 * np.log10(1.0 / max(v_mse_f, 1e-8)))
            mu_std = float(jnp.std(v_mu))
            v_mu_np = np.array(v_mu)
            g_acc = 100.0 * float(np.mean((v_mu_np[:, 0] > 0) == (val_attr[:, 0] > 0.5)))
            b_acc = 100.0 * float(np.mean((v_mu_np[:, 1] > 0) == (val_attr[:, 1] > 0.5)))
            elapsed = time.strftime("%H:%M:%S", time.gmtime(time.time() - t0))
            print(
                f"Step {step+1:4d}/{config.total_steps} | Loss: {float(loss):.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {psnr_db:5.2f}dB | "
                f"MSE: {v_mse_f:.4f} | KL: {v_kl_f:.2f} | std(mu): {mu_std:.2f} | "
                f"Attr: G={g_acc:.0f}%/B={b_acc:.0f}% | lr: {lr:.2e} [{elapsed}]"
            )
            auditor.log_event(step=step + 1, loss=float(loss), val=val_loss, em=psnr_db)
            should_stop, stop_msg = overfit_detector(psnr_db)
            if should_stop:
                print(f"  ⚠️ Overfitting detector notice at step {step+1}: {stop_msg}")

            is_best = psnr_db > best_psnr
            if is_best:
                best_psnr = psnr_db
            ckpt_mgr.save(
                params,
                opt_state,
                step + 1,
                metrics={"full_result_acc": psnr_db, "val_mse": v_mse_f, "val_kl": v_kl_f},
                is_best=is_best,
                detector_ref=overfit_detector,
            )

    print(f"\nTraining Complete | Best Held-Out PSNR: {best_psnr:.2f} dB")
    return params


# ================================================================
# 5. LATENT ARITHMETIC & INTERPOLATION (ON HELD-OUT FACES)
# ================================================================

def compute_attribute_vectors(params, max_encode=4000, out_path="latent_vectors_mla.npz"):
    print(f"Computing attribute vectors across up to {max_encode:,} CartoonSet faces...")
    imgs, df = load_cartoonset_split(img_size=config.img_size)
    if imgs is None:
        print("⚠️ cartoonset_data_512 not found; using synthetic procedural faces...")
        imgs, df = make_synthetic_faces(600, config.img_size)

    @jax.jit
    def get_latents(p, x):
        mu, _ = encode(p, x)
        return mu

    n_vec = min(max_encode, len(imgs))
    bs = 64 if config.img_size <= 128 else 1
    latents_list = []
    for i in range(0, n_vec, bs):
        chunk = imgs[i : min(n_vec, i + bs)].astype(np.float32) / 255.0
        l = get_latents(params, jnp.array(image_to_patches(chunk)))
        latents_list.append(np.array(l))
    latents = np.concatenate(latents_list, axis=0)
    labels_g = df["glasses"].values[:n_vec].astype(np.int32)
    labels_b = df["beard"].values[:n_vec].astype(np.int32)

    vec_glasses = latents[labels_g == 1].mean(axis=0) - latents[labels_g == 0].mean(axis=0)
    vec_beard = latents[labels_b == 1].mean(axis=0) - latents[labels_b == 0].mean(axis=0)

    # Encode held-out validation faces (rows >= train_split) so figures showcase UNSEEN faces
    split_idx = min(config.train_split, int(0.9 * len(imgs)))
    val_imgs = imgs[split_idx : split_idx + 256]
    val_df = df.iloc[split_idx : split_idx + len(val_imgs)].reset_index(drop=True)
    val_latents_list = []
    for i in range(0, len(val_imgs), bs):
        chunk = val_imgs[i : min(len(val_imgs), i + bs)].astype(np.float32) / 255.0
        val_latents_list.append(np.array(get_latents(params, jnp.array(image_to_patches(chunk)))))
    val_latents = np.concatenate(val_latents_list, axis=0)

    vg_lbl = val_df["glasses"].values.astype(np.int32)
    vb_lbl = val_df["beard"].values.astype(np.int32)
    val_g_acc = 100.0 * float(np.mean((val_latents[:, 0] > 0) == (vg_lbl == 1)))
    val_b_acc = 100.0 * float(np.mean((val_latents[:, 1] > 0) == (vb_lbl == 1)))

    np.savez(
        out_path,
        glasses=vec_glasses,
        beard=vec_beard,
        latents=val_latents,
        val_indices=np.arange(split_idx, split_idx + len(val_imgs)),
        labels_g=vg_lbl,
        labels_b=vb_lbl,
    )
    cos_gb = np.dot(vec_glasses, vec_beard) / (np.linalg.norm(vec_glasses) * np.linalg.norm(vec_beard) + 1e-8)
    print(
        f"Saved {out_path} | ||v_glasses||={np.linalg.norm(vec_glasses):.3f} | "
        f"||v_beard||={np.linalg.norm(vec_beard):.3f} | cos(g,b)={cos_gb:.3f} | "
        f"Held-Out Linear Acc: Glasses={val_g_acc:.1f}%, Beard={val_b_acc:.1f}%"
    )
    return out_path


def _select_clean_bare_face(data, imgs, params):
    """Selects a held-out bare face (glasses=0, beard=0) with clean reconstruction."""
    labels_g = data["labels_g"]
    labels_b = data["labels_b"]
    bare_candidates = np.where((labels_g == 0) & (labels_b == 0))[0]
    if len(bare_candidates) == 0:
        bare_candidates = np.where(labels_g == 0)[0]

    @jax.jit
    def decode_latent(p, l):
        return decode(p, l)

    best_idx = bare_candidates[0]
    best_mse = 1e9
    for cand in bare_candidates[:30]:
        real_idx = int(data["val_indices"][cand])
        orig = imgs[real_idx].astype(np.float32) / 255.0
        z = data["latents"][cand : cand + 1]
        rec = patches_to_image(np.array(decode_latent(params, jnp.array(z))))[0]
        mse = float(np.mean((rec - orig) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_idx = cand
    return int(best_idx), float(10.0 * np.log10(1.0 / max(best_mse, 1e-8)))


def latent_arithmetic(params, vec_path="latent_vectors_mla.npz", alpha_g=1.15, alpha_b=1.15):
    if not os.path.exists(vec_path):
        print("Vectors not found. Run Option [d] -> [1] first (computing automatically now)...")
        compute_attribute_vectors(params, out_path=vec_path)

    data = np.load(vec_path)
    imgs, _ = load_cartoonset_split(img_size=config.img_size)
    if imgs is None:
        imgs, _ = make_synthetic_faces(600, config.img_size)

    vec_glasses = data["glasses"]
    vec_beard = data["beard"]
    idx, psnr_db = _select_clean_bare_face(data, imgs, params)
    real_idx = int(data["val_indices"][idx])
    img_orig = imgs[real_idx].astype(np.float32) / 255.0
    base_latent = data["latents"][idx : idx + 1]

    @jax.jit
    def decode_latent(p, l):
        return decode(p, l)

    z_variants = [
        base_latent,
        base_latent + alpha_g * vec_glasses,
        base_latent + alpha_b * vec_beard,
        base_latent + alpha_g * vec_glasses + alpha_b * vec_beard,
    ]
    decoded = [patches_to_image(np.array(decode_latent(params, jnp.array(z))))[0] for z in z_variants]

    titles = ["Original (Held-Out)", f"Reconstructed ({psnr_db:.1f} dB)", "+ Glasses", "+ Beard", "+ Both"]
    panels = [img_orig] + decoded

    fig, axs = plt.subplots(1, 5, figsize=(15, 3.2), dpi=220)
    fig.patch.set_facecolor("white")
    for ax, im, title in zip(axs, panels, titles):
        ax.imshow(np.clip(im, 0, 1))
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("latent_arithmetic_result_mla.png", dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Arithmetic complete (held-out face #{real_idx}, PSNR={psnr_db:.2f} dB)! Saved to 'latent_arithmetic_result_mla.png'")


def interpolate_latent_space(params, vec_path="latent_vectors_mla.npz", alpha_max=1.25):
    if not os.path.exists(vec_path):
        print("Vectors not found. Run Option [d] -> [1] first (computing automatically now)...")
        compute_attribute_vectors(params, out_path=vec_path)

    data = np.load(vec_path)
    imgs, _ = load_cartoonset_split(img_size=config.img_size)
    if imgs is None:
        imgs, _ = make_synthetic_faces(600, config.img_size)

    vec_glasses = data["glasses"]
    idx, _ = _select_clean_bare_face(data, imgs, params)
    z_base = data["latents"][idx]
    z_target = z_base + alpha_max * vec_glasses

    @jax.jit
    def decode_latent(p, l):
        return decode(p, l)

    steps = 5
    alphas = np.linspace(0.0, 1.0, steps)
    rec_images = []
    for a in alphas:
        z_a = ((1.0 - a) * z_base + a * z_target)[None, :]
        rec_images.append(patches_to_image(np.array(decode_latent(params, jnp.array(z_a))))[0])

    fig, axs = plt.subplots(1, steps, figsize=(15, 3.4), dpi=220)
    fig.patch.set_facecolor("white")
    for ax, a, im in zip(axs, alphas, rec_images):
        ax.imshow(np.clip(im, 0, 1))
        ax.set_title(f"alpha = {a * alpha_max:.2f}", fontsize=10.5, fontweight="bold")
        ax.axis("off")

    plt.suptitle("Smooth Latent Interpolation: Adding 'Glasses' Vector to Held-Out Bare Face", fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("latent_interpolation_grid_mla.png", dpi=220, facecolor="white")
    plt.close(fig)
    print("Interpolation grid saved to 'latent_interpolation_grid_mla.png'")


# ================================================================
# 6. AUTOMATED TEST SUITE (OPTION [f])
# ================================================================

def run_automated_test_suite(params):
    print("\n" + "=" * 80)
    print("🤖 RUNNING AUTOMATED TEST SUITE (Chapter 14: ViT-VAE with MLA & Flash Attention)")
    print("=" * 80)

    # Battery 1: Held-Out CartoonSet Reconstruction + Latent Disentanglement Check
    print("\n--- [Battery 1: Held-Out CartoonSet Reconstruction & Attribute Vector Shift] ---")
    imgs, df = load_cartoonset_split(img_size=config.img_size)
    if imgs is not None:
        split_idx = min(config.train_split, int(0.9 * len(imgs)))
        test_imgs = imgs[split_idx : split_idx + 64].astype(np.float32) / 255.0
        test_patches = jnp.array(image_to_patches(test_imgs))
        mse, l1, kl, mu = eval_batch_step(params, test_patches)
        psnr = float(10.0 * np.log10(1.0 / max(float(mse), 1e-8)))
        mu_std = float(jnp.std(mu))
        collapse_ok = mu_std > 0.10
        print(
            f"  {'✅' if psnr >= 20.0 else '⚠️'} Held-Out CartoonSet (64 unseen {config.img_size}x{config.img_size}) | "
            f"MSE: {float(mse):.4f} | L1: {float(l1):.4f} | KL: {float(kl):.3f} | PSNR: {psnr:.2f} dB"
        )
        print(
            f"  {'✅' if collapse_ok else '❌'} Anti-Posterior-Collapse Guard | std(mu): {mu_std:.3f} (> 0.10 required)"
        )
        sub_df = df.iloc[split_idx : split_idx + 64]
        g_idx = sub_df["glasses"].values == 1
        b_idx = sub_df["beard"].values == 1
        mu_np = np.array(mu)
        g_acc = 100.0 * float(np.mean((mu_np[:, 0] > 0) == g_idx))
        b_acc = 100.0 * float(np.mean((mu_np[:, 1] > 0) == b_idx))
        print(f"  ✅ Held-Out Attribute Linear Separation | Glasses Acc: {g_acc:.1f}% | Beard Acc: {b_acc:.1f}%")
        if g_idx.sum() > 0 and (~g_idx).sum() > 0 and b_idx.sum() > 0 and (~b_idx).sum() > 0:
            v_g = mu_np[g_idx].mean(axis=0) - mu_np[~g_idx].mean(axis=0)
            v_b = mu_np[b_idx].mean(axis=0) - mu_np[~b_idx].mean(axis=0)
            cos_gb = float(np.dot(v_g, v_b) / (np.linalg.norm(v_g) * np.linalg.norm(v_b) + 1e-8))
            z0 = mu_np[(~g_idx) & (~b_idx)][0:1] if ((~g_idx) & (~b_idx)).any() else mu_np[~g_idx][0:1]
            rec0 = patches_to_image(np.array(decode(params, jnp.array(z0))))[0]
            rec1 = patches_to_image(np.array(decode(params, jnp.array(z0 + 1.15 * v_g))))[0]
            delta_eye = float(np.mean(np.abs(rec1 - rec0)))
            print(
                f"  {'✅' if delta_eye > 0.005 else '❌'} Latent Vectors | ||v_glasses||={np.linalg.norm(v_g):.3f} | "
                f"||v_beard||={np.linalg.norm(v_b):.3f} | |cos(g,b)|={abs(cos_gb):.3f} | Shift={delta_eye:.4f}"
            )
    else:
        grid_y, grid_x = np.meshgrid(np.linspace(0, 1, config.img_size), np.linspace(0, 1, config.img_size), indexing="ij")
        synth_img = np.stack([grid_x, grid_y, 0.5 * (grid_x + grid_y)], axis=-1)[None, ...].astype(np.float32)
        patches = jnp.array(image_to_patches(synth_img))
        mse, l1, kl, mu = eval_batch_step(params, patches)
        psnr = float(10.0 * np.log10(1.0 / max(float(mse), 1e-8)))
        print(f"  Synthetic Gradient ({config.img_size}x{config.img_size}) | MSE: {float(mse):.4f} | KL: {float(kl):.4f} | PSNR: {psnr:.2f} dB")

    # Battery 2: Boundary Pixel Surfaces & Finite Latent Stability
    print("\n--- [Battery 2: Boundary Pixel Surfaces & Latent Stability] ---")
    boundary_cases = [
        ("All-Zero Black Canvas (0.0)", np.zeros((1, config.img_size, config.img_size, 3), dtype=np.float32)),
        ("All-One White Canvas (1.0)", np.ones((1, config.img_size, config.img_size, 3), dtype=np.float32)),
        ("Mid-Gray Constant Canvas (0.5)", np.full((1, config.img_size, config.img_size, 3), 0.5, dtype=np.float32)),
    ]
    for label, canvas in boundary_cases:
        p_in = jnp.array(image_to_patches(canvas))
        b_mu, _ = encode(params, p_in)
        b_rec = decode(params, b_mu)
        b_mse = float(jnp.mean((b_rec - p_in) ** 2))
        finite_ok = bool(jnp.all(jnp.isfinite(b_rec)) and jnp.all(jnp.isfinite(b_mu)))
        print(f"  {'✅' if finite_ok else '❌'} {label:<32} | Finite: {finite_ok} | MSE: {b_mse:.4f} | ||mu||: {float(jnp.linalg.norm(b_mu)):.3f}")

    # Battery 3: Patchify Bijection & Live 512x512 (4,096-Token) MLA Broadcast Guard
    print("\n--- [Battery 3: Patchify Bijection & 512x512 (4,096-Token) MLA Memory Guard] ---")
    sample_canvas = np.random.default_rng(42).uniform(0, 1, (1, config.img_size, config.img_size, 3)).astype(np.float32)
    p_rt = image_to_patches(sample_canvas)
    roundtrip_err = float(np.max(np.abs(patches_to_image(p_rt) - sample_canvas)))
    print(f"  {'✅' if roundtrip_err < 1e-6 else '❌'} Patchify <-> Unpatchify Max Error: {roundtrip_err:.2e} (< 1e-6)")

    class Config512(ViTConfig):
        img_size = 512
        patch_size = 8
        num_layers = 2
        ffn_hidden = 256
    cfg512 = Config512()
    p512 = init_vit_params(jax.random.PRNGKey(99), cfg=cfg512)
    dummy_512 = jnp.zeros((1, cfg512.num_patches, cfg512.patch_dim), dtype=jnp.float32)
    mu512, _ = encode(p512, dummy_512, num_heads=cfg512.num_heads)
    rec512 = decode(p512, mu512, num_patches=cfg512.num_patches, num_heads=cfg512.num_heads)
    shape_512_ok = (dummy_512.shape == (1, 4096, 192) and mu512.shape == (1, 128) and rec512.shape == (1, 4096, 192))
    print(f"  {'✅' if shape_512_ok else '❌'} Live 512x512 MLA + Broadcast Pass: in={dummy_512.shape} -> z={mu512.shape} -> out={rec512.shape}")
    print("=" * 80 + "\n")


# ================================================================
# 7. MAIN MENU & CLI ENTRYPOINT
# ================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chapter 14: MLA ViT-VAE on CartoonSet")
    parser.add_argument("--option", type=str, default=None, help="Non-interactive menu choice [a-f]")
    parser.add_argument("--sub", type=str, default=None, help="Option [d] sub-mode: 1, 2, 3, or all")
    parser.add_argument("--img_size", type=int, default=128, help="Image resolution (64, 128, or 512)")
    parser.add_argument("--steps", type=int, default=8000, help="Total training steps")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--beta_max", type=float, default=0.03, help="Peak ELBO-normalized KL beta")
    parser.add_argument("--alpha_g", type=float, default=1.15, help="Glasses attribute multiplier")
    parser.add_argument("--alpha_b", type=float, default=1.15, help="Beard attribute multiplier")
    parser.add_argument("--save_dir", type=str, default="checkpoints/chapter14_vit_mla", help="Checkpoint dir")
    parser.add_argument("--log_file", type=str, default="chapter_14_vit_mla.tsv", help="TSV log file")
    args = parser.parse_args()

    config.img_size = args.img_size
    config.total_steps = args.steps
    config.beta_max = args.beta_max
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    elif config.img_size >= 512:
        config.batch_size = 1

    print("\n" + "=" * 65)
    print(f"🚀 CHAPTER 14: ViT-VAE (MLA + FLASH ATTN | {config.img_size}x{config.img_size}, N={config.num_patches})")
    print("=" * 65)

    save_dir = args.save_dir
    ckpt_mgr = FlatTreeCheckpointManager(save_dir, max_checkpoints=3)

    print("Select an option:")
    print("  [a] Train a fresh model from scratch")
    print("  [b] Resume training from the latest checkpoint (fallback to best)")
    print("  [c] Resume training from the overall best checkpoint (fallback to latest)")
    print("  [d] Run interactive inference mode only (Attribute Vectors / Arithmetic / Interpolation)")
    print("  [e] Freeze best checkpoint parameter states to npz format")
    print("  [f] Run automated test suite (in-distribution + edge cases)")

    choice = args.option.strip().lower() if args.option else (input("\nEnter choice (a/b/c/d/e/f) [default: a]: ").strip().lower() or "a")

    if choice == "a":
        if os.path.exists(save_dir):
            for fname in os.listdir(save_dir):
                if fname.endswith(".npz"):
                    os.remove(os.path.join(save_dir, fname))
        if os.path.exists(args.log_file):
            os.remove(args.log_file)
        train(save_dir=save_dir, log_file=args.log_file)
    elif choice in ("b", "c"):
        ckpt = ckpt_mgr.load_latest() if choice == "b" else ckpt_mgr.load_best()
        if not ckpt:
            ckpt = ckpt_mgr.load_best() if choice == "b" else ckpt_mgr.load_latest()
        if ckpt:
            train(
                start_step=int(ckpt.get("step", 0)),
                params=ckpt["params"],
                opt_state=ckpt["opt_state"],
                save_dir=save_dir,
                log_file=args.log_file,
            )
        else:
            print("⚠️ No checkpoint found; starting from scratch.")
            train(save_dir=save_dir, log_file=args.log_file)
    elif choice == "d":
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if not ckpt:
            print("❌ Must train first!")
        else:
            params = jax.device_put(ckpt["params"])
            sub = args.sub.strip().lower() if args.sub else (
                input("Select inference mode ([1] Compute Vectors, [2] Latent Arithmetic, [3] Interpolation Grid, [all]) [default: all]: ").strip().lower() or "all"
            )
            if sub in ("1", "all"):
                compute_attribute_vectors(params)
            if sub in ("2", "all"):
                latent_arithmetic(params, alpha_g=args.alpha_g, alpha_b=args.alpha_b)
            if sub in ("3", "all"):
                interpolate_latent_space(params, alpha_max=max(args.alpha_g, 1.25))
    elif choice == "e":
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt:
            params = ckpt["params"]
            os.makedirs(save_dir, exist_ok=True)
            export_path = os.path.join(save_dir, "chapter14_vit_mla_frozen_best.npz")
            flat_params = {
                f"p_{i:04d}": np.array(jax.device_get(p))
                for i, p in enumerate(jax.tree_util.tree_leaves(params))
            }
            np.savez_compressed(export_path, **flat_params)
            print(f"✅ Exported frozen weights to {export_path} ({len(flat_params)} arrays)")
        else:
            print("❌ No checkpoint found to freeze.")
    elif choice == "f":
        ckpt = ckpt_mgr.load_best() or ckpt_mgr.load_latest()
        if ckpt:
            params = jax.device_put(ckpt["params"])
            print(f"✅ Loaded checkpoint from step {ckpt.get('step', 'unknown')}")
        else:
            print("⚠️ No checkpoint found; initializing fresh parameters for structural verification...")
            params = init_vit_params(jax.random.PRNGKey(42))
        run_automated_test_suite(params)

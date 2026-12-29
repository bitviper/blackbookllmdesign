import jax
import jax.numpy as jnp
print("Available Devices:", jax.devices())
print("Default Array Device:", jnp.ones(3).devices())

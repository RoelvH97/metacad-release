# import necessary libraries
import flax.linen as nn
import jax
import jax.numpy as jnp

from .blocks import frame_to_matrix, geglu, local_coordinates, nearest_tokens, SpatialAttention


class TokenDecoder(nn.Module):
    """The field: f(x; z) -> (CT value, lumen SDF) at any point x, decoded from posed latent tokens.

    z = {"pose": (T, 9) token position + frame (fixed), "ctx": (T, C) one latent per token, "glob": (C,) one latent
    per scan}. A query point attends to its ``nearest_k`` tokens through its coordinates in their frames, so the
    field moves rigidly with the tokens. There is no mixing between tokens: each token only reads the scan latent."""
    model_dim: int = 128
    n_heads: int = 4
    nearest_k: int = 8
    freq_q: float = 1.0
    freq_v: float = 3.0
    window: float = 0.2
    value_shift: float = 0.05
    value_scale: float = 0.1
    output_dim: int = 2

    @nn.compact
    def __call__(self, coords, z, token_mask):
        M, H = self.model_dim, self.n_heads
        d = M // H
        pose = z["pose"]
        T = pose.shape[0]
        R = frame_to_matrix(pose[:, 3:9])
        content = nn.Dense(M, name="content_proj")(z["ctx"])

        # every token reads the scan latent through a gate per head (zero-initialised output)
        gn = nn.LayerNorm(name="glob_norm")(nn.Dense(M, name="glob_proj")(z["glob"][None]))
        cn = nn.LayerNorm(name="glob_q_norm")(content)
        q = nn.Dense(M, use_bias=False, name="glob_wq")(cn).reshape(T, H, d)
        k_null = nn.Dense(M, use_bias=False, name="glob_wk_null")(cn).reshape(T, H, d)
        k_g = nn.Dense(M, use_bias=False, name="glob_wk")(gn).reshape(1, H, d)
        v_g = nn.Dense(M, use_bias=False, name="glob_wv")(gn).reshape(1, H, d)
        gate = jax.nn.sigmoid(jnp.sum(q * (k_g - k_null), axis=-1) * d ** -0.5)
        content = content + nn.Dense(M, name="glob_wo", kernel_init=nn.initializers.zeros)(
            (gate[..., None] * v_g).reshape(T, M))

        # readout: single-head attention of the query points over their nearest tokens, then a feed-forward block
        idx = nearest_tokens(coords, pose, min(self.nearest_k, T), token_mask)
        rel = local_coordinates(coords, pose, idx, R)
        q = SpatialAttention(n_heads=1, freq_q=self.freq_q, freq_v=self.freq_v, window=self.window,
                             value_shift=self.value_shift, value_scale=self.value_scale, name="ca")(
            rel, nn.LayerNorm(name="ca_k_norm")(content), idx, token_mask[idx])
        q = q + nn.Dense(M, name="ca_ff2")(geglu(nn.Dense(M * 8, use_bias=False, name="ca_ff1")(
            nn.LayerNorm(name="ca_ff_norm")(q))))
        return nn.Dense(self.output_dim, name="output_layer", kernel_init=nn.initializers.normal(stddev=1e-3))(q)

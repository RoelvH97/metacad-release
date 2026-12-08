# import necessary libraries
import flax.linen as nn
import jax
import jax.numpy as jnp


def geglu(x):
    # gated GELU: split x in half along the last axis
    x1, x2 = jnp.split(x, 2, axis=-1)
    return x1 * nn.gelu(x2)


def frame_to_matrix(frame, eps=1e-8):
    """Rotation matrices (..., 3, 3) with columns [tangent, normal, binormal] from two raw 3-D frame columns
    (..., 6), by Gram-Schmidt; deterministic fallbacks keep rank-deficient inputs (padding rows) finite."""
    a1, a2 = frame[..., :3], frame[..., 3:6]
    sq1 = jnp.sum(a1 * a1, axis=-1, keepdims=True)
    n1 = jnp.sqrt(jnp.maximum(sq1, eps ** 2))
    e1 = jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0], dtype=frame.dtype), a1.shape)
    b1 = jnp.where(sq1 > eps ** 2, a1 / n1, e1)

    u2 = a2 - jnp.sum(b1 * a2, axis=-1, keepdims=True) * b1
    sq2 = jnp.sum(u2 * u2, axis=-1, keepdims=True)
    n2 = jnp.sqrt(jnp.maximum(sq2, eps ** 2))
    axis = jax.nn.one_hot(jnp.argmin(jnp.abs(b1), axis=-1), 3, dtype=frame.dtype)
    fallback2 = axis - jnp.sum(b1 * axis, axis=-1, keepdims=True) * b1
    fallback2 /= jnp.linalg.norm(fallback2, axis=-1, keepdims=True)
    b2 = jnp.where(sq2 > eps ** 2, u2 / n2, fallback2)
    b3 = jnp.cross(b1, b2, axis=-1)
    return jnp.stack([b1, b2, b3], axis=-1)


def nearest_tokens(coords, pose, k, token_mask):
    # indices (N, k) of the k nearest tokens of every query point, nearest first; padding tokens are never selected
    delta = coords[:, None, :3] - pose[None, :, :3]
    distance_sq = jnp.sum(delta * delta, axis=-1)
    distance_sq = jnp.where(token_mask[None, :], distance_sq, jnp.inf)
    _, indices = jax.lax.top_k(-distance_sq, k)
    return indices


def local_coordinates(coords, pose, indices, rotation):
    # query points in the frames of their selected tokens: R_k^T (x - p_k), (N, k, 3); invariant to rigid motion
    rel = coords[:, None, :3] - pose[indices][..., :3]
    return jnp.einsum("qkab,qka->qkb", rotation[indices], rel)


class PosEmb(nn.Module):
    """Sinusoidal embedding of relative coordinates with learnable frequencies (random Fourier features)."""
    embedding_dim: int
    freq: float = 1.0

    @nn.compact
    def __call__(self, x):
        emb = nn.Dense(self.embedding_dim // 2, kernel_init=nn.initializers.normal(self.freq),
                       use_bias=False)(jnp.pi * (x + 1))
        feat = jnp.sin(jnp.concatenate([x, emb, emb + jnp.pi / 2.0], axis=-1))
        return nn.Dense(self.embedding_dim)(feat)


class SpatialAttention(nn.Module):
    """Attention of query points over their nearest tokens, routed by relative position alone.

    The scores are <embedding of the local coordinates, key content> minus a Gaussian window on the query-token
    distance. The values are the key content, modulated (FiLM) by an embedding of the local coordinates; every token
    may shift and rescale the coordinates its values are read at (zero-initialised: the identity at the start)."""
    n_heads: int
    freq_q: float = 1.0
    freq_v: float = 1.0
    window: float = 0.0
    value_shift: float = 0.0
    value_scale: float = 0.0

    @nn.compact
    def __call__(self, rel, content, indices, mask):
        Nq, K, _ = rel.shape
        Nk, M = content.shape
        head_d = M // self.n_heads

        # project the keys once, then gather the selected pairs
        keys = nn.Dense(M, use_bias=False, name="wk")(content).reshape(Nk, self.n_heads, head_d)[indices]
        v_base = nn.Dense(M, use_bias=False, name="wv")(content)[indices]

        # scores
        Q = PosEmb(M, self.freq_q, name="pos_emb_q")(rel)
        Q = nn.Dense(M, use_bias=False, name="wq")(Q).reshape(Nq, K, self.n_heads, head_d)
        scores = (Q * keys).sum(-1) * (head_d ** -0.5)
        scores = scores - (jnp.sum(rel[..., :3] ** 2, axis=-1) / self.window ** 2)[..., None]
        scores = jnp.where(mask[..., None], scores, -1e9)
        attn = nn.softmax(scores, axis=1)

        # values, read at the shifted and rescaled local coordinates
        t = jnp.tanh(nn.Dense(4, use_bias=False, kernel_init=nn.initializers.zeros, name="value_transform")(content))
        rel_v = rel - self.value_shift * t[:, :3][indices]
        rel_v = rel_v / (1.0 + self.value_scale * t[:, 3:][indices])
        b_v, g_v = jnp.split(PosEmb(2 * M, self.freq_v, name="pos_emb_v")(rel_v), 2, axis=-1)
        v = (v_base * (1.0 + b_v) + g_v).reshape(Nq, K, self.n_heads, head_d)
        out = jnp.einsum("qkh,qkhd->qhd", attn, v).reshape(Nq, M)
        return nn.Dense(M, name="wo")(out)

"""The network and the shipped weights, on synthetic input."""

# import necessary libraries
import jax
import jax.numpy as jnp
import numpy as np

from os.path import dirname, join

from main import load_config
from metacad import build_model, init_params, load_params, make_fit, n_params, save_params

ROOT = dirname(dirname(__file__))
CONFIG = load_config()


def rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return (q * np.sign(np.linalg.det(q))).astype(np.float32)


def scan(rng, n_tokens=24, t_max=32, steps=5, n=256):
    """A straight vessel of posed tokens (padded to t_max) with random image draws around it."""
    pose = np.tile(np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], np.float32), (t_max, 1))
    pose[:n_tokens, 2] = 0.2 * np.arange(n_tokens)                       # 2 mm apart in model units (10 mm)
    pose[:n_tokens, 3:] = np.array([0, 0, 1, 1, 0, 0], np.float32)       # tangent along z
    x = rng.uniform(-0.5, 0.5, (steps, n, 3)).astype(np.float32) + np.array([0, 0, 0.1 * n_tokens], np.float32)
    return {"pose": pose, "node_type": np.zeros(t_max, np.int32), "token_mask": np.arange(t_max) < n_tokens,
            "x_steps": x, "y_steps": np.tanh(4 * (0.15 - np.linalg.norm(x[..., :2], axis=-1, keepdims=True))).astype(np.float32)}


def test_weights():
    params = load_params(join(ROOT, CONFIG.model.weights))
    assert n_params(params) == 448_450
    assert set(params) == {"model", "ctx_init", "glob_init", "meta_lr"}
    assert params["meta_lr"]["ctx"].shape == (CONFIG.data.inner_draws, 3, CONFIG.model.latent_dim)
    assert all(bool(jnp.isfinite(p).all()) for p in jax.tree.leaves(params))


def test_init_matches_weights(tmp_path):
    # a fresh initialisation has the layout of the shipped weights, and survives a save / load round trip
    model, s = build_model(CONFIG.model), scan(np.random.default_rng(0))
    fresh = init_params(model, CONFIG.model, CONFIG.optimization, s, 0)
    shipped = load_params(join(ROOT, CONFIG.model.weights))
    assert jax.tree.map(jnp.shape, fresh) == jax.tree.map(jnp.shape, shipped)
    save_params(str(tmp_path / "params.npz"), fresh)
    loaded = load_params(str(tmp_path / "params.npz"))
    assert all(bool((a == b).all()) for a, b in zip(jax.tree.leaves(fresh), jax.tree.leaves(loaded)))


def test_fit_and_query():
    # the inner loop lowers the image loss of a scan it has never seen, and the field is finite
    model, s = build_model(CONFIG.model), scan(np.random.default_rng(0))
    params = load_params(join(ROOT, CONFIG.model.weights))
    fit, query = make_fit(model)
    sd = {k: jnp.asarray(v) for k, v in s.items()}
    z, inner = fit(params, sd)
    out = query(params, z, sd, sd["x_steps"][0])
    assert out.shape == (s["x_steps"].shape[1], 2) and bool(jnp.isfinite(out).all())
    assert inner.shape == (s["x_steps"].shape[0] + 1,) and float(inner[-1]) < float(inner[0])


def test_rigid_motion():
    # the field moves with the tokens: rotating and translating tokens and query points leaves its values unchanged
    rng = np.random.default_rng(1)
    model, s = build_model(CONFIG.model), scan(rng)
    params = load_params(join(ROOT, CONFIG.model.weights))
    fit, query = make_fit(model)
    R, t = rotation(rng), rng.normal(size=3).astype(np.float32)
    moved = dict(s, pose=np.concatenate([s["pose"][:, :3] @ R.T + t, s["pose"][:, 3:6] @ R.T, s["pose"][:, 6:] @ R.T], 1),
                 x_steps=s["x_steps"] @ R.T + t)
    out = []
    for c in (s, moved):
        sd = {k: jnp.asarray(v) for k, v in c.items()}
        z, _ = fit(params, sd)
        out.append(np.asarray(query(params, z, sd, sd["x_steps"][0])))
    assert np.allclose(out[0], out[1], atol=2e-3), np.abs(out[0] - out[1]).max()


def test_padding():
    # padding tokens have no influence, wherever they are
    model, s = build_model(CONFIG.model), scan(np.random.default_rng(2))
    params = load_params(join(ROOT, CONFIG.model.weights))
    fit, query = make_fit(model)
    other = dict(s, pose=np.where(s["token_mask"][:, None], s["pose"], 1.0).astype(np.float32),
                 node_type=np.where(s["token_mask"], s["node_type"], 2).astype(np.int32))
    out = []
    for c in (s, other):
        sd = {k: jnp.asarray(v) for k, v in c.items()}
        z, _ = fit(params, sd)
        out.append(np.asarray(query(params, z, sd, sd["x_steps"][0])))
    assert np.allclose(out[0], out[1], atol=1e-5), np.abs(out[0] - out[1]).max()

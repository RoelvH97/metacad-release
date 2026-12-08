# import necessary libraries
import jax
import jax.numpy as jnp
import numpy as np
import optax
import os

from .losses import batch_loss, decode, inner_loop, LUMEN
from .model import TokenDecoder

NODE_TYPES = 3      # centerline, bifurcation, endpoint: one initial latent and one set of inner step sizes per type
FIT_KEYS = ("pose", "node_type", "token_mask", "x_steps", "y_steps")
LOSS_KEYS = FIT_KEYS + ("x_out", "y_out", "x_sdf", "y_sdf", "x_surf", "x_cl", "y_cl")


def to_device(sample, keys=LOSS_KEYS):
    return {k: jnp.asarray(sample[k]) for k in keys}


def build_model(config):
    return TokenDecoder(model_dim=config["model_dim"], n_heads=config["n_heads"], nearest_k=config["nearest_k"],
                        freq_q=config["freq_q"], freq_v=config["freq_v"], window=config["window"],
                        value_shift=config["value_shift"], value_scale=config["value_scale"])


def init_params(model, config_m, config_o, sample, seed):
    """All outer parameters: the decoder, the initial latents and the inner step sizes (one per step, type, channel)."""
    C, S = config_m["latent_dim"], sample["x_steps"].shape[0]
    ctx_init = jnp.ones((NODE_TYPES, C), jnp.float32) / C
    z0 = {"pose": jnp.asarray(sample["pose"]), "ctx": ctx_init[sample["node_type"]], "glob": jnp.ones((C,), jnp.float32) / C}
    variables = model.init(jax.random.key(seed), jnp.asarray(sample["x_steps"][0][:8]), z0, jnp.asarray(sample["token_mask"]))
    return {"model": variables["params"], "ctx_init": ctx_init, "glob_init": z0["glob"],
            "meta_lr": {"ctx": jnp.full((S, NODE_TYPES, C), config_o["inner_lr_ctx"], jnp.float32),
                        "glob": jnp.full((S, C), config_o["inner_lr_glob"], jnp.float32)}}


def n_params(params):
    return sum(int(np.prod(p.shape)) for p in jax.tree.leaves(params))


def group(path, x):
    """Optimizer of a parameter: Muon for the hidden weight matrices of the decoder, Adam for the rest (latent
    initialisations, biases, norms, first and last layers), and an Adam of its own for the inner step sizes."""
    names = [getattr(k, "key", str(k)) for k in path]
    if names[0] == "meta_lr":
        return "meta"
    hidden = (names[0] == "model" and names[-1] == "kernel" and x.ndim == 2 and min(x.shape) > 1
              and names[1] not in ("output_layer", "content_proj", "glob_proj") and "Dense_0" not in names)
    return "muon" if hidden else "adamw"


def make_optimizer(config, params, total_steps):
    """Outer optimizer; all learning rates decay to zero over ``total_steps`` (cosine). The gradient clip acts on
    everything but the inner step sizes."""
    groups = jax.tree_util.tree_map_with_path(group, params)
    main = jax.tree.map(lambda g: g != "meta", groups)
    tx = {"adamw": optax.adamw(optax.cosine_decay_schedule(config["lr"], total_steps), weight_decay=0.0),
          "meta": optax.adam(optax.cosine_decay_schedule(config["meta_lr"], total_steps)),
          "muon": optax.contrib.muon(optax.cosine_decay_schedule(config["lr"], total_steps), consistent_rms=config["muon_rms"])}
    return optax.chain(optax.masked(optax.clip_by_global_norm(config["grad_clip"]), main), optax.multi_transform(tx, groups))


def make_train_step(model, config, tx):
    lo, hi = config["meta_lr_clip"]

    @jax.jit
    def train_step(params, opt_state, batch):
        (loss, aux), grads = jax.value_and_grad(batch_loss, has_aux=True)(params, model, config, batch)
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        params = {**params, "meta_lr": jax.tree.map(lambda x: jnp.clip(x, lo, hi), params["meta_lr"])}
        aux["grad_norm"] = optax.global_norm({k: v for k, v in grads.items() if k != "meta_lr"})
        return params, opt_state, loss, aux

    return train_step


def make_fit(model):
    """jit-compiled inference: ``fit(params, s) -> (z, image loss per inner step)`` and
    ``query(params, z, s, coords) -> (n, 3)`` field values at the model coordinates ``coords`` (n, 3)."""

    @jax.jit
    def fit(params, s):
        return inner_loop(params, model, s)

    @jax.jit
    def query(params, z, s, coords):
        return decode(model, params["model"], coords, z, s)

    return fit, query


def query_all(query, params, z, s, x, chunk=65536):
    """The field at any number of points: chunks of a fixed length (padded), so that ``query`` compiles once."""
    out = []
    for a in range(0, len(x), chunk):
        xc = x[a:a + chunk]
        pad = xc if len(xc) == chunk else np.concatenate([xc, np.repeat(xc[-1:], chunk - len(xc), axis=0)])
        out.append(np.asarray(query(params, z, s, jnp.asarray(pad)))[:len(xc)])
    return np.concatenate(out)


def voxel_coords(c):
    """Model coordinates of the centres of all voxels in the tube around the centerline."""
    return (c["ijk"].astype(np.float64) @ c["vox_M"].T + c["vox_b"]).astype(np.float32)


def lumen_field(query, params, z, s, c, coord_scale_mm):
    """The lumen SDF as a function of position: RAS mm (n, 3) -> mm (n,), negative inside."""
    A = c["affine"].astype(np.float64)
    Ainv = np.linalg.inv(A[:3, :3]).T

    def field(X):
        x = (((X - A[:3, 3]) @ Ainv) @ c["vox_M"].T + c["vox_b"]).astype(np.float32)
        return query_all(query, params, z, s, x)[:, LUMEN] * coord_scale_mm
    return field


def validate(fit, query, params, samples, store):
    """Fixed-draw validation: per case the PSNR of the image channel at held-out voxels and the Dice of {lumen SDF < 0}
    against the reference at all voxels of the tube."""
    rows = []
    for cid, s in samples.items():
        sd, c = to_device(s, FIT_KEYS), store.get(cid)
        z, inner = fit(params, sd)
        p_out = np.asarray(query(params, z, sd, jnp.asarray(s["x_out"])))
        pred = query_all(query, params, z, sd, voxel_coords(c))[:, LUMEN] < 0
        gt = c["vox_sdf"].astype(np.float32) < 0
        rows.append({"kind": "val", "case": int(cid),
                     "psnr": float(10 * np.log10(4.0 / max(np.mean((p_out[:, 0] - s["y_out"][:, 0]) ** 2), 1e-12))),
                     "dice": float(2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)),
                     "inner": np.asarray(inner).tolist()})
    return rows


def save_params(path, params):
    """One flat .npz: the keys are the '/'-joined paths of the parameter tree."""
    flat = {"/".join(getattr(k, "key", str(k)) for k in p): np.asarray(x) for p, x in jax.tree_util.tree_leaves_with_path(params)}
    with open(path + ".part", "wb") as f:
        np.savez(f, **flat)
    os.replace(path + ".part", path)


def load_params(path):
    params = {}
    with np.load(path) as f:
        for name in f.files:
            *parents, leaf = name.split("/")
            node = params
            for k in parents:
                node = node.setdefault(k, {})
            node[leaf] = jnp.asarray(f[name])
    return params

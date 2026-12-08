# import necessary libraries
import jax
import jax.numpy as jnp

# Channels of the field: 0 = CT value, 1 = lumen SDF (in model units, negative inside).
IMAGE, LUMEN = 0, 1


def decode(model, model_params, coords, z, s):
    return model.apply({"params": model_params}, coords, z, s["token_mask"])


def inner_loop(params, model, s):
    """Fit the latents of one scan to its CT values: one gradient step per image draw, from the learned initial
    latents (one per node type, one per scan) with the learned step sizes (per step, node type and channel).

    No geometry label enters here: the image is the only input. Returns (z*, image MSE before every step and after
    the last one)."""
    z = {"pose": s["pose"], "ctx": params["ctx_init"][s["node_type"]], "glob": params["glob_init"]}

    def image_loss(adapt, x, y):
        pred = decode(model, params["model"], x, {"pose": z["pose"], **adapt}, s)
        return jnp.mean((pred[:, :1] - y) ** 2)

    losses = []
    for k in range(s["x_steps"].shape[0]):
        x, y = s["x_steps"][k], s["y_steps"][k]
        adapt = {"ctx": z["ctx"], "glob": z["glob"]}
        loss, g = jax.value_and_grad(image_loss)(adapt, x, y)
        lr = {"ctx": params["meta_lr"]["ctx"][k][s["node_type"]], "glob": params["meta_lr"]["glob"][k]}
        z = {**z, **{n: adapt[n] - lr[n] * g[n] for n in adapt}}
        losses.append(loss)
    losses.append(image_loss({"ctx": z["ctx"], "glob": z["glob"]}, x, y))
    return z, jnp.stack(losses)


def sample_loss(params, model, config, s):
    """Outer loss of one scan: the geometry of the field decoded from the image-fitted latents, differentiated through
    the inner loop."""
    z, inner = inner_loop(params, model, s)
    n_out, n_sdf, n_surf, n_cl = s["x_out"].shape[0], s["x_sdf"].shape[0], s["x_surf"].shape[0], s["x_cl"].shape[0]
    pred = decode(model, params["model"], jnp.concatenate([s["x_out"], s["x_sdf"], s["x_surf"], s["x_cl"]]), z, s)
    o = n_out + n_sdf + n_surf

    # held-out CT voxels
    l_img = jnp.mean((pred[:n_out, :1] - s["y_out"]) ** 2)

    # lumen: signed distance off the surface, zero on the surface
    d = config["sdf_clamp"]
    l_sdf = jnp.mean(jnp.abs(jnp.clip(pred[n_out:n_out + n_sdf, 1:2], -d, d) - jnp.clip(s["y_sdf"], -d, d)))
    l_surf = jnp.mean(jnp.abs(pred[n_out + n_sdf:o, LUMEN]))

    # centerline depth: the field on the centerline may not be shallower than the reference
    l_cl = jnp.mean(jax.nn.relu(pred[o:o + n_cl, LUMEN] - s["y_cl"]))

    # eikonal: unit gradient norm near the surface, in the tube and on the surface
    h, k = n_sdf // 2, config["n_eik"] // 2
    x_eik = jnp.concatenate([s["x_sdf"][:h][::max(1, h // k)][:k], s["x_sdf"][h:][::max(1, h // k)][:k], s["x_surf"]])
    _, vjp = jax.vjp(lambda x: decode(model, params["model"], x, z, s)[:, LUMEN], x_eik)
    gx = vjp(jnp.ones(x_eik.shape[0], x_eik.dtype))[0]
    gn = jnp.sqrt(jnp.sum(gx ** 2, axis=-1) + 1e-12)
    l_eik = jnp.mean((gn - 1.0) ** 2)

    loss = l_img + config["lambda_sdf"] * (l_sdf + l_surf) + config["lambda_cl"] * l_cl + config["lambda_eik"] * l_eik
    return loss, {"loss": loss, "l_img": l_img, "l_sdf": l_sdf, "l_surf": l_surf, "l_cl": l_cl, "l_eik": l_eik,
                  "inner_first": inner[0], "inner_last": inner[-1]}


def batch_loss(params, model, config, batch):
    losses, aux = jax.vmap(lambda s: sample_loss(params, model, config, s))(batch)
    return jnp.mean(losses), jax.tree.map(lambda a: jnp.mean(a, axis=0), aux)

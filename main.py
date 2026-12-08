# import necessary libraries
import hydra
import jax
import json
import numpy as np
import os
import pandas as pd
import time

from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from multiprocessing import get_context
from omegaconf import OmegaConf
from os.path import abspath, dirname, exists, join

from data import BatchIterator, CaseStore, ImageCAS, preprocess_case, sample_case
from metacad import build_model, init_params, load_params, lumen_field, make_fit, make_optimizer, make_train_step, n_params, \
    query_all, save_params, to_device, validate, voxel_coords, FIT_KEYS, LUMEN
from utils.cfd import cfd_metrics
from utils.io import load_mask, load_mesh, save_mask, save_mesh
from utils.mesher import mesh_lumen
from utils.metrics import bootstrap_ci, in_mask, mesh_metrics, reference_bodies, voxel_metrics

# the columns of the results table: name -> (per-case column, decimals)
TABLE = {"DSC": ("dice", 3), "clDice": ("cl_dice", 3), "ASSD (mm)": ("mesh_assd", 3), "HD95 (mm)": ("mesh_hd95", 2),
         "Self-int. (%)": ("self_intersecting", 1), "Betti-0 err.": ("b0_error", 2), "Angle (deg)": ("min_angle_min_deg", 1),
         "Rough. (deg)": ("dihedral_mean_deg", 1), "Sim.-ready (%)": ("sim_ready", 1)}


def load_config(overrides=()):
    # the config of main.py for use outside of a run, e.g. load_config(["experiment=train", "data.workers=2"])
    with initialize_config_dir(join(dirname(abspath(__file__)), "configs"), version_base=None):
        return compose("metacad", overrides=list(overrides))


def cases(config_d, name):
    # the list in the config, or else the ImageCAS-X split of that name
    ids = config_d[f"{name}_cases"]
    return list(ids) if ids is not None else ImageCAS(config_d).split(name)


def output_dir():
    # the directory of this run: hydra.run.dir of the config
    out = HydraConfig.get().runtime.output_dir
    os.makedirs(join(out, "predictions"), exist_ok=True)
    return out


def log(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}), flush=True)


def preprocess(config):
    config_d = config.data

    # one image cache and one SDF cache per case
    ids = sorted(set(cases(config_d, "train")) | set(cases(config_d, "val")) | set(cases(config_d, "test")))
    jobs = [(config_d, cid, config_d["overwrite"]) for cid in ids]
    with get_context("spawn").Pool(min(config_d["workers"], len(ids))) as pool:
        for i, cid in enumerate(pool.imap_unordered(preprocess_case, jobs)):
            print(f"[{i + 1}/{len(ids)}] case {cid}", flush=True)


def train(config):
    config_d, config_m, config_o = config.data, config.model, config.optimization
    out = output_dir()

    # start a new log (the config of the run is saved by Hydra: .hydra/train/config.yaml)
    open(join(out, "log.jsonl"), "w").close()

    # init data
    store = CaseStore(config_d)
    train_cases, val_cases = cases(config_d, "train"), cases(config_d, "val")
    val_samples = {cid: sample_case(store.get(cid), config_d, np.random.default_rng([12345, cid])) for cid in val_cases}

    # init model and optimizer
    model = build_model(config_m)
    first = sample_case(store.get(train_cases[0]), config_d, np.random.default_rng(0))
    params = init_params(model, config_m, config_o, first, config.seed)
    if config_m["init"] is not None:
        # start from given parameters, e.g. to fine-tune the paper model
        params = load_params(config_m["init"])
    tx = make_optimizer(config_o, params, config_o["epochs"] * (len(train_cases) // config_d["batch_size"]))
    opt_state = tx.init(params)
    train_step = make_train_step(model, config_o, tx)
    fit, query = make_fit(model)
    print(f"{n_params(params)} parameters, {len(train_cases)} training cases, {len(val_cases)} validation cases", flush=True)

    # train
    step, t0 = 0, time.time()
    with BatchIterator(store, train_cases, config_d["batch_size"], config.seed, config_d["workers"]) as batches:
        for epoch in range(config_o["epochs"]):
            for batch in batches.epoch(epoch):
                params, opt_state, loss, aux = train_step(params, opt_state, to_device(batch))
                step += 1
                if step % config_o["log_every"] == 0:
                    if not np.isfinite(float(loss)):
                        raise FloatingPointError(f"non-finite loss at step {step}")
                    log(join(out, "log.jsonl"), {"kind": "train", "epoch": epoch + 1, "step": step, "hours": (time.time() - t0) / 3600,
                                                 **{k: float(v) for k, v in aux.items()}})

            # validate on fixed draws and save the latest parameters
            if (epoch + 1) % config_o["val_every"] == 0 or epoch + 1 == config_o["epochs"]:
                rows = validate(fit, query, params, val_samples, store)
                log(join(out, "log.jsonl"), {"kind": "val", "epoch": epoch + 1, "step": step, "n": len(rows),
                                             "psnr": float(np.mean([r["psnr"] for r in rows])) if rows else None,
                                             "dice": float(np.mean([r["dice"] for r in rows])) if rows else None})
                save_params(join(out, "params.npz"), params)


def test(config):
    config_d, config_m = config.data, config.model
    out = output_dir()

    # the surface is located to 0.001 mm: matrix products at full float32 precision
    jax.config.update("jax_default_matmul_precision", "float32")

    # init model
    weights = config_m["weights"] or join(out, "params.npz")
    print(f"weights: {weights}", flush=True)
    model, params = build_model(config_m), load_params(weights)
    fit, query = make_fit(model)

    # predict (predictions.csv lists the cases of this run: evaluate does not score what an earlier run left behind)
    if exists(join(out, "predictions.csv")):
        os.remove(join(out, "predictions.csv"))
    store, rows = CaseStore(config_d), []
    for cid in cases(config_d, "test"):
        c = store.load(cid)
        t0 = time.time()

        # fit the latents to the image
        s = to_device(sample_case(c, config_d, np.random.default_rng([12345, cid])), FIT_KEYS)
        z, _ = jax.block_until_ready(fit(params, s))
        t_fit = time.time() - t0

        # mesh the zero level set of the lumen SDF by point queries of the field
        field = lumen_field(query, params, z, s, c, config_d["coord_scale_mm"])
        V, F, info = mesh_lumen(field, c["centerline"], c["ijk"], c["affine"], c["roi_radius_mm"])
        seconds = time.time() - t0

        # the same field at the voxel centres of the CT grid
        mask = np.zeros(c["shape"], bool)
        mask[tuple(c["ijk"].astype(np.int64).T)] = query_all(query, params, z, s, voxel_coords(c))[:, LUMEN] < 0

        save_mesh(join(out, "predictions", f"{cid}.vtp"), V, F)
        save_mask(join(out, "predictions", f"{cid}.nii.gz"), mask, c["affine"])
        rows.append({"case": cid, "vertices": len(V), "faces": len(F), "seconds": seconds, "fit_seconds": t_fit,
                     **{k: v for k, v in info.items() if np.isscalar(v)}})
        print(f"[{len(rows)}] case {cid}: {len(F)} faces, {seconds:.1f} s", flush=True)
        pd.DataFrame(rows).to_csv(join(out, "predictions.csv"), index=False)


def evaluate_case(args):
    config_d, pred_dir, cid = args
    dataset = ImageCAS(config_d)

    # reference: the ImageCAS-X surface, and its inside at the voxels of the tube around the centerline
    img = np.load(join(config_d["cache_dir"], "img_cache", f"{cid}.img.npz"))
    affine = np.load(join(config_d["cache_dir"], "sdf_cache", f"{cid}.sdf.npz"))["affine"]
    ijk = tuple(img["ijk"].astype(np.int64).T)
    roi, gt = np.zeros(img["shape"], bool), np.zeros(img["shape"], bool)
    roi[ijk], gt[ijk] = True, img["sdf"] < 0
    Vg, Fg = dataset.load_surface(cid)

    # prediction
    pred = load_mask(join(pred_dir, f"{cid}.nii.gz")) & roi
    V, F = load_mesh(join(pred_dir, f"{cid}.vtp"))

    row = {"case": cid} | voxel_metrics(pred, gt) | mesh_metrics(V, F, Vg, Fg, keep=in_mask(roi, affine))
    if row["empty_mesh"]:
        return row | {"cfd_ready": False}
    row["ref_bodies"] = reference_bodies(Vg, Fg)
    row["b0_error"] = abs(row["n_bodies"] - row["ref_bodies"])
    return row | cfd_metrics(V, F, dataset.load_centerlines(cid))


def evaluate(config):
    config_d = config.data
    out = output_dir()

    # score every case of the last test run
    ids = cases(config_d, "test")
    done = set(pd.read_csv(join(out, "predictions.csv"))["case"]) if exists(join(out, "predictions.csv")) else set()
    if not done.issuperset(ids):
        raise FileNotFoundError(f"{len(set(ids) - done)} of {len(ids)} test cases have no prediction in {out}: run mode=test first")
    jobs = [(config_d, join(out, "predictions"), cid) for cid in ids]
    rows = []
    with get_context("spawn").Pool(min(config_d["workers"], len(ids))) as pool:
        for row in pool.imap_unordered(evaluate_case, jobs):
            rows.append(row)
            print(f"[{len(rows)}/{len(ids)}] case {row['case']}", flush=True)
    df = pd.DataFrame(rows).sort_values("case")
    # a case without a mesh has no mesh metrics: empty entries, left out of the means
    df = df.reindex(columns=df.columns.union(["self_intersecting_faces"] + [col for col, _ in TABLE.values()], sort=False))
    df["self_intersecting"] = (100.0 * (df["self_intersecting_faces"] > 0)).where(df["self_intersecting_faces"].notna())
    df["sim_ready"] = 100.0 * df["cfd_ready"].astype(bool)
    df.to_csv(join(out, "metrics_cases.csv"), index=False)

    # mean over the cases, with a 95 % bootstrap interval
    table = []
    for name, (col, digits) in TABLE.items():
        x = df[col].to_numpy(np.float64)
        lo, hi = bootstrap_ci(x)
        table.append({"metric": name, "mean": round(float(np.nanmean(x)), digits), "ci_lo": round(lo, digits),
                      "ci_hi": round(hi, digits), "n": int(np.isfinite(x).sum())})
    table = pd.DataFrame(table)
    table.to_csv(join(out, "metrics.csv"), index=False)
    print(table.to_string(index=False), flush=True)


@hydra.main(version_base=None, config_path="configs", config_name="metacad")
def main(config):
    print(OmegaConf.to_yaml(config, resolve=True), flush=True)

    # preprocess, train, test or evaluate
    if config.mode == "preprocess":
        preprocess(config)
    elif config.mode == "train":
        train(config)
    elif config.mode == "test":
        test(config)
    elif config.mode == "evaluate":
        evaluate(config)
    else:
        raise ValueError(f"Unknown mode: {config.mode}")


if __name__ == "__main__":
    main()

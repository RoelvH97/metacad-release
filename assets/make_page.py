"""The data of the interactive page (docs/): the inner loop of one scan, step by step.

    python assets/make_page.py <case id> [overrides of the config, as for main.py]

Writes docs/data/<case id>.bin (arrays) and docs/data/<case id>.json (numbers and the table of the arrays): the CT voxels
of the inner steps, and after 0 ... 5 inner steps the intensity decoded at these voxels and the lumen surface; the
clipped and capped surface of the last step. Not part of the method. Needs the preprocessed case."""

# import necessary libraries
import jax
import json
import numpy as np
import sys

from os import makedirs
from os.path import abspath, dirname, join

sys.path[:0] = [dirname(dirname(abspath(__file__))), dirname(abspath(__file__))]

from data import CaseStore, ImageCAS, sample_case  # noqa: E402
from main import load_config  # noqa: E402
from make_gif import latents  # noqa: E402
from metacad import build_model, load_params, lumen_field, make_fit, query_all, to_device, voxel_coords, FIT_KEYS, IMAGE, LUMEN  # noqa: E402
from utils.cfd import make_cfd_surface  # noqa: E402
from utils.mesher import mesh_lumen  # noqa: E402


def level(y):
    """Model intensities (the HU window of the config mapped to [-1, 1]) as 8 bits over that window."""
    return np.round((np.clip(y, -1, 1) + 1) / 2 * 255).astype(np.uint8)


def split_caps(V, F, kind):
    """The capped surface with its faces sorted by kind (0 wall, 1 inlet cap, 2 outlet cap) and the caps on vertices
    of their own, so that a cap is shaded flat. Returns vertices, faces and the number of faces per kind."""
    F, on_cap = F.copy(), kind > 0
    used, inv = np.unique(F[on_cap], return_inverse=True)
    F[on_cap] = len(V) + inv.reshape(-1, 3)
    return np.concatenate([V, V[used]]), F[np.argsort(kind, kind="stable")], np.bincount(kind, minlength=3)


if __name__ == "__main__":
    cid, config = int(sys.argv[1]), load_config(sys.argv[2:])
    config_d, config_m = config.data, config.model
    jax.config.update("jax_default_matmul_precision", "float32")

    # the latents of this scan after 0 ... 5 inner steps
    model, params = build_model(config_m), load_params(config_m["weights"])
    fit, query = make_fit(model)
    c = CaseStore(config_d).load(cid)
    sample = sample_case(c, config_d, np.random.default_rng([12345, cid]))
    s = to_device(sample, FIT_KEYS)
    zs, _ = latents(model, params, s)

    # per step: the intensity at the voxels of the inner draws, the PSNR at the held-out voxels, the Dice of the lumen
    # at the voxels of the tube around the centerline (as main.py mode=evaluate), and the surface
    x_in, y_in = np.concatenate(sample["x_steps"]), np.concatenate(sample["y_steps"])[:, 0]
    gt, decoded, psnr, dice, surfaces = c["vox_sdf"] < 0, [], [], [], []
    for k, z in enumerate(zs):
        decoded.append(level(query_all(query, params, z, s, x_in)[:, IMAGE]))
        psnr.append(10 * np.log10(4.0 / np.mean((query_all(query, params, z, s, sample["x_out"])[:, IMAGE] - sample["y_out"][:, 0]) ** 2)))
        pred = query_all(query, params, z, s, voxel_coords(c))[:, LUMEN] < 0
        dice.append(2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1))
        V, F, info = mesh_lumen(lumen_field(query, params, z, s, c, config_d["coord_scale_mm"]), c["centerline"], c["ijk"], c["affine"],
                                c["roi_radius_mm"])
        surfaces.append((V, F))
        print(f"inner step {k}: PSNR {psnr[-1]:.2f} dB, Dice {dice[-1]:.4f}, {len(F)} faces, {info['f_evals']} queries", flush=True)

    # the surface of the last step, clipped and capped at its inlets and outlets
    cfd = make_cfd_surface(*surfaces[-1], ImageCAS(config_d).load_centerlines(cid))
    kind = np.array([0] + [1 if p["kind"] == "inlet" else 2 for p in cfd["planes"]])[cfd["cap"] + 1]
    Vc, Fc, n_kind = split_caps(cfd["V"], cfd["F"], kind)
    opened = [p["kind"] for p, ok in zip(cfd["planes"], cfd["opened"]) if ok]

    # positions (RAS mm) as 16 bits over the bounding cube of the case: steps of about 0.002 mm
    scale = config_d["coord_scale_mm"]
    points = x_in.astype(np.float64) * scale + c["origin_mm"]
    tokens = c["pose"][:c["n_tokens"], :3].astype(np.float64) * scale + c["origin_mm"]
    everything = np.concatenate([points, tokens, Vc] + [V for V, _ in surfaces])
    lo, step = everything.min(0), np.ptp(everything, axis=0).max() / 65535

    def position(P):
        return np.round((P - lo) / step).astype("<u2")

    def index(F):
        return F.astype("<u2" if F.max(initial=0) < 65536 else "<u4")

    arrays = {"points": position(points), "ct": level(y_in), "decoded": np.stack(decoded), "tokens": position(tokens),
              "capped_vertices": position(Vc), "capped_faces": index(Fc)}
    for k, (V, F) in enumerate(surfaces):
        arrays |= {f"surface{k}_vertices": position(V), f"surface{k}_faces": index(F)}

    out, table, offset = join(dirname(dirname(abspath(__file__))), "docs", "data"), {}, 0
    makedirs(out, exist_ok=True)
    with open(join(out, f"{cid}.bin"), "wb") as f:
        for name, a in arrays.items():
            f.write(a.tobytes())
            table[name] = {"dtype": a.dtype.name, "shape": list(a.shape), "offset": offset}
            offset += a.nbytes
    meta = {"case": cid, "origin_mm": lo.tolist(), "step_mm": step, "hu_window": list(config_d["hu_window"]),
            "roi_radius_mm": config_d["roi_radius_mm"], "voxels_per_step": len(sample["x_steps"][0]), "tokens": c["n_tokens"],
            "psnr": [round(float(p), 2) for p in psnr], "dice": [round(float(d), 4) for d in dice],
            "faces": [len(F) for _, F in surfaces],
            "capped": {"faces": n_kind.tolist(), "inlets": opened.count("inlet"), "outlets": opened.count("outlet")},
            "bytes": offset, "arrays": table}
    with open(join(out, f"{cid}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {join(out, str(cid))}.json / .bin: {offset / 1e6:.1f} MB", flush=True)

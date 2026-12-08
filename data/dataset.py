# import necessary libraries
import numpy as np
import threading

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from os.path import join
from .tokens import build_tokens, centerlines_from_npz, components, dense_centerline, jitter_tokens, IDENTITY_FRAME

# A sample is a dict of fixed-shape numpy arrays (so batches stack and the training step is compiled once).
# Model coordinates are (RAS mm - origin) / coord_scale_mm with origin = the case's token centroid.
#
#   tokens (padded to t_max)   pose (T, 9) = [position, tangent, normal], node_type (T,), token_mask (T,)
#   inner loop (image only)    x_steps (inner_draws, n_in + n_bright, 3), y_steps (..., 1): one fresh draw of CT
#                              voxels per inner step, half within r_near_mm of the centerline, half uniform in the
#                              ROI, plus n_bright of the brightest voxels near the centerline
#   outer loss                 x_out / y_out (n_out, .) held-out CT voxels; x_sdf / y_sdf (n_sdf, .) signed distance
#                              to the reference surface (half near-surface, half uniform); x_surf (n_surf, 3) points
#                              on the surface; x_cl / y_cl (n_cl, .) centerline points with their depth
#
# CT targets are HU clipped to hu_window and mapped to [-1, 1], distances are in model units (negative inside).
TOKEN_KEYS = ("pose", "node_type", "token_mask")


class CaseStore:
    """Loads each case once (image ROI, SDF pools, tokens) from the caches of ``data/preprocess.py`` and keeps it in
    RAM: about 22 MiB per case, 12 GiB for the 560 training cases."""

    def __init__(self, config):
        self.config = config
        self.cases = {}
        self.locks = {}
        self.lock = threading.Lock()

    def get(self, cid):
        c = self.cases.get(cid)
        if c is not None:
            return c
        with self.lock:
            lock = self.locks.setdefault(cid, threading.Lock())
        with lock:
            if cid not in self.cases:
                self.cases[cid] = self.load(cid)
        return self.cases[cid]

    def load(self, cid):
        config = self.config
        img = np.load(join(config["cache_dir"], "img_cache", f"{cid}.img.npz"))
        sdf = np.load(join(config["cache_dir"], "sdf_cache", f"{cid}.sdf.npz"))
        if not np.allclose(img["affine"], sdf["affine"], atol=1e-4):
            raise ValueError(f"case {cid}: image and SDF caches disagree on the affine")

        # tokens on the centerline tree, padded to t_max (padding rows get the identity frame)
        cl = centerlines_from_npz(sdf)
        tok = build_tokens(cl, config["spacing_mm"], k_sa=config["k_sa"])
        T, t_max, s = len(tok["pos"]), config["t_max"], config["coord_scale_mm"]
        if T > t_max:
            raise ValueError(f"case {cid}: {T} tokens > t_max={t_max}")
        origin = tok["pos"].mean(0)
        pose = np.tile(np.r_[np.zeros(3, np.float32), IDENTITY_FRAME], (t_max, 1))
        pose[:T, :3] = (tok["pos"] - origin) / s
        pose[:T, 3:] = tok["frame"]
        neighbors = np.tile(np.arange(t_max, dtype=np.int32)[:, None], (1, config["k_sa"]))
        neighbors[:T] = tok["neighbors"]
        neighbor_mask = np.zeros((t_max, config["k_sa"]), bool)
        neighbor_mask[:T] = tok["neighbor_mask"]
        node_type = np.zeros(t_max, np.int32)
        node_type[:T] = tok["node_type"]
        token_mask = np.zeros(t_max, bool)
        token_mask[:T] = True

        # voxel index -> model coordinates is affine: x = ijk @ M.T + b (applied only to drawn voxels)
        A = img["affine"]
        M = A[:3, :3] / s
        b = (A[:3, 3] - origin) / s
        near = np.flatnonzero(img["cl_dist"].astype(np.float32) <= config["r_near_mm"]).astype(np.int32)
        need_near = int(round(config["near_frac"] * config["n_in"])) + int(round(config["near_frac"] * config["n_out"]))
        n_uni = config["n_in"] + config["n_out"] - need_near
        if len(near) < need_near + n_uni or len(img["hu"]) < config["n_in"] + config["n_out"]:
            raise ValueError(f"case {cid}: ROI too small for the requested draw")

        # centerline pool with its exact depth
        cl_pts = dense_centerline(cl)
        cl_sdf = np.load(join(config["cache_dir"], "sdf_cache", f"{cid}.cl.npz"))
        if cl_sdf["points"].shape != cl_pts.shape or not np.allclose(cl_sdf["points"], cl_pts, rtol=0.0, atol=1e-6):
            raise ValueError(f"case {cid}: the centerline cache does not match the SDF cache")

        return {
            "case": cid, "n_tokens": T, "origin_mm": origin.astype(np.float64), "affine": A, "centerline": cl,
            "shape": tuple(int(n) for n in img["shape"]), "roi_radius_mm": float(img["roi_radius_mm"]),
            "pose": pose.astype(np.float32), "node_type": node_type, "token_mask": token_mask,
            "neighbors": neighbors, "neighbor_mask": neighbor_mask,
            "ijk": img["ijk"], "hu": img["hu"], "vox_sdf": img["sdf"], "vox_M": M, "vox_b": b, "near_idx": near,
            "near_x": ((sdf["near_points"] - origin) / s).astype(np.float32),
            "near_y": (sdf["near_sdf"] / s).astype(np.float32)[:, None],
            "tube_x": ((sdf["tube_points"] - origin) / s).astype(np.float32),
            "tube_y": (sdf["tube_sdf"] / s).astype(np.float32)[:, None],
            "surf_x": ((sdf["surf_points"] - origin) / s).astype(np.float32),
            "cl_x": ((cl_pts - origin) / s).astype(np.float32), "cl_y": (cl_sdf["sdf"] / s).astype(np.float32),
            "bright_idx": bright_pool(img, config),
        }


def bright_pool(img, config):
    # the brightest bright_q of the voxels within bright_r_mm of the centerline
    cand = np.flatnonzero(img["cl_dist"].astype(np.float32) <= config["bright_r_mm"])
    hu = img["hu"][cand].astype(np.float32)
    n = max(1, int(np.ceil(config["bright_q"] * len(cand))))
    return np.sort(cand[np.argpartition(-hu, n - 1)[:n]])


def voxels(c, idx, config):
    """Model coordinates (n, 3) and CT targets (n, 1) of the ROI voxels ``idx``."""
    lo, hi = config["hu_window"]
    x = (c["ijk"][idx].astype(np.float64) @ c["vox_M"].T + c["vox_b"]).astype(np.float32)
    y = np.clip((c["hu"][idx].astype(np.float32) - lo) / (hi - lo) * 2 - 1, -1, 1)[:, None]
    return x, y


def pick(pool, n, rng):
    # n indices into pool, without replacement when it is large enough
    if len(pool) == 0:
        raise ValueError("empty sampling pool")
    return rng.choice(len(pool), size=n, replace=len(pool) < n)


def image_draw(c, n_in, n_out, near_frac, rng):
    """Disjoint, repeat-free inner / outer voxel indices, each half near the centerline and half uniform in the ROI."""
    N = len(c["hu"])
    k_in, k_out = int(round(near_frac * n_in)), int(round(near_frac * n_out))
    u_in, u_out = n_in - k_in, n_out - k_out
    uni = rng.choice(N, size=u_in + u_out, replace=False)
    taken = np.zeros(N, bool)
    taken[uni] = True
    pool = c["near_idx"][~taken[c["near_idx"]]]
    nr = pool[rng.choice(len(pool), size=k_in + k_out, replace=False)]
    idx_in = np.concatenate([nr[:k_in], uni[:u_in]])
    idx_out = np.concatenate([nr[k_in:], uni[u_in:]])
    return idx_in, idx_out


def fresh_inner_draw(c, n_in, near_frac, rng, idx_out):
    """One more inner draw with the same mixture (independent of the other inner draws), never on the outer voxels."""
    N = len(c["hu"])
    k_in = int(round(near_frac * n_in))
    taken = np.zeros(N, bool)
    taken[idx_out] = True
    rest = np.flatnonzero(~taken)
    uni = rest[pick(rest, n_in - k_in, rng)]
    taken[uni] = True
    pool = c["near_idx"][~taken[c["near_idx"]]]
    return np.concatenate([pool[pick(pool, k_in, rng)], uni])


def add_bright(c, idx_in, idx_out, n, rng):
    """idx_in + n voxels of the bright pool, never outer voxels nor voxels already in the draw."""
    taken = np.zeros(len(c["hu"]), bool)
    taken[idx_out] = taken[idx_in] = True
    pool = c["bright_idx"][~taken[c["bright_idx"]]]
    if not len(pool):
        raise ValueError(f"case {c['case']}: empty bright pool")
    return np.concatenate([idx_in, rng.choice(pool, size=n, replace=len(pool) < n)])


def sample_case(c, config, rng, augment=False):
    T, s = c["n_tokens"], config["coord_scale_mm"]
    out = {k: c[k] for k in TOKEN_KEYS}

    # training only: displace the tokens off the centerline and tilt their frames
    jitter = config["jitter"]
    if augment and rng.random() < jitter["prob"]:
        comp = components(c["token_mask"], c["neighbors"], c["neighbor_mask"])
        out["pose"] = jitter_tokens(c["pose"], c["token_mask"], comp, T, rng, jitter, s)

    # image voxels of the first inner step and of the outer loss
    idx_in, idx_out = image_draw(c, config["n_in"], config["n_out"], config["near_frac"], rng)

    # geometry points of the outer loss
    h = config["n_sdf"] // 2
    i_near = rng.choice(len(c["near_y"]), size=h, replace=False)
    i_tube = rng.choice(len(c["tube_y"]), size=h, replace=False)
    i_surf = rng.choice(len(c["surf_x"]), size=config["n_surf"], replace=False)
    i_cl = rng.choice(len(c["cl_x"]), size=config["n_cl"], replace=len(c["cl_x"]) < config["n_cl"])

    # a fresh image draw for every further inner step, each with its bright voxels
    steps = [idx_in] + [fresh_inner_draw(c, config["n_in"], config["near_frac"], rng, idx_out)
                        for _ in range(config["inner_draws"] - 1)]
    steps = [add_bright(c, i, idx_out, config["n_bright"], rng) for i in steps]
    xy = [voxels(c, i, config) for i in steps]

    x_out, y_out = voxels(c, idx_out, config)
    out.update(
        x_steps=np.stack([x for x, _ in xy]), y_steps=np.stack([y for _, y in xy]), x_out=x_out, y_out=y_out,
        x_sdf=np.concatenate([c["near_x"][i_near], c["tube_x"][i_tube]]),
        y_sdf=np.concatenate([c["near_y"][i_near], c["tube_y"][i_tube]]),
        x_surf=c["surf_x"][i_surf], x_cl=c["cl_x"][i_cl], y_cl=c["cl_y"][i_cl],
    )
    return out


class BatchIterator:
    """Shuffled fixed-size batches of augmented samples, drawn by ``workers`` threads with one batch in flight.

    The sample for (epoch e, batch b, slot j) uses rng = default_rng([seed, e, b, j]), so a run is reproducible
    regardless of thread timing. Incomplete last batches are dropped."""

    def __init__(self, store, cases, batch_size, seed=0, workers=4):
        if len(cases) < batch_size:
            raise ValueError("fewer cases than batch_size")
        self.store, self.cases, self.bs, self.seed = store, list(cases), batch_size, seed
        self.pool = ThreadPoolExecutor(max_workers=workers)      # per-sample work
        self.prefetch = ThreadPoolExecutor(max_workers=1)        # the batch in flight

    def close(self):
        self.prefetch.shutdown(wait=True, cancel_futures=True)
        self.pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __len__(self):
        return len(self.cases) // self.bs

    def one(self, cid, key):
        return sample_case(self.store.get(cid), self.store.config, np.random.default_rng(key), augment=True)

    def batch(self, epoch, b, order):
        ids = order[b * self.bs:(b + 1) * self.bs]
        samples = list(self.pool.map(self.one, ids, [[self.seed, epoch, b, j] for j in range(self.bs)]))
        return {k: np.stack([s[k] for s in samples]) for k in samples[0]}

    def epoch(self, epoch):
        order = list(self.cases)
        np.random.default_rng([self.seed, epoch, 1 << 20]).shuffle(order)
        n = len(self)
        pending = deque([self.prefetch.submit(self.batch, epoch, 0, order)] if n else [])
        try:
            for b in range(n):
                cur = pending.popleft().result()
                if b + 1 < n:
                    pending.append(self.prefetch.submit(self.batch, epoch, b + 1, order))
                yield cur
        finally:  # generator abandoned mid-epoch: drop the pending batch
            for f in pending:
                f.cancel()

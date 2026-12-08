# import necessary libraries
import numpy as np

from collections import deque

# Posed tokens on the coronary centerline tree (RAS mm).
#
# Tokens are placed on every bifurcation, every endpoint (including the two ostia) and at near-uniform arc-length
# spacing along each branch between them. Each token carries an SE(3) pose: a position on the centerline plus an
# orthonormal frame (tangent pointing distally, normal from a rotation-minimising frame transported down the tree).
# Every quantity is built from the centerline geometry only: the free rotation of the root frame about its tangent
# is fixed by the tree's own centroid, so a rigid motion of the input moves positions by (R, t) and rotates every
# frame by R. Polylines share point ids at bifurcations and run in no consistent direction, so the tree is traversed
# as an undirected graph from each ostium.
CENTERLINE, BIFURCATION, ENDPOINT = 0, 1, 2
IDENTITY_FRAME = np.array([1, 0, 0, 0, 1, 0], np.float32)


def centerlines_from_npz(d):
    """Centerline dict from the ``cl_*`` arrays of ``derived/sdf_cache/<id>.sdf.npz``."""
    off, ids = d["cl_line_offsets"], d["cl_line_ids"]
    return {
        "points": np.asarray(d["cl_points"], np.float64),
        "lines": [np.asarray(ids[off[i]:off[i + 1]], np.int64) for i in range(len(off) - 1)],
        "is_start": np.asarray(d["cl_is_start"], bool),
        "segment": np.asarray(d["cl_segment"], np.uint8),
        "side": np.asarray(d["cl_side"], np.uint8),
    }


def dense_centerline(cl, ds_mm=1.0):
    """Every centerline line of ``cl`` (``centerlines_from_npz``) resampled by arc length at ``ds_mm`` (end points kept),
    concatenated: (N, 3) mm. The pool of the centerline term of the outer loss."""
    out = []
    for line in cl["lines"]:
        pts = np.asarray(cl["points"][line], np.float64)
        pts = pts[np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9]]
        if len(pts) < 2:
            out.append(pts)
            continue
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        t = np.linspace(0.0, cum[-1], max(2, int(np.ceil(cum[-1] / ds_mm)) + 1))
        out.append(np.stack([np.interp(t, cum, pts[:, k]) for k in range(3)], 1))
    return np.concatenate(out) if out else np.zeros((0, 3))


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


def _resample_branch(raw, ds_target, sigma):
    """Arc-length resampling, Gaussian smoothing with odd-reflection padding and
    central-difference tangents.

    Returns (pts on the raw polyline (n,3), smoothed positions (n,3), tangents (n,3),
    ds, raw cumulative arc length)."""
    step = np.linalg.norm(np.diff(raw, axis=0), axis=1)
    raw = raw[np.r_[True, step > 1e-9]]  # drop consecutive coincident points
    seg = np.linalg.norm(np.diff(raw, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    length = cum[-1]
    if len(raw) < 2 or length < 1e-6:
        raise ValueError("zero-length centerline branch")
    n = max(2, int(round(length / ds_target)) + 1)
    ds = length / (n - 1)
    s = np.linspace(0.0, length, n)
    pts = np.stack([np.interp(s, cum, raw[:, a]) for a in range(3)], axis=1)
    h = max(1, int(round(3 * sigma / ds)))
    k = np.arange(-h, h + 1)
    w = np.exp(-0.5 * (k * ds / sigma) ** 2)
    w /= w.sum()
    # odd reflection p[-k] = 2 p[0] - p[k]: keeps the endpoints and their direction; numpy
    # repeats the reflection when h > n - 1, so short branches stay undistorted
    padded = np.pad(pts, ((h, h), (0, 0)), mode="reflect", reflect_type="odd")
    pos = np.stack([np.convolve(padded[:, a], w[::-1], mode="valid") for a in range(3)], axis=1)
    d = pos[np.minimum(n - 1, np.arange(n) + 1)] - pos[np.maximum(0, np.arange(n) - 1)]
    ok = np.linalg.norm(d, axis=1) > 1e-9
    if not ok.any():
        raise ValueError("centerline branch has no direction (closed cusp)")
    if not ok.all():  # cusp after smoothing: take the nearest defined tangent
        good = np.flatnonzero(ok)
        d = d[good[np.abs(np.arange(n)[:, None] - good[None]).argmin(1)]]
    tan = _unit(d)
    return pts, pos, tan, ds, cum


def _rmf(pos, tan, n0):
    """Double-reflection rotation-minimising frame (Wang et al. 2008)."""
    nor = np.empty_like(pos)
    nor[0] = n0
    for r in range(len(pos) - 1):
        v1 = pos[r + 1] - pos[r]
        c1 = v1 @ v1
        if c1 < 1e-12:
            nor[r + 1] = nor[r]
            continue
        rl = nor[r] - (2 / c1) * (v1 @ nor[r]) * v1
        tl = tan[r] - (2 / c1) * (v1 @ tan[r]) * v1
        v2 = tan[r + 1] - tl
        c2 = v2 @ v2
        nr = rl if c2 < 1e-12 else rl - (2 / c2) * (v2 @ rl) * v2
        nor[r + 1] = _unit(nr)
    return nor


def _perp(ref, t):
    v = ref - (ref @ t) * t
    nv = np.linalg.norm(v)
    return v / nv if nv > 1e-6 else None


def _root_normal(t, origin, tree_pts, mode):
    if mode == "centroid":
        n = _perp(tree_pts.mean(0) - origin, t)
        if n is not None:
            return n
        # centroid on the tangent line (e.g. a symmetric Y): use the tree point farthest
        # from that line -- still rigid-motion covariant; ties broken by point order
        v = tree_pts - origin
        off = v - (v @ t)[:, None] * t
        k = int(np.argmax(np.linalg.norm(off, axis=1)))
        n = _perp(v[k], t)
        if n is not None:
            return n
        # fully collinear tree: the roll about the tangent is undefined; world axis below
    elif mode != "anterior":
        raise ValueError(f"root_normal must be 'centroid' or 'anterior', got {mode!r}")
    ref = np.array([0.0, 1.0, 0.0]) if abs(t[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
    return _perp(ref, t)


def build_tokens(cl, spacing_mm=10.0, *, k_sa=4, ds_mm=0.25, sigma_mm=0.75, root_normal='centroid'):
    """Tokens on the centerline tree.

    Interior tokens: a branch of length L between two tree nodes (bifurcation /
    endpoint / ostium) gets ``max(1, round(L / spacing)) - 1`` interior tokens at
    equal arc-length gaps, so every gap is L / max(1, round(L / spacing)).

    Returns a dict of per-token arrays (T tokens):
      pos (T,3) RAS mm on the centerline; frame (T,6) = [tangent, normal] (binormal
      = tangent x normal);
      node_type (T,) uint8 (0 centerline, 1 bifurcation, 2 endpoint incl. ostium);
      is_ostium (T,) bool; parent (T,) int32 (-1 at tree roots: ostia, and the root tip
      of an ostium-less orphan component); neighbors (T,k_sa) int32
      (proximal first, then distal; padded with the token's own index) and
      neighbor_mask (T,k_sa) bool; segment (T,) uint8; side (T,) uint8;
      arc_s (T,) mm from the ostium along the tree; branch_id (T,) int32
      (the branch a token ends; -1 for roots). Scalars: n_trees, n_orphan_trees,
      n_loop_edges_dropped (annotation loops broken by the BFS spanning tree).
    """
    P = np.asarray(cl["points"], np.float64)
    N = len(P)
    adj: list[set[int]] = [set() for _ in range(N)]
    for line in cl["lines"]:
        line = np.asarray(line)
        for a, b in zip(line[:-1], line[1:]):
            if a != b:
                adj[a].add(int(b))
                adj[b].add(int(a))
    deg = np.array([len(a) for a in adj])
    is_start = np.asarray(cl["is_start"], bool)
    seg_lab = np.asarray(cl["segment"], np.uint8)
    side_lab = np.asarray(cl["side"], np.uint8)

    # BFS from each ostium: parent pointers give the distal direction. Tokens follow
    # the BFS spanning tree, so an annotation loop (3 of 800 cases) loses exactly the
    # edge that closes it. Components without an ostium (2 of 800 cases) become extra
    # trees rooted at their degree-1 point nearest to an ostium-rooted tree.
    parent = np.full(N, -1, np.int64)
    comp = np.full(N, -1, np.int64)
    used = deg > 0

    def bfs(s, ci):
        comp[s], parent[s] = ci, s
        q = deque([s])
        while q:
            u = q.popleft()
            for v in sorted(adj[u]):
                if comp[v] < 0:
                    comp[v], parent[v] = ci, u
                    q.append(v)

    starts = [int(s) for s in np.flatnonzero(is_start & used)]
    if any(deg[s] != 1 for s in starts):
        raise ValueError("ostium with degree != 1 (branching ostium is not supported)")
    starts.sort(key=lambda s: (int(side_lab[s]), s))
    for ci, s in enumerate(starts):
        if comp[s] >= 0:
            raise ValueError(f"ostia {s} and another share one centerline tree")
        bfs(s, ci)
    roots = list(starts)
    while np.any(used & (comp < 0)):
        rest = np.flatnonzero(used & (comp < 0))
        tips = rest[deg[rest] == 1]
        if len(tips) == 0:
            raise ValueError("centerline component without ostium or tip (pure loop)")
        done = np.flatnonzero(comp >= 0)
        if len(done):
            dist = np.min(np.linalg.norm(P[tips][:, None] - P[done][None], axis=-1), axis=1)
            r = int(tips[np.argmin(dist)])
        else:
            r = int(tips[0])
        bfs(r, len(roots))
        roots.append(r)
    children = [[] for _ in range(N)]
    for v in range(N):
        if parent[v] >= 0 and parent[v] != v:
            children[parent[v]].append(v)
    n_tree_edges = sum(len(c) for c in children)
    n_graph_edges = int(deg.sum() // 2)
    is_root = np.zeros(N, bool)
    is_root[roots] = True
    # tree nodes: roots, bifurcations and tips of the spanning tree
    is_node = is_root | (np.array([len(c) for c in children]) != 1)

    tok = {k: [] for k in ("pos", "frame", "node_type", "is_ostium", "parent", "segment", "side", "arc_s", "branch_id")}

    def add(pos, t, n, ntype, par, seg, side, s, bid, ostium=False):
        tok["pos"].append(pos)
        tok["frame"].append(np.concatenate([t, _unit(n - (n @ t) * t)]))
        tok["node_type"].append(ntype)
        tok["is_ostium"].append(ostium)
        tok["parent"].append(par)
        tok["segment"].append(seg)
        tok["side"].append(side)
        tok["arc_s"].append(s)
        tok["branch_id"].append(bid)
        return len(tok["pos"]) - 1

    node_token: dict[int, int] = {}
    node_frame: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # tree node -> (tangent, normal) at its distal end
    branch_id = 0
    for ci, s in enumerate(roots):
        tree_pts = P[comp == ci]
        queue = deque([s])
        while queue:
            j = queue.popleft()
            for c in children[j]:
                path = [j, c]
                while not is_node[path[-1]]:
                    (nxt,) = children[path[-1]]
                    path.append(nxt)
                ids = np.array(path)
                _, spos, tan, ds, cum = _resample_branch(P[ids], ds_mm, sigma_mm)
                if j == s:  # root branch: create the ostium token
                    n0 = _root_normal(tan[0], P[s], tree_pts, root_normal)
                    nor = _rmf(spos, tan, n0)
                    node_token[s] = add(P[s], tan[0], nor[0], ENDPOINT, -1, seg_lab[s], side_lab[s], 0.0, -1,
                                        ostium=bool(is_start[s]))
                else:
                    t_par, n_par = node_frame[j]
                    n0 = _perp(n_par, tan[0])
                    if n0 is None:  # child leaves along the parent normal: use the parent binormal
                        n0 = _perp(np.cross(t_par, n_par), tan[0])
                    nor = _rmf(spos, tan, n0)
                length = cum[-1]
                n_gap = max(1, int(round(length / spacing_mm)))
                prev = node_token[j]
                s0 = tok["arc_s"][prev]
                rcum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P[ids], axis=0), axis=1))])
                for k in range(1, n_gap):
                    sk = length * k / n_gap
                    x = np.array([np.interp(sk, rcum, P[ids, a]) for a in range(3)])  # exactly on the raw polyline
                    r0 = min(int(sk // ds), len(tan) - 2)
                    a = sk / ds - r0
                    t_k = _unit((1 - a) * tan[r0] + a * tan[r0 + 1])
                    n_k = (1 - a) * nor[r0] + a * nor[r0 + 1]
                    e = min(len(ids) - 2, max(0, int(np.searchsorted(rcum, sk, side="right")) - 1))
                    f = (sk - rcum[e]) / max(rcum[e + 1] - rcum[e], 1e-12)
                    raw_id = ids[e] if f < 0.5 else ids[e + 1]
                    prev = add(x, t_k, n_k, CENTERLINE, prev, seg_lab[raw_id], side_lab[raw_id], s0 + sk, branch_id)
                d = ids[-1]
                ntype = ENDPOINT if not children[d] else BIFURCATION
                node_token[d] = add(P[d], tan[-1], nor[-1], ntype, prev, seg_lab[d], side_lab[d], s0 + length, branch_id)
                node_frame[d] = (tan[-1], nor[-1])
                if j == s:
                    node_frame[s] = (tan[0], nor[0])
                branch_id += 1
                queue.append(d)

    out = {k: np.asarray(v) for k, v in tok.items()}
    out["pos"] = out["pos"].astype(np.float64)
    out["frame"] = out["frame"].astype(np.float64)
    out["node_type"] = out["node_type"].astype(np.uint8)
    out["parent"] = out["parent"].astype(np.int32)
    out["segment"] = out["segment"].astype(np.uint8)
    out["side"] = out["side"].astype(np.uint8)
    out["branch_id"] = out["branch_id"].astype(np.int32)
    T = len(out["pos"])
    kids = [[] for _ in range(T)]
    for i, p in enumerate(out["parent"]):
        if p >= 0:
            kids[p].append(i)
    nb = np.tile(np.arange(T, dtype=np.int32)[:, None], (1, k_sa))
    mask = np.zeros((T, k_sa), bool)
    for i in range(T):
        lst = ([int(out["parent"][i])] if out["parent"][i] >= 0 else []) + kids[i]
        if len(lst) > k_sa:
            raise ValueError(f"token {i} has {len(lst)} neighbours > k_sa={k_sa}")
        nb[i, :len(lst)] = lst
        mask[i, :len(lst)] = True
    out["neighbors"], out["neighbor_mask"] = nb, mask
    out["spacing_mm"] = float(spacing_mm)
    out["n_trees"] = len(roots)
    out["n_orphan_trees"] = len(roots) - len(starts)
    out["n_loop_edges_dropped"] = n_graph_edges - n_tree_edges
    return out


def components(tmask, nbr, nmask):
    """Connected trees over the token links: component id per token, -1 for padding."""
    link = nmask & tmask[nbr] & tmask[:, None]
    comp = np.full(len(tmask), -1, np.int64)
    cid = 0
    for s in np.flatnonzero(tmask):
        if comp[s] >= 0:
            continue
        comp[s] = cid
        q = deque([s])
        while q:
            u = q.popleft()
            for v in nbr[u][link[u]]:
                if comp[v] < 0:
                    comp[v] = cid
                    q.append(v)
        cid += 1
    return comp


def jitter_tokens(pose, tmask, comp, T, rng, jitter, scale_mm):
    """Displace the tokens (rows < T with token_mask) off the centerline and tilt their tangents; normals are
    re-orthogonalised, padding rows are untouched. ``jitter``: frag_mm / tok_mm (the per-axis sigma of the per-tree and
    of the per-token offset is drawn U(0, .) per sample), max_mm (clip of a token's displacement), tilt_deg (sigma of
    the tangent tilt angle)."""
    pose = pose.copy()
    sf = float(rng.uniform(0, jitter["frag_mm"]))
    st = float(rng.uniform(0, jitter["tok_mm"]))
    real = np.zeros(len(tmask), bool)
    real[:T] = tmask[:T]
    n_comp = int(comp.max()) + 1
    off_c = rng.normal(0.0, sf, size=(max(n_comp, 1), 3)) if sf > 0 else np.zeros((max(n_comp, 1), 3))
    off = off_c[np.maximum(comp, 0)] + (rng.normal(0.0, st, size=(len(tmask), 3)) if st > 0 else 0.0)
    nrm = np.linalg.norm(off, axis=1, keepdims=True)
    off = np.where(nrm > jitter["max_mm"], off * (jitter["max_mm"] / np.maximum(nrm, 1e-9)), off)
    pose[real, :3] += (off[real] / scale_mm).astype(np.float32)
    if jitter["tilt_deg"] > 0 and real.any():
        t = pose[real, 3:6].astype(np.float64)
        n = pose[real, 6:9].astype(np.float64)
        ang = np.deg2rad(rng.normal(0.0, jitter["tilt_deg"], size=len(t)))[:, None]
        a = rng.normal(size=t.shape)
        a -= (a * t).sum(1, keepdims=True) * t                           # random axis perpendicular to t
        deg = np.linalg.norm(a, axis=1) < 1e-6                           # (probability-zero) draw parallel to t
        if deg.any():
            a[deg] = n[deg]
        a = _unit(a)
        t2 = _unit(t * np.cos(ang) + np.cross(a, t) * np.sin(ang))       # Rodrigues with a ⟂ t
        n2 = n - (n * t2).sum(1, keepdims=True) * t2
        bad = np.linalg.norm(n2, axis=1) < 1e-6
        if bad.any():
            n2[bad] = np.cross(t2[bad], np.cross(t[bad], n[bad]))
        pose[real, 3:6] = t2.astype(np.float32)
        pose[real, 6:9] = _unit(n2).astype(np.float32)
    return pose

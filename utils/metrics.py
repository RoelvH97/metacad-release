"""The metrics of the paper's results table, for one predicted lumen (a voxel mask on the CT grid and a surface mesh)
against the ImageCAS-X reference (the released surface mesh and its signed distance at the voxel centres).

Volume overlap: Dice and clDice of the masks. Surface distance: ASSD and HD95 between area-uniform samples of the two
meshes (exact point-to-triangle distances), in mm. Mesh validity: self-intersecting faces, connected bodies (and their
difference to the reference: the Betti-0 error), boundary and non-manifold edges. Mesh quality: the smallest triangle
angle of the mesh and the area-weighted mean dihedral angle between adjacent faces (roughness). Everything is restricted
to the tube around the reference centerline that the model reads (roi).
"""

# import necessary libraries
import numpy as np

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


# --- volume overlap ----------------------------------------------------------------------------------------------------

def crop(*masks, margin=2):
    any_ = np.logical_or.reduce([m for m in masks])
    idx = np.argwhere(any_)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, any_.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def voxel_metrics(pred, gt):
    """Dice and clDice (Shit et al. 2021; skeletons by skimage.morphology.skeletonize) of two binary volumes."""
    from skimage.morphology import skeletonize
    pred, gt = pred.astype(bool), gt.astype(bool)
    out = {"dice": float(2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1))}
    if not pred.any() or not gt.any():
        return out | {"cl_dice": np.nan}
    sl = crop(pred, gt)
    p, g = pred[sl], gt[sl]
    sp, sg = skeletonize(p), skeletonize(g)
    tp, ts = (sp & g).sum() / (sp.sum() + 1e-8), (sg & p).sum() / (sg.sum() + 1e-8)
    return out | {"cl_dice": float(2 * tp * ts / (tp + ts)) if tp + ts > 0 else 0.0}


# --- surface distance --------------------------------------------------------------------------------------------------

def in_mask(mask, affine):
    """Predicate: RAS points whose nearest voxel is set in mask."""
    inv = np.linalg.inv(affine)

    def f(X):
        ijk = np.rint(X @ inv[:3, :3].T + inv[:3, 3]).astype(int)
        ok = np.all((ijk >= 0) & (ijk < mask.shape), axis=1)
        out = np.zeros(len(X), bool)
        out[ok] = mask[tuple(ijk[ok].T)]
        return out
    return f


def sample_surface(V, F, density, rng, cap=400_000):
    """Area-uniform points on a triangle mesh, density per mm^2."""
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if len(F) == 0 or area.sum() <= 0:
        return np.empty((0, 3))
    n = int(min(max(area.sum() * density, 1), cap))
    fi = rng.choice(len(F), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[fi]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


def distance(P, V, F):
    """Distance from the points P to the mesh (V, F)."""
    import igl
    if len(P) == 0:
        return np.empty(0)
    return np.sqrt(igl.point_mesh_squared_distance(P, V, F)[0])


def mesh_metrics(V, F, Vg, Fg, keep=None, density=4.0, seed=0):
    """ASSD and HD95 (mm) of the surface (V, F) against the reference (Vg, Fg), and the validity / quality of (V, F).

    keep: predicate on (n, 3) RAS points restricting both sample sets (the tube the model reads). A side without
    samples leaves the other side's terms."""
    if len(F) == 0 or len(Fg) == 0:
        return {"empty_mesh": True}
    rng = np.random.default_rng(seed)
    P = sample_surface(V, F, density, rng)
    G = sample_surface(Vg, Fg, density, rng)
    if keep is not None:
        P, G = P[keep(P)], G[keep(G)]
    sides = [d for d in (distance(P, Vg, Fg), distance(G, V, F)) if len(d)]
    out = {"empty_mesh": False,
           "mesh_assd": float(np.mean([d.mean() for d in sides])) if sides else np.nan,
           "mesh_hd95": float(max(np.percentile(d, 95) for d in sides)) if sides else np.nan}
    return out | validity(V, F)


# --- mesh validity and quality -----------------------------------------------------------------------------------------

def edges(faces):
    """Undirected edges with counts, and per-edge face lists for 2-face edges."""
    directed = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    und = np.sort(directed, axis=1)
    uniq, inv, counts = np.unique(und, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    face_of = np.repeat(np.arange(len(faces)), 3)
    order = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    two = np.flatnonzero(counts == 2)
    pairs = np.stack([face_of[order[starts[two]]], face_of[order[starts[two] + 1]]], axis=1)
    winding_ok = len(np.unique(directed, axis=0)) == len(directed)
    return uniq, counts, pairs, winding_ok


def bodies(n_vertices, faces):
    """Connected-component label per face."""
    e = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_vertices, n_vertices))
    _, vlab = connected_components(g, directed=False)
    return vlab[faces[:, 0]]


def seg_tri(p0, p1, a, b, c, eps=1e-9):
    """Vectorised Möller–Trumbore restricted to the open segment p0->p1."""
    d, e1, e2 = p1 - p0, b - a, c - a
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    scale = np.linalg.norm(d, axis=1) * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    ok = np.abs(det) > 1e-12 * scale
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = p0 - a
    u = inv * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = inv * np.einsum("ij,ij->i", d, q)
    t = inv * np.einsum("ij,ij->i", e2, q)
    return ok & (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)


def self_intersections(tri, faces, chunk=250000):
    """Return [K,2] array of intersecting face index pairs (i < j).

    Counts proper crossings only: an edge must pierce the interior of the other
    face. Exact edge-on-edge or vertex contacts (measure-zero, e.g. mirror-
    symmetric test meshes) are not counted, so unwelded duplicate vertices do
    not masquerade as intersections.
    """
    cen = tri.mean(1)
    rad = np.linalg.norm(tri - cen[:, None], axis=2).max(1)
    # One stretched face must not inflate the search radius for all faces:
    # KD-tree for typical faces, explicit AABB sweep for the outliers.
    # cap: robust (a percentile can itself land on an outlier) and never above max
    cap = min(4.0 * float(np.median(rad)), float(rad.max()))
    cand = cKDTree(cen).query_pairs(2 * cap, output_type="ndarray")  # unique, i < j
    outliers = np.flatnonzero(rad > cap)
    if len(outliers):
        cand = cand[~np.isin(cand, outliers).any(1)]
        lo, hi = tri.min(1), tri.max(1)
        extra = []
        for b in outliers:
            hit = np.flatnonzero(np.all((lo <= hi[b]) & (hi >= lo[b]), axis=1))
            hit = hit[hit != b]
            extra.append(np.stack([np.minimum(hit, b), np.maximum(hit, b)], 1))
        extra = np.unique(np.concatenate(extra), axis=0)  # small: pairs touching outliers
        cand = np.concatenate([cand, extra])
    if len(cand) == 0:
        return np.empty((0, 2), int)
    i, j = cand[:, 0], cand[:, 1]
    keep = np.linalg.norm(cen[i] - cen[j], axis=1) <= rad[i] + rad[j]
    fi, fj = faces[i], faces[j]
    eq = fi[:, :, None] == fj[:, None, :]
    shared = eq.sum(axis=(1, 2))
    keep &= shared <= 1
    # one shared vertex: a fold still pierces, and then the edge opposite the shared vertex of one face crosses the other
    # face (the edges through the vertex meet the other plane only there) and must strictly straddle its plane; exactly
    # coplanar pairs (flat caps) touch, they do not cross, and their edge tests are ill-conditioned
    one = shared == 1
    sv_i = np.where(one, eq.any(2).argmax(1), -1)          # position of the shared vertex in face i / face j
    sv_j = np.where(one, eq.any(1).argmax(1), -1)
    cand, sv_i, sv_j = cand[keep], sv_i[keep], sv_j[keep]
    hits = []
    for s in range(0, len(cand), chunk):
        c, si, sj = cand[s:s + chunk], sv_i[s:s + chunk], sv_j[s:s + chunk]
        A, B = tri[c[:, 0]], tri[c[:, 1]]
        hit = np.zeros(len(c), bool)
        for X, Y, sx in ((A, B, si), (B, A, sj)):
            ny = np.cross(Y[:, 1] - Y[:, 0], Y[:, 2] - Y[:, 0])
            ny /= np.maximum(np.linalg.norm(ny, axis=1, keepdims=True), 1e-30)
            tol = 1e-9 * np.linalg.norm(np.ptp(np.concatenate([X, Y], 1), axis=1), axis=1)
            for k in range(3):
                d0 = np.einsum("ij,ij->i", X[:, k] - Y[:, 0], ny)
                d1 = np.einsum("ij,ij->i", X[:, (k + 1) % 3] - Y[:, 0], ny)
                straddle = (d0 * d1 < 0) & (np.minimum(np.abs(d0), np.abs(d1)) > tol)
                # shared pairs: only the edge k -> k+1 opposite vertex k+2, strictly through the other plane
                test = (sx < 0) | ((sx == (k + 2) % 3) & straddle)
                hit |= test & seg_tri(X[:, k], X[:, (k + 1) % 3], Y[:, 0], Y[:, 1], Y[:, 2])
        hits.append(c[hit])
    return np.concatenate(hits) if hits else np.empty((0, 2), int)


def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def validity(V, F):
    """Bodies, open and non-manifold edges, self-intersecting faces, the smallest triangle angle and the area-weighted
    mean dihedral angle between edge-adjacent faces (degrees; zero-area faces are left out of the last two)."""
    uniq, counts, pairs, _ = edges(F)
    tri = V[F]
    inter = self_intersections(tri, F)

    # roughness
    nrm = normals(V, F)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    L = np.linalg.norm(tri - tri[:, [1, 2, 0]], axis=2).max(1)
    good = area > 1e-12 * np.maximum(L, 1e-30) ** 2
    pr = pairs[good[pairs[:, 0]] & good[pairs[:, 1]]] if len(pairs) else pairs
    dih = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", nrm[pr[:, 0]], nrm[pr[:, 1]]), -1, 1)))
    w = area[pr[:, 0]] + area[pr[:, 1]]

    # smallest angle
    e = np.stack([tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 2], tri[:, 1] - tri[:, 0]], 1)   # edge opposite corner i
    L = np.linalg.norm(e, axis=2)
    a = 0.5 * np.linalg.norm(np.cross(e[:, 2], -e[:, 1]), axis=1)
    ok = a > 1e-12 * np.maximum(L.max(1), 1e-30) ** 2
    L, e = L[ok], e[ok]
    ang = np.degrees(np.arccos(np.clip(np.stack([np.einsum("ij,ij->i", -e[:, (i + 1) % 3], e[:, (i + 2) % 3])
                                                 / (L[:, (i + 1) % 3] * L[:, (i + 2) % 3]) for i in range(3)], 1), -1, 1)))
    return {"n_bodies": int(len(np.unique(bodies(len(V), F)))),
            "boundary_edges": int((counts == 1).sum()), "nonmanifold_edges": int((counts > 2).sum()),
            "self_intersecting_faces": int(len(np.unique(inter))),
            "min_angle_min_deg": float(ang.min(1).min()) if ok.any() else np.nan,
            "dihedral_mean_deg": float((dih * w).sum() / w.sum()) if len(dih) else np.nan,
            "n_faces": int(len(F))}


def reference_bodies(V, F, min_mm3=1.0):
    """Connected bodies of a surface that enclose at least min_mm3 (smaller ones are specks of the annotation)."""
    tri = V[F]
    body = np.unique(bodies(len(V), F), return_inverse=True)[1]
    vol = np.abs(np.bincount(body, weights=np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0))
    return int((vol >= min_mm3).sum())


# --- summary -----------------------------------------------------------------------------------------------------------

def bootstrap_ci(x, n=10000, seed=2):
    """95 % interval of the mean of x over cases (percentile bootstrap over the cases; NaN entries left out of a mean)."""
    x = np.asarray(x, np.float64)
    if not np.isfinite(x).any():
        return np.nan, np.nan
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    lo, hi = np.nanquantile(np.nanmean(x[idx], axis=1), [0.025, 0.975])
    return float(lo), float(hi)

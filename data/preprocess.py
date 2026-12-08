# import necessary libraries
import igl
import nibabel as nib
import numpy as np
import os
import trimesh

from os.path import exists, join
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from .imagecas import ImageCAS
from .tokens import dense_centerline

# Per-case caches of the training targets (everything in RAS mm, SDF negative inside the lumen):
#
#   img_cache/<id>.img.npz   every CT voxel within roi_radius_mm of a centerline point: ijk (N, 3) voxel index
#                            (RAS mm = ijk @ affine[:3, :3].T + affine[:3, 3]), hu (N,) CT value, cl_dist (N,) mm to
#                            the nearest centerline point, xseg (N,) ImageCAS-X label, sdf (N,) mm to the reference
#                            surface, affine, shape
#   sdf_cache/<id>.sdf.npz   point pools with their exact signed distance to the reference surface: tube (uniform in
#                            the ROI), near (surface samples jittered at two Gaussian scales), surf (on-surface
#                            anchors with outward normals), and the centerline (cl_*)
#   sdf_cache/<id>.cl.npz    the centerline resampled at 1 mm with its signed distance (the depth of the centerline)
MIN_BODY_VOLUME_MM3 = 0.01
MIN_OPEN_BODY_AREA_MM2 = 5.0
MAX_REJECTION_ROUNDS = 50
SDF_CHUNK = 500_000


def clean_mesh(V, F):
    """Outward-oriented reference mesh without fragment bodies: closed bodies below 0.01 mm^3 are dropped, closed
    bodies still negative after the flip are inverted, open bodies are kept only above 5 mm^2.

    Pure numpy / scipy: trimesh's ``split`` repairs (hole-fills) open bodies as a side effect, which must not happen
    to reference geometry."""
    F = F[:, ::-1]                                   # dataset convention: inward -> outward
    nV = len(V)
    e = F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    adj = coo_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])), shape=(nV, nV))
    _, vlabel = connected_components(adj, directed=False)
    body = vlabel[F[:, 0]]
    n_bodies = int(body.max()) + 1

    tri = V[F]                                        # (nF, 3, 3)
    svol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    und = np.sort(e, axis=1)
    _, inv, cnt = np.unique(und, axis=0, return_inverse=True, return_counts=True)
    boundary_face = np.unique(np.nonzero(cnt[inv.ravel()] == 1)[0] // 3)
    b_vol = np.bincount(body, weights=svol, minlength=n_bodies)
    b_area = np.bincount(body, weights=area, minlength=n_bodies)
    b_open = np.bincount(body[boundary_face], minlength=n_bodies) > 0

    keep = np.where(b_open, b_area >= MIN_OPEN_BODY_AREA_MM2, np.abs(b_vol) >= MIN_BODY_VOLUME_MM3)
    invert = keep & ~b_open & (b_vol < 0)
    if not keep.any():
        raise ValueError("no mesh body survived cleaning")
    Fk = F[keep[body]].copy()
    flip = invert[body[keep[body]]]
    Fk[flip] = Fk[flip, ::-1]
    return trimesh.Trimesh(V, Fk, process=False)


def signed_distance(mesh, P):
    """Signed Euclidean distance (mm) to the mesh, negative inside; the sign comes from the fast winding number, which
    stays correct across self-intersections and small holes."""
    V = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    F = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    S, _, _, _ = igl.signed_distance(np.ascontiguousarray(P, dtype=np.float64), V, F,
                                     igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)
    return np.asarray(S, dtype=np.float32)


def roi_voxels(points_mm, affine, shape, radius):
    """Every voxel centre within ``radius`` mm of a centerline point: (ijk (N, 3) int64, distance (N,) mm).

    The selection is exact: a distance transform of the voxelised centerline proposes candidates with a margin of half
    a voxel diagonal, then a KD-tree keeps those whose true distance to the nearest centerline point is <= radius."""
    A = affine[:3, :3]
    if not np.allclose(A, np.diag(np.diag(A)), atol=1e-6):
        raise ValueError("oblique affine: the voxel-box distance transform assumes an axis-aligned grid")
    zooms = np.abs(np.diag(A))
    shape = np.asarray(shape)
    inv = np.linalg.inv(affine)
    pij = points_mm @ inv[:3, :3].T + inv[:3, 3]
    lo = np.clip(np.floor(pij.min(0) - radius / zooms) - 1, 0, shape - 1).astype(int)
    hi = np.clip(np.ceil(pij.max(0) + radius / zooms) + 1, 0, shape - 1).astype(int)
    box = hi - lo + 1
    seed = np.ones(box, bool)
    pv = np.clip(np.round(pij).astype(int) - lo, 0, box - 1)
    seed[pv[:, 0], pv[:, 1], pv[:, 2]] = False
    edt = ndimage.distance_transform_edt(seed, sampling=zooms)
    margin = 0.5 * float(np.linalg.norm(zooms)) + 1e-6
    cand = np.argwhere(edt <= radius + margin) + lo
    dist = cKDTree(points_mm).query(cand @ A.T + affine[:3, 3], workers=1)[0]
    keep = dist <= radius
    return cand[keep], dist[keep]


def sample_tube(tree, lo, hi, radius, n, rng):
    """n uniform points in the tube {x : distance to the centerline points <= radius}, by rejection."""
    out, got = [], 0
    for _ in range(MAX_REJECTION_ROUNDS):
        cand = rng.uniform(lo, hi, size=(4 * n, 3))
        keep = tree.query(cand, workers=1)[0] <= radius
        out.append(cand[keep])
        got += int(keep.sum())
        if got >= n:
            return np.concatenate(out)[:n]
    raise RuntimeError(f"tube pool: only {got}/{n} accepted after {MAX_REJECTION_ROUNDS} rounds")


def save_npz(path, **arrays):
    # write to a temporary file first, so an interrupted run never leaves half a cache
    tmp = f"{path[:-len('.npz')]}.tmp{os.getpid()}.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def image_cache(dataset, cid, path, config):
    img = nib.load(dataset.image_path(cid))
    affine = img.affine.astype(np.float64)
    vol = np.asanyarray(img.dataobj)
    if img.dataobj.slope not in (None, 1.0) or img.dataobj.inter not in (None, 0.0) or vol.dtype != np.int16:
        raise ValueError(f"case {cid}: expected an unscaled int16 CT volume (HU)")
    xseg, xaff = dataset.load_xseg(cid)
    if xseg.shape != vol.shape or not np.allclose(xaff, affine, atol=1e-4):
        raise ValueError(f"case {cid}: the ImageCAS-X mask grid differs from the image grid")
    cl = dataset.load_centerlines(cid)

    # voxels of the tube around the centerline
    ijk, dist = roi_voxels(cl["points"], affine, vol.shape, config["roi_radius_mm"])
    if ijk.max() >= 2 ** 16:
        raise ValueError("voxel index exceeds uint16")
    i, j, k = ijk.T
    xyz = ijk @ affine[:3, :3].T + affine[:3, 3]

    # signed distance to the reference surface
    mesh = clean_mesh(*dataset.load_surface(cid))
    sdf = np.concatenate([signed_distance(mesh, xyz[a:a + SDF_CHUNK]) for a in range(0, len(xyz), SDF_CHUNK)])

    save_npz(path, ijk=ijk.astype(np.uint16), hu=vol[i, j, k].astype(np.int16), cl_dist=dist.astype(np.float16),
             xseg=xseg[i, j, k].astype(np.uint8), sdf=sdf.astype(np.float16), affine=affine,
             shape=np.array(vol.shape, np.int64), roi_radius_mm=np.float32(config["roi_radius_mm"]), case=np.int64(cid))


def sdf_cache(dataset, cid, path, config):
    pools = config["pools"]
    rng = np.random.default_rng(pools["seed"] * 100_003 + cid)
    n_tube, n_near, n_surf = pools["n_tube"], pools["n_near"], pools["n_surf"]

    mesh = clean_mesh(*dataset.load_surface(cid))
    cl = dataset.load_centerlines(cid)
    tree = cKDTree(cl["points"])
    lo = cl["points"].min(0) - config["roi_radius_mm"]
    hi = cl["points"].max(0) + config["roi_radius_mm"]

    # surface anchors + near-surface pool (area-weighted surface sampling, jittered at two scales)
    s_pts, s_face = trimesh.sample.sample_surface(mesh, n_surf + n_near, seed=int(rng.integers(2 ** 31)))
    s_pts = np.asarray(s_pts, dtype=np.float64)
    surf_pts = s_pts[:n_surf]
    surf_nrm = np.asarray(mesh.face_normals[np.asarray(s_face)[:n_surf]], dtype=np.float32)
    base = s_pts[n_surf:]
    half = n_near // 2
    jit = np.empty_like(base)
    jit[:half] = rng.normal(0.0, pools["near_sigmas_mm"][0], size=(half, 3))
    jit[half:] = rng.normal(0.0, pools["near_sigmas_mm"][1], size=(n_near - half, 3))
    near_pts = base + jit

    # uniform tube pool
    tube_pts = sample_tube(tree, lo, hi, config["roi_radius_mm"], n_tube, rng)
    _, affine = dataset.load_xseg(cid)

    offsets = np.cumsum([0] + [len(line) for line in cl["lines"]]).astype(np.int64)
    save_npz(path,
             tube_points=tube_pts.astype(np.float32), tube_sdf=signed_distance(mesh, tube_pts),
             near_points=near_pts.astype(np.float32), near_sdf=signed_distance(mesh, near_pts),
             surf_points=surf_pts.astype(np.float32), surf_normals=surf_nrm,
             cl_points=cl["points"].astype(np.float32), cl_segment=cl["segment"], cl_side=cl["side"],
             cl_is_branch=cl["is_branch"], cl_is_end=cl["is_end"], cl_is_start=cl["is_start"],
             cl_line_offsets=offsets, cl_line_ids=np.concatenate(cl["lines"]).astype(np.int64),
             affine=affine.astype(np.float64), roi_radius_mm=np.float32(config["roi_radius_mm"]), case=np.int64(cid))

    # exact depth of the centerline (the voxel SDF read trilinearly on the axis is 0.06 - 0.09 mm too shallow)
    pts = dense_centerline({"points": np.asarray(cl["points"], np.float32).astype(np.float64), "lines": cl["lines"]})
    save_npz(path[:-len(".sdf.npz")] + ".cl.npz", points=pts, sdf=signed_distance(mesh, pts))


def preprocess_case(args):
    config, cid, overwrite = args
    dataset = ImageCAS(config)
    img_dir, sdf_dir = join(config["cache_dir"], "img_cache"), join(config["cache_dir"], "sdf_cache")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(sdf_dir, exist_ok=True)

    img_path, sdf_path = join(img_dir, f"{cid}.img.npz"), join(sdf_dir, f"{cid}.sdf.npz")
    if overwrite or not exists(img_path):
        image_cache(dataset, cid, img_path, config)
    if overwrite or not (exists(sdf_path) and exists(sdf_path[:-len(".sdf.npz")] + ".cl.npz")):
        sdf_cache(dataset, cid, sdf_path, config)
    return cid

"""Meshing by point queries, the mesh metrics and the simulation-readiness check, on analytic shapes."""

# import necessary libraries
import numpy as np

from scipy.spatial import cKDTree
from utils.cfd import cfd_metrics
from utils.mesher import delaunay_surface, mesh_lumen
from utils.metrics import bootstrap_ci, mesh_metrics, reference_bodies, validity, voxel_metrics


def sphere(radius, centre=(0.0, 0.0, 0.0)):
    return lambda X: np.linalg.norm(X - np.asarray(centre), axis=1) - radius


def sphere_mesh(radius, centre=(0.0, 0.0, 0.0), **kw):
    seeds = np.asarray(centre) + radius * np.concatenate([np.eye(3), -np.eye(3)])
    return delaunay_surface(sphere(radius, centre), seeds, **kw)


def volume(V, F):
    tri = V[F]
    return np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0


def vessel(length=30.0, radius=1.5, step=0.4):
    """A gently bending vessel: its SDF (a tube around the curve), its centerline in the layout of ImageCAS-X and the voxel
    grid (index array and affine) of the tube around it."""
    def curve(t):
        return np.stack([2.0 * np.sin(t / 8.0), 1.0 - np.cos(t / 11.0), t], 1)

    points = curve(np.linspace(0.0, length, int(round(length / step)) + 1))
    n = len(points)
    flag = np.zeros(n, bool)
    cl = {"points": points, "lines": [np.arange(n)], "segment": np.ones(n, np.uint8), "side": np.zeros(n, np.uint8),
          "is_start": flag.copy(), "is_end": flag.copy(), "is_branch": flag.copy()}
    cl["is_start"][0] = cl["is_end"][0] = cl["is_end"][-1] = True
    dense = cKDTree(curve(np.linspace(0.0, length, int(round(length / 0.001)) + 1)))

    def field(X):
        return dense.query(X)[0] - radius

    affine = np.diag([0.4, 0.4, 0.4, 1.0])
    affine[:3, 3] = [-10.0, -10.0, -10.0]
    ijk = np.indices((50, 50, 125)).reshape(3, -1).T
    ijk = ijk[dense.query(ijk @ affine[:3, :3].T + affine[:3, 3])[0] <= 8.0]
    return field, cl, ijk, affine


def test_delaunay_surface():
    V, F, info = sphere_mesh(3.0)
    v = validity(V, F)
    assert info["converged"] and info["stuck"] == 0 and info["non_manifold"] == 0
    assert np.abs(np.linalg.norm(V, axis=1) - 3.0).max() < 2e-3              # every vertex is on the surface
    assert v["boundary_edges"] == 0 and v["nonmanifold_edges"] == 0 and v["self_intersecting_faces"] == 0 and v["n_bodies"] == 1
    assert v["min_angle_min_deg"] >= 29.9
    assert abs(volume(V, F) / (4 / 3 * np.pi * 27.0) - 1.0) < 0.02 and volume(V, F) > 0   # closed and wound outward


def test_mesh_lumen_and_readiness():
    field, cl, ijk, affine = vessel()
    V, F, info = mesh_lumen(field, cl, ijk, affine, 8.0)
    v = validity(V, F)
    assert info["converged"] and v["n_bodies"] == 1 and v["boundary_edges"] == 0 and v["self_intersecting_faces"] == 0
    arc = np.linalg.norm(np.diff(cl["points"], axis=0), axis=1).sum()
    assert abs(volume(V, F) / (np.pi * 1.5 ** 2 * arc + 4 / 3 * np.pi * 1.5 ** 3) - 1.0) < 0.02
    row = cfd_metrics(V, F, cl)
    assert row["inlets"] == row["inlets_opened"] == 1 and row["outlets"] == row["outlets_opened"] == 1
    assert row["tet_ok"] and row["cfd_ready"] and row["n_tets"] > 0

    # a vessel that stops 5 mm short of its annotated end has no outlet there: not simulation-ready
    short = vessel(length=25.0)[0]
    V, F, _ = mesh_lumen(short, cl, ijk, affine, 8.0)
    row = cfd_metrics(V, F, cl)
    assert row["outlets_opened"] == 0 and not row["cfd_ready"]


def test_mesh_metrics():
    V, F, _ = sphere_mesh(3.0)
    Vg, Fg, _ = sphere_mesh(3.2)
    m = mesh_metrics(V, F, Vg, Fg)
    assert abs(m["mesh_assd"] - 0.2) < 0.01 and abs(m["mesh_hd95"] - 0.2) < 0.03   # facets sag up to 0.03 mm
    assert mesh_metrics(V, F, V, F)["mesh_assd"] < 1e-6

    # two spheres that overlap: two bodies with faces that cross
    V2, F2, _ = sphere_mesh(3.0, (4.0, 0.0, 0.0))
    v = validity(np.concatenate([V, V2]), np.concatenate([F, F2 + len(V)]))
    assert v["n_bodies"] == 2 and v["self_intersecting_faces"] > 0

    # a speck below 1 mm^3 does not count as a body of the reference
    Vs, Fs, _ = sphere_mesh(0.3, (10.0, 0.0, 0.0), radius_mm=0.1)
    assert reference_bodies(np.concatenate([V, Vs]), np.concatenate([F, Fs + len(V)])) == 1


def test_voxel_metrics():
    x = np.indices((40, 40, 40)).reshape(3, -1).T
    a = (np.linalg.norm(x[:, :2] - 20, axis=1) < 5).reshape(40, 40, 40)           # a tube along the third axis
    b = (np.linalg.norm(x[:, :2] - [20, 21], axis=1) < 5).reshape(40, 40, 40)     # the same tube, one voxel aside
    m = voxel_metrics(a, a)
    assert m["dice"] == 1.0 and m["cl_dice"] > 1.0 - 1e-6
    m = voxel_metrics(a, b)
    assert 0.8 < m["dice"] < 0.95 and m["cl_dice"] > 0.99                         # the overlap drops, the topology does not
    assert voxel_metrics(a, np.zeros_like(a))["dice"] == 0.0


def test_bootstrap_ci():
    lo, hi = bootstrap_ci(np.r_[np.zeros(50), np.ones(50)])
    assert 0.38 < lo < 0.42 and 0.58 < hi < 0.62
    assert bootstrap_ci(np.full(10, 2.0)) == (2.0, 2.0)

"""Meshing by point queries: Delaunay refinement of the zero level set of a function that is queried at points: no grid, no interpolant.

``delaunay_surface(f, seeds)``: ``f`` maps positions (n, 3) float64 to values (n,), negative inside. The mesh is the
Delaunay triangulation of points on {f = 0} restricted to that surface (Boissonnat & Oudot 2005, the algorithm of CGAL's
Surface_mesher, which is usually run on the trilinear interpolant of a voxel grid): a
Delaunay facet belongs to the mesh when its dual Voronoi edge, the segment between the circumcentres of its two
tetrahedra, crosses the surface, read as f having different signs at the two circumcentres (CGAL's implicit-surface
test). The crossing, found by bisection on f, is the centre of the facet's surface Delaunay ball. A facet is bad when
that ball is larger than ``radius_mm``, when its centre is farther than ``distance_mm`` from the facet's circumcentre, or
when the facet's smallest angle is below ``angle_deg``; bad facets get their ball centre inserted. With ``manifold`` the
facets at an edge with other than two facets or at a vertex with more than one umbrella are refined as well.

CGAL inserts one point at a time. Here one round inserts a set of ball centres, taken largest ball first, such that no
centre accepted before lies inside the ball of a later one: inserted in that order, each centre still has its empty ball
when its turn comes (a later, smaller one may land inside an earlier, larger ball — the order, not mutual independence,
is what holds). Every query of ``f`` is then one batch (a network on a GPU). Only balls above ``min_ball_mm`` are
refined, so new points keep that distance from all others and the loop ends on a bounded surface. Every vertex position
and every facet of the output comes from values of ``f`` at points the mesher chose; the seeds only say where to start,
and every seed is on the surface itself.

Limits, as for CGAL: a component of the surface without seeds near it can be missed, and a Voronoi edge that crosses the
surface twice reads as no crossing. Reported in ``info`` rather than hidden: bad facets whose ball is below
``min_ball_mm`` (``stuck``), numerically flat tetrahedra, whose circumcentre is not used so that a facet next to one can
be missing (``flat``; a hole in a mesh shows as a non-manifold edge and is refined, a body made of flat tetrahedra only
is lost), surface facets at the far box (``box_facets`` > 0: ``bounds`` do not enclose the surface), facets at
non-manifold edges or vertices of the final mesh (measured with ``manifold=True`` only) and points that ended on no
facet (``unused_points``: every point is on the surface, so a body whose points are all unused was seeded and lost —
possible for one with fewer than four seeds or far below the seed spacing). ``converged`` says that nothing refinable
is left, not that these counts are zero.
"""

# import necessary libraries
import numpy as np

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree

_CORNERS = np.array([[i, j, k] for i in (-1.0, 1.0) for j in (-1.0, 1.0) for k in (-1.0, 1.0)])


def circumcentres(X):
    """X (m, 4, 3) -> circumcentres (m, 3); NaN for a (numerically) flat tetrahedron."""
    a = X[:, 1:] - X[:, :1]
    b = 0.5 * np.einsum("mij,mij->mi", a, a)
    det = np.linalg.det(a)
    ok = np.abs(det) > 1e-10 * np.linalg.norm(a, axis=2).max(1) ** 3
    c = np.full((len(X), 3), np.nan)
    c[ok] = np.linalg.solve(a[ok], b[ok][..., None])[..., 0] + X[ok, 0]
    return c


def bisect(f, a, b, tol):
    """Zero of f on the segments a -> b (f(a) < 0 <= f(b)) to ``tol`` in position, all segments in one batch per step."""
    a, b = np.array(a, np.float64), np.array(b, np.float64)
    act = np.arange(len(a))
    while True:
        act = act[np.linalg.norm(b[act] - a[act], axis=1) > tol]
        if not len(act):
            return 0.5 * (a + b)
        m = 0.5 * (a[act] + b[act])
        neg = np.asarray(f(m)) < 0
        a[act[neg]], b[act[~neg]] = m[neg], m[~neg]


def ray_seeds(f, origins, dirs, r_max, step, tol=0.001):
    """First exit of every ray origins[m] + t dirs[m, k], t in [0, r_max], from {f < 0}, as seen at samples at most
    ``step`` apart (a gap in the lumen thinner than that is stepped over: the point is then on the next wall, still on
    the surface): points (n, 3) and their distance t (n,). Rays whose origin is not inside, or that stay inside up to
    ``r_max``, give nothing."""
    t = np.linspace(0.0, r_max, int(np.ceil(r_max / step)) + 1)
    X = origins[:, None, None] + t[None, None, :, None] * dirs[:, :, None]
    neg = (np.asarray(f(X.reshape(-1, 3))) < 0).reshape(X.shape[:3])
    out = ~neg
    first = np.argmax(out, axis=2)                                             # first sample not inside
    m, k = np.nonzero(neg[:, :, 0] & out.any(2))
    i = first[m, k]
    p = bisect(f, X[m, k, i - 1], X[m, k, i], tol)
    return p, np.linalg.norm(p - origins[m], axis=1)


def thin(P, radius):
    """Indices of a subset of P, taken largest ``radius`` (per point) first: a point is kept when no point kept before it
    lies within its own radius."""
    order = np.argsort(-np.asarray(radius), kind="stable")
    nb = cKDTree(P[order]).query_ball_point(P[order], np.asarray(radius)[order])
    acc = np.zeros(len(order), bool)
    for q, lst in enumerate(nb):
        acc[q] = not acc[lst].any()
    return order[acc]


def lattice_seeds(f, ijk, affine, thin_mm, floor_mm=0.1, tol=0.001):
    """Start points from a probe of f at the lattice points ``ijk`` (n, 3) int (positions ijk @ affine): the crossing of f
    (bisection) on every lattice edge from a probed point with f < 0 to a neighbour that is not (probed with f >= 0, or
    not probed and f >= 0 there). Thinned per 6-connected component of the negative probe points, to ``thin_mm`` or half
    the radius of the ball with the component's volume if that is less (not below ``floor_mm``): a small body keeps a
    cloud of seeds, and seeds of one probed component never remove those of another. Components are those of the probe,
    not of the field: a body below ``floor_mm`` can still be left with too few seeds to be meshed. Memory is that of
    the dense index box of ``ijk``."""
    from scipy import ndimage
    if not len(ijk):
        return np.empty((0, 3))
    ijk = np.asarray(ijk, np.int64)                                             # an unsigned cache index would wrap at lo
    A, t0 = np.asarray(affine, np.float64)[:3, :3], np.asarray(affine, np.float64)[:3, 3]
    lo = ijk.min(0) - 1
    neg = np.zeros(ijk.max(0) - lo + 2, bool)
    neg[tuple((ijk - lo).T)] = np.asarray(f(ijk @ A.T + t0)) < 0
    probed = np.zeros(neg.shape, bool)
    probed[tuple((ijk - lo).T)] = True
    lab, _ = ndimage.label(neg)
    ia, ib = [], []
    for ax in range(3):
        s0, s1 = [slice(None)] * 3, [slice(None)] * 3
        s0[ax], s1[ax] = slice(0, -1), slice(1, None)
        i0 = np.argwhere(neg[tuple(s0)] != neg[tuple(s1)])
        i1 = i0.copy()
        i1[:, ax] += 1
        first = neg[tuple(i0.T)][:, None]
        ia.append(np.where(first, i0, i1))
        ib.append(np.where(first, i1, i0))
    ia, ib = np.concatenate(ia), np.concatenate(ib)
    pos = lambda I: (I + lo) @ A.T + t0                                         # noqa: E731
    out = probed[tuple(ib.T)]
    out[~out] = np.asarray(f(pos(ib[~out]))) >= 0                              # an unprobed neighbour must really be outside
    ia, ib = ia[out], ib[out]
    p = bisect(f, pos(ia), pos(ib), tol)
    comp = lab[tuple(ia.T)]
    r_eq = (3.0 * np.bincount(lab.ravel())[comp] * abs(np.linalg.det(A)) / (4.0 * np.pi)) ** (1.0 / 3.0)
    rad = np.clip(0.5 * r_eq, floor_mm, thin_mm)
    order = np.argsort(comp, kind="stable")
    cuts = np.flatnonzero(np.diff(comp[order])) + 1
    keep = [g[thin(p[g], rad[g])] for g in np.split(order, cuts)] if len(p) else []
    return p[np.concatenate(keep)] if keep else np.empty((0, 3))


def _restricted(f, X, tol):
    """Restricted Delaunay facets of the points X (the first 8 are the far box): vertex ids (m, 3), ball centre (m, 3),
    the inside and outside ends of the dual edge, the number of flat tetrahedra and of restricted facets at the box."""
    tri = Delaunay(X)
    T, N = tri.simplices, tri.neighbors
    C = circumcentres(X[T])
    flat = np.isnan(C).any(1)
    inside = np.zeros(len(T), bool)
    inside[~flat] = np.asarray(f(C[~flat])) < 0
    i, k = np.nonzero(N > np.arange(len(T))[:, None])                          # every interior facet once
    j = N[i, k]
    sel = (inside[i] != inside[j]) & ~flat[i] & ~flat[j]
    i, k, j = i[sel], k[sel], j[sel]
    m = np.ones((len(i), 4), bool)
    m[np.arange(len(i)), k] = False
    Fv = T[i][m].reshape(-1, 3)
    a, b = np.where(inside[i][:, None], C[i], C[j]), np.where(inside[i][:, None], C[j], C[i])
    ok = (Fv >= 8).all(1)                                                      # a facet at the far box is not surface
    Fv, a, b = Fv[ok], a[ok], b[ok]
    return Fv, bisect(f, a, b, tol), a, b, int(flat.sum()), int((~ok).sum())


def _facet_quality(V, p):
    """V (m, 3, 3) facet vertices, p (m, 3) ball centres -> ball radius, centre-to-circumcentre distance, smallest angle (deg)."""
    e1, e2 = V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]
    n = np.cross(e1, e2)
    n2 = np.maximum(np.einsum("ij,ij->i", n, n), 1e-300)
    cc = V[:, 0] + (np.einsum("ij,ij->i", e1, e1)[:, None] * np.cross(e2, n) + np.einsum("ij,ij->i", e2, e2)[:, None] * np.cross(n, e1)) / (2 * n2[:, None])
    R = np.linalg.norm(cc - V[:, 0], axis=1)
    lmin = np.minimum(np.minimum(np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)), np.linalg.norm(V[:, 2] - V[:, 1], axis=1))
    ang = np.degrees(np.arcsin(np.clip(lmin / np.maximum(2 * R, 1e-300), 0.0, 1.0)))
    return np.linalg.norm(p - V[:, 0], axis=1), np.linalg.norm(p - cc, axis=1), ang


def non_manifold(F):
    """bool (m,): facets at an edge that does not have exactly two facets, or at a vertex whose facets form more than one
    umbrella."""
    m = len(F)
    if not m:
        return np.zeros(0, bool)
    E = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [0, 2]]], 1).reshape(-1, 2), axis=1)
    fid = np.repeat(np.arange(m), 3)
    _, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    bad = np.zeros(m, bool)
    bad[fid[cnt[inv] != 2]] = True
    order = np.argsort(inv, kind="stable")                                     # the two facets of every regular edge
    two = order[cnt[inv[order]] == 2].reshape(-1, 2)
    fa, fb, ed = fid[two[:, 0]], fid[two[:, 1]], E[two[:, 0]]
    node = lambda f_, v: 3 * f_ + np.argmax(F[f_] == v[:, None], axis=1)        # noqa: E731  (facet, corner) -> node id
    r = np.concatenate([node(fa, ed[:, 0]), node(fa, ed[:, 1])])
    c = np.concatenate([node(fb, ed[:, 0]), node(fb, ed[:, 1])])
    _, lab = connected_components(coo_matrix((np.ones(len(r), bool), (r, c)), shape=(3 * m, 3 * m)), directed=False)
    pairs = np.unique(np.stack([F.ravel(), lab], 1), axis=0)                    # (vertex, umbrella)
    v, n = np.unique(pairs[:, 0], return_counts=True)
    bad[np.isin(F, v[n > 1]).any(1)] = True
    return bad


def delaunay_surface(f, seeds, angle_deg=30.0, radius_mm=0.5, distance_mm=0.03, tol_mm=0.001, min_ball_mm=None,
                     manifold=True, max_rounds=500, bounds=None, log=None):
    """Vertices (n, 3), outward-wound triangles (m, 3) and an info dict for the zero level set of ``f`` (see the module
    docstring). ``seeds`` (s, 3): points on the surface, at least four that span 3-D. ``angle_deg`` <= 30. ``bounds``
    (lo, hi): a box that contains the surface (default: the box of the seeds); the far box is ten times its size."""
    P = np.unique(np.asarray(seeds, np.float64), axis=0)
    info = {"converged": False, "rounds": 0, "stuck": 0, "non_manifold": 0, "flat": 0, "box_facets": 0, "unused_points": 0}
    if len(P) < 4:
        return np.empty((0, 3)), np.empty((0, 3), np.int64), info
    floor = 0.2 * distance_mm if min_ball_mm is None else min_ball_mm
    lo, hi = (P.min(0), P.max(0)) if bounds is None else (np.minimum(bounds[0], P.min(0)), np.maximum(bounds[1], P.max(0)))
    box = 0.5 * (lo + hi) + (10.0 * (hi - lo).max() + 10.0) * _CORNERS
    for rnd in range(max_rounds + 1):
        Fv, p, a, b, n_flat, n_box = _restricted(f, np.concatenate([box, P]), tol_mm)
        r, dist, ang = _facet_quality(P[Fv - 8], p)
        bad = (r > radius_mm) | (dist > distance_mm) | (ang < angle_deg)
        nm = np.zeros(len(Fv), bool)
        if manifold and (rnd == max_rounds or not (bad & (r > floor)).any()):   # topology once the geometry is done, and at the end
            nm = non_manifold(Fv)
        cand = np.flatnonzero((bad | nm) & (r > floor))
        info.update(rounds=rnd, stuck=int(((bad | nm) & (r <= floor)).sum()), non_manifold=int(nm.sum()), flat=n_flat, box_facets=n_box)
        if log:
            log(f"round {rnd}: {len(P)} points, {len(Fv)} facets, {int(bad.sum())} bad, {int(nm.sum())} non-manifold")
        if not len(cand):
            info["converged"] = True
            break
        if rnd == max_rounds:
            break
        P = np.concatenate([P, p[cand[thin(p[cand], r[cand])]]])
    V = P[Fv - 8]
    flip = np.einsum("ij,ij->i", np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), b - a) < 0
    Fv = np.where(flip[:, None], Fv[:, [0, 2, 1]], Fv) - 8
    used, F = np.unique(Fv, return_inverse=True)
    info["unused_points"] = len(P) - len(used)
    return P[used], F.reshape(-1, 3).astype(np.int64), info


# --- the lumen of a field along a centerline ---------------------------------------------------------------------------

# all in mm: ray stations along the centerline, rays per station, ray length and step, thinning of the ray seeds
# (times their distance to the axis, with a floor), thinning of the lattice seeds, position tolerance of a crossing,
# sampling of the centerline edges
STATION, K, R_MAX, RAY_STEP, RAY_THIN, RAY_FLOOR, PROBE_THIN, TOL, DS = 0.25, 6, 4.0, 0.05, 0.5, 0.05, 1.5, 1e-3, 0.05


def centerline_graph(cl):
    """Centerline graph: the polyline points (N, 3) mm and the unique undirected edges between consecutive points."""
    E = np.concatenate([np.stack([line[:-1], line[1:]], 1) for line in cl["lines"] if len(line) > 1])
    return np.asarray(cl["points"], np.float64), np.unique(np.sort(E, axis=1), axis=0)


def edge_samples(P, E, ds):
    """Points along every edge (end points included) at <= ds mm and the edge index of each."""
    n = np.maximum(2, np.ceil(np.linalg.norm(P[E[:, 1]] - P[E[:, 0]], axis=1) / ds).astype(int) + 1)
    eid = np.repeat(np.arange(len(E)), n)
    t = np.concatenate([np.linspace(0.0, 1.0, k) for k in n])[:, None]
    return P[E[eid, 0]] * (1 - t) + P[E[eid, 1]] * t, eid


def ray_frames(P, E):
    """Ray origins (M, 3) on the centerline edges, K unit directions (M, K, 3) perpendicular to the edge, and all edge
    samples at <= DS mm."""
    S, eid = edge_samples(P, E, DS)
    t = P[E[:, 1]] - P[E[:, 0]]
    sel = np.arange(0, len(S), int(round(STATION / DS)))
    sel = sel[np.linalg.norm(t[eid[sel]], axis=1) > 1e-6]
    t = t[eid[sel]] / np.linalg.norm(t[eid[sel]], axis=1, keepdims=True)
    n1 = np.cross(t, np.eye(3)[np.argmin(np.abs(t), axis=1)])                   # with the axis least aligned with the tangent
    n1 /= np.linalg.norm(n1, axis=1, keepdims=True)
    n2 = np.cross(t, n1)
    phi = (np.arange(len(sel))[:, None] * 0.5 + np.arange(K)[None]) * 2 * np.pi / K   # every other station turned by half a step
    return S[sel], np.cos(phi)[..., None] * n1[:, None] + np.sin(phi)[..., None] * n2[:, None], S


def mesh_lumen(field, cl, ijk, affine, roi_radius_mm, log=None):
    """Surface mesh of the lumen {field < 0} inside the tube of ``roi_radius_mm`` around the centerline ``cl``.

    ``field`` maps positions (n, 3) in RAS mm to the lumen SDF in mm (negative inside); it is only queried inside the
    tube, where the image was seen. Lumen that reaches the edge of the tube is closed by the tube wall. Start points,
    all on the surface itself: the first exit of rays cast from the centerline (a thin branch gets a ring of them
    whatever the voxel size), and the crossings of the field between neighbouring voxel centres ``ijk`` of the tube
    (lumen away from the centerline that the rays cannot see). Returns vertices (n, 3) float64 RAS mm, outward-wound
    triangles (m, 3) and the info dict of ``delaunay_surface`` plus the number of seeds and of field queries."""
    P, E = centerline_graph(cl)
    C, U, S = ray_frames(P, E)
    tube = cKDTree(S[:: int(round(0.5 / DS))])
    n_eval = [0]

    def f(X):                                                                  # RAS mm (n, 3) -> mm, negative inside
        X = np.asarray(X, np.float64)
        v = np.full(len(X), roi_radius_mm)
        fin = np.isfinite(X).all(1)
        v[fin] = tube.query(X[fin], workers=-1)[0] - roi_radius_mm              # the tube: > 0 outside
        ok = v < 0
        if ok.any():
            v[ok] = np.maximum(v[ok], field(X[ok]))
            n_eval[0] += int(ok.sum())
        return v

    p_ray, t_ray = ray_seeds(f, C, U, R_MAX, RAY_STEP, TOL)
    p_probe = lattice_seeds(f, np.asarray(ijk, np.int64), affine, PROBE_THIN, tol=TOL)
    rad = np.maximum(RAY_THIN * t_ray, RAY_FLOOR)
    if len(p_probe) and len(p_ray):
        far = cKDTree(p_probe).query(p_ray)[0] > rad                           # a ray seed next to a lattice seed is dropped
        p_ray, rad = p_ray[far], rad[far]
    seeds = np.concatenate([p_probe, p_ray[thin(p_ray, rad)]])
    V, F, info = delaunay_surface(f, seeds, tol_mm=TOL, bounds=(S.min(0) - roi_radius_mm, S.max(0) + roi_radius_mm),
                                  log=log)
    return V, F, info | {"seeds": len(seeds), "probe_seeds": len(p_probe), "f_evals": n_eval[0]}

"""Simulation-readiness of a closed lumen surface: centerline-based inlet / outlet clipping, flat caps, and a volume mesh.

A CFD model of a coronary tree needs, per tree, one open inlet at the ostium and one open outlet at every distal end, all in
one connected lumen, cut perpendicular to the vessel, capped flat (the caps carry the boundary conditions), and a closed,
self-intersection-free surface a volume mesher accepts without repair. ``make_cfd_surface`` builds that from any closed
lumen mesh and the case's ImageCAS-X centerlines, the same for every method:

* cut planes: at each tree start (``is_start``) ``inlet_mm`` along the centerline into the vessel, and at each distal end
  (``is_end & ~is_start``) ``outlet_mm`` back from the end, normal = the centerline tangent there (pointing to the part
  that is removed: the aortic side / the tip);
* only the connected part of the mesh beyond the plane at the plane crossing nearest the cut point is removed (vertex
  connectivity among the vertices beyond the plane), and only if that crossing lies within ``reach_mm`` of the cut point
  and the removed part's cross-section in the plane surrounds the cut point (else the opening is *missing*: the vessel is not
  there, e.g. a truncated prediction; a neighbour's wall crossing the plane does not stand in for it) and no centerline
  point other than this opening's stub and the stubs already cut away (containment = generalised winding number of the
  part's faces closed by a fan to their rim centroid; else *ambiguous*: the part is another branch's lumen too, e.g. a
  merged aorta); a
  prediction that continues past the annotated end is clipped like any other; a landmark without a centerline neighbour
  is *no_plane*; the cut itself is ``vtkClipPolyData`` on a per-vertex scalar that is the plane distance, set to -1 on the
  vertices beyond the plane outside that part, so nothing else the plane crosses is touched;
* each new boundary loop is capped flat by a constrained Delaunay triangulation in the plane (``triangle``, boundary kept,
  smallest angle >= 30 degrees; a cap is rejected unless its loop is one simple cycle and its winding matches the wall);
* bodies without an inlet are discarded (fragments a CFD model cannot use).

``tet_mesh`` runs TetGen (``tetgen`` wheel; ``-pq<ratio>/<dihedral>``) in a subprocess, so a crash or a refusal (e.g.
intersecting facets) is a recorded failure. ``cfd_metrics`` summarises a case: inlets / outlets expected and opened,
trees connected (inlet and every opened outlet of a side in one body), discarded bodies, TetGen success, tetrahedra, the
smallest dihedral angle and the share of tetrahedra with one below 10 degrees, and ``cfd_ready`` = every opening present,
every tree connected, and TetGen succeeded.
"""

# import necessary libraries
import numpy as np
import subprocess
import sys
import tempfile

from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .io import arrays, polydata
from .metrics import bodies

TET = Path(__file__).with_name("tet.py")


def _adjacency(cl):
    adj = [[] for _ in range(len(cl["points"]))]
    for ln in cl["lines"]:
        for a, b in zip(ln[:-1], ln[1:]):
            if b not in adj[a]:
                adj[a].append(b)
                adj[b].append(a)
    return adj


def cut_planes(cl, inlet_mm=2.0, outlet_mm=1.0):
    """One entry per tree start and per distal end: ``kind``, ``side``, ``center``, ``normal`` (towards the removed part;
    None where the landmark has no centerline neighbour), ``landmark``, ``stub`` (centerline points between landmark and
    cut)."""
    P, adj = cl["points"], _adjacency(cl)
    out = []
    for i in np.flatnonzero(cl["is_start"] | cl["is_end"]):
        kind = "inlet" if cl["is_start"][i] else "outlet"
        dist = inlet_mm if kind == "inlet" else outlet_mm
        path, prev = [int(i)], -1
        while True:                               # walk into the vessel until a branch point or dist + 0.5 mm
            nxt = [j for j in adj[path[-1]] if j != prev]
            if len(nxt) != 1:
                break
            prev = path[-1]
            path.append(nxt[0])
            if np.linalg.norm(np.diff(P[path], axis=0), axis=1).sum() >= dist + 0.5:
                break
        if len(path) < 2:                         # isolated point: no direction, the opening cannot be made
            out.append({"kind": kind, "side": int(cl["side"][i]), "center": None, "normal": None, "landmark": P[i],
                        "stub": np.array(path)})
            continue
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P[path], axis=0), axis=1))])
        t = min(dist, arc[-1] - 0.5) if arc[-1] > 1.0 else arc[-1] / 2

        def at(x):
            return np.array([np.interp(np.clip(x, 0, arc[-1]), arc, P[path][:, k]) for k in range(3)])
        n = at(t - 0.5) - at(t + 0.5)             # towards the landmark = the removed side
        out.append({"kind": kind, "side": int(cl["side"][i]), "center": at(t), "normal": n / np.linalg.norm(n),
                    "landmark": P[i], "stub": np.array(path)[arc <= t]})
    return out


def _section_contains(V, F, s, c, n):
    """Whether ``c`` lies inside the cross-section of faces ``F`` with the plane (c, n); ``s`` = signed plane distance per
    vertex (> 0 beyond). Ray-casting parity in the plane over the segments where the faces cross it."""
    side = s[F] > 0
    F = F[side.any(1) & ~side.all(1)]
    if not len(F):
        return False
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    seg = []
    for a, b in ((0, 1), (1, 2), (2, 0)):         # each crossing face has exactly two edges that change side
        va, vb = F[:, a], F[:, b]
        t = s[va] / np.where(s[va] - s[vb] == 0, 1, s[va] - s[vb])
        X = V[va] + t[:, None] * (V[vb] - V[va]) - c
        seg.append(np.where(((s[va] > 0) != (s[vb] > 0))[:, None], np.stack([X @ u, X @ w], 1), np.nan))
    P = np.stack(seg, 1)                          # (m, 3 edges, 2); the non-crossing edge is NaN
    ok = ~np.isnan(P[..., 0])
    P = P[ok].reshape(-1, 2, 2)
    (x0, y0), (x1, y1) = P[:, 0].T, P[:, 1].T
    hit = (y0 > 0) != (y1 > 0)
    xi = x0 + (0 - y0) * (x1 - x0) / np.where(y1 == y0, 1, y1 - y0)
    return bool((hit & (xi > 0)).sum() % 2)


def _clip_part(V, F, plane, reach_mm, others):
    """Remove the part beyond ``plane`` attached at its center. Returns (V, F, status). ``others``: centerline points of
    the trees other than this opening's stub; the part must not contain one (winding number of the part's faces closed
    by a fan to the plane center)."""
    import igl
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk
    c, n = plane["center"], plane["normal"]
    s = (V - c) @ n
    beyond = s > 0
    e = F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    cross = e[beyond[e[:, 0]] != beyond[e[:, 1]]]
    if not len(cross):
        return V, F, "missing"
    # crossing points within reach of the cut center
    w = s[cross[:, 0]] / (s[cross[:, 0]] - s[cross[:, 1]])
    X = V[cross[:, 0]] + w[:, None] * (V[cross[:, 1]] - V[cross[:, 0]])
    d = np.linalg.norm(X - c, axis=1)
    if d.min() > reach_mm:
        return V, F, "missing"
    bb = e[beyond[e[:, 0]] & beyond[e[:, 1]]]
    g = coo_matrix((np.ones(len(bb)), (bb[:, 0], bb[:, 1])), shape=(len(V), len(V)))
    _, lab = connected_components(g, directed=False)
    k = int(np.argmin(d))                        # only the piece at the nearest crossing (not every one within reach)
    tip_v = cross[k, 0] if beyond[cross[k, 0]] else cross[k, 1]
    part = (lab == lab[tip_v]) & beyond
    sub = F[part[F].any(1)]                      # the faces the cut removes, closed by a fan over their boundary
    de = sub[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, inv, cnt = np.unique(np.sort(de, 1), axis=0, return_inverse=True, return_counts=True)
    rim = de[cnt[inv.ravel()] == 1]
    Vc = np.vstack([V, V[np.unique(rim)].mean(0)[None] if len(rim) else c[None]])
    Fc = np.ascontiguousarray(np.vstack([sub, np.stack([rim[:, 1], rim[:, 0], np.full(len(rim), len(V))], 1)]), np.int64)
    if not _section_contains(V, sub, s, c, n):  # the vessel itself must cross the plane around its centerline, not a neighbour
        return V, F, "missing"
    Q = others[(others - c) @ n > 0]
    if len(Q) and (np.abs(igl.fast_winding_number(np.ascontiguousarray(Vc), Fc, np.ascontiguousarray(Q))) > 0.5).any():
        return V, F, "ambiguous"
    pd = polydata(V, F)
    arr = numpy_to_vtk(np.where(beyond & ~part, -1.0, s).astype(np.float64), deep=True)
    arr.SetName("cut")
    pd.GetPointData().SetScalars(arr)
    clip = vtk.vtkClipPolyData()
    clip.SetInputData(pd)
    clip.SetValue(0.0)
    clip.InsideOutOn()                           # keep scalar <= 0
    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(clip.GetOutputPort())
    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(tri.GetOutputPort())
    clean.PointMergingOff()
    clean.Update()
    V2, F2 = arrays(clean.GetOutput())
    return V2, F2, "ok"


def _loop(E):
    """Vertex order of one boundary loop from its directed edges (None unless it is a single simple cycle)."""
    nxt = dict(zip(E[:, 0].tolist(), E[:, 1].tolist()))
    if len(nxt) != len(E):
        return None
    order = [int(E[0, 0])]
    while len(order) <= len(E):
        v = nxt.get(order[-1])
        if v is None:
            return None
        if v == order[0]:
            return np.array(order) if len(order) == len(E) else None
        order.append(v)
    return None


def _cap(V, F, planes, tol_mm=0.0001):
    """Flat caps on the boundary loops lying in a cut plane: constrained Delaunay (``triangle``, ``-pq30Y``: the loop's
    edges kept, interior Steiner points, smallest angle >= 30 degrees, target area of an equilateral triangle with the
    loop's mean edge). Returns V, F, cap id per face (-1 wall), and per plane the list of loops (True = capped)."""
    import triangle
    e = F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    key = np.sort(e, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bnd = e[cnt[inv.ravel()] == 1]                # directed boundary edges (a -> b as in their face)
    nV, nF, ids = [V], [F], [np.full(len(F), -1)]
    loops, base = {}, len(V)
    cut = [k for k, p in enumerate(planes) if p["center"] is not None]
    if len(bnd) and cut:
        g = coo_matrix((np.ones(len(bnd)), (bnd[:, 0], bnd[:, 1])), shape=(len(V), len(V)))
        _, lab = connected_components(g, directed=False)
        el = lab[bnd[:, 0]]
        for L in np.unique(el):
            E = bnd[el == L]
            off = {k: np.abs((V[E.ravel()] - planes[k]["center"]) @ planes[k]["normal"]).max() for k in cut}
            k = min(cut, key=lambda k: (off[k] > tol_mm, np.linalg.norm(V[E].mean((0, 1)) - planes[k]["center"])))
            if off[k] > tol_mm:
                continue                          # an open boundary that is not a cut (a method's own hole): left open
            p, order = planes[k], _loop(E)
            ok = order is not None
            if ok:
                n = p["normal"]
                u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
                u /= np.linalg.norm(u)
                w = np.cross(n, u)                    # (u, w, n) right-handed: CCW in (u, w) = normal +n (outward)
                X = V[order] - p["center"]
                xy = np.c_[X @ u, X @ w]
                h = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1).mean()
                m = len(order)
                try:
                    t = triangle.triangulate({"vertices": xy, "segments": np.c_[np.arange(m), (np.arange(m) + 1) % m]},
                                             f"pq30Ya{np.sqrt(3) / 4 * h * h:.9f}Q")
                    ok = "triangles" in t and np.allclose(t["vertices"][:m], xy)
                except Exception:
                    ok = False
            if ok:
                new = t["vertices"][m:]
                idx = np.concatenate([order, base + np.arange(len(new))])
                T = idx[t["triangles"]]
                # each wall boundary edge a -> b must appear as b -> a in the cap (consistent winding)
                cap_e = set(map(tuple, T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).tolist()))
                ok = all((int(b_), int(a_)) in cap_e for a_, b_ in E)
            loops.setdefault(k, []).append(ok)
            if ok:
                nV.append(p["center"] + new[:, :1] * u + new[:, 1:2] * w)
                nF.append(T)
                ids.append(np.full(len(T), k))
                base += len(new)
    return np.vstack(nV), np.vstack(nF), np.concatenate(ids), loops


def make_cfd_surface(V, F, cl, inlet_mm=2.0, outlet_mm=1.0, reach_mm=3.0):
    """Clip, cap and keep the inlet bodies. Returns the surface, its cap id per face and the per-opening status."""
    planes = cut_planes(cl, inlet_mm, outlet_mm)
    status = []
    gone = np.zeros(len(cl["points"]), bool)    # stubs already cut away cannot block a later opening
    for p in planes:
        if p["center"] is None:
            status.append("no_plane")
            continue
        own = np.zeros_like(gone)
        own[p["stub"]] = True
        V, F, st = _clip_part(V, F, p, reach_mm, cl["points"][~(own | gone)])
        gone |= own & (st == "ok")
        status.append(st)
    V, F, cap, loops = _cap(V, F, planes)
    for k, ls in loops.items():
        if status[k] == "ok" and (len(ls) != 1 or not ls[0]):
            status[k] = "bad_cap"
    for k, st in enumerate(status):
        if st == "ok" and k not in loops:
            status[k] = "bad_cap"
    body = bodies(len(V), F)
    inlet_bodies = {int(b) for b in np.unique(body[np.isin(cap, [k for k, p in enumerate(planes) if p["kind"] == "inlet"
                                                                    and status[k] == "ok"])])}
    keep = np.isin(body, list(inlet_bodies))
    n_discarded = len(np.unique(body)) - len(inlet_bodies)
    opened = []
    for k, p in enumerate(planes):
        b = np.unique(body[cap == k])
        opened.append(status[k] == "ok" and len(b) == 1 and int(b[0]) in inlet_bodies)
    connected = {}
    for side in sorted({p["side"] for p in planes}):
        ks = [k for k, p in enumerate(planes) if p["side"] == side and opened[k]]
        bs = {int(np.unique(body[cap == k])[0]) for k in ks}
        connected[side] = len(bs) == 1 and any(planes[k]["kind"] == "inlet" for k in ks)
    F2 = F[keep]
    used, inv = np.unique(F2, return_inverse=True)
    return {"V": V[used], "F": inv.reshape(-1, 3), "cap": cap[keep], "planes": planes, "status": status, "opened": opened,
            "connected": connected, "n_discarded_bodies": int(n_discarded)}


def tet_mesh(V, F, ratio=1.5, dihedral=10.0, timeout=900):
    """TetGen ``-pq{ratio}/{dihedral}`` in a subprocess: ok, reason, n_tets, smallest dihedral angle (degrees)."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:     # NFS scratch: stray .nfs files must not crash
        src, dst = Path(d) / "surf.npz", Path(d) / "tet.npz"
        np.savez(src, V=V, F=F)
        try:
            r = subprocess.run([sys.executable, str(TET), str(src), str(dst), str(ratio), str(dihedral)],
                               capture_output=True, text=True, timeout=timeout, cwd=d)   # TetGen dumps failures into cwd
        except subprocess.TimeoutExpired:
            return {"tet_ok": False, "tet_reason": "timeout"}
        if r.returncode != 0 or not dst.exists():
            msg = (r.stderr or r.stdout).strip().splitlines()
            return {"tet_ok": False, "tet_reason": (msg[-1] if msg else f"exit {r.returncode}")[:200]}
        with np.load(dst) as out:
            return {"tet_ok": True, "tet_reason": "", "n_tets": int(out["n_tets"]), "tet_min_dihedral_deg": float(out["min_dih"]),
                    "tet_frac_below_10deg": float(out["frac10"])}


def cfd_metrics(V, F, cl, tet=True):
    """Simulation-readiness of one mesh: ``cfd_ready`` = every opening present, every tree connected, TetGen succeeded."""
    s = make_cfd_surface(V, F, cl)
    P, st = s["planes"], s["status"]
    inl = [k for k, p in enumerate(P) if p["kind"] == "inlet"]
    outl = [k for k, p in enumerate(P) if p["kind"] == "outlet"]
    row = {"inlets": len(inl), "inlets_opened": int(sum(s["opened"][k] for k in inl)),
           "outlets": len(outl), "outlets_opened": int(sum(s["opened"][k] for k in outl)),
           "outlets_missing": int(sum(st[k] == "missing" for k in outl)),
           "openings_ambiguous": int(sum(x == "ambiguous" for x in st)), "caps_bad": int(sum(x == "bad_cap" for x in st)),
           "trees_connected": int(sum(s["connected"].values())), "trees": len(s["connected"]),
           "discarded_bodies": s["n_discarded_bodies"]}
    row["outlet_fraction"] = row["outlets_opened"] / max(row["outlets"], 1)
    row["openings_complete"] = row["inlets_opened"] == row["inlets"] and row["outlets_opened"] == row["outlets"]
    if tet and len(s["F"]):
        row |= tet_mesh(s["V"], s["F"])
    else:
        row |= {"tet_ok": False, "tet_reason": "empty" if tet else "skipped"}
    row["cfd_ready"] = bool(row["openings_complete"] and row["trees_connected"] == row["trees"] and row["tet_ok"])
    return row

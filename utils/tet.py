"""TetGen on a closed surface, run as a script by ``utils.cfd.tet_mesh`` so that a crash is a recorded failure:

    python utils/tet.py surf.npz tet.npz RATIO DIHEDRAL

surf.npz: V (n, 3), F (m, 3). tet.npz: number of tetrahedra, smallest dihedral angle (degrees), share below 10 degrees.
"""

# import necessary libraries
import numpy as np
import sys
import tetgen


def _min_dihedral(nodes, elem):
    """Smallest dihedral angle (degrees) per tetrahedron."""
    T = nodes[elem]
    best = np.full(len(elem), np.inf)
    for a, b, c, d in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1)):
        e = T[:, b] - T[:, a]
        n1 = np.cross(e, T[:, c] - T[:, a])
        n2 = np.cross(e, T[:, d] - T[:, a])
        cos = np.einsum("ij,ij->i", n1, n2) / np.maximum(np.linalg.norm(n1, axis=1) * np.linalg.norm(n2, axis=1), 1e-30)
        best = np.minimum(best, np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return best


def _tet_main(src, dst, ratio, dihedral):
    z = np.load(src)
    tg = tetgen.TetGen(z["V"], z["F"].astype(np.int32))
    nodes, elem = tg.tetrahedralize(switches=f"pq{float(ratio)}/{float(dihedral)}Q")[:2]
    if elem is None or len(elem) == 0:
        raise SystemExit("tetgen produced no tetrahedra")
    dih = _min_dihedral(np.asarray(nodes), np.asarray(elem)[:, :4])
    np.savez(dst, n_tets=len(elem), min_dih=dih.min(), frac10=np.mean(dih < 10.0))


if __name__ == "__main__":
    _tet_main(*sys.argv[1:5])

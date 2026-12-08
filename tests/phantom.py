"""A synthetic stand-in for ImageCAS + ImageCAS-X: a few small CT volumes with two vessel trees each, written in the
file layout and conventions of the real datasets (see README, "Datasets"), so that every step runs without a download."""

# import necessary libraries
import nibabel as nib
import numpy as np
import os
import vtk

from os.path import join
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from vtk.util.numpy_support import numpy_to_vtk

from utils.io import polydata

LPS_TO_RAS = np.array([-1.0, -1.0, 1.0])
SHAPE, ZOOMS = (224, 224, 144), (0.35, 0.35, 0.5)
STEP = 0.4                                          # spacing of the centerline points, mm


def curve(rng, start, direction, length, bend=0.01):
    """A smooth random polyline: the direction turns by a little noise at every step."""
    pts, d = [np.asarray(start, np.float64)], np.asarray(direction, np.float64) / np.linalg.norm(direction)
    turn = rng.normal(0.0, bend, 3)
    for _ in range(int(round(length / STEP))):
        turn = 0.9 * turn + 0.1 * rng.normal(0.0, bend, 3)
        d = (d + turn) / np.linalg.norm(d + turn)
        pts.append(pts[-1] + STEP * d)
    return np.array(pts), d


def rotate(d, axis, deg):
    a, k = np.radians(deg), axis / np.linalg.norm(axis)
    return d * np.cos(a) + np.cross(k, d) * np.sin(a) + k * (k @ d) * (1 - np.cos(a))


def trees(rng):
    """Left tree: a trunk that splits into two branches; right tree: one vessel. Per tree a list of (points, radius mm);
    the first point of a branch is the last point of the trunk."""
    trunk, d = curve(rng, (-12.0, -24.0, 4.0), (0.1, 1.0, 0.1), 14.0)
    up = np.cross(d, np.cross(d, (0.0, 0.0, 1.0)))
    a, _ = curve(rng, trunk[-1], rotate(d, up, 28.0), 38.0)
    b, _ = curve(rng, trunk[-1], rotate(d, up, -28.0), 38.0)
    right, _ = curve(rng, (24.0, -26.0, -8.0), (0.0, 1.0, 0.15), 52.0)
    return [[(trunk, 1.9), (a, 1.5), (b, 1.3)], [(right, 1.7)]]


def write_centerline(path, branches):
    """One tree in the ImageCAS-X layout: LPS mm, one line per branch (lines share the point at a bifurcation), point
    arrays segment_label / start_points / branch_points / end_points (the start counts as an end as well)."""
    pts, lines, seg = [branches[0][0][:1]], [], [np.ones(1, np.int64)]
    n = 1
    for i, (p, _) in enumerate(branches):
        first = 0 if i == 0 else len(branches[0][0]) - 1
        lines.append(np.r_[first, np.arange(n, n + len(p) - 1)])
        pts.append(p[1:])
        seg.append(np.full(len(p) - 1, i + 1, np.int64))
        n += len(p) - 1
    pts, seg = np.concatenate(pts), np.concatenate(seg)
    start, branch, end = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    start[0] = end[0] = 1
    if len(branches) > 1:
        branch[len(branches[0][0]) - 1] = 1
    for line in lines[1:] if len(branches) > 1 else lines:
        end[line[-1]] = 1

    pd = vtk.vtkPolyData()
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(pts * LPS_TO_RAS, np.float32), deep=True))
    pd.SetPoints(points)
    cells = vtk.vtkCellArray()
    for line in lines:
        cells.InsertNextCell(len(line), [int(k) for k in line])
    pd.SetLines(cells)
    for name, values in (("segment_label", seg), ("start_points", start), ("branch_points", branch), ("end_points", end)):
        arr = numpy_to_vtk(values, deep=True)
        arr.SetName(name)
        pd.GetPointData().AddArray(arr)
    write_polydata(path, pd)


def write_polydata(path, pd):
    w = vtk.vtkPolyDataWriter()
    w.SetFileName(path)
    w.SetInputData(pd)
    w.SetFileTypeToBinary()
    w.Write()


def make_case(root_image, root_x, cid):
    rng = np.random.default_rng(cid)
    affine = np.diag([-ZOOMS[0], ZOOMS[1], ZOOMS[2], 1.0])
    affine[:3, 3] = [0.5 * SHAPE[0] * ZOOMS[0], -0.5 * SHAPE[1] * ZOOMS[1], -0.5 * SHAPE[2] * ZOOMS[2]]
    tree = trees(rng)

    # signed distance to the vessel wall at the voxel centres (exact up to the 0.4 mm steps of the centerline)
    ijk = np.indices(SHAPE).reshape(3, -1).T
    xyz = ijk @ affine[:3, :3].T + affine[:3, 3]
    sdf = np.full(len(xyz), 10.0)
    for branches in tree:
        for p, r in branches:
            fine = np.concatenate([np.linspace(p[k], p[k + 1], 8, endpoint=False) for k in range(len(p) - 1)] + [p[-1:]])
            sdf = np.minimum(sdf, cKDTree(fine).query(xyz, distance_upper_bound=10.0, workers=-1)[0] - r)
    sdf = sdf.reshape(SHAPE)
    if min(sdf[[0, -1]].min(), sdf[:, [0, -1]].min(), sdf[:, :, [0, -1]].min()) < 2.0:
        raise ValueError(f"case {cid}: a vessel leaves the volume")

    # CT: contrast-filled lumen in soft tissue, a soft edge (partial volume) and noise
    hu = 60.0 + 360.0 / (1.0 + np.exp(sdf / 0.25)) + rng.normal(0.0, 20.0, SHAPE)
    nib.save(nib.Nifti1Image(np.round(hu).astype(np.int16), affine), join(root_image, f"{cid}.img.nii.gz"))
    nib.save(nib.Nifti1Image((sdf < 0).astype(np.uint8), affine), join(root_x, "segmentations", f"{cid}.coronary.nii.gz"))

    # reference surface: LPS mm, triangles wound inward (the convention of ImageCAS-X)
    V, F, _, _ = marching_cubes(sdf, 0.0)
    V = V @ affine[:3, :3].T + affine[:3, 3]
    tri = V[F]
    if np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() > 0:
        F = F[:, ::-1]
    write_polydata(join(root_x, "surfaces", f"{cid}.coronary_surface.vtk"), polydata(V * LPS_TO_RAS, F))
    for side, branches in zip(("left", "right"), tree):
        write_centerline(join(root_x, "centerlines", f"{cid}.coronary_{side}_centerline.vtk"), branches)


def make_dataset(root, splits):
    """splits: {"train": [ids], "val": [ids], "test": [ids]} -> (imagecas_dir, imagecas_x_dir)."""
    root_image, root_x = join(root, "ImageCAS"), join(root, "ImageCAS-X_dataset")
    for d in (root_image, join(root_x, "segmentations"), join(root_x, "surfaces"), join(root_x, "centerlines"), join(root_x, "filelist")):
        os.makedirs(d, exist_ok=True)
    for name, ids in splits.items():
        with open(join(root_x, "filelist", f"{name}.txt"), "w") as f:
            f.write("".join(f"{cid}\n" for cid in ids))
        for cid in ids:
            make_case(root_image, root_x, cid)
    return root_image, root_x

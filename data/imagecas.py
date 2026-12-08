# import necessary libraries
import nibabel as nib
import numpy as np
import vtk

from os.path import exists, join
from vtk.util.numpy_support import vtk_to_numpy

# The ImageCAS-X VTK files store world coordinates in LPS mm (ITK convention), the NIfTI affines map voxel indices
# to RAS mm. Everything returned by this module is in RAS mm, so meshes, centerlines and voxel grids share one frame.
RANGES = ["1-200", "201-400", "401-600", "601-800", "801-1000"]
LPS_TO_RAS = np.array([-1.0, -1.0, 1.0])


class ImageCAS:
    """Paths and readers of ImageCAS (CT volumes) and ImageCAS-X (surfaces, centerlines, masks, splits).

    config: the DATA section of a config file, with
      imagecas_dir    folder with the CT volumes, <id>.img.nii.gz, directly or in the sub-folders 1-200 ... 801-1000
      imagecas_x_dir  the ImageCAS-X_dataset folder (segmentations / surfaces / centerlines / filelist)
    """

    def __init__(self, config):
        self.image_dir = config["imagecas_dir"]
        self.x_dir = config["imagecas_x_dir"]

    def image_path(self, cid):
        # in the folders of 200 cases of the ImageCAS archive, or directly in image_dir
        k = (cid - 1) // 200
        nested = join(self.image_dir, RANGES[k], f"{cid}.img.nii.gz") if 0 <= k < len(RANGES) else None
        return nested if nested and exists(nested) else join(self.image_dir, f"{cid}.img.nii.gz")

    def xseg_path(self, cid):
        return join(self.x_dir, "segmentations", f"{cid}.coronary.nii.gz")

    def surface_path(self, cid):
        return join(self.x_dir, "surfaces", f"{cid}.coronary_surface.vtk")

    def centerline_path(self, cid, side):
        return join(self.x_dir, "centerlines", f"{cid}.coronary_{side}_centerline.vtk")

    def split(self, name):
        """Sorted case ids of an ImageCAS-X split (train 560 / val 80 / test 160)."""
        with open(join(self.x_dir, "filelist", f"{name}.txt")) as f:
            return sorted(int(line.split(".")[0]) for line in f.read().split())

    def load_surface(self, cid):
        """Reference surface as (V (n, 3) float64 RAS mm, F (m, 3) int64), winding as stored (inward)."""
        pd = read_polydata(self.surface_path(cid))
        V = vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64) * LPS_TO_RAS
        polys = pd.GetPolys()
        conn = vtk_to_numpy(polys.GetConnectivityArray()).astype(np.int64)
        offs = vtk_to_numpy(polys.GetOffsetsArray()).astype(np.int64)
        if not np.all(np.diff(offs) == 3):
            raise ValueError(f"case {cid}: surface has non-triangle cells")
        return V, conn.reshape(polys.GetNumberOfCells(), 3)

    def load_centerlines(self, cid):
        """Both centerline trees (RAS mm): points (N, 3) float64, segment (N,) uint8, is_branch / is_end / is_start
        (N,) bool, side (N,) uint8 (0 left, 1 right) and lines (list of index arrays into points)."""
        pts, seg, br, en, st, side, lines = [], [], [], [], [], [], []
        base = 0
        for si, name in enumerate(("left", "right")):
            path = self.centerline_path(cid, name)
            if not exists(path):
                continue
            pd = read_polydata(path)
            xyz = vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64) * LPS_TO_RAS
            pdata = pd.GetPointData()

            def arr(n):
                a = pdata.GetArray(n)
                return vtk_to_numpy(a).astype(np.int64) if a is not None else np.zeros(len(xyz), np.int64)

            pts.append(xyz)
            seg.append(arr("segment_label"))
            br.append(arr("branch_points") > 0)
            en.append(arr("end_points") > 0)
            st.append(arr("start_points") > 0)
            side.append(np.full(len(xyz), si, np.uint8))
            cells, ids = pd.GetLines(), vtk.vtkIdList()
            cells.InitTraversal()
            while cells.GetNextCell(ids):
                lines.append(np.array([ids.GetId(k) for k in range(ids.GetNumberOfIds())], np.int64) + base)
            base += len(xyz)
        if not pts:
            raise FileNotFoundError(f"case {cid}: no centerlines")
        return {
            "points": np.concatenate(pts),
            "segment": np.concatenate(seg).astype(np.uint8),
            "is_branch": np.concatenate(br),
            "is_end": np.concatenate(en),
            "is_start": np.concatenate(st),
            "side": np.concatenate(side),
            "lines": lines,
        }

    def load_xseg(self, cid):
        """ImageCAS-X label mask (voxel order of the file) and its voxel index -> RAS mm affine."""
        img = nib.load(self.xseg_path(cid))
        return np.asarray(img.dataobj).astype(np.uint8), img.affine.astype(np.float64)


def read_polydata(path):
    r = vtk.vtkPolyDataReader()
    r.SetFileName(str(path))
    r.Update()
    pd = r.GetOutput()
    if pd.GetNumberOfPoints() == 0:
        raise ValueError(f"{path}: empty polydata")
    return pd

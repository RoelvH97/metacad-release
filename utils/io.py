# import necessary libraries
import nibabel as nib
import numpy as np
import os
import vtk

from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy


def polydata(V, F):
    pd, p, cells = vtk.vtkPolyData(), vtk.vtkPoints(), vtk.vtkCellArray()
    p.SetData(numpy_to_vtk(np.ascontiguousarray(V, np.float64), deep=True))
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(F) + 1, 3, dtype=np.int64), deep=True),
                  numpy_to_vtkIdTypeArray(np.ascontiguousarray(F, np.int64).ravel(), deep=True))
    pd.SetPoints(p)
    pd.SetPolys(cells)
    return pd


def arrays(pd):
    if pd.GetNumberOfPoints() == 0:
        return np.empty((0, 3)), np.empty((0, 3), np.int64)
    return (vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64),
            vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).astype(np.int64).reshape(-1, 3))


def save_mesh(path, V, F):
    """Triangle mesh -> .vtp (vertices float64 in RAS mm, as the NIfTI affines; triangles wound outward)."""
    w = vtk.vtkXMLPolyDataWriter()
    w.SetFileName(path + ".part")
    w.SetInputData(polydata(V, F))
    w.SetDataModeToAppended()
    w.EncodeAppendedDataOff()
    if not w.Write():
        raise OSError(f"could not write {path}")
    os.replace(path + ".part", path)


def load_mesh(path):
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(path)
    r.Update()
    return arrays(r.GetOutput())


def save_mask(path, mask, affine):
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), path)


def load_mask(path):
    return np.asarray(nib.load(path).dataobj) > 0

"""The animation of the README (assets/metacad.gif): one scan, from the image fit to the simulation-ready mesh.

    python assets/make_gif.py <case id> [overrides of the config, as for main.py]

Not part of the method. Needs the preprocessed case and an OpenGL context for VTK (off-screen: EGL)."""

# import necessary libraries
import jax
import jax.numpy as jnp
import numpy as np
import sys
import vtk

from os.path import abspath, dirname, join
from PIL import Image
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

sys.path.insert(0, dirname(dirname(abspath(__file__))))

from data import CaseStore, ImageCAS, sample_case  # noqa: E402
from main import load_config  # noqa: E402
from metacad import build_model, decode, load_params, lumen_field, make_fit, to_device, FIT_KEYS  # noqa: E402
from utils.cfd import make_cfd_surface  # noqa: E402
from utils.io import polydata  # noqa: E402
from utils.mesher import mesh_lumen  # noqa: E402

SIZE, BAND = (960, 560), 72  # frame size and the height of the caption band above the view, in pixels
PANEL = SIZE[0] // 2         # width of the image panel (left) and of the geometry panel (right) in the split view
DISPLAY_HU = (-100.0, 700.0)  # grey window of the CT and decoded-intensity panels
WALL, INLET, OUTLET, TOKEN = (0.86, 0.33, 0.28), (0.98, 0.75, 0.18), (0.17, 0.42, 0.78), (0.25, 0.25, 0.25)


def latents(model, params, s):
    """The latents before the first and after every step of the inner loop (the updates of metacad.losses.inner_loop)."""
    @jax.jit
    def step(z, x, y, lr):
        def image_loss(adapt):
            return jnp.mean((decode(model, params["model"], x, {"pose": s["pose"], **adapt}, s)[:, :1] - y) ** 2)
        loss, g = jax.value_and_grad(image_loss)(z)
        return {n: z[n] - lr[n] * g[n] for n in z}, loss

    z, out, losses = {"ctx": params["ctx_init"][s["node_type"]], "glob": params["glob_init"]}, [], []
    for k in range(s["x_steps"].shape[0]):
        out.append({"pose": s["pose"], **z})
        z, loss = step(z, s["x_steps"][k], s["y_steps"][k], {"ctx": params["meta_lr"]["ctx"][k][s["node_type"]], "glob": params["meta_lr"]["glob"][k]})
        losses.append(float(loss))
    return out + [{"pose": s["pose"], **z}], losses


def grey(y, hu_window):
    """Model intensities (the HU window mapped to [-1, 1]) as grey levels in [0, 1] of DISPLAY_HU."""
    lo, hi = hu_window
    hu = lo + (np.asarray(y, np.float64) + 1) / 2 * (hi - lo)
    return np.clip((hu - DISPLAY_HU[0]) / (DISPLAY_HU[1] - DISPLAY_HU[0]), 0, 1)


class Scene:
    """An off-screen VTK window with a caption and either one view or two side by side (parallel projection, one camera):
    an image panel on the left (black; point samples drawn as a maximum-intensity projection) and the geometry on the
    right."""

    def __init__(self, centre, half_height):
        self.renderer, self.window = vtk.vtkRenderer(), vtk.vtkRenderWindow()
        self.renderer.SetBackground(1, 1, 1)
        self.window.SetOffScreenRendering(1)
        self.window.SetSize(*SIZE)
        self.window.AddRenderer(self.renderer)
        self.image = vtk.vtkRenderer()
        self.image.SetBackground(0, 0, 0)
        self.image.SetActiveCamera(self.renderer.GetActiveCamera())
        self.labels = []
        for r, rgb in ((self.image, (0.95, 0.95, 0.95)), (self.renderer, (0.1, 0.1, 0.1))):
            t = vtk.vtkTextActor()
            t.GetTextProperty().SetFontSize(15)
            t.GetTextProperty().SetColor(*rgb)
            t.SetPosition(12, 10)
            r.AddViewProp(t)
            self.labels.append(t)
        self.mip, self.split = None, None
        self.layout(False)
        caption = vtk.vtkRenderer()
        caption.SetBackground(1, 1, 1)
        caption.SetViewport(0, 1 - BAND / SIZE[1], 1, 1)
        self.window.AddRenderer(caption)
        self.centre, self.half = np.asarray(centre), half_height
        self.text = []
        for y, size, bold in ((BAND - 34, 20, True), (BAND - 60, 16, False)):
            t = vtk.vtkTextActor()
            t.GetTextProperty().SetFontSize(size)
            t.GetTextProperty().SetBold(bold)
            t.GetTextProperty().SetColor(0.1, 0.1, 0.1)
            t.SetPosition(16, y)
            caption.AddViewProp(t)
            self.text.append(t)

    def layout(self, split):
        if split == self.split:
            return
        top = 1 - BAND / SIZE[1]
        self.renderer.SetViewport(0.5 if split else 0.0, 0, 1, top)
        if split:
            self.image.SetViewport(0, 0, 0.5, top)
            self.window.AddRenderer(self.image)
        else:
            self.window.RemoveRenderer(self.image)
            self.mip = None
            for t in self.labels:
                t.SetInput("")
        self.split = split

    def samples(self, P, g, label_image="", label_geometry=""):
        """Points P (n, 3, RAS mm) with grey levels g in the image panel, the brightest in front (maximum-intensity
        projection), with the same camera as the geometry."""
        w, h = PANEL, SIZE[1] - BAND
        m = vtk.vtkMatrix4x4()
        m.DeepCopy(self.renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(w / h, -1, 1))
        M = np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])
        ndc = np.c_[P, np.ones(len(P))] @ M.T
        col = np.round((ndc[:, 0] / ndc[:, 3] + 1) / 2 * w - 0.5).astype(int)
        row = np.round((1 - ndc[:, 1] / ndc[:, 3]) / 2 * h - 0.5).astype(int)
        img = np.zeros((h, w))
        for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):             # a small cross per sample
            r, c = row + dr, col + dc
            ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
            np.maximum.at(img, (r[ok], c[ok]), g[ok])
        self.mip = np.round(255 * img).astype(np.uint8)
        self.labels[0].SetInput(label_image)
        self.labels[1].SetInput(label_geometry)

    def camera(self, azimuth=0.0, centre=None, half=None):
        # from the front of the patient (RAS: +y is anterior), head up, turned about the head-foot axis
        a, c = np.radians(azimuth), self.centre if centre is None else np.asarray(centre)
        cam = self.renderer.GetActiveCamera()
        cam.ParallelProjectionOn()
        cam.SetFocalPoint(*c)
        cam.SetPosition(*(c + 500.0 * np.array([np.sin(a), np.cos(a), 0.0])))
        cam.SetViewUp(0, 0, 1)
        cam.SetParallelScale(self.half if half is None else half)
        cam.SetClippingRange(1, 2000)

    def mesh(self, V, F, colors, edges=False):
        pd = polydata(V, F)
        rgb = numpy_to_vtk(np.ascontiguousarray(np.broadcast_to(255 * np.asarray(colors), (len(F), 3)), np.uint8), deep=True)
        pd.GetCellData().SetScalars(rgb)
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(pd)
        normals.SplittingOff()
        mapper, actor = vtk.vtkPolyDataMapper(), vtk.vtkActor()
        mapper.SetInputConnection(normals.GetOutputPort())
        actor.SetMapper(mapper)
        actor.GetProperty().SetAmbient(0.3)                   # vessels seen end-on are not left black by the headlight
        actor.GetProperty().SetDiffuse(0.75)
        actor.GetProperty().SetSpecular(0.25)
        actor.GetProperty().SetSpecularPower(30)
        if edges:
            actor.GetProperty().EdgeVisibilityOn()
            actor.GetProperty().SetEdgeColor(0.15, 0.1, 0.1)
            actor.GetProperty().SetLineWidth(1.0)
        self.renderer.AddActor(actor)
        return actor

    def points(self, P, radius, color):
        src, pd, pts = vtk.vtkSphereSource(), vtk.vtkPolyData(), vtk.vtkPoints()
        src.SetRadius(radius)
        src.SetThetaResolution(12)
        src.SetPhiResolution(12)
        pts.SetData(numpy_to_vtk(np.ascontiguousarray(P, np.float64), deep=True))
        pd.SetPoints(pts)
        glyph, mapper, actor = vtk.vtkGlyph3D(), vtk.vtkPolyDataMapper(), vtk.vtkActor()
        glyph.SetInputData(pd)
        glyph.SetSourceConnection(src.GetOutputPort())
        mapper.SetInputConnection(glyph.GetOutputPort())
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        self.renderer.AddActor(actor)
        return actor

    def clear(self, *actors):
        for a in actors:
            self.renderer.RemoveActor(a)

    def frame(self, title, line=""):
        self.text[0].SetInput(title)
        self.text[1].SetInput(line)
        self.window.Render()
        f = vtk.vtkWindowToImageFilter()
        f.SetInput(self.window)
        f.Update()
        nx, ny, _ = f.GetOutput().GetDimensions()
        img = vtk_to_numpy(f.GetOutput().GetPointData().GetScalars()).reshape(ny, nx, -1)[::-1, :, :3].copy()
        if self.split and self.mip is not None:
            img[BAND:, :PANEL] = np.maximum(img[BAND:, :PANEL], self.mip[:, :, None])
        return img


if __name__ == "__main__":
    cid, config = int(sys.argv[1]), load_config(sys.argv[2:])
    config_d, config_m = config.data, config.model
    jax.config.update("jax_default_matmul_precision", "float32")

    # the field of this scan after 0 ... 5 inner steps, meshed by point queries
    model, params = build_model(config_m), load_params(config_m["weights"])
    fit, query = make_fit(model)
    c = CaseStore(config_d).load(cid)
    sample = sample_case(c, config_d, np.random.default_rng([12345, cid]))
    s = to_device(sample, FIT_KEYS)
    zs, losses = latents(model, params, s)
    z, _ = fit(params, s)
    print("latents against the inner loop of the model:", max(float(jnp.abs(zs[-1][n] - z[n]).max()) for n in ("ctx", "glob")), flush=True)
    meshes = []
    for k, z in enumerate(zs):
        V, F, info = mesh_lumen(lumen_field(query, params, z, s, c, config_d["coord_scale_mm"]), c["centerline"], c["ijk"], c["affine"],
                                c["roi_radius_mm"])
        meshes.append((V, F))
        print(f"inner step {k}: {len(F)} faces, {info['f_evals']} queries", flush=True)
    V, F = meshes[-1]
    cl = ImageCAS(config_d).load_centerlines(cid)
    cfd = make_cfd_surface(V, F, cl)
    kinds = np.array([WALL] + [INLET if p["kind"] == "inlet" else OUTLET for p in cfd["planes"]])

    # the CT voxels of the inner steps (one draw each) and the decoded intensity there; PSNR at the held-out voxels
    scale, hu = config_d["coord_scale_mm"], config_d["hu_window"]
    draws = [np.asarray(x) * scale + c["origin_mm"] for x in s["x_steps"]]
    ct = [grey(y[:, 0], hu) for y in s["y_steps"]]
    dec = [grey(np.concatenate([decode(model, params["model"], x, z, s)[:, 0] for x in s["x_steps"]]), hu) for z in zs]
    psnr = [float(10 * np.log10(4.0 / np.mean((np.asarray(decode(model, params["model"], jnp.asarray(sample["x_out"]), z, s)[:, 0]) -
                                               sample["y_out"][:, 0]) ** 2))) for z in zs]
    print("PSNR at the held-out voxels per inner step:", [round(p, 2) for p in psnr], flush=True)

    # frames: (image, duration in ms)
    tokens = c["pose"][:c["n_tokens"], :3] * scale + c["origin_mm"]
    centre = 0.5 * (V.min(0) + V.max(0))
    half = 0.56 * max(np.ptp(V[:, 2]), np.ptp(V[:, :2], axis=0).max() * (SIZE[1] - BAND) / SIZE[0])
    half2 = 0.56 * max(np.ptp(V[:, 2]), np.ptp(V[:, :2], axis=0).max() * (SIZE[1] - BAND) / PANEL)
    scene, frames = Scene(centre, half), []
    scene.layout(True)
    scene.camera(half=half2)

    a = scene.points(tokens, 0.9, TOKEN)
    title = "1  Input: the CT image around the centerline"
    for k in range(1, len(draws) + 1):
        scene.samples(np.concatenate(draws[:k]), np.concatenate(ct[:k]), f"CT voxels, draws 1-{k}" if k > 1 else "CT voxels, draw 1",
                      f"{c['n_tokens']} latent tokens, one every 2 mm")
        line = f"{len(draws[0]):,} CT voxels within {config_d['roi_radius_mm']:g} mm, a fresh draw for each of the {len(draws)} inner steps"
        frames.append((scene.frame(title, line), 2000 if k == len(draws) else 500))
    scene.clear(a)
    P = np.concatenate(draws)
    for k, (Vk, Fk) in enumerate(meshes):
        a = scene.mesh(Vk, Fk, WALL)
        scene.samples(P, dec[k], f"decoded intensity, PSNR {psnr[k]:.1f} dB", "decoded lumen surface")
        line = f"gradient step {k} of {len(meshes) - 1} on the CT values: no labels, 0.04 s in total"
        line = "learned initial latents: the same for every scan" if k == 0 else line
        frames.append((scene.frame("2  The latents are fitted to the image", line), 1500 if k in (0, len(meshes) - 1) else 700))
        scene.clear(a)
    scene.layout(False)

    a = scene.mesh(V, F, WALL)
    for az in np.arange(0.0, 360.0, 9.0):
        scene.camera(az)
        frames.append((scene.frame("3  The surface, from point queries of the field", f"{len(F):,} triangles, watertight, no smoothing or repair"), 70))
    scene.clear(a)

    # close-up of the bifurcation nearest to the largest vessel start
    deg = np.bincount(np.concatenate([np.r_[ln[:-1], ln[1:]] for ln in cl["lines"]]), minlength=len(cl["points"]))
    start = cl["points"][np.flatnonzero(cl["is_start"])[0]]
    bif = cl["points"][deg > 2]
    focus = bif[np.argmin(np.linalg.norm(bif - start, axis=1))]
    a = scene.mesh(V, F, WALL, edges=True)
    for t in np.linspace(0.0, 1.0, 16):
        w = 0.5 - 0.5 * np.cos(np.pi * t)
        h = half * (1 - w) + 9.0 * w
        a.GetProperty().SetEdgeVisibility(bool(h < 18.0))           # from afar the edges would paint the whole surface dark
        scene.camera(0.0, centre + w * (focus - centre), h)
        frames.append((scene.frame("3  The surface, from point queries of the field", "every vertex lies on the zero level set: no voxel grid"), 70))
    for az in np.r_[np.linspace(0.0, 40.0, 12), np.linspace(40.0, 0.0, 12)]:
        scene.camera(az, focus, 9.0)
        frames.append((scene.frame("3  The surface, from point queries of the field", "every vertex lies on the zero level set: no voxel grid"), 70))
    scene.clear(a)

    title, line = "4  Clipped and capped: simulation-ready", "inlets and outlets open at the centerline ends; TetGen accepts the mesh as is"
    a = scene.mesh(cfd["V"], cfd["F"], kinds[cfd["cap"] + 1])
    for az in np.arange(0.0, 360.0, 9.0):
        scene.camera(az)
        frames.append((scene.frame(title, line), 70))
    scene.clear(a)

    # close-up of the inlet cap that faces the camera most directly
    inlet = max((p for k, p in enumerate(cfd["planes"]) if p["kind"] == "inlet" and cfd["opened"][k]), key=lambda p: np.hypot(*p["normal"][:2]))
    face = np.degrees(np.arctan2(inlet["normal"][0], inlet["normal"][1]))
    a = scene.mesh(cfd["V"], cfd["F"], kinds[cfd["cap"] + 1], edges=True)
    for t in np.linspace(0.0, 1.0, 16):
        w = 0.5 - 0.5 * np.cos(np.pi * t)
        h = half * (1 - w) + 8.0 * w
        a.GetProperty().SetEdgeVisibility(bool(h < 16.0))
        scene.camera(w * (face - 35.0), centre + w * (inlet["center"] - centre), h)
        frames.append((scene.frame(title, "flat caps close the inlets (yellow) and outlets (blue)"), 70))
    for az in np.r_[np.linspace(-35.0, 35.0, 16), np.linspace(35.0, -35.0, 16)]:
        scene.camera(face + az, inlet["center"], 8.0)
        frames.append((scene.frame(title, "flat caps close the inlets (yellow) and outlets (blue)"), 70))

    # one palette for all frames keeps the file small (from the last frames of steps 1 and 2, a middle and the last frame: all colours occur)
    images = [Image.fromarray(f) for f, _ in frames]
    palette = Image.fromarray(np.concatenate([frames[k][0] for k in (4, 10, len(frames) // 2, -1)])).quantize(128, method=Image.Quantize.MEDIANCUT)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    out = join(dirname(abspath(__file__)), "metacad.gif")
    images[0].save(out, save_all=True, append_images=images[1:], duration=[d for _, d in frames], loop=0, optimize=True)
    print(f"wrote {out}: {len(frames)} frames", flush=True)

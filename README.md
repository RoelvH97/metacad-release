# Staying off-grid with MetaCAD

Code and weights for the paper "Staying off-grid: Meta-learned optimization encoders for simulation-ready arterial tree
meshes from CT" (under review). A coronary CT angiography (CCTA) scan and the centerlines of the coronary tree go in; a
surface mesh of the coronary lumen that a flow solver accepts comes out. No voxelwise segmentation, no marching cubes, no
smoothing and no mesh repair in between.

![MetaCAD on a test case](assets/metacad.gif)

*One test scan of ImageCAS-X. (1) The input: CT voxels drawn within 8 mm of the centerline, a fresh draw of 18,432 for
each inner step (left, maximum-intensity projection), and latent tokens placed along the centerline tree (right). (2) Five
gradient steps fit the latents to these CT values; after each step, the intensity decoded at the same voxels (left, PSNR at
held-out voxels) and the decoded lumen surface (right). (3) The zero level set of the decoded signed-distance field is
meshed by point queries, every triangle with a smallest angle of about 30°. (4) The mesh is clipped and capped at its
inlets and outlets, ready for volume meshing.*

**[Interactive version](https://roelvh97.github.io/metacad-release/)**: step through the fit of four test scans in the
browser, with the CT voxels, the decoded intensity and the decoded surface side by side in 3D.

## Project Overview

Blood flow simulation in the coronary arteries requires a watertight surface mesh of the lumen, without
self-intersections, with well-shaped triangles, and with every vessel reaching its outlet. The usual route from image to
voxelwise segmentation to marching cubes to smoothing loses this at each step: segmentations fall apart into loose pieces,
marching cubes leaves a staircase, and smoothing the staircase creates sliver triangles. MetaCAD stays off the voxel grid
altogether:

1. **Latent tokens on the centerline tree.** One token at each ostium, bifurcation and vessel end, and one every 2 mm in
   between. A token has a fixed pose (position on the centerline, frame from its tangent) and a 64-dimensional latent.
   One global latent without a pose is shared by the scan.
2. **A neural field as decoder.** A single cross-attention layer between a query point and its 8 nearest tokens, in the
   local frame of each token, returns the image intensity and the signed distance to the lumen surface at that point. The
   decoder has 0.45 M parameters and does not depend on the position or orientation of the heart in the scan.
3. **An optimization encoder.** There is no image encoder. The latents of a scan are obtained by five gradient steps
   that fit the decoded intensities to the image around the centerline (the inner loop). The decoder, the initial
   latents and the step sizes are meta-learned through these steps (the outer loop), so that latents which explain the
   image also describe the lumen. The reference geometry enters only this outer loss: at test time the latents come
   from the image and the centerline alone.
4. **clDepth.** A one-sided loss on the signed distance at the reference centerline: the centerline has to lie at least
   as deep inside the predicted lumen as inside the reference, which keeps thin distal branches connected.
5. **Delaunay meshing by point queries.** The zero level set of the signed-distance field is meshed by Delaunay
   refinement, which only asks the field for its value at points. All triangles meet a 30° angle bound, and bifurcations
   are part of one surface.

![MetaCAD: decoder and test-time inference](assets/method.png)

*(a) The decoder (items 1 and 2): a query point is expressed in the local frame of each of its nearest tokens and
attends to them; the output is the image intensity and the signed distance at that point. (b) Inference (item 3): the
latents are fitted to the CT image by gradient steps on the image loss alone; the decoded image and lumen surface are shown
from the learned initial latents (k = 0) to the last step (k = 5). The reference geometry enters only the outer loss of
meta-training.*

A mesh is called **simulation-ready** if, without any repair, every inlet and outlet can be opened and capped at its
centerline landmark, each coronary tree is one connected body, and TetGen meshes the enclosed volume.

### Results

Mean over the cases of the ImageCAS-X test set (n = 160) and, without retraining, ASOCA (n = 40). ASSD and HD95 in mm;
Self-int.: meshes with self-intersecting faces (%); Betti-0 err.: absolute difference in the number of connected
components to the reference; Angle: smallest triangle angle of a mesh (°); Rough.: mean dihedral angle (°).

| ImageCAS-X | DSC | clDice | ASSD | HD95 | Self-int. | Betti-0 err. | Angle | Rough. | Sim.-ready (%) |
|---|---|---|---|---|---|---|---|---|---|
| CAS-Net | 0.890 | 0.943 | 0.265 | 1.94 | 7.5 | 1.93 | 3.7 | 9.8 | 1.9 |
| nnU-Net | 0.888 | 0.943 | 0.228 | 1.12 | 50.6 | 7.11 | 2.0 | 10.0 | 1.2 |
| nnU-Net + centerline | 0.909 | **0.990** | **0.089** | **0.24** | **0.0** | 0.03 | 10.9 | 9.9 | 93.1 |
| FanCNN | 0.911 | 0.987 | 0.101 | 0.28 | 100.0 | 5.90 | 1.4 | 7.6 | 0.0 |
| GEM-CNN | 0.910 | 0.987 | 0.102 | 0.28 | 100.0 | 5.90 | 1.3 | 8.3 | 0.0 |
| **MetaCAD** | **0.917** | **0.990** | **0.089** | 0.26 | **0.0** | **0.02** | **29.9** | 9.2 | **95.6** |

| ASOCA | DSC | clDice | ASSD | HD95 | Self-int. | Betti-0 err. | Angle | Rough. | Sim.-ready (%) |
|---|---|---|---|---|---|---|---|---|---|
| nnU-Net + centerline | 0.872 | **0.977** | 0.185 | 0.62 | 2.5 | 0.12 | 9.2 | 9.8 | 70.0 |
| GEM-CNN | **0.886** | 0.976 | **0.171** | **0.52** | 100.0 | 6.60 | 1.6 | 8.2 | 0.0 |
| **MetaCAD** | 0.862 | **0.977** | 0.198 | 0.59 | **0.0** | **0.03** | **30.0** | 8.5 | **82.5** |

The ImageCAS-X row of MetaCAD is what `test` followed by `evaluate` reproduces with the shipped weights (see
[Reproducing the paper numbers](#reproducing-the-paper-numbers)).

## Repository Structure

```
metacad/
├── main.py              # entry point: preprocess / train / test / evaluate
├── configs/             # Hydra configs
│   ├── metacad.yaml     # the paper model (all settings; shipped weights)
│   └── experiment/
│       ├── train.yaml   # training from scratch
│       └── smoke.yaml   # 8 cases, 2 epochs: end-to-end check on the real data
├── weights/
│   └── metacad.npz      # the model of the paper (448,450 parameters)
├── data/
│   ├── imagecas.py      # readers of ImageCAS / ImageCAS-X
│   ├── tokens.py        # tokens on the centerline tree
│   ├── preprocess.py    # per-case caches: image voxels around the centerline, point pools with signed distances
│   └── dataset.py       # sampling of the inner / outer loop points, batches
├── metacad/
│   ├── blocks.py        # attention blocks
│   ├── model.py         # the decoder
│   ├── losses.py        # inner loop, outer loss (image, SDF, eikonal, clDepth)
│   └── trainer.py       # optimizer, training step, fitting and querying a scan
├── utils/
│   ├── mesher.py        # Delaunay refinement of the zero level set by point queries
│   ├── metrics.py       # DSC, clDice, ASSD, HD95, mesh validity and quality
│   ├── cfd.py, tet.py   # clipping and capping at inlets / outlets, TetGen, simulation-readiness
│   └── io.py            # meshes (.vtp) and masks (.nii.gz)
├── tests/               # pytest suite on a synthetic phantom, no download needed
└── assets/              # the animation above and the script that renders it
```

## Installation

The code runs on Linux with one NVIDIA GPU (CUDA 12) and is managed by [uv](https://docs.astral.sh/uv/). All versions
are pinned in `uv.lock` (Python 3.12, JAX 0.11.2, Flax 0.12.10, Optax 0.2.8).

```bash
git clone https://github.com/RoelvH97/metacad-release.git metacad
cd metacad
uv sync
```

Every command below is run from the repository root with `uv run`, which uses this environment.

### Check the installation (no data needed)

```bash
uv run pytest
```

13 tests on a synthetic phantom (small CT volumes with two vessel trees each, written in the file layout of the datasets): the
model (shipped weights, invariance to rigid motion and to padding, the inner loop), the mesher and the metrics on shapes
with known answers, and all four modes of `main.py`, once with the shipped weights and once with a short training run.
About 9 minutes on a GPU (A100: 8 min, A40: 9.5 min) and 12 minutes on 8 CPU cores.

## Datasets

- **ImageCAS** ([Zeng et al., 2023](https://doi.org/10.1016/j.compmedimag.2023.102287)): 1,000 CCTA scans,
  `<id>.img.nii.gz`. Download from [Kaggle](https://www.kaggle.com/datasets/xiaoweixumedicalai/imagecas); see also the
  [ImageCAS repository](https://github.com/XiaoweiXu/ImageCAS-A-Large-Scale-Dataset-and-Benchmark-for-Coronary-Artery-Segmentation-based-on-CT).
- **ImageCAS-X** ([Bransby et al., 2026](https://arxiv.org/abs/2608.30404)): lumen annotations, surfaces, centerlines
  and the train / val / test split (560 / 80 / 160) for the 800 ImageCAS scans of diagnostic quality. Download from
  [Zenodo](https://doi.org/10.5281/zenodo.21887809); see also the [project page](https://kitbransby.github.io/ImageCAS-X/).
  The CT volumes are not included; they come from ImageCAS.
- **ASOCA** ([Gharleghi et al., 2023](https://doi.org/10.1038/s41597-023-02016-2)): 40 CCTA scans with lumen
  annotations, used only as an external test set. Download from the
  [UK Data Service](https://doi.org/10.5255/UKDA-SN-855916); see also the [challenge page](https://asoca.grand-challenge.org/).

Expected layout (the CT volumes may also lie directly in `ImageCAS/`):

```
ImageCAS/
└── 1-200/ 201-400/ 401-600/ 601-800/ 801-1000/
    └── <id>.img.nii.gz                          # CT volume, HU
ImageCAS-X_dataset/
├── segmentations/<id>.coronary.nii.gz           # label mask on the CT grid (0 background, > 0 lumen)
├── surfaces/<id>.coronary_surface.vtk           # reference lumen surface (triangles, LPS mm)
├── centerlines/<id>.coronary_left_centerline.vtk
├── centerlines/<id>.coronary_right_centerline.vtk
└── filelist/train.txt  val.txt  test.txt        # one case id per line
```

Set the three paths at the top of the `data` section of `configs/metacad.yaml` (they are marked as missing, `???`); the
experiments inherit them.

```yaml
data:
  imagecas_dir: /path/to/ImageCAS
  imagecas_x_dir: /path/to/ImageCAS-X_dataset
  cache_dir: /path/to/cache
```

To run on other data, write it in this layout. `tests/phantom.py` writes a small synthetic dataset in exactly these
formats and can be read as their specification (coordinate frames, point arrays of the centerline files).

## Usage

```bash
uv run python main.py [mode=preprocess|train|test|evaluate] [experiment=<name>] [<key>=<value> ...]
```

The configs are read with [Hydra](https://hydra.cc): `configs/metacad.yaml` holds all settings, `experiment=<name>`
applies `configs/experiment/<name>.yaml` on top of it, and any value can be set on the command line
(`data.batch_size=2`, `data.test_cases=[3,9]`). Outputs are written to `<root_dir>/outputs/<name>/`. The modes of a run
have to see the same settings: put what differs from `configs/metacad.yaml` in an experiment file and pass it to every
mode, as below for training.

### Preprocessing

```bash
uv run python main.py mode=preprocess
```

Writes for each case of the three splits the caches that training, testing and evaluation read: the CT voxels within
8 mm of the centerline, and point pools with their exact signed distance to the reference surface.
About 70 minutes for the 800 cases with 8 workers; the caches take 25 GB (31 MB per case). Existing caches are kept
unless `data.overwrite=true` is set.

### Testing the paper model

```bash
uv run python main.py mode=test
```

For each test case, fits the latents to the image with the shipped weights (`weights/metacad.npz`), meshes the lumen
surface and writes `predictions/<id>.vtp` (surface mesh, RAS mm) and `predictions/<id>.nii.gz` (the lumen at the voxels
of the CT grid within 8 mm of the centerline). About 35 s per case on an A40 or L40S GPU and 25 s on an H100 (one or
two minutes more for the first case, which compiles the model): 100 and 70 minutes for the 160 test cases. Needs about
2 GB of GPU memory.

### Evaluation

```bash
uv run python main.py mode=evaluate
```

Scores the predictions against the reference surfaces and writes `metrics_cases.csv` (one row per case) and
`metrics.csv` (one row per column of the table above: mean over the cases, 95 % bootstrap interval, number of cases).
About 5 minutes for the 160 cases with 8 workers. No GPU is needed.

### Training

```bash
uv run python main.py experiment=train                    # -> outputs/metacad_train/params.npz
uv run python main.py experiment=train mode=test          # uses outputs/metacad_train/params.npz
uv run python main.py experiment=train mode=evaluate
```

Trains from scratch with the settings of the paper: 400 epochs on the 560 training cases, batches of 4 scans, Muon for
the hidden weight matrices and Adam for all other parameters, cosine decay. Takes 2.9 hours on an H100 GPU and about
12 GiB of RAM (the caches of the training cases are held in memory). The log
(`log.jsonl`) has one row per `log_every` steps with the loss terms, and one row per `val_every` epochs with the PSNR of
the fitted image and the Dice of the lumen on the validation cases. Parameters are saved at each validation; there is
no resuming of an interrupted run.

`test` uses `model.weights` if it is set, and `outputs/<name>/params.npz` otherwise. `evaluate` loads no model: it
scores the predictions of the last `test` run under the same `name`, and stops if a test case has none.

### End-to-end check on the real data

```bash
for mode in preprocess train test evaluate; do
    uv run python main.py experiment=smoke mode=$mode
done
```

Runs all four steps on 8 cases (4 train, 2 val, 2 test), with 2 epochs of training that start from the shipped weights.
About 5 minutes on an H100 (preprocess 45 s, train 2 min, test 2 min, evaluate 15 s). The two test cases come out with
a DSC of 0.91 and are both simulation-ready.

### Reproducing the paper numbers

```bash
uv run python main.py mode=preprocess
uv run python main.py mode=test
uv run python main.py mode=evaluate
cat outputs/metacad/metrics.csv
```

Run on a fresh copy of this repository (A40 GPU), these commands give the row of the paper. The same code, trained from
scratch with `experiment=train` (same seed, validation Dice 0.919 after 400 epochs), is the third row.

| ImageCAS-X test (n = 160) | DSC | clDice | ASSD | HD95 | Self-int. | Betti-0 err. | Angle | Rough. | Sim.-ready (%) |
|---|---|---|---|---|---|---|---|---|---|
| Paper | 0.917 | 0.990 | 0.089 | 0.26 | 0.0 | 0.02 | 29.9 | 9.2 | 95.6 |
| Shipped weights, this code | 0.917 | 0.990 | 0.089 | 0.26 | 0.0 | 0.02 | 29.9 | 9.2 | 95.6 |
| Retrained with `experiment=train` (H100) | 0.917 | 0.990 | 0.089 | 0.26 | 0.0 | 0.02 | 30.0 | 9.2 | 95.6 |

With the shipped weights, the same 153 of the 160 meshes are simulation-ready as in the paper, and no case differs
from the paper's value by more than 2e-5 in DSC, 0.005 mm in ASSD or 0.03 mm in HD95. These small differences come from
the GPU type (see Notes). The retrained model is a different set of weights than the shipped one: its per-case values
differ by up to 0.006 in DSC, and the same 153 meshes are simulation-ready.

## Configuration Parameters

`configs/metacad.yaml` has four run settings at the top and three sections. An experiment file only lists what it
changes with respect to it.

| Section | Parameter | Meaning |
|---|---|---|
| (top level) | `root_dir`, `name` | outputs go to `<root_dir>/outputs/<name>/` |
| | `mode`, `seed` | default mode; seed of the initialization and of the batches |
| `data` | `imagecas_dir`, `imagecas_x_dir`, `cache_dir` | dataset folders and the folder of the preprocessed caches |
| | `train_cases`, `val_cases`, `test_cases` | lists of case ids; `null` takes the ImageCAS-X split |
| | `roi_radius_mm`, `pools` | region around the centerline that is used (8 mm); sizes of the cached point pools |
| | `spacing_mm`, `t_max` | token spacing (2 mm); maximum number of tokens of a scan |
| | `n_in`, `inner_draws`, `n_bright` | image points of each of the 5 inner steps |
| | `n_out`, `n_sdf`, `n_surf`, `n_cl` | points of the outer loss: image, SDF, on-surface, centerline |
| | `jitter` | perturbation of the token poses during training |
| | `batch_size`, `workers` | scans per batch; processes for preprocessing and evaluation, threads that draw the training batches |
| `model` | `latent_dim`, `model_dim`, `n_heads`, `nearest_k`, `window` | latent size (64), hidden size (128), heads (4), tokens read by a query (8), width of the Gaussian window (0.2 cm) |
| | `value_shift`, `value_scale` | bounds of the offset (cm) and of the scale factor that a token applies to its value frame |
| | `init` | parameter file that training starts from (e.g. `weights/metacad.npz` to fine-tune); `null` trains from scratch |
| | `weights` | parameter file for `test`; `null` takes `outputs/<name>/params.npz` |
| `optimization` | `epochs`, `lr`, `meta_lr`, `grad_clip` | epochs (400), learning rate (1e-4; 1e-3 for the step sizes), gradient clipping |
| | `inner_lr_ctx`, `inner_lr_glob` | initial step sizes of the inner loop (tokens, global latent) |
| | `lambda_sdf`, `lambda_eik`, `lambda_cl` | weights of the SDF, eikonal and clDepth terms |
| | `val_every`, `log_every` | validation interval (epochs) and logging interval (steps) |

Coordinates and distances are in cm inside the model (`coord_scale_mm = 10`), and in mm (RAS, as given by the NIfTI
affine) in everything that is read or written.

## Output

```
outputs/<name>/
├── .hydra/<mode>/       # config.yaml and overrides.yaml: the config and the command line of the last run of each mode
├── log.jsonl            # training and validation log
├── params.npz           # trained parameters
├── predictions/
│   ├── <id>.vtp         # lumen surface mesh (triangles, RAS mm)
│   └── <id>.nii.gz      # lumen mask on the CT grid
├── predictions.csv      # per case: vertices, faces, seconds, state of the mesher
├── metrics_cases.csv    # per case: all metrics
└── metrics.csv          # mean and 95 % bootstrap interval per metric
```

## Using the model in your own code

```python
import jax
import numpy as np

from data import CaseStore, sample_case
from main import load_config
from metacad import FIT_KEYS, build_model, load_params, lumen_field, make_fit, to_device
from utils.mesher import mesh_lumen

jax.config.update("jax_default_matmul_precision", "float32")
config = load_config()                                                  # configs/metacad.yaml; takes a list of overrides
config_d, config_m = config.data, config.model

model, params = build_model(config_m), load_params(config_m.weights)
fit, query = make_fit(model)

c = CaseStore(config_d).load(3)                                         # a preprocessed case
s = to_device(sample_case(c, config_d, np.random.default_rng(0)), FIT_KEYS)
z, inner_losses = fit(params, s)                                        # five gradient steps on the image
field = lumen_field(query, params, z, s, c, config_d.coord_scale_mm)     # RAS mm (n, 3) -> signed distance in mm (n,)
V, F, info = mesh_lumen(field, c["centerline"], c["ijk"], c["affine"], c["roi_radius_mm"])
```

`field` can be queried at any point; the mesher is one consumer of it.

## Notes

- The centerlines are an input, also at test time. The repository does not extract them.
- Fitting and meshing read only the CT voxels and the centerline of a case. The loader (`CaseStore`) nevertheless reads
  the caches that `preprocess` writes from the image and the reference together, so all commands here need the
  ImageCAS-X annotation of a case, also for `test`. Scans without a reference are not supported as is.
- The shipped weights were trained with one more output channel and loss term, an auxiliary task that is not part
  of this release. That channel is removed from the weights, which leaves the two outputs above as they were;
  training with this code does not have the term.
- Meshes are not bit-reproducible across GPUs: the field differs in its last float32 digits, and the mesh of the same
  case by a fraction of a percent of its faces (case 252: between 53,850 and 54,090 faces on A100 and L40S GPUs). The
  numbers of the table do not change with it (see "Reproducing the paper numbers").
- Matrix products have to run at full float32 precision when the field is meshed (`main.py` sets
  `jax_default_matmul_precision`); the reduced-precision default of recent GPUs perturbs the field by more than the
  tolerance of the mesher.
- `test` is meant for a trained model. The mesher refines until the surface of the field is resolved, and on the
  ragged field of a model after a few epochs from scratch this can take very long. `experiment=smoke` therefore
  starts its two epochs from the shipped weights (`model.init`).
- The conversion of ASOCA to the layout above is not part of this repository.
- The animation at the top is rendered by `uv run python assets/make_gif.py 252` (13 minutes on an
  RTX 6000 GPU; VTK needs an OpenGL context, off-screen through EGL).
- The interactive page is the folder `docs/` (static files; three.js 0.160.1 in `docs/vendor/`, MIT license). Its data
  of one case, `docs/data/<case>.json` and `.bin`, is written by `uv run python assets/make_page.py <case>` (9 minutes
  on a GPU); the cases shown are listed at the top of `docs/viewer.js`. To look at it locally:
  `python -m http.server -d docs`.

## Citation

```bibtex
@article{metacad,
  title  = {Staying off-grid: Meta-learned optimization encoders for simulation-ready arterial tree meshes from CT},
  author = {van Herten, Rudolf L. M. and Feldman, Paula and Ben Haddou, Soufiane and I{\v{s}}gum, Ivana and Paetzold, Johannes C.},
  note   = {Under review},
  year   = {2026}
}
```

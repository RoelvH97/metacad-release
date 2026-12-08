"""All four modes of main.py, as run from the command line, on a synthetic dataset (tests/phantom.py): no download
needed. Takes about 8 minutes on a GPU and 12 minutes on 8 CPU cores."""

# import necessary libraries
import json
import numpy as np
import pandas as pd
import pytest
import subprocess
import sys

from omegaconf import OmegaConf
from os.path import dirname, exists, join

from main import load_config
from phantom import make_dataset

ROOT = dirname(dirname(__file__))
SPLITS = {"train": [1, 2], "val": [3], "test": [4]}


def run(overrides, mode):
    r = subprocess.run([sys.executable, "main.py", *overrides, f"mode={mode}"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    return r.stdout


@pytest.fixture(scope="module")
def configs(tmp_path_factory):
    """The synthetic dataset, preprocessed, and the overrides of two runs on it: the shipped weights as they are, and a
    short training run from scratch with small draws."""
    root = str(tmp_path_factory.mktemp("phantom"))
    image_dir, x_dir = make_dataset(join(root, "data"), SPLITS)
    data = [f"root_dir={root}", f"data.imagecas_dir={image_dir}", f"data.imagecas_x_dir={x_dir}", f"data.cache_dir={join(root, 'cache')}",
            "data.workers=2", "data.pools.n_tube=50000", "data.pools.n_near=50000", "data.pools.n_surf=20000"]
    paper = data + ["name=paper", f"model.weights={join(ROOT, 'weights', 'metacad.npz')}"]
    short = data + ["name=short", "data.n_in=2048", "data.n_bright=256", "data.n_out=1024", "data.n_sdf=2048", "data.n_surf=256", "data.n_cl=256",
                    "data.batch_size=2", "model.weights=null", "optimization.epochs=2", "optimization.n_eik=512",
                    "optimization.val_every=1", "optimization.log_every=1"]
    run(paper, "preprocess")
    return {"root": root, "paper": paper, "short": short}


def test_preprocess(configs):
    for cid in sum(SPLITS.values(), []):
        img = np.load(join(configs["root"], "cache", "img_cache", f"{cid}.img.npz"))
        sdf = np.load(join(configs["root"], "cache", "sdf_cache", f"{cid}.sdf.npz"))
        assert exists(join(configs["root"], "cache", "sdf_cache", f"{cid}.cl.npz"))
        assert len(sdf["tube_points"]) == 50000 and np.abs(sdf["tube_sdf"]).max() < 12.0
        # the cached distance of the voxels agrees with the label mask of the dataset
        assert ((img["sdf"] < 0) == (img["xseg"] > 0)).mean() > 0.999


def test_shipped_weights(configs):
    # the paper model has never seen the phantom: its inner loop reads the image, and the mesh comes out right
    run(configs["paper"], "test")
    out = join(configs["root"], "outputs", "paper")
    assert exists(join(out, "predictions", "4.vtp")) and exists(join(out, "predictions", "4.nii.gz"))
    stdout = run(configs["paper"], "evaluate")
    row = pd.read_csv(join(out, "metrics_cases.csv")).iloc[0]
    table = pd.read_csv(join(out, "metrics.csv"))
    assert list(table["metric"]) == ["DSC", "clDice", "ASSD (mm)", "HD95 (mm)", "Self-int. (%)", "Betti-0 err.", "Angle (deg)",
                                     "Rough. (deg)", "Sim.-ready (%)"]
    assert "Sim.-ready (%)" in stdout
    assert row["dice"] > 0.75 and row["cl_dice"] > 0.95 and row["mesh_assd"] < 0.4, row.to_dict()
    assert row["boundary_edges"] == 0 and row["self_intersecting_faces"] == 0 and row["b0_error"] == 0, row.to_dict()
    assert row["min_angle_min_deg"] > 25.0 and row["cfd_ready"], row.to_dict()


def test_train(configs):
    run(configs["short"], "train")
    out = join(configs["root"], "outputs", "short")
    with open(join(out, "log.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    train, val = [r for r in rows if r["kind"] == "train"], [r for r in rows if r["kind"] == "val"]
    assert len(train) == 2 and len(val) == 2 and all(np.isfinite(r["loss"]) for r in train)
    # Hydra saves the config of the run
    saved = OmegaConf.load(join(out, ".hydra", "train", "config.yaml"))
    assert exists(join(out, "params.npz")) and saved.mode == "train" and saved.data == load_config(configs["short"]).data

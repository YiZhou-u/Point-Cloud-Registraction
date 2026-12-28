"""Regression checks for paired FPS coordinates, poses and interactive reports."""
import os
import tempfile
from unittest.mock import patch
import csv
import benchmark as bm
from pathlib import Path
import numpy as np
import torch
import pointnet2_utils as utils
import open3d as o3d
from scipy.spatial import cKDTree


def check_centers(model):
    # Record the actual FPS indices even when the input is randomly reordered.
    saved = []
    fps = utils.farthest_point_sample

    def record(x, n):
        ids = fps(x, n)
        saved.append(ids)
        return ids

    for count in (87, 1408):
        raw = np.random.rand(count, 3)
        with patch.object(utils, "farthest_point_sample", record):
            data = bm.pn.prepare_pointcloud_for_pointnet(raw)
            xyz, features = model.local_keypoints(data)
        assert features.shape == (128, 512)
        np.testing.assert_array_equal(xyz, data[0].T[saved[-1][0]].numpy())
        assert not np.array_equal(xyz, data[0].T[:512].numpy())


def check_cc(src, dst):
    rows = []
    for seed in bm.SEEDS:
        np.random.seed(seed)
        algo = bm.CCRANSAC({"voxel_size": bm.VOXEL})
        result, _ = algo.cc_ransac_registration(src, dst, False)
        np.testing.assert_allclose(result, np.loadtxt(bm.OUT/f"cc_ransac_{seed}.txt"), atol=1e-7)
        for name, pose in algo.stages.items():
            scores = bm.evaluate(pose, np.asarray(src.points), cKDTree(np.asarray(dst.points)), bm.reference_pose())
            rows.append(dict(seed=seed, stage=name, **scores))
    with (bm.OUT/"cc_stages.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def check_entry_points(src, dst, model):
    root = Path.cwd()
    with tempfile.TemporaryDirectory() as folder:
        try:
            os.chdir(folder)
            for main in [bm.improved["main_improved"], bm.pn.main]:
                np.random.seed(42)
                torch.manual_seed(42)
                with patch.dict(main.__globals__, load_point_clouds=lambda: (src, dst, *bm.FILES),
                                load_pointnet2_model=lambda *args: model), patch("builtins.input", return_value="1"), patch.object(o3d.visualization,"draw_geometries"):
                    main()
            reports = list(Path("results").glob("*/*.txt"))
            assert len(reports) >= 2
            assert len(list(Path("results").glob("*/source_registered.ply"))) == 2
            assert list(Path("results/figures").glob("global_feature_analysis_*.png"))
        finally:
            os.chdir(root)


if __name__ == "__main__":
    torch.set_num_threads(1)
    model = bm.PointNet2Cls(num_class=40, normal_channel=False)
    model.load_state_dict(torch.load("best_model.pth", map_location="cpu", weights_only=False)["model_state_dict"])
    model.eval()
    check_centers(model)
    src, dst = [o3d.io.read_point_cloud("data/"+file) for file in bm.FILES]
    check_cc(src, dst)
    check_entry_points(src, dst, model)
    print("All checks passed")

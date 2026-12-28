"""Run the seven registration pipelines on the same two Bunny scans."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"

import csv
import runpy
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import ICP
import FHFP_RANSAC as fpfh
import pointnet2_registration as pn
from CC_RANSAC_registration import CCRANSAC
from pointnet2_model import PointNet2Cls

improved = runpy.run_path("PointNet2_registration_2.py.py")
VOXEL = 0.005
THRESHOLD = 0.01
OUT = Path("results/benchmark")
FILES = ("bun000.ply", "bun045.ply")
SEEDS = (42, 43, 44)


def reference_pose(files=FILES):
    poses = {}
    for line in Path("data/bun.conf").read_text().splitlines():
        if line.startswith("bmesh "):
            _, name, *values = line.split()
            pose = np.eye(4)
            pose[:3, 3] = np.array(values[:3], float)
            # Stanford range-file rotation written for row vectors.
            pose[:3, :3] = Rotation.from_quat(np.array(values[3:], float)).as_matrix().T
            poses[name] = pose
    return np.linalg.inv(poses[files[1]]) @ poses[files[0]]


def register(name, src, dst, model):
    if name.startswith("icp_"):
        a, b = [ICP.preprocess_point_cloud(p, VOXEL) for p in (src, dst)]
        if name == "icp_manual":
            return ICP.point_to_point_icp_manual(a, b)[0]
        matrix, fitness, _ = ICP.icp_open3d(a, b, name[4:])
        if fitness == 0:
            raise RuntimeError("ICP has no correspondences")
        return matrix
    if name == "fpfh":
        a, b = [fpfh.preprocess_point_cloud(p, VOXEL) for p in (src, dst)]
        fa, fb = [fpfh.extract_fpfh_features(p, VOXEL) for p in (a, b)]
        coarse = fpfh.execute_global_registration(a, b, fa, fb, VOXEL)
        return fpfh.execute_local_refinement(a, b, coarse.transformation, VOXEL).transformation
    if name == "cc_ransac":
        algo = CCRANSAC()
        algo.params["voxel_size"] = VOXEL
        return algo.cc_ransac_registration(src, dst, visualize=False)[0]
    if name == "pointnet":
        return pn.pointnet_feature_registration(src, dst, model, VOXEL, "cpu")
    if name == "pointnet_pca":
        return improved["pointnet_feature_registration_improved"](src, dst, model, VOXEL, "cpu")[0]
    raise ValueError(name)


def evaluate(matrix, xyz, tree, ref):
    r, t = matrix[:3, :3], matrix[:3, 3]
    assert np.allclose(r.T @ r, np.eye(3)) and np.isclose(np.linalg.det(r), 1)
    distances = tree.query(xyz @ r.T + t)[0]
    angle = Rotation.from_matrix(r @ ref[:3, :3].T).magnitude()
    return dict(rotation_deg=np.degrees(angle), translation=np.linalg.norm(t-ref[:3, 3]),
                mean_nn=distances.mean(), inlier_pct=100*np.mean(distances < THRESHOLD))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src, dst = [o3d.io.read_point_cloud("data/" + f) for f in FILES]
    xyz, tree = np.asarray(src.points), cKDTree(np.asarray(dst.points))
    ref = reference_pose()
    print("Points", len(xyz), tree.n, "Reference", evaluate(ref, xyz, tree, ref),
          "Before", evaluate(np.eye(4), xyz, tree, ref))
    np.savetxt(OUT/"reference.txt", ref)
    torch.set_num_threads(1)
    # Only use the trusted local project checkpoint. Never fall back to random weights.
    state = torch.load("best_model.pth", map_location="cpu", weights_only=False)["model_state_dict"]
    model = PointNet2Cls(num_class=40, normal_channel=False)
    print("Weights", state["sa1.mlp_convs.0.weight"].shape)
    model.load_state_dict(state, strict=True)
    model.eval()
    rows = []
    for seed in SEEDS:
        for name in ("icp_manual", "icp_point_to_point", "icp_point_to_plane",
                     "fpfh", "cc_ransac", "pointnet", "pointnet_pca"):
            np.random.seed(seed)
            torch.manual_seed(seed)
            o3d.utility.random.seed(seed)
            a, b = deepcopy(src), deepcopy(dst)
            start = perf_counter()
            matrix = register(name, a, b, model)
            seconds = perf_counter() - start
            row = dict(method=name, seed=seed, **evaluate(matrix, xyz, tree, ref), seconds=seconds)
            print("RESULT", row, flush=True)
            rows.append(row)
            np.savetxt(OUT/f"{name}_{seed}.txt", matrix)
    with (OUT/"metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def report():
    """Re-evaluate saved poses on the original scans, preserving measured times."""
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter

    src, dst = [o3d.io.read_point_cloud("data/" + f) for f in FILES]
    xyz, target = np.asarray(src.points), np.asarray(dst.points)
    tree = cKDTree(target)
    ref = reference_pose()
    np.savetxt(OUT/"reference.txt", ref)
    with (OUT/"metrics.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    poses = {"input": np.eye(4)}
    for row in rows:
        name, seed = row["method"], int(row["seed"])
        matrix = np.loadtxt(OUT/f"{name}_{seed}.txt")
        row.update(evaluate(matrix, xyz, tree, ref))
        if seed == SEEDS[0]:
            poses[name] = matrix
    assert len(poses) == 8 and len(rows) == 7 * len(SEEDS)
    with (OUT/"metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for name, matrix in [("input", np.eye(4)), ("reference", ref)]:
        print(name, evaluate(matrix, xyz, tree, ref))
    for name in list(poses)[1:]:
        values = np.array([[float(row[k]) for k in list(row)[2:]]
                           for row in rows if row["method"] == name])
        print(name, "median", np.median(values, axis=0), "angles", values[:, 0])

    labels = ["Input", "Manual ICP", "Point-to-point ICP", "Point-to-plane ICP",
              "FPFH + RANSAC", "CC-RANSAC", "PointNet++", "PointNet++ + PCA"]
    clouds = [xyz @ m[:3, :3].T + m[:3, 3] for m in poses.values()]
    # Shared oblique orthographic projection. Additive colour makes overlap visible.
    view = Rotation.from_euler("y", -28, degrees=True).as_matrix()[:2].T
    projected = [p @ view for p in [target] + clouds]
    all_xy = np.vstack(projected)
    center = (all_xy.min(0) + all_xy.max(0)) / 2
    radius = np.ptp(all_xy, axis=0).max() * .54
    limits = np.stack([center-radius, center+radius], axis=1)

    def density(points):
        counts = np.histogram2d(*points.T, bins=400, range=limits)[0].T
        return (1 - np.exp(-3 * gaussian_filter(counts, 1.15)))[:, :, None]

    fig, axes = plt.subplots(2, 4, figsize=(13, 7.5), facecolor="#101c2c")
    fig.subplots_adjust(.015, .04, .985, .88, .025, .18)
    fig.text(.034, .942, "STANFORD BUNNY    /    SEED 42", color="white", weight="bold", size=14)
    for x, label, color in [(.49, "Source", "#ff9755"), (.64, "Target", "#38c6ff"), (.79, "Overlap", "white")]:
        fig.text(x, .942, "●  " + label, color=color, size=13)
    base = density(projected[0]) * [30, 174, 227] + [16, 28, 44]
    for ax, label, points in zip(axes.flat, labels, projected[1:]):
        pixels = base + density(points) * [239, 111, 46]
        ax.imshow(np.clip(pixels/255, 0, 1), origin="lower")
        ax.set_title(label, color="white", fontsize=13)
        ax.axis("off")
    fig.savefig(OUT/"comparison.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true", help="Re-score existing matrices")
    if not parser.parse_args().report_only:
        main()
    report()

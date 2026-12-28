"""Seven methods, ten held-out scan pairs, three seeds. Run from the project root."""
import csv
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import benchmark as bm
import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

OUT = Path("results/multiview")
PAIRS = [
    ("bun045", "bun090"), ("bun270", "bun315"), ("bun315", "bun000"),
    ("bun000", "bun090"), ("bun090", "bun180"), ("bun180", "bun270"),
    ("bun000", "top2"), ("bun045", "top3"), ("bun000", "chin"),
    ("bun180", "ear_back"),
]
METHODS = ("icp_manual", "icp_point_to_point", "icp_point_to_plane", "fpfh",
           "cc_ransac", "pointnet", "pointnet_pca")
FIELDS = ["source", "target", "seed", "method", "overlap_pct", "initial_deg",
          "rotation_deg", "translation", "mean_nn", "inlier_pct", "seconds",
          "success", "error", "matrix"]


def main(pairs=PAIRS, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    model = bm.PointNet2Cls(num_class=40, normal_channel=False)
    weights = torch.load("best_model.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(weights["model_state_dict"], strict=True)
    model.eval()
    scans = {n: o3d.io.read_point_cloud(f"data/{n}.ply") for pair in pairs for n in pair}
    assert all(len(scan.points) > 0 for scan in scans.values())
    with (out/"metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for seed in bm.SEEDS:
            for src, dst in pairs:
                a, b = scans[src], scans[dst]
                xyz, tree = np.asarray(a.points), cKDTree(np.asarray(b.points))
                ref = bm.reference_pose((src+".ply", dst+".ply"))
                overlap = bm.evaluate(ref, xyz, tree, ref)["inlier_pct"]
                angle = bm.evaluate(np.eye(4), xyz, tree, ref)["rotation_deg"]
                for name in METHODS:
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    o3d.utility.random.seed(seed)
                    x, y = deepcopy(a), deepcopy(b)
                    row = dict(source=src, target=dst, seed=seed, method=name,
                               overlap_pct=overlap, initial_deg=angle, success=0)
                    start = perf_counter()
                    try:
                        pose = bm.register(name, x, y, model)
                        row["seconds"] = perf_counter() - start
                        scores = bm.evaluate(pose, xyz, tree, ref)
                        row.update(scores)
                        row["success"] = int(scores["rotation_deg"] < 5 and scores["translation"] < 0.01)
                        row["matrix"] = " ".join(map(str, pose.flatten().tolist()))
                    except (RuntimeError, ValueError, AssertionError, np.linalg.LinAlgError) as err:
                        row.setdefault("seconds", perf_counter()-start)
                        row["error"] = f"{type(err).__name__}: {err}"
                    writer.writerow(row)
                    stream.flush()
                    print("TRIAL", src, dst, seed, name, row.get("rotation_deg"), row.get("error"), flush=True)


if __name__ == "__main__":
    main()

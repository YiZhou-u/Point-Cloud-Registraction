"""Render three near-90-degree tests, using the first seed regardless of outcome."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

OUT = Path("results/multiview")
CASES = [("bun000", "bun090"), ("bun090", "bun180"), ("bun180", "bun270")]


def scan(name):
    with Path(f"data/{name}.ply").open(encoding="ascii") as f:
        for line in f:
            if line.startswith("element vertex "):
                n = int(line.split()[-1])
            if line.strip() == "end_header":
                break
        return np.loadtxt(f, max_rows=n, usecols=(0, 1, 2))


def poses():
    matrices = {}
    for line in Path("data/bun.conf").read_text().splitlines():
        if line.startswith("bmesh "):
            _, name, *values = line.split()
            m = np.eye(4)
            m[:3,:3] = Rotation.from_quat(np.array(values[3:], float)).inv().as_matrix()
            m[:3,3] = values[:3]
            matrices[Path(name).stem] = m
    return matrices


def render(cases=CASES, out=OUT):
    with (out/"metrics.csv").open(encoding="utf-8") as stream:
        records = {(r["source"], r["target"]): r for r in csv.DictReader(stream)
                   if r["method"] == "cc_ransac" and r["seed"] == "42"}
    fig, axes = plt.subplots(3, 3, figsize=(11, 9), facecolor="#101c2c")
    fig.subplots_adjust(.215, .025, .985, .86, .025, .07)
    fig.text(.035, .946, "CC-RANSAC    /    SEED 42", color="white", weight="bold", size=15)
    for x, name, color in ((.50,"Source","#ff9755"), (.66,"Target","#38c6ff"), (.82,"Overlap","white")):
        fig.text(x, .946, "●  "+name, color=color, size=13)
    transform = poses()
    for i, pair in enumerate(cases):
        src, dst = pair
        record = records[pair]
        estimated = np.fromstring(record["matrix"], sep=" ").reshape(4,4)
        reference = np.linalg.solve(transform[dst], transform[src])
        points, fixed = scan(src), scan(dst)
        view = Rotation.from_euler("y", -28, degrees=True).as_matrix()[:2].T
        planes = [fixed @ view] + [(points @ m[:3,:3].T + m[:3,3]) @ view
                                   for m in (np.eye(4), estimated, reference)]
        xy = np.vstack(planes)
        center = (xy.min(0)+xy.max(0))/2
        radius = np.ptp(xy, axis=0).max()*.54
        limits = np.stack([center-radius, center+radius], axis=1)

        def density(cloud):
            grid = np.histogram2d(*cloud.T, bins=350, range=limits)[0].T
            return (1-np.exp(-3*gaussian_filter(grid, 1.2)))[:,:,None]

        base = density(planes[0])*[30,174,227] + [16,28,44]
        for col, ax in enumerate(axes[i]):
            pixels = base + density(planes[col+1])*[239,111,46]
            ax.imshow(np.clip(pixels/255, 0, 1), origin="lower")
            ax.axis("off")
            if not i:
                ax.set_title(["Input", "Estimated", "Reference"][col], color="white", size=14)
        y = axes[i,0].get_position().y0 + .14
        fig.text(.035, y+.025, f"{src} → {dst}", size=12, color="white", weight="bold")
        fig.text(.035, y-.01, f'Overlap  {float(record["overlap_pct"]):.1f}%', size=11, color="#bdccda")
        fig.text(.035, y-.045, f'Error  {float(record["rotation_deg"]):.2f}°', size=12,
                 color="#67e0c2" if record["success"]=="1" else "#ff9755")
    fig.savefig(out/"cc_cases.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    render()

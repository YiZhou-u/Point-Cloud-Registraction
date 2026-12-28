"""Summarize multiview.py output without rerunning registration or loading model weights."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
from math import isfinite
from html import escape

OUT = Path("results/multiview")
LABELS = {
    "icp_manual": "Manual ICP",
    "icp_point_to_point": "ICP P2P",
    "icp_point_to_plane": "ICP P2L",
    "fpfh": "FPFH",
    "cc_ransac": "CC-RANSAC",
    "pointnet": "PointNet++",
    "pointnet_pca": "PN++ PCA",
}


def save_csv(name, rows, out=OUT):
    with (out/name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_trials(out=OUT, expected_pairs=None):
    groups = defaultdict(list)
    pairs = {}
    with (out/"metrics.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pair = (row["source"], row["target"])
            method = row["method"]
            assert method in LABELS
            info = (float(row["initial_deg"]), float(row["overlap_pct"]))
            assert pairs.setdefault(pair, info) == info
            assert float(row["seconds"]) >= 0
            if row["error"]:
                assert not row["matrix"] and row["success"] == "0"
            else:
                matrix = [float(x) for x in row["matrix"].split()]
                assert len(matrix) == 16 and all(map(isfinite, matrix))
                assert matrix[12:] == [0, 0, 0, 1]
                assert all(isfinite(float(row[k])) for k in
                           ("rotation_deg", "translation", "mean_nn", "inlier_pct"))
                passed = float(row["rotation_deg"]) < 5 and float(row["translation"]) < .01
                assert int(row["success"]) == int(passed)
            groups[pair, method].append(row)
    if expected_pairs is None:
        assert len(pairs) == 10 and ("bun000", "bun045") not in pairs
    else:
        assert set(pairs) == set(expected_pairs)
    for pair in pairs:
        for method in LABELS:
            assert sorted(int(x["seed"]) for x in groups[pair, method]) == [42, 43, 44], (pair, method)
    return pairs, groups


def draw(rows, out=OUT):
    height = 156 + 43 * len(rows)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1130 {height}" width="1130" height="{height}">',
           '<title>Successful registrations out of three trials for each scan pair</title>',
           f'<rect width="1130" height="{height}" fill="#101c2c"/>']
    def label(x, y, value, size=16, color="#ecf3fa", anchor="middle", weight=400):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" font-family="Arial, sans-serif">{escape(str(value))}</text>')
    label(24, 37, "STANFORD BUNNY    /    MULTI-VIEW REGISTRATION", 20, anchor="start", weight=700)
    label(1100, 37, "Successes per pair   ·   3 trials", 17, "#bdccda", "end")
    label(24, 82, "Source → target", anchor="start")
    label(228, 82, "Angle")
    label(315, 82, "Overlap")
    for col, title in enumerate(LABELS.values()):
        label(418+col*106, 82, title, 15, weight=700)
    for i, row in enumerate(rows):
        y = 98 + i*43
        label(24, y+26, row["source"]+" → "+row["target"], 16, anchor="start")
        label(228, y+26, f'{row["initial_deg"]:.1f}°', 16, "#bdccda")
        label(315, y+26, f'{row["overlap_pct"]:.1f}%', 16, "#bdccda")
        for col, name in enumerate(LABELS):
            n = row[name]
            x = 418 + col*106
            fill = ["#343f52", "#995029", "#106a70", "#67e0c2"][n]
            svg.append(f'<rect x="{x-50}" y="{y}" width="100" height="37" rx="5" fill="{fill}"/>')
            label(x, y+25, n, 18, "#102232" if n == 3 else "#ffffff", weight=700)
    label(24, height-25, "Success requires rotation error < 5° and translation error < 0.01.    Overlap uses the reference pose.", 16, "#bdccda", "start")
    svg.append("</svg>")
    (out/"success.svg").write_text("\n".join(svg), encoding="utf-8")


def main(out=OUT, expected_pairs=None):
    pairs, groups = read_trials(out, expected_pairs)
    per_pair = []
    for pair, (angle, overlap) in pairs.items():
        row = dict(source=pair[0], target=pair[1], initial_deg=angle, overlap_pct=overlap)
        for name in LABELS:
            row[name] = sum(int(x["success"]) for x in groups[pair,name])
        per_pair.append(row)
    summary = []
    for name in LABELS:
        trials = [x for pair in pairs for x in groups[pair,name]]
        valid = [x for x in trials if not x["error"]]
        row = dict(method=name, successes=sum(r[name] for r in per_pair), trials=len(trials),
                   all_three=sum(r[name] == 3 for r in per_pair), errors=len(trials)-len(valid))
        for key in ("rotation_deg", "translation", "mean_nn", "seconds"):
            values = [float(x[key]) for x in (trials if key == "seconds" else valid)]
            row[key] = median(values) if values else None
        summary.append(row)
        print(row)
    save_csv("summary.csv", summary, out)
    save_csv("pairs.csv", per_pair, out)
    draw(per_pair, out)


if __name__ == "__main__":
    main()

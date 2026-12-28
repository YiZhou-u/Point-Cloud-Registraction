"""Reproduce the three adjacent-view registration tests from the project root."""
import argparse
from pathlib import Path

PAIRS = [("bun090", "bun045"), ("bun315", "bun270"), ("bun000", "bun315")]
OUT = Path("results/adjacent")


def verify(out, cases):
    """Independently validate every estimated pose against the scan metadata."""
    import csv
    import numpy as np
    from render_cases import poses

    frames = poses()
    with (out / "metrics.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["error"]:
                continue
            pair = row["source"], row["target"]
            assert pair in cases
            matrix = np.fromstring(row["matrix"], sep=" ").reshape(4, 4)
            r = matrix[:3, :3]
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-6)
            assert abs(np.linalg.det(r) - 1) < 1e-6
            ref = np.linalg.solve(frames[pair[1]], frames[pair[0]])
            cosine = (np.trace(r @ ref[:3, :3].T) - 1) / 2
            angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            distance = np.linalg.norm(matrix[:3, 3] - ref[:3, 3])
            assert abs(angle - float(row["rotation_deg"])) < 1e-5
            assert abs(distance - float(row["translation"])) < 1e-8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true", help="Reuse saved trial matrices")
    if not parser.parse_args().report_only:
        import multiview
        multiview.main(PAIRS, OUT)
    import summarize_multiview
    import render_cases
    verify(OUT, PAIRS)
    summarize_multiview.main(OUT, PAIRS)
    render_cases.render(PAIRS, OUT)


if __name__ == "__main__":
    main()

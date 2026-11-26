"""Table and scaling plot of the efficiency results of all methods in a folder.

    python -m benchmarks.efficiency.summarize [--results_dir outputs/efficiency] [--views 64]

Prints parameters, throughput and peak memory at `--views` views (the paper table) and writes
throughput against clip length to <results_dir>/scaling.png (the paper figure).
"""

import argparse
import glob
import json
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", default=os.path.join("outputs", "efficiency"))
    parser.add_argument("--views", type=int, default=64, help="clip length of the table")
    args = parser.parse_args()

    results = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(args.results_dir, "*", "results.json")))]
    if not results:
        raise SystemExit(f"No results in {args.results_dir}; run benchmarks.efficiency.run first")

    print(f"{'method':<14}{'params (B)':>11}{'views/s':>9}{'VRAM (GB)':>11}   ({args.views} views)")
    for r in results:
        row = next((x for x in r["rows"] if x["views"] == args.views), None)
        params = f"{r['n_params'] / 1e9:.2f}" if r.get("n_params") else "-"
        if row is None or row.get("oom"):
            speed = mem = "OOM" if row else "-"
        else:
            speed, mem = f"{row['views_per_s']:.1f}", f"{row['peak_reserved_gb']:.1f}"
        print(f"{r['method']:<14}{params:>11}{speed:>9}{mem:>11}   {r['gpu']}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.2))
    for r in results:
        rows = [x for x in r["rows"] if not x.get("oom")]
        ax.plot([x["views"] for x in rows], [x["views_per_s"] for x in rows], marker="o", label=r["method"])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("views")
    ax.set_ylabel("views / s")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(args.results_dir, "scaling.png")
    fig.savefig(path, dpi=150)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()

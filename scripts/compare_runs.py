"""Summarize topology runs written under an output root (default: ./output).

Each run folder looks like `output/<config>__<N>n<G>g__<gpu_type>/` and contains
`run_info.json` (written by the job script) and `metrics/<timestamp>/metrics.jsonl`
(written by the trainer). This script writes:

- `output/summary.md`   : a table per run + loss parity between topologies
- `output/summary.csv`  : the same table as CSV
- `output/loss_curves_<gpu_type>.png`, `output/throughput_<gpu_type>.png` (if matplotlib is installed)

Topologies are only compared against each other on the same GPU type.

Usage: uv run --with matplotlib python scripts/compare_runs.py [output_root]
"""

import csv
import glob
import json
import os
import statistics
import sys

# Validated categorical palette (first three slots pass all-pairs CVD checks).
STRATEGY_COLORS = ["#257de0", "#f47230", "#00b894"]
TOPOLOGY_COLORS = {"1n2g": "#257de0", "2n1g": "#f47230"}
TOPOLOGY_STYLE = {"1n2g": "-", "2n1g": "--"}
TOPOLOGY_LABEL = {"1n2g": "1 node x 2 GPUs", "2n1g": "2 nodes x 1 GPU"}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"

WARMUP_LOGS = 2  # ignore the first logged intervals (CUDA/NCCL warmup) for throughput


def load_runs(root: str) -> list[dict]:
    runs = []
    for info_path in sorted(glob.glob(os.path.join(root, "*", "run_info.json"))):
        run_dir = os.path.dirname(info_path)
        with open(info_path) as f:
            info = json.load(f)
        metric_files = sorted(glob.glob(os.path.join(run_dir, "metrics", "*", "metrics.jsonl")))
        if not metric_files:
            continue
        records = []
        with open(metric_files[-1]) as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        if not records:
            continue
        info["run_dir"] = run_dir
        info["records"] = records
        runs.append(info)
    return runs


def summarize(run: dict) -> dict:
    recs = run["records"]
    steady = recs[WARMUP_LOGS:] or recs
    last = recs[-3:]
    return {
        "run": os.path.basename(run["run_dir"]),
        "config": run["config"],
        "gpu_type": run.get("gpu_type", "a100"),
        "topology": run["topology"],
        "nodes": run["nodes"],
        "gpus_per_node": run["gpus_per_node"],
        "gpu": run.get("gpu_name", "?"),
        "nodelist": run.get("nodelist", "?"),
        "steps": recs[-1]["step"],
        "final_loss": statistics.mean(r["loss_metrics/global_avg_loss"] for r in last),
        "tps_per_gpu": statistics.mean(r["throughput(tps)"] for r in steady),
        "step_time_s": statistics.mean(r["time_metrics/end_to_end(s)"] for r in steady),
        "mfu_pct": statistics.mean(r["mfu(%)"] for r in steady),
        "peak_mem_gib": max(r["memory/max_reserved(GiB)"] for r in recs),
        "wall_time_s": run.get("wall_time_s"),
        "nccl_transport": run.get("nccl_transport", "?"),
        "exit_code": run.get("exit_code", "?"),
    }


def loss_parity(runs: list[dict]) -> list[dict]:
    by_cfg: dict[tuple[str, str], dict[str, dict]] = {}
    for r in runs:
        by_cfg.setdefault((r.get("gpu_type", "a100"), r["config"]), {})[r["topology"]] = r
    rows = []
    for (gpu_type, cfg), topo in sorted(by_cfg.items()):
        if "1n2g" not in topo or "2n1g" not in topo:
            continue
        a = {x["step"]: x["loss_metrics/global_avg_loss"] for x in topo["1n2g"]["records"]}
        b = {x["step"]: x["loss_metrics/global_avg_loss"] for x in topo["2n1g"]["records"]}
        common = sorted(set(a) & set(b))
        diffs = [abs(a[s] - b[s]) for s in common]
        rows.append(
            {
                "gpu_type": gpu_type,
                "config": cfg,
                "steps_compared": len(common),
                "max_abs_loss_diff": max(diffs) if diffs else float("nan"),
                "mean_abs_loss_diff": statistics.mean(diffs) if diffs else float("nan"),
            }
        )
    return rows


def write_tables(root: str, rows: list[dict], parity: list[dict]) -> None:
    with open(os.path.join(root, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = ["# Topology comparison: 1 node x 2 GPUs vs 2 nodes x 1 GPU", ""]
    lines += [
        "Same config, seed, data and global batch in both topologies; only the placement of the two ranks differs.",
        f"Throughput numbers average every logged interval after the first {WARMUP_LOGS}.",
        "",
        "| run | GPU | nodes | steps | final loss | tokens/s/GPU | s/step | MFU % | peak mem GiB | wall s | NCCL transport | exit |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        wall = f"{r['wall_time_s']:.0f}" if r["wall_time_s"] else "?"
        lines.append(
            f"| {r['run']} | {r['gpu']} | {r['nodelist']} | {r['steps']} | {r['final_loss']:.4f} | "
            f"{r['tps_per_gpu']:,.0f} | {r['step_time_s']:.3f} | {r['mfu_pct']:.2f} | "
            f"{r['peak_mem_gib']:.2f} | {wall} | {r['nccl_transport']} | {r['exit_code']} |"
        )

    lines += ["", "## Throughput: 2 nodes x 1 GPU relative to 1 node x 2 GPUs", ""]
    lines += [
        "| GPU type | config | tokens/s/GPU (1n2g) | tokens/s/GPU (2n1g) | ratio 2n1g / 1n2g |",
        "|---|---|---|---|---|",
    ]
    by = {(r["gpu_type"], r["config"], r["topology"]): r for r in rows}
    if not parity:
        lines.append("_No config has finished runs in both topologies on the same GPU type yet._")
    for gpu_type, cfg in sorted({(r["gpu_type"], r["config"]) for r in rows}):
        a, b = by.get((gpu_type, cfg, "1n2g")), by.get((gpu_type, cfg, "2n1g"))
        if a and b:
            lines.append(
                f"| {gpu_type} | {cfg} | {a['tps_per_gpu']:,.0f} | {b['tps_per_gpu']:,.0f} | "
                f"{b['tps_per_gpu'] / a['tps_per_gpu']:.2f} |"
            )

    lines += ["", "## Loss parity between topologies", ""]
    lines += [
        "| GPU type | config | logged steps compared | max abs loss diff | mean abs loss diff |",
        "|---|---|---|---|---|",
    ]
    if not parity:
        lines.append("_No config has finished runs in both topologies on the same GPU type yet._")
    for p in parity:
        lines.append(
            f"| {p['gpu_type']} | {p['config']} | {p['steps_compared']} | {p['max_abs_loss_diff']:.4f} | {p['mean_abs_loss_diff']:.4f} |"
        )
    with open(os.path.join(root, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def _style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(root: str, runs: list[dict], rows: list[dict], suffix: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return

    configs = sorted({r["config"] for r in runs})
    color_of = {c: STRATEGY_COLORS[i % len(STRATEGY_COLORS)] for i, c in enumerate(configs)}

    # Loss curves: color = strategy, line style = topology.
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for r in sorted(runs, key=lambda r: (r["config"], r["topology"])):
        steps = [x["step"] for x in r["records"]]
        loss = [x["loss_metrics/global_avg_loss"] for x in r["records"]]
        ax.plot(steps, loss, color=color_of[r["config"]], linestyle=TOPOLOGY_STYLE[r["topology"]], linewidth=2)
    _style_axes(ax)
    ax.set_xlabel("step", color=TEXT_2)
    ax.set_ylabel("training loss", color=TEXT_2)
    ax.set_title(f"Loss ({suffix}): same run on 1 node x 2 GPUs vs 2 nodes x 1 GPU", color=TEXT, loc="left", fontsize=11)
    handles = [Line2D([], [], color=color_of[c], linewidth=2, label=c) for c in configs]
    handles += [
        Line2D([], [], color=TEXT_2, linewidth=2, linestyle=TOPOLOGY_STYLE[t], label=TOPOLOGY_LABEL[t])
        for t in ("1n2g", "2n1g")
    ]
    ax.legend(handles=handles, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(root, f"loss_curves_{suffix}.png"))
    plt.close(fig)

    # Throughput: grouped bars, x = strategy, color = topology.
    by = {(r["config"], r["topology"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    width = 0.36
    for j, topo in enumerate(("1n2g", "2n1g")):
        xs, ys = [], []
        for i, cfg in enumerate(configs):
            if (cfg, topo) in by:
                xs.append(i + (j - 0.5) * (width + 0.02))
                ys.append(by[(cfg, topo)]["tps_per_gpu"])
        bars = ax.bar(xs, ys, width=width, color=TOPOLOGY_COLORS[topo], label=TOPOLOGY_LABEL[topo])
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y, f"{y:,.0f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    _style_axes(ax)
    ax.set_xticks(range(len(configs)), configs)
    ax.set_ylabel("tokens / s / GPU (steady state)", color=TEXT_2)
    ax.set_title(f"Throughput ({suffix}) by parallelism strategy and node topology", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(root, f"throughput_{suffix}.png"))
    plt.close(fig)


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "output"
    runs = load_runs(root)
    if not runs:
        sys.exit(f"No finished runs found under {root}")
    rows = [summarize(r) for r in runs]
    parity = loss_parity(runs)
    write_tables(root, rows, parity)
    for gpu_type in sorted({r["gpu_type"] for r in rows}):
        plot(
            root,
            [r for r in runs if r.get("gpu_type", "a100") == gpu_type],
            [r for r in rows if r["gpu_type"] == gpu_type],
            gpu_type,
        )
    print(open(os.path.join(root, "summary.md")).read())


if __name__ == "__main__":
    main()

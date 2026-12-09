"""Run benchmarks and update summary.csv."""

import argparse
import csv
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "Results" / "Bechmark_Dataset_29l_ob_spatial_WindowSamples_721"
COLUMNS = ["model", "status", "train_rows", "validation_mae", "validation_rmse",
           "validation_r2", "test_mae", "test_rmse", "test_r2"]
PATTERN = re.compile(
    r"^\s*(train|validation|test)\s*\|\s*RMSE=([-+.\deE]+)\s*\|\s*"
    r"MAE=([-+.\deE]+)\s*\|\s*R2=([-+.\deE]+)", re.MULTILINE,
)


def normalize(values):
    return [part.strip().removeprefix("benchmark_").removesuffix(".py")
            for value in values for part in value.split(",") if part.strip()]


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", help="Run only these models; omit for all")
    parser.add_argument("-x", "--exclude", action="append", default=[],
                        help="Exclude model; repeat or use comma-separated names")
    parser.add_argument("--list", action="store_true", help="List models and exit")
    return parser.parse_args()


def main():
    args = arguments()
    scripts = {path.stem.removeprefix("benchmark_"): path
               for path in sorted(HERE.glob("benchmark_*.py"))
               if path.stem not in {"benchmark_mlp_gnn", "benchmark_cgaf_gnn"}}
    if args.list:
        print("\n".join(scripts)); return
    requested, excluded = normalize(args.models), set(normalize(args.exclude))
    unknown = (set(requested) | excluded) - set(scripts)
    if unknown:
        raise SystemExit(f"Unknown models: {', '.join(sorted(unknown))}")
    selected = [name for name in (requested or list(scripts)) if name not in excluded]
    if not selected:
        raise SystemExit("No models selected")
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS / "summary.csv"
    rows = {}
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8-sig", newline="") as file:
            rows = {row["model"]: row for row in csv.DictReader(file)}

    for name in selected:
        result_name = {
            "fc_gnn_mlp": "mlp_fully_connected_gnn",
            "fc_gnn": "fully_connected_gnn",
            "cs_gnn": "correlation_gnn",
            "rs_gnn": "random_sparse_gnn",
            "mlp": "pytorch_mlp",
        }.get(name, name)
        directory = RESULTS / result_name; directory.mkdir(parents=True, exist_ok=True)
        print(f"\nRunning {name} ...", flush=True)
        process = subprocess.Popen([sys.executable, "-u", str(scripts[name])], cwd=HERE,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        lines = []
        for line in process.stdout:
            print(line, end="", flush=True); lines.append(line)
        return_code = process.wait()
        log = "".join(lines)
        (directory / "run.log").write_text(log, encoding="utf-8")
        found = {split: {"rmse": float(rmse), "mae": float(mae), "r2": float(r2)}
                 for split, rmse, mae, r2 in PATTERN.findall(log)}
        metrics_file = directory / "metrics.json"
        train_rows = ""
        if metrics_file.exists():
            try:
                train_rows = json.loads(metrics_file.read_text(encoding="utf-8"))["metadata"].get("train_rows", "")
            except (OSError, KeyError, json.JSONDecodeError):
                pass
        rows[name] = {
            "model": name, "status": "success" if return_code == 0 else "failed",
            "train_rows": train_rows,
            "validation_mae": found.get("validation", {}).get("mae", ""),
            "validation_rmse": found.get("validation", {}).get("rmse", ""),
            "validation_r2": found.get("validation", {}).get("r2", ""),
            "test_mae": found.get("test", {}).get("mae", ""),
            "test_rmse": found.get("test", {}).get("rmse", ""),
            "test_r2": found.get("test", {}).get("r2", ""),
        }
        with summary_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS); writer.writeheader()
            writer.writerows(rows[key] for key in sorted(rows))
        print(f"{name}: {rows[name]['status']}", flush=True)
    (RESULTS / "run_metadata.json").write_text(json.dumps({
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "python": sys.executable, "selected": selected,
    }, indent=2), encoding="utf-8")
    print(f"\nSummary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()

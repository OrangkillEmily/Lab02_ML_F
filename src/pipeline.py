import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from src.tracking import (
    create_run_id,
    initialize_progress,
    save_progress,
    update_run_status
)

ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = ROOT / "data" / "raw" / "customer_shopping_behavior.csv"
LOG_DIR = ROOT / "logs"
RESULT_DIR = ROOT / "progress_results"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"


def load_config():
    with open(ROOT / "config.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def run_module(module, stage, run_id, progress, log_file):
    started = time.time()

    tracking_info = {
        "PREPROCESSING": {
            "input": {
                "file": str(RAW_FILE)
            },
            "output": {
                "directory": str(ROOT / "data" / "processed"),
                "description": "Dữ liệu đã làm sạch và chia Train/Test"
            }
        },

        "TRAINING": {
            "input": {
                "directory": str(ROOT / "data" / "processed"),
                "config": str(ROOT / "config.yaml")
            },
            "output": {
                "directory": str(ROOT / "models"),
                "experiment_log": str(REPORT_DIR / "experiment_logs.csv")
            }
        },

        "EVALUATION": {
            "input": {
                "directory": str(ROOT / "data" / "processed"),
                "models": str(ROOT / "models")
            },
            "output": {
                "metrics": str(REPORT_DIR / "metrics_summary.csv"),
                "figures": str(ROOT / "docs" / "images")
            }
        }
    }

    info = tracking_info.get(stage, {})

    step = {
        "step": stage,
        "module": module,
        "status": "RUNNING",
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "input": info.get("input", {}),
        "output": info.get("output", {})
    }

    progress["steps"].append(step)
    save_progress(run_id, progress)

    print(f"\n{'=' * 72}\n{stage.upper()}\n{'=' * 72}", flush=True)

    env = os.environ.copy()
    env["LAB02_RUN_ID"] = run_id

    result = subprocess.run(
        [sys.executable, "-m", module],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    output = (result.stdout or "") + (result.stderr or "")

    with open(log_file, "a", encoding="utf-8") as file:
        file.write(f"\n\n{'=' * 24} {stage} {'=' * 24}\n{output}")

    print(output, end="", flush=True)

    step["duration_seconds"] = round(time.time() - started, 3)
    step["finished_at"] = datetime.now().isoformat(timespec="seconds")
    step["status"] = "SUCCESS" if result.returncode == 0 else "FAILED"
    step["return_code"] = result.returncode

    save_progress(run_id, progress)

    if result.returncode != 0:
        raise RuntimeError(f"Giai đoạn {stage} thất bại. Xem {log_file}")

    return output


def run_eda(run_id, progress, log_file):
    started = time.time()

    step = {
        "step": "EDA",
        "status": "RUNNING",
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "input": {
            "file": str(RAW_FILE)
        },
        "output": {}
    }

    progress["steps"].append(step)
    save_progress(run_id, progress)

    from src.eda import (
        load_data,
        basic_clean_for_eda,
        print_outlier_analysis,
        plot_outlier_boxplots,
        plot_correlation_heatmap,
        plot_top_selling_products,
        plot_timeseries_rolling_mean
    )

    df = basic_clean_for_eda(load_data(str(RAW_FILE)))

    out = FIGURE_DIR / run_id / "eda"
    out.mkdir(parents=True, exist_ok=True)

    print_outlier_analysis(df)
    plot_outlier_boxplots(df, str(out))
    plot_correlation_heatmap(df, str(out))
    plot_top_selling_products(df, str(out))
    plot_timeseries_rolling_mean(df, str(out))

    step.update(
        status="SUCCESS",
        duration_seconds=round(time.time() - started, 3),
        finished_at=datetime.now().isoformat(timespec="seconds"),
        output={
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "figures": [p.name for p in out.glob("*.png")]
        }
    )

    with open(log_file, "a", encoding="utf-8") as file:
        file.write(
            f"\nEDA completed: {len(df)} rows, "
            f"{len(df.columns)} columns\n"
        )

    save_progress(run_id, progress)


def snapshot_figures(run_id):
    source = ROOT / "docs" / "images"
    destination = FIGURE_DIR / run_id / "evaluation"

    destination.mkdir(parents=True, exist_ok=True)

    if source.exists():
        for image in source.glob("*.png"):
            shutil.copy2(image, destination / image.name)


def main():
    for folder in [LOG_DIR, RESULT_DIR, FIGURE_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

    run_id = create_run_id()
    log_file = LOG_DIR / f"pipeline_{run_id}.log"

    progress = initialize_progress(
        run_id,
        "Lab02 - Retail Spending Prediction"
    )

    save_progress(run_id, progress)

    print(f"LAB02 PIPELINE | Run_ID: {run_id}", flush=True)

    try:
        # 1. EDA
        run_eda(run_id, progress, log_file)

        # 2. PREPROCESSING
        run_module(
            "src.preprocess",
            "PREPROCESSING",
            run_id,
            progress,
            log_file
        )

        from src.visualize import create_preprocessing_figures
        create_preprocessing_figures(run_id)

        # 3. TRAINING
        run_module(
            "src.train",
            "TRAINING",
            run_id,
            progress,
            log_file
        )

        from src.visualize import create_training_figures
        create_training_figures(run_id)

        # 4. EVALUATION
        run_module(
            "src.evaluate",
            "EVALUATION",
            run_id,
            progress,
            log_file
        )

        snapshot_figures(run_id)

        # 5. REPORT
        update_run_status(progress, "SUCCESS")

        from src.report import generate_report
        report_paths = generate_report(run_id, progress)

        progress["reports"] = {
            k: str(v.relative_to(ROOT))
            for k, v in report_paths.items()
        }

        update_run_status(progress, "SUCCESS")

    except Exception as error:
        update_run_status(progress, "FAILED", error)

        with open(log_file, "a", encoding="utf-8") as file:
            file.write(f"\nPIPELINE ERROR: {error}\n")

        save_progress(run_id, progress)
        raise

    save_progress(run_id, progress)

    print(f"\nPIPELINE SUCCESS | Run_ID: {run_id}")
    print(f"Log: {log_file}")
    print(f"Progress: {RESULT_DIR / f'progress_{run_id}.json'}")


if __name__ == "__main__":
    main()

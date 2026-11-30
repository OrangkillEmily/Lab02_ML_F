import json
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "progress_results"


def create_run_id():
    return datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]


def initialize_progress(run_id, project_name):
    return {
        "run_id": run_id,
        "project": project_name,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "status": "RUNNING",
        "steps": []
    }


def save_progress(run_id, progress):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / f"progress_{run_id}.json"
    path.write_text(
        json.dumps(progress, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    return path


def update_run_status(progress, status, error=None):
    progress["status"] = status
    progress["finished_at"] = datetime.now().isoformat(timespec="seconds")
    if error is not None:
        progress["error"] = str(error)
    return progress

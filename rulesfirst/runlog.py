"""Run log: query, configuration, data snapshot, outputs, timestamps, config hash (spec 4.3 / 13)."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def write(run_dir, query, config, snapshot, data_cards, outputs, started):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-{cfg_hash[:8]}"
    rec = {
        "run_id": run_id, "query": query, "config": config, "config_hash": cfg_hash,
        "data_snapshot": snapshot, "data_cards": data_cards, "outputs": outputs,
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
        "rerun": "python3 -I run_note2.py <project_root>  (same raw files -> same snapshot -> same outputs)",
    }
    (run_dir / f"{run_id}.json").write_text(json.dumps(rec, indent=1, default=str))
    return run_id

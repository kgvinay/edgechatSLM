from __future__ import annotations

import hashlib
import json
from pathlib import Path

from edgechat.observability.logging import get_logger

logger = get_logger("edgechat.data.versioning")


class DatasetVersion:
    def __init__(self, dvc_repo_path: str):
        self.dvc_repo_path = Path(dvc_repo_path)

    def track(self, data_dir: str, message: str = "") -> None:
        data_path = Path(data_dir)
        metadata = self._compute_metadata(data_path)
        metadata_path = data_path / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info("dataset_versioned", hash=metadata["hash"], samples=metadata["sample_count"], message=message)

    def _compute_metadata(self, data_path: Path) -> dict:
        files = sorted(data_path.glob("shard-*.json"))
        sample_count = 0
        sha = hashlib.sha256()
        for fp in files:
            content = fp.read_bytes()
            sha.update(content)
            with open(fp) as f:
                data = json.load(f)
                sample_count += len(data)

        return {
            "hash": sha.hexdigest()[:16],
            "sample_count": sample_count,
            "shard_count": len(files),
            "files": [f.name for f in files],
        }

    def push(self, data_dir: str, remote: str | None = None) -> None:
        logger.info("dataset_push_started", data_dir=data_dir, remote=remote)
        try:
            import subprocess
            subprocess.run(["dvc", "add", data_dir], check=True, capture_output=True)
            if remote:
                subprocess.run(["dvc", "push", "-r", remote], check=True, capture_output=True)
            logger.info("dataset_push_completed")
        except FileNotFoundError:
            logger.warning("dvc_not_installed")
        except Exception as e:
            logger.error("dataset_push_failed", error=str(e))

"""Download the configured Waymo Open Dataset v2 parquet components from GCS."""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..config import Config
from ..utils import enabled_tasks, get_logger

log = get_logger(__name__)


def _run(args: list[str]) -> str:
    result = subprocess.run(args, check=True, text=True, capture_output=True)
    return result.stdout


def _list_objects(tool: str, prefix: str) -> list[str]:
    if tool == "gsutil":
        command = ["gsutil", "ls", prefix.rstrip("/") + "/*.parquet"]
    elif tool == "gcloud":
        command = ["gcloud", "storage", "ls", prefix.rstrip("/") + "/*.parquet"]
    else:
        raise ValueError(f"Unsupported dataset.download.tool {tool!r}; use 'gsutil' or 'gcloud'.")
    try:
        return [line.strip() for line in _run(command).splitlines() if line.strip().endswith(".parquet")]
    except subprocess.CalledProcessError as exc:
        # An empty component prefix is normal in some splits; surface other failures clearly.
        if exc.returncode == 1 and not (exc.stderr or "").strip():
            return []
        raise RuntimeError(
            f"Could not list {prefix}. Confirm gcloud/gsutil is installed, authenticated, and "
            "your Google account has Waymo Open Dataset access."
        ) from exc


def _components(cfg: Config) -> list[str]:
    configured = cfg.dataset.download.components
    if configured:
        return [str(component) for component in configured]
    tasks = enabled_tasks(cfg)
    result: list[str] = []
    if tasks["detection"]:
        result.extend(["camera_image", "camera_box"])
    if tasks["lane"]:
        result.extend(["camera_image", "camera_segmentation"])
    return list(dict.fromkeys(result))


def run_download(cfg: Config) -> dict[str, list[str]]:
    """Choose reproducible segments present in all requested components and fetch them."""
    tool = str(cfg.dataset.download.tool)
    bucket = str(cfg.dataset.gcs_bucket).rstrip("/")
    raw_root = cfg.path("paths.raw_dir")
    components = _components(cfg)
    if not components:
        log.info("No enabled tasks/components; skipping dataset download")
        return {}

    downloaded: dict[str, list[str]] = {}
    for split_key, split_folder in cfg.dataset.splits.items():
        available: dict[str, dict[str, str]] = {}
        for component in components:
            prefix = f"{bucket}/{split_folder}/{component}"
            urls = _list_objects(tool, prefix)
            available[component] = {Path(url).stem: url for url in urls}
        common = set.intersection(*(set(items) for items in available.values())) if available else set()
        ordered = sorted(common)
        maximum = cfg.dataset.download.max_segments.get(split_key)
        if maximum is not None:
            ordered = ordered[: int(maximum)]
        if not ordered:
            raise RuntimeError(
                f"No segments containing all requested components {components} were found in "
                f"the {split_folder!r} split. Check bucket access and component availability."
            )

        downloaded[split_key] = ordered
        for component in components:
            destination = raw_root / str(split_folder) / component
            destination.mkdir(parents=True, exist_ok=True)
            pending = [
                available[component][segment]
                for segment in ordered
                if not (destination / f"{segment}.parquet").exists()
            ]
            if not pending:
                log.info("%s/%s: all %d files already exist", split_folder, component, len(ordered))
                continue
            if tool == "gsutil":
                command = (["gsutil", "-m"] if cfg.dataset.download.parallel else ["gsutil"])
                command += ["cp", *pending, str(destination) + "/"]
            else:
                command = ["gcloud", "storage", "cp", *pending, str(destination) + "/"]
            log.info("Downloading %d %s parquet file(s) for %s", len(pending), component, split_folder)
            subprocess.run(command, check=True)
    return downloaded

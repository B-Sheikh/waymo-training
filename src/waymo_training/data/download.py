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
    """Choose reproducible labeled segments per task and fetch their component union."""
    tool = str(cfg.dataset.download.tool)
    bucket = str(cfg.dataset.gcs_bucket).rstrip("/")
    raw_root = cfg.path("paths.raw_dir")
    explicit_components = cfg.dataset.download.components
    tasks = enabled_tasks(cfg)
    if explicit_components:
        component_groups = {"configured": [str(component) for component in explicit_components]}
    else:
        component_groups = {}
        if tasks["detection"]:
            component_groups["detection"] = ["camera_image", "camera_box"]
        if tasks["lane"]:
            component_groups["lane"] = ["camera_image", "camera_segmentation"]
    if not component_groups:
        log.info("No enabled tasks/components; skipping dataset download")
        return {}

    downloaded: dict[str, list[str]] = {}
    for split_key, split_folder in cfg.dataset.splits.items():
        available: dict[str, dict[str, str]] = {}
        components = list(dict.fromkeys(component for group in component_groups.values() for component in group))
        for component in components:
            prefix = f"{bucket}/{split_folder}/{component}"
            urls = _list_objects(tool, prefix)
            available[component] = {Path(url).stem: url for url in urls}
        maximum = cfg.dataset.download.max_segments.get(split_key)
        selected: dict[str, set[str]] = {}
        for task, required in component_groups.items():
            common = set.intersection(*(set(available[c]) for c in required))
            ordered = sorted(common)
            if maximum is not None:
                ordered = ordered[: int(maximum)]
            if not ordered:
                raise RuntimeError(
                    f"No {task} segments containing {required} were found in the {split_folder!r} split. "
                    "Check bucket access and component availability."
                )
            selected[task] = set(ordered)
            downloaded[f"{split_key}_{task}"] = ordered

        component_segments: dict[str, set[str]] = {component: set() for component in components}
        for task, required in component_groups.items():
            for component in required:
                component_segments[component].update(selected[task])

        for component in components:
            destination = raw_root / str(split_folder) / component
            destination.mkdir(parents=True, exist_ok=True)
            pending = [
                available[component][segment]
                for segment in sorted(component_segments[component])
                if not (destination / f"{segment}.parquet").exists()
            ]
            if not pending:
                log.info(
                    "%s/%s: all %d files already exist",
                    split_folder,
                    component,
                    len(component_segments[component]),
                )
                continue
            # Keep argv lengths bounded when the user requests every segment.
            for start in range(0, len(pending), 100):
                batch = pending[start : start + 100]
                if tool == "gsutil":
                    command = (["gsutil", "-m"] if cfg.dataset.download.parallel else ["gsutil"])
                    command += ["cp", *batch, str(destination) + "/"]
                else:
                    command = ["gcloud", "storage", "cp", *batch, str(destination) + "/"]
                log.info(
                    "Downloading %d %s parquet file(s) for %s",
                    len(batch),
                    component,
                    split_folder,
                )
                subprocess.run(command, check=True)
    return downloaded

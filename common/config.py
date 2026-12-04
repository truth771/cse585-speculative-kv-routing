"""Config loading shared by deploy, proxy, replayer and analysis.

One YAML file (deploy/config.yaml) drives everything. Sweeps override single
keys on the command line with dotted paths: ``--set replay.latency_scale=0.5``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "deploy" / "config.yaml"
VERSIONS_LOCK = REPO_ROOT / "deploy" / "versions.lock"

# Response header the proxy sets to say where a request ran (e.g. "P>D").
ROUTE_HEADER = "x-agentic-route"


def read_model_pin(path: Path = VERSIONS_LOCK) -> tuple[str, str]:
    """Return the model repository and revision from the versions lock.

    Args:
        path: The lock containing a ``model: <repo_id>@<revision>`` entry.

    Returns:
        The repository ID and revision as a pair.

    Raises:
        ValueError: If the model entry is missing or malformed.
    """
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("model:"):
            repo_id, sep, revision = line.removeprefix("model:").strip().partition("@")
            if not sep or not repo_id or not revision:
                raise ValueError(f"malformed model pin in {path}: {line!r}")
            return repo_id, revision
    raise ValueError(f"no model pin in {path}")


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML configuration, using an empty mapping for an empty file."""
    with open(path) as f:
        data = yaml.safe_load(f)
    return data or {}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with nested mappings merged and other values replaced."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_dotted(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    """Set a dotted configuration key, replacing non-mapping parents as needed."""
    keys = dotted.split(".")
    node = cfg
    for key in keys[:-1]:
        if not isinstance(node.get(key), dict):
            node[key] = {}
        node = node[key]
    node[keys[-1]] = value


def get_dotted(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    """Look up a dotted configuration key or return its fallback value."""
    node: Any = cfg
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``key.path=value`` overrides; values are parsed as YAML scalars."""
    out = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key.path=value, got {item!r}")
        key, raw = item.split("=", 1)
        set_dotted(out, key.strip(), yaml.safe_load(raw))
    return out


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load the settings, apply overrides, and resolve the pinned model."""
    return resolve(apply_overrides(load_yaml(path or DEFAULT_CONFIG), overrides))


def resolve(cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply the model lock and validate the model identity in resolved configs."""
    out = copy.deepcopy(cfg)
    model = out.get("model")
    if not isinstance(model, dict):
        raise ValueError("configuration must contain a model mapping")
    name, revision = read_model_pin()
    for key, value in (("name", name), ("revision", revision)):
        if model.setdefault(key, value) != value:
            raise ValueError(f"model.{key} must match {VERSIONS_LOCK.name}")
    return out


def deployment_instances(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Instances of the active deployment (cfg['deployment'])."""
    name = cfg.get("deployment")
    deps = cfg.get("deployments", {})
    if name not in deps:
        raise KeyError(f"deployment {name!r} not in deployments: {sorted(deps)}")
    return deps[name]["instances"]


def instance_host(cfg: dict[str, Any], inst: dict[str, Any]) -> str:
    """Resolve a worker-specific host, falling back to the deployment host."""
    return inst.get("host") or cfg.get("network", {}).get("host", "127.0.0.1")


def instance_url(cfg: dict[str, Any], inst: dict[str, Any]) -> str:
    """Build the worker's HTTP base URL from its resolved host and port."""
    return f"http://{instance_host(cfg, inst)}:{inst['port']}"


def proxy_url(cfg: dict[str, Any]) -> str:
    """Return the proxy's HTTP base URL."""
    proxy = cfg["proxy"]
    return f"http://{proxy.get('host', '127.0.0.1')}:{proxy['port']}"


def resolve_path(p: str | Path | None) -> Path | None:
    """Relative paths in the config are relative to the repo root."""
    if p is None:
        return None
    path = Path(p).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def resolve_runs_dir(cfg: dict[str, Any]) -> Path:
    """Return the run output directory, defaulting to the repository's runs directory.

    Raises:
        ValueError: If the configuration explicitly sets the run directory to null.
    """
    path = resolve_path(get_dotted(cfg, "paths.runs_dir", "runs"))
    if path is None:
        raise ValueError("paths.runs_dir must be a path")
    return path

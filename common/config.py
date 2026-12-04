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

# Response header the proxy sets to say where a request ran (e.g. "P>D").
ROUTE_HEADER = "x-agentic-route"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        data = yaml.safe_load(f)
    return data or {}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_dotted(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for key in keys[:-1]:
        if not isinstance(node.get(key), dict):
            node[key] = {}
        node = node[key]
    node[keys[-1]] = value


def get_dotted(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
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
    """Load, apply overrides, resolve the model profile. Overrides of
    ``model.*`` apply after the profile is resolved, so they win over it."""
    overrides = list(overrides or [])
    late = [o for o in overrides if o.strip().startswith("model.")]
    early = [o for o in overrides if o not in late]
    cfg = resolve(apply_overrides(load_yaml(path or DEFAULT_CONFIG), early))
    return apply_overrides(cfg, late)


def resolve(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fill derived fields: the active model profile becomes ``cfg['model']``.
    A config that already has a resolved ``model`` for its profile (a run's
    saved config.yaml) keeps it, including any ``model.*`` overrides."""
    out = copy.deepcopy(cfg)
    profiles = out.get("models", {})
    profile = out.get("profile")
    if isinstance(out.get("model"), dict) and out["model"].get("profile") == profile:
        return out
    if profile is not None:
        if profile not in profiles:
            raise KeyError(f"profile {profile!r} not in models: {sorted(profiles)}")
        out["model"] = copy.deepcopy(profiles[profile])
        out["model"]["profile"] = profile
    return out


def deployment_instances(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Instances of the active deployment (cfg['deployment'])."""
    name = cfg.get("deployment")
    deps = cfg.get("deployments", {})
    if name not in deps:
        raise KeyError(f"deployment {name!r} not in deployments: {sorted(deps)}")
    return deps[name]["instances"]


def instance_host(cfg: dict[str, Any], inst: dict[str, Any]) -> str:
    return inst.get("host") or cfg.get("network", {}).get("host", "127.0.0.1")


def instance_url(cfg: dict[str, Any], inst: dict[str, Any]) -> str:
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


def require_path(p: str | Path | None, *, key: str) -> Path:
    """Resolve a required config path, naming the missing key on error."""
    path = resolve_path(p)
    if path is None:
        raise ValueError(f"{key} must be set")
    return path

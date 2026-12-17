"""Config loading shared by deploy, proxy, replayer, bench and analysis.

One YAML file (deploy/config.yaml) holds the shared settings. An environment
overlay, ``deploy/env/NAME.yaml`` selected with ``--env NAME``, is merged over
it before command-line ``--set`` overrides. Overlays hold machine-specific GPUs,
ports, per-instance memory settings and paths. The resolved configuration
records the overlay name under ``env``, so a saved run configuration reloads
without the overlay.

Sweeps override single keys with dotted paths: ``--set replay.latency_scale=0.5``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "deploy" / "config.yaml"
ENV_DIR = REPO_ROOT / "deploy" / "env"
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
    """Read a YAML configuration, using an empty mapping for an empty file.

    Args:
        path: Path to the file.

    Returns:
        Result of load yaml.
    """
    with open(path) as f:
        data = yaml.safe_load(f)
    return data or {}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with nested mappings merged and other values replaced.

    Args:
        base: Base.
        override: Override.

    Returns:
        Result of deep merge.
    """
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_dotted(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    """Set a dotted configuration key, replacing non-mapping parents as needed.

    Args:
        cfg: Deployment configuration.
        dotted: Dotted.
        value: Value to validate.
    """
    keys = dotted.split(".")
    node = cfg
    for key in keys[:-1]:
        if not isinstance(node.get(key), dict):
            node[key] = {}
        node = node[key]
    node[keys[-1]] = value


def get_dotted(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    """Look up a dotted configuration key or return its fallback value.

    Args:
        cfg: Deployment configuration.
        dotted: Dotted.
        default: Default.

    Returns:
        Result of get dotted.
    """
    node: Any = cfg
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``key.path=value`` overrides; values are parsed as YAML scalars.

    Args:
        cfg: Deployment configuration.
        overrides: Config overrides.

    Returns:
        Result of apply overrides.

    Raises:
        ValueError: If the operation fails.
    """
    out = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key.path=value, got {item!r}")
        key, raw = item.split("=", 1)
        set_dotted(out, key.strip(), yaml.safe_load(raw))
    return out


def env_names() -> list[str]:
    """Return the environment overlays shipped in ``deploy/env``.

    Returns:
        Result of env names.
    """
    return sorted(path.stem for path in ENV_DIR.glob("*.yaml"))


def load_env_overlay(name: str) -> dict[str, Any]:
    """Read one environment overlay by name.

    Args:
        name: Object name.

    Returns:
        Result of load env overlay.

    Raises:
        ValueError: If no overlay of that name exists.
    """
    path = ENV_DIR / f"{name}.yaml"
    if not path.is_file():
        raise ValueError(f"unknown environment {name!r}; available: {env_names()}")
    return load_yaml(path)


def load_config(
    path: str | Path | None = None, overrides: list[str] | None = None, env: str | None = None
) -> dict[str, Any]:
    """Load the settings, merge an environment overlay, apply overrides, and resolve the model.

    Args:
        path: Base configuration, defaulting to ``deploy/config.yaml``.
        overrides: ``key.path=value`` overrides applied after the overlay.
        env: Overlay name under ``deploy/env``, or None for no overlay.

    Returns:
        The resolved configuration, with ``env`` set when an overlay was applied.
    """
    cfg = load_yaml(path or DEFAULT_CONFIG)
    if env is not None:
        cfg = deep_merge(cfg, load_env_overlay(env))
        cfg["env"] = env
    return resolve(apply_overrides(cfg, overrides))


def resolve(cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply the model lock and validate the model identity in resolved configs.

    Args:
        cfg: Deployment configuration.

    Returns:
        Result of resolve.

    Raises:
        ValueError: If the operation fails.
    """
    out = copy.deepcopy(cfg)
    model = out.get("model")
    if not isinstance(model, dict):
        raise ValueError("configuration must contain a model mapping")
    name, revision = read_model_pin()
    for key, value in (("name", name), ("revision", revision)):
        if model.setdefault(key, value) != value:
            raise ValueError(f"model.{key} must match {VERSIONS_LOCK.name}")

    for deployment in (out.get("deployments") or {}).values():
        for inst in (deployment.get("instances") or {}).values():
            instance_serve_args(out, inst)
    return out


# Settings that must stay identical on every worker: the proxy reads the block
# size, and per-instance flags must not change the served model.
_SHARED_SERVE_ARGS = frozenset({"block-size", "model", "revision", "tokenizer", "tokenizer-revision"})


def instance_serve_args(cfg: dict[str, Any], inst: dict[str, Any]) -> dict[str, Any]:
    """Return ``vllm.serve_args`` with the instance's ``serve_args`` merged over it.

    Args:
        cfg: Configuration with an optional ``vllm.serve_args`` mapping.
        inst: Deployment instance with an optional ``serve_args`` mapping.

    Returns:
        A new mapping of flag names (without dashes) to values.

    Raises:
        ValueError: If either mapping is malformed or the instance overrides a
                    shared setting such as the block size.
    """
    base = (cfg.get("vllm") or {}).get("serve_args") or {}
    local = inst.get("serve_args") or {}
    if not isinstance(base, dict) or not isinstance(local, dict):
        raise ValueError("serve_args must be mappings")

    shared = sorted(key for key in local if str(key).replace("_", "-") in _SHARED_SERVE_ARGS)
    if shared:
        raise ValueError(f"instance serve_args cannot override shared settings: {shared}")
    return {**base, **local}


def deployment_instances(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Instances of the active deployment (cfg['deployment']).

    Args:
        cfg: Deployment configuration.

    Returns:
        Result of deployment instances.

    Raises:
        KeyError: If the operation fails.
    """
    name = cfg.get("deployment")
    deps = cfg.get("deployments", {})
    if name not in deps:
        raise KeyError(f"deployment {name!r} not in deployments: {sorted(deps)}")
    return deps[name]["instances"]


def pd_worker_names(instances: dict[str, dict[str, Any]]) -> tuple[str, list[str]]:
    """Validate P/D roles and return the prefill name and ordered decode names.

    Args:
        instances: Instances.

    Returns:
        Result of pd worker names.

    Raises:
        ValueError: If the operation fails.
    """
    prefill = [name for name, inst in instances.items() if inst.get("kv_role") == "kv_producer"]
    decode = [name for name, inst in instances.items() if inst.get("kv_role") == "kv_consumer"]
    if len(prefill) != 1 or not decode or len(instances) != len(decode) + 1:
        raise ValueError("P/D requires exactly one kv_producer and at least one kv_consumer")
    return prefill[0], decode


def instance_host(cfg: dict[str, Any], inst: dict[str, Any]) -> str:
    """Resolve a worker-specific host, falling back to the deployment host.

    Args:
        cfg: Deployment configuration.
        inst: Inst.

    Returns:
        Result of instance host.
    """
    return inst.get("host") or cfg.get("network", {}).get("host", "127.0.0.1")


def instance_url(cfg: dict[str, Any], inst: dict[str, Any]) -> str:
    """Build the worker's HTTP base URL from its resolved host and port.

    Args:
        cfg: Deployment configuration.
        inst: Inst.

    Returns:
        Result of instance url.
    """
    return f"http://{instance_host(cfg, inst)}:{inst['port']}"


def proxy_url(cfg: dict[str, Any]) -> str:
    """Return the proxy's HTTP base URL.

    Args:
        cfg: Deployment configuration.

    Returns:
        Result of proxy url.
    """
    proxy = cfg["proxy"]
    return f"http://{proxy.get('host', '127.0.0.1')}:{proxy['port']}"


def resolve_path(p: str | Path | None) -> Path | None:
    """Relative paths in the config are relative to the repo root.

    Args:
        p: P.

    Returns:
        Result of resolve path.
    """
    if p is None:
        return None
    path = Path(p).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def resolve_runs_dir(cfg: dict[str, Any]) -> Path:
    """Return the run output directory, defaulting to the repository's runs directory.

    Args:
        cfg: Deployment configuration.

    Returns:
        Result of resolve runs dir.

    Raises:
        ValueError: If the configuration explicitly sets the run directory to null.
    """
    path = resolve_path(get_dotted(cfg, "paths.runs_dir", "runs"))
    if path is None:
        raise ValueError("paths.runs_dir must be a path")
    return path

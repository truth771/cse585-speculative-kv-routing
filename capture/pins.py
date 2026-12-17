"""Resolve, fetch, and verify pinned inputs for capture.

The project's serving lock owns the model revision and serving versions.
The capture pins own upstream dataset, searcher, and snippet tokenizer
revisions. Fetch records local paths and digests in ``inputs.json``. Verify
checks that inventory against the checked-in pins and local bytes before the
runner or sandbox builder uses it. Decrypted queries stay in private storage.

Run ``python -m capture.pins {resolve,fetch,verify}``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import HfApi, RepoFile, snapshot_download

from common.util import sha256_file
from deploy.capture_env import read_lock, read_model_pin

PIN_FILE = Path(__file__).with_name("pins.yaml")
DEFAULT_ROOT = Path("/root/cse585-traces/runs")
TOKENIZER_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "*.jinja"]


def load_pins() -> dict[str, Any]:
    """Return the capture pins augmented with the model and serving version.

    Returns:
        The pins recorded with a run, excluding the separately checked input
        digests from ``pins.yaml``.
    """
    pins = yaml.safe_load(PIN_FILE.read_text())
    pins.pop("input_sha256", None)
    model, revision = read_model_pin()
    pins["model"] = {"repo": model, "revision": revision}
    pins["vllm_version"] = read_lock()["vllm"]
    return pins


def input_root(capture_root: Path | None = None) -> Path:
    """Return the private inputs directory under the capture root.

    Args:
        capture_root: Explicit root, or None to use ``CAPTURE_ROOT`` or the host default.

    Returns:
        The inputs path, without creating it.
    """
    return (capture_root or Path(os.environ.get("CAPTURE_ROOT", DEFAULT_ROOT))) / "inputs"


def _snapshot(pin: dict[str, str], kind: str, pattern: list[str]) -> Path:
    """Snapshot.

    Args:
        pin: Pin.
        kind: Kind.
        pattern: Pattern.

    Returns:
        The computed result.
    """
    return Path(
        snapshot_download(
            pin["repo"],
            revision=pin["revision"],
            repo_type=kind,
            allow_patterns=pattern,
            max_workers=3,
        )
    )


def _inventory(path: Path) -> dict[str, str]:
    """Inventory.

    Args:
        path: Path.

    Returns:
        The computed result.
    """
    return {str(file.relative_to(path)): sha256_file(file) for file in sorted(path.rglob("*")) if file.is_file()}


def _verify_upstream(path: Path, pin: dict[str, str], inventory: dict[str, str]) -> None:
    """Verify upstream.

    Args:
        path: Path.
        pin: Pin.
        inventory: Inventory.

    Raises:
        ValueError: Raised when this operation fails.
    """
    entries = HfApi().list_repo_tree(pin["repo"], repo_type="dataset", revision=pin["revision"], recursive=True)
    for entry in entries:
        if not isinstance(entry, RepoFile) or entry.path not in inventory:
            continue
        if entry.lfs:
            valid = inventory[entry.path] == entry.lfs.sha256

        else:
            # The Hub identifies non-LFS files by their Git blob hash.

            payload = (path / entry.path).read_bytes()
            valid = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest() == entry.blob_id

        if not valid:
            raise ValueError(f"upstream digest mismatch for {entry.path}")


def _verify_code_checkout(path: Path, pin: dict[str, str]) -> None:
    """Verify code checkout.

    Args:
        path: Path.
        pin: Pin.

    Raises:
        ValueError: Raised when this operation fails.
    """
    git = ["git", "-C", str(path)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    # Ignored files can affect execution too: the retrieval build copies the searcher tree.
    dirty = subprocess.check_output(
        [*git, "status", "--porcelain", "--untracked-files=all", "--ignored"],
        text=True,
    ).strip()

    if revision != pin["revision"] or dirty:
        raise ValueError("BrowseComp-Plus checkout differs from the pin")


def _decrypt_queries(code: Path, snapshot: Path, queries: Path) -> None:
    """Write all BrowseComp-Plus query rows using the already verified checkout.

    Args:
        code: Code.
        snapshot: Snapshot.
        queries: Queries.
    """
    from runpy import run_path

    from datasets import load_dataset

    decrypt = run_path(str(code / "scripts_build_index/decrypt_dataset.py"))
    shards = sorted(str(path) for path in snapshot.glob("data/test-*.parquet"))
    tmp = queries.with_suffix(".tmp")

    with tmp.open("w", encoding="utf-8") as out:
        for row in load_dataset("parquet", data_files=shards, split="train"):
            result = decrypt["transform_decrypt"](row, decrypt["DEFAULT_CANARY"], {"query_id"})
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
    tmp.replace(queries)


def fetch(root: Path) -> dict[str, Any]:
    """Fetch pinned inputs, decrypt queries upstream, and record their digests.

    Args:
        root: Private host directory for the input inventory and decrypted data.

    Returns:
        Input locations, revisions and per-file hashes used by the runner.
    """
    _fetch(root, load_pins())
    return verify(root)


def _fetch(root: Path, pins: dict[str, Any]) -> dict[str, Any]:
    """Fetch.

    Args:
        root: Root.
        pins: Pins.

    Returns:
        The computed result.
    """
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    code = root / "BrowseComp-Plus"
    if not code.exists():
        subprocess.run(["git", "clone", pins["browsecomp_code"]["repo"], str(code)], check=True)
    subprocess.run(["git", "-C", str(code), "checkout", "--detach", pins["browsecomp_code"]["revision"]], check=True)

    paths = {
        "model": _snapshot(
            pins["model"],
            "model",
            TOKENIZER_FILES + ["*.safetensors", "*.safetensors.index.json", "generation_config.json"],
        ),
    }
    paths["snippet_tokenizer"] = _snapshot(pins["snippet_tokenizer"], "model", TOKENIZER_FILES)

    paths["swebench"] = _snapshot(pins["swebench"], "dataset", ["data/test-*.parquet"])
    paths["browsecomp"] = _snapshot(pins["browsecomp"], "dataset", ["data/test-*.parquet"])
    paths["index"] = _snapshot(pins["index"], "dataset", ["bm25/*"])
    inventories = {name: _inventory(path) for name, path in paths.items()}
    for name in ("swebench", "browsecomp", "index"):
        _verify_upstream(paths[name], pins[name], inventories[name])

    # The next phase executes code from this checkout.

    _verify_code_checkout(code, pins["browsecomp_code"])

    queries = root / "queries.jsonl"

    _decrypt_queries(code, paths["browsecomp"], queries)
    inputs = {
        "pins": pins,
        "paths": {name: str(path) for name, path in paths.items()} | {"code": str(code), "queries": str(queries)},
        "sha256": inventories | {"queries": sha256_file(queries)},
    }
    path = root / "inputs.json"
    tmp = path.with_suffix(".tmp")

    tmp.write_text(json.dumps(inputs, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
    return inputs


def verify(root: Path) -> dict[str, Any]:
    """Verify the fetched inventory, package pins and loaded chat template.

    Check the recorded query and index digests against ``pins.yaml`` and
    verify that all recorded inputs still match the local files.

    Args:
        root: Private host directory containing the fetched inventory.

    Returns:
        The verified inventory and input locations.

    Raises:
        ValueError: If any local artifact or installed version differs from its pin.
    """
    from transformers import AutoTokenizer

    inputs = json.loads((root / "inputs.json").read_text())
    pins = load_pins()
    if inputs["pins"] != pins:
        raise ValueError("capture pins changed since fetch")
    expected = yaml.safe_load(PIN_FILE.read_text())["input_sha256"]
    if any(inputs["sha256"][name] != digest for name, digest in expected.items()):
        raise ValueError("capture input inventory differs from pinned dataset or index digests")

    paths = {name: Path(value) for name, value in inputs["paths"].items()}
    for name, inventory in inputs["sha256"].items():
        actual = sha256_file(paths[name]) if name == "queries" else _inventory(paths[name])
        if not actual or actual != inventory:
            raise ValueError(f"capture input {name} failed digest verification")
    _verify_code_checkout(paths["code"], pins["browsecomp_code"])

    for package, version in {"mini-swe-agent": pins["harness"], "vllm": pins["vllm_version"]}.items():
        if metadata.version(package) != version:
            raise ValueError(f"{package} differs from its locked version {version}")
    tokenizer = AutoTokenizer.from_pretrained(paths["model"], local_files_only=True)
    template = tokenizer.chat_template if tokenizer is not None else None

    if not isinstance(template, str) or hashlib.sha256(template.encode()).hexdigest() != pins["chat_template_sha256"]:
        raise ValueError("Qwen3 chat template hash differs from the pin")
    return inputs


def main() -> None:
    """Resolve registry revisions or manage the local input inventory."""
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("resolve", "fetch", "verify"))
    args = parser.parse_args()

    if args.command == "resolve":
        pins = load_pins()

        api = HfApi()

        for name in ("swebench", "browsecomp", "index"):
            pins[name]["revision"] = api.dataset_info(pins[name]["repo"]).sha

        pins["snippet_tokenizer"]["revision"] = api.model_info(pins["snippet_tokenizer"]["repo"]).sha

        inputs = _fetch(input_root(), pins)

        pins.pop("model")
        pins.pop("vllm_version")
        pins["input_sha256"] = {name: inputs["sha256"][name] for name in ("queries", "index")}
        PIN_FILE.write_text(yaml.safe_dump(pins, sort_keys=False))
        verify(input_root())

    else:
        inputs = fetch(input_root()) if args.command == "fetch" else verify(input_root())

        print(json.dumps(inputs, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

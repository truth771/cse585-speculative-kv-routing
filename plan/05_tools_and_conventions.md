# Tools and conventions

This document covers project conventions, the `uv` Python runtime, and access rules for the 4090 host (`agent-box`).

## Code and documentation conventions

[`AGENTS.md`](../AGENTS.md) sets the principles for design, contracts, comments and writing. This section fixes the concrete Python style that applies them.

### Formatting, linting and type checking

- `ruff format` formats and `ruff check` lints. `ruff` is in the `dev` dependency group. The configuration lives in `pyproject.toml` under `[tool.ruff]`:
  - `line-length = 120`;
  - `target-version = "py312"`;
  - lint rules `E`, `F`, `W`, `D`, `I`, `B`, `UP`, `C90` and `PLR0915`;
  - `D105` and `D107` are ignored, because constructor arguments are documented on the class;
  - `[tool.ruff.lint.pydocstyle] convention = "google"`.
- Tests ignore `D103` only. A test name states the behavior, so the function docstring is optional. Module and class docstrings still apply.
- `pydoclint` checks Google docstrings on maintained code outside `tests/`. Argument types stay in the signature, and class attributes are documented under `Attributes:`.
- `interrogate` requires a docstring on every definition outside `tests/`, including private and nested functions. `__init__`, other magic methods, overloaded functions and setters are exempt. The fail-under is 100.
- Run `uv run --locked python -m scripts.check_density PATH ...` to flag code blocks that run for more than 8 lines or 400 non-whitespace characters without a blank line. Import-only blocks are exempt, and a single statement is limited only by the character count.
- Run `uv run --locked --group capture ty check` from the repository root to type-check the project, including the optional capture modules. [ty](https://docs.astral.sh/ty/) uses the project `.venv` and is in the `dev` dependency group.
- Every module starts with `from __future__ import annotations`.
- Every public function, method and dataclass field has a type hint. Use built-in generics and unions: `list[int]`, `dict[str, Any]`, `X | None`.
- Names carry their unit as a suffix: `_s`, `_ms`, `_tokens`, `_bytes`. Examples are `wait_s` and `prefix_tokens`.

### Repository style review

Run `uv run --locked python -m scripts.check_style` from the repository root.
The command checks tracked and non-ignored new files. It skips vendored upstream code, extracted reference papers, binary assets, and the generated `uv.lock`.
Pass repository-relative paths to narrow the review. Repeat `--only` to select multiple checks.

| Check | What it reports |
|---|---|
| `--only format` | Ruff lint and formatting diagnostics for Python, including the sandbox's extensionless Python tools. Trailing whitespace and missing final newlines in other maintained text files. |
| `--only layout` | Dense blocks in Python, configuration and shell files, including the character and line limits from `scripts.check_density`. Also checks for top-level Python test functions outside `tests/`. |
| `--only writing` | Comment conventions, Google docstring section order, decorative Markdown list markers, and long paragraphs and sentences. |
| `--only code` | Missing annotations on public Python functions and methods, and literal paths inside specific home directories. |

The command exits with status 1 when it reports findings. Review layout, readability, and path findings in context. A threshold marks a place to review.

Use the full guide during code review. Check that components have clear responsibilities, validation lives at the boundary, and resources are available in each supported environment. Check that docs describe current contracts in one place and comments explain reasons or constraints. [Development and documentation guide](../AGENTS.md)

### Docstrings

Docstrings use the Google style. Code inside a docstring uses double backticks, as in ``` ``kv_transfer_params`` ```.

**Module docstring.** Every module has one.

- The first line states what the module owns, in one sentence.
- The following paragraphs state its contract, its invariants and how it interacts with other components.
- A module with a `__main__` entry point ends with its command line, as in ``` ``python -m proxy.server --policy reactive`` ```.

**Function and method docstrings.** Every public function and method has one. A private function (`_name`) has one only when its logic is not obvious.

- The summary line is one imperative sentence that ends with a period.
- An optional description follows a blank line.
- Sections follow in this order, and empty sections are omitted:
  - `Args:`
  - `Returns:` or `Yields:`
  - `Raises:`
  - `Example:`
- `Args` describes meaning, units and valid ranges. It does not repeat the type hint.
- A function at a boundary states what it validates and what its result guarantees.

**Class docstrings.** They state what an instance represents and its invariants. Dataclasses and configuration classes list public fields under `Attributes:`.

The proxy cost module's `CostModel.final_thresholds` documents units, return values and validation. [Proxy cost module](../proxy/cost.py)

### Comments

- A comment explains a reason, a constraint or non-obvious logic. It never restates the code.
- Write comments as full sentences on their own line above the code they describe. Inline comments are limited to short qualifiers, such as units.
- Code that implements an equation or rule from a plan names it, as in `# 01_math_model.md section 7.1: L*(b, m_h, m_r).`
- Do not commit commented-out code.
- A `TODO` names the follow-up it needs: `# TODO(owner): ...`.

### Tests

- Tests live in subsystem directories under `tests/`, in files named `test_<module>.py`. Cross-component tests live in `tests/integration/`.
- Shared pytest setup lives in `tests/conftest.py`, reusable helpers and mock workers in `tests/support/`, and shared fixture data in `tests/fixtures/`. Generate fixtures during setup when a checked-in input would be too large or restricted.
- Each test function, `test_<behavior>`, checks one behavior.
- Tests that need downloads or hardware carry a pytest marker, such as `tokenizer`.

## Python runtime (`uv`)

`uv` manages all Python environments from `pyproject.toml`, `uv.lock`, and `.python-version` (Python 3.12). Because `package = false`, modules run from the repository root with `uv run python -m <module>`.

| Use case | Command | Packages |
|---|---|---|
| Local development and unit/mock tests | `uv sync` then `uv run pytest` | Default `dev` group (no `torch` or GPU wheels) |
| Serving and benchmarking (`agent-box`, RunPod) | `uv sync --group serve --frozen` | Serving stack and model revision pinned in `deploy/versions.lock` |
| Trace capture (`agent-box`) | `uv sync --group serve --group capture --frozen` | Serving stack plus `mini-swe-agent==2.4.6` and `datasets` |

Use `--frozen` on GPU hosts so installed packages stay locked to `uv.lock`.

## 4090 host (`ssh root@agent-box`)

### Host profile and prerequisites

`agent-box` is an unprivileged Linux `x86_64` Incus container with one RTX 4090 (`24,564 MiB`, Compute Mode `Default`), 12 vCPUs, 64 GiB RAM, and a `250 GiB` idmapped Btrfs root filesystem.

- **Compiler headers:** `gcc` and `python3.12-dev` (`Python.h`). Triton compiles its `CudaUtils` module when `vllm serve` starts. `nvcc` and `ninja` are not required.
- **Docker:** trace capture ([02_agent_traces.md](02_agent_traces.md)) needs Docker Engine inside the container, with `security.nesting=true` set on the Incus container.

### Connection and paths

Run commands over SSH, and transfer files with `scp` or `rsync`:

```bash
ssh -o BatchMode=yes root@agent-box '<command>'
```

Keep `HF_HOME`, `UV_CACHE_DIR`, and `VLLM_CACHE_ROOT` on the root filesystem, not in `/tmp`, so model snapshots and compile caches persist.

### Exclusive single-task rule

**Only one task, agent, or session may use `agent-box` at a time.** Trace capture, gates, functional runs, and ad-hoc probes share one 24 GB GPU, local ports (`8000`, `8100`, `8200`, `5600`, `5601`), and Docker state. They must never run concurrently.

1. **Acquire the lock** before any GPU or Docker command:

   ```bash
   ssh -o BatchMode=yes root@agent-box 'flock -n /var/lock/agent-box.lock -c "<command>"'
   ```

2. **Confirm the host is idle** before launching servers. `nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv` must show no compute processes, and `docker ps -q` must be empty.
3. **Clean up on exit.** Terminate spawned `vllm`, proxy, and container processes in `try/finally` or `trap EXIT` blocks. Confirm `nvidia-smi` is clear before releasing the lock.
4. **Do not interrupt active work.** If the lock is held or unexpected GPU or Docker processes exist, stop and report. Never kill another task's processes.

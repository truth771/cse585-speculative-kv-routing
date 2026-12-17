"""Build fake run directories and decision-log rows for analysis tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def proxy_event(event: str, **fields: Any) -> dict[str, Any]:
    return {"event": event, "t": fields.pop("t", 0.0), "run_id": "r", "policy": "p", "session_id": None, **fields}


def fake_run(
    root: Path, policy: str, seed: int, ttft: dict[tuple[str, int], float], ok: bool = True, capacity_ok: bool = True
) -> Path:
    run_dir = root / f"{policy}-s{seed}"

    rows = [
        {
            "session_id": sid,
            "turn_idx": turn,
            "request_kind": "resume",
            "t_send": 0.0,
            "t_tool_return": 0.0,
            "t_first_token": value,
            "t_last_token": value + 1.0,
            "output_len": 11,
            "new_tokens": 100 * turn,
            "prompt_len": 1000,
            "cached_tokens": 0,
            "error": None,
        }
        for (sid, turn), value in ttft.items()
    ]

    write_jsonl(run_dir / "requests.jsonl", rows)
    sessions = {sid for sid, _ in ttft}

    write_jsonl(
        run_dir / "sessions.jsonl",
        [
            {
                "replay_id": sid,
                "status": "ok",
                "t_arrival": 0.0,
                "t_end": sum(v for (s, _), v in ttft.items() if s == sid),
            }
            for sid in sorted(sessions)
        ],
    )

    (run_dir / "analysis").mkdir(parents=True)

    summary = {
        "run_checks": {"capacity_ok": capacity_ok},
        "staging": {"wasted_compute_tokens": 7},
        "bytes_transferred": {"P": 10.0, "D": 5.0},
        "victim_gaps": {"ratio": 1.5},
    }
    (run_dir / "analysis" / "summary.json").write_text(json.dumps(summary))
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"proxy": {"policy": policy}, "replay": {"seed": seed}}))

    meta = {"cell": {"workload": "swe", "load_point": "b16", "seed": seed, "policy": policy}}
    (run_dir / "run_meta.json").write_text(json.dumps(meta))
    (run_dir / "run_status.json").write_text(json.dumps({"ok": ok}))

    return run_dir


def resume_ttft(scale: float, seed: int) -> dict[tuple[str, int], float]:
    rng = np.random.default_rng(seed)
    return {(f"s{i}" + ("#1" if i % 3 == 0 else ""), t): scale * (1 + rng.random()) for i in range(12) for t in (1, 2)}

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench.gates import replays


def _outputs(run_dir: Path, tokens: dict[str, list[int]]) -> Path:
    run_dir.mkdir(parents=True)
    rows = [{"session_id": sid, "turn_idx": 0, "error": None, "output_token_ids": ids} for sid, ids in tokens.items()]
    (run_dir / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return run_dir


def test_equivalence_passes_only_within_the_baseline_noise(tmp_path: Path) -> None:
    same = {"a": list(range(20)), "b": list(range(20))}
    late = {"a": list(range(20)), "b": [*range(15), 99, 99, 99, 99, 99]}
    early = {"a": [99, *range(19)], "b": list(range(20))}
    runs = {
        "upstream_offload": [_outputs(tmp_path / "u0", same), _outputs(tmp_path / "u1", same)],
        "reactive": [_outputs(tmp_path / "r", same)],
    }
    assert replays.equivalence_verdict(runs)[0]

    runs["reactive"] = [_outputs(tmp_path / "late", late)]
    assert not replays.equivalence_verdict(runs)[0]
    runs["upstream_offload"][1] = _outputs(tmp_path / "u1-late", late)
    assert replays.equivalence_verdict(runs)[0]

    runs["reactive"] = [_outputs(tmp_path / "early", early)]
    ok, detail = replays.equivalence_verdict(runs)
    assert not ok and detail["comparisons"]["reactive"]["diverged_in_first_tokens"] == 1


def test_policy_order_repeats_the_baseline_for_the_noise_floor() -> None:
    order = replays.policy_order()

    assert order[0] == order[-1] == "upstream_offload"
    assert sorted(set(order)) == sorted(
        ["upstream_offload", "decode_inline", "reactive", "predictive", "stage_always", "oracle"]
    )


def test_functional_runs_need_fixture_results_unless_samples_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replays, "RESULTS_DIR", tmp_path)

    verdict, payload = replays.run_functional_runs(None, tmp_path, [], {}, 2)
    assert verdict == "fail" and "output_equivalence first" in payload["inputs"]["fixtures"]["error"]

    verdict, payload = replays.run_functional_runs(None, tmp_path, [], {}, 2, samples_only=True)
    assert verdict == "fail" and payload["samples_only"] and payload["inputs"] == {}

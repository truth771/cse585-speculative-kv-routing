"""Download, normalize, and load public and local agentic trace datasets.

Public Hugging Face traces are stored under ``data/external/raw/`` and
normalized into ``data/external/normalized/*.jsonl`` as ``SessionRecord`` rows.
Reading parquet shards during ``download`` requires ``pyarrow`` (for example,
``uv run --with pyarrow python -m analysis.predictors.datasets download``).
Loading already-normalized JSONL files, checked-in ``eval_turns.json``, and
local ``data/traces/*.jsonl`` files needs only the default environment.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from analysis.model.tracelab import nonneg_int
from analysis.predictors.scoring import command_signature
from common import util
from common.config import read_model_pin
from proxy.category import category_key
from proxy.predictor import TurnContext
from proxy.predictors.base import LabeledTurn
from proxy.predictors.turns import (
    CAPTURE_SETTINGS,
    SessionRecord,
    load_sessions_jsonl,
    plan_sessions,
    save_sessions_jsonl,
)

EXTERNAL_DIR = Path("data/external")
RAW_DIR = EXTERNAL_DIR / "raw"
NORMALIZED_DIR = EXTERNAL_DIR / "normalized"
HF_CACHE_DIR = Path("data/hf_cache")
REPO_EVAL_TURNS = Path("results/measure-first-2026-12-05/model/eval_turns.json")
LOCAL_TRACES_DIR = Path("data/traces")

_BASH_BLOCK = re.compile(r"```(?:mswea_bash_command|bash|sh)?\s*\n(.*?)```", re.DOTALL)
_OH_FUNC = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_OH_PARAM = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_DONE_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

_SWESMITH_URL = (
    "https://huggingface.co/datasets/Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k/resolve/main/data"
)
_OPENHANDS_URL = (
    "https://huggingface.co/datasets/SWE-Gym/OpenHands-SFT-Trajectories/"
    "resolve/main/data/train.success.oss-00000-of-00001.parquet"
)
_TAUBENCH_URL = "https://huggingface.co/datasets/AgentSuite/tau-bench-trajectories/resolve/main"
_TRACELAB_URL = "https://huggingface.co/datasets/UW-SyFI/TraceLab/resolve/main/data/v0.0.2"


@dataclass(frozen=True)
class _DialogueTurn:
    """Intermediate tool turn referencing queued texts for batch tokenization."""

    asst_idx: int
    obs_indices: tuple[int, ...]
    categories: tuple[str | None, ...]
    tool_calls: tuple[dict[str, Any], ...]
    thought: str | None


@dataclass(frozen=True)
class _DialogueSpec:
    """Intermediate chat session referencing queued texts for batch tokenization."""

    session_id: str
    init_idx: int
    turns: tuple[_DialogueTurn, ...]


def _download_file(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` atomically, reusing an existing non-empty file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
        response.raise_for_status()
        with tmp.open("wb") as handle:
            for chunk in response.iter_bytes(chunk_size=1024 * 256):
                handle.write(chunk)
    tmp.replace(dest)
    return dest


def _read_parquet_rows(path: Path, columns: list[str]) -> list[dict[str, Any]]:
    """Read selected columns from a parquet file using lazily imported ``pyarrow``."""
    try:
        pq = importlib.import_module("pyarrow.parquet")
    except ImportError as exc:
        raise RuntimeError(
            "Reading parquet shards requires pyarrow "
            "(run with: uv run --with pyarrow python -m analysis.predictors.datasets download)"
        ) from exc
    return list(pq.read_table(path, columns=columns).to_pylist())


def _load_qwen_tokenizer() -> tuple[Any, dict[str, int]]:
    """Load the pinned Qwen HF tokenizer and per-role observation wrapper lengths."""
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR.resolve()))

    from replayer.tokens import ChatTokenizer

    model_name, revision = read_model_pin()
    tok = ChatTokenizer(model_name, revision=revision, chat_template_kwargs={"enable_thinking": False})
    wrapper_lens = {
        role: len(tok.encode(pieces[0])) + len(tok.encode(pieces[1]))
        for role in ("user", "tool")
        for pieces in (tok._segment_pieces((role,)),)
    }
    return tok.hf, wrapper_lens


def _batch_token_lengths(hf_tok: Any, texts: Sequence[str], batch_size: int = 512) -> list[int]:
    """Return unpadded token lengths for ``texts`` encoded in batches."""
    lengths: list[int] = []
    for start in range(0, len(texts), batch_size):
        encoded = hf_tok(list(texts[start : start + batch_size]), add_special_tokens=False, truncation=False)
        lengths.extend(len(ids) for ids in encoded["input_ids"])
    return lengths


def _make_call(
    name: str,
    args: dict[str, Any] | None,
    args_raw: str,
    *,
    input_chars: int | None = None,
    executables: list[str] | None = None,
    command_skeleton: str | None = None,
) -> dict[str, Any]:
    """Build one normalized tool-call dictionary matching ``TurnContext.tool_calls``."""
    return {
        "kind": "tool",
        "name": name,
        "args": args,
        "args_raw": args_raw,
        "input_chars": len(args_raw) if input_chars is None else input_chars,
        "executables": executables,
        "command_skeleton": command_skeleton,
    }


def _queue_text(texts: list[str], value: str) -> int:
    """Append ``value`` to the tokenization buffer and return its index."""
    idx = len(texts)
    texts.append(value)
    return idx


def _build_dialogue_sessions(
    specs: Sequence[_DialogueSpec],
    texts: Sequence[str],
    hf_tok: Any,
    obs_wrap: int,
    benchmark: str,
) -> list[SessionRecord]:
    """Batch-tokenize queued dialogue texts and assemble ``SessionRecord`` objects."""
    tok_lens = _batch_token_lengths(hf_tok, texts)
    sessions: list[SessionRecord] = []
    for spec in specs:
        init_tokens = max(1, tok_lens[spec.init_idx] + 16)
        prefix = init_tokens
        labeled: list[LabeledTurn] = []
        for turn_idx, turn in enumerate(spec.turns):
            asst_len = max(1, tok_lens[turn.asst_idx])
            append_len = max(1, sum(tok_lens[i] for i in turn.obs_indices) + obs_wrap)
            prefix += asst_len
            feat = TurnContext(
                session_id=spec.session_id,
                turn_idx=turn_idx,
                benchmark=benchmark,
                categories=turn.categories,
                tool_calls=turn.tool_calls,
                prefix_tokens=prefix,
                assistant_tokens=asst_len,
                assistant_text=turn.thought,
            )
            labeled.append(LabeledTurn(features=feat, append_tokens=append_len, wait_s=None))
            prefix += append_len
        if labeled:
            sessions.append(
                SessionRecord(
                    session_id=spec.session_id,
                    benchmark=benchmark,
                    initial_tokens=init_tokens,
                    final_tokens=32,
                    has_real_waits=False,
                    turns=tuple(labeled),
                )
            )
    return sessions


def _extract_user_obs_dialogue(
    messages: Sequence[Any],
    texts: list[str],
    parse_assistant: Callable[[str], tuple[tuple[str | None, ...], tuple[dict[str, Any], ...], str | None] | None],
) -> tuple[tuple[_DialogueTurn, ...], str]:
    """Extract assistant/user observation pairs from a chat transcript."""
    init_parts: list[str] = []
    turns: list[_DialogueTurn] = []
    for pos, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = str(msg.get("content") or "")
        if pos < 2 and role in ("system", "user"):
            init_parts.append(content)
            continue
        if role != "assistant" or pos + 1 >= len(messages):
            continue
        nxt = messages[pos + 1]
        if not isinstance(nxt, dict) or nxt.get("role") != "user":
            continue
        parsed = parse_assistant(content)
        if parsed is None:
            continue
        cats, calls, thought = parsed
        turns.append(
            _DialogueTurn(
                asst_idx=_queue_text(texts, content),
                obs_indices=(_queue_text(texts, str(nxt.get("content") or "")),),
                categories=cats,
                tool_calls=calls,
                thought=thought,
            )
        )
    return tuple(turns), "\n".join(init_parts)


def _parse_swesmith_assistant(content: str) -> tuple[tuple[str | None, ...], tuple[dict[str, Any], ...], str] | None:
    """Parse the trailing fenced bash command from a SWE-smith assistant message."""
    matches = _BASH_BLOCK.findall(content)
    if not matches:
        return None
    cmd = matches[-1].strip()
    if not cmd or _DONE_MARKER in cmd:
        return None
    fence = content.rfind("```")
    thought = content[: content.rfind("```", 0, fence)].strip() if fence != -1 else content.strip()
    cat = category_key("swebench-verified", {"kind": "tool", "name": "shell", "args": {"command": cmd}})
    return (cat,), (_make_call("shell", {"command": cmd}, cmd),), thought


def _normalize_swesmith_shard(
    rows: Sequence[dict[str, Any]],
    benchmark: str,
    max_sessions: int,
    exclude_instances: set[str],
    hf_tok: Any,
    user_wrap: int,
) -> tuple[list[SessionRecord], set[str]]:
    """Normalize up to ``max_sessions`` disjoint SWE-smith trajectories."""
    specs: list[_DialogueSpec] = []
    texts: list[str] = []
    used: set[str] = set()
    for idx, row in enumerate(rows):
        if len(specs) >= max_sessions:
            break
        instance_id = str(row.get("instance_id") or f"row_{idx}")
        messages = row.get("messages")
        if instance_id in exclude_instances or not isinstance(messages, list):
            continue
        turns, init_text = _extract_user_obs_dialogue(messages, texts, _parse_swesmith_assistant)
        if len(turns) < 2:
            continue
        used.add(instance_id)
        specs.append(_DialogueSpec(f"{benchmark}:{instance_id}:{idx}", _queue_text(texts, init_text), turns))
    return _build_dialogue_sessions(specs, texts, hf_tok, user_wrap, benchmark), used


def build_swesmith(hf_tok: Any, wrapper_lens: dict[str, int]) -> dict[str, Any]:
    """Download and normalize SWE-smith pretrain and eval shards."""
    shard0 = _download_file(f"{_SWESMITH_URL}/train-00000-of-00047.parquet", RAW_DIR / "swesmith_shard0.parquet")
    shard1 = _download_file(f"{_SWESMITH_URL}/train-00001-of-00047.parquet", RAW_DIR / "swesmith_shard1.parquet")

    rows0 = _read_parquet_rows(shard0, ["instance_id", "messages"])
    pretrain, used = _normalize_swesmith_shard(rows0, "swesmith-pretrain", 1200, set(), hf_tok, wrapper_lens["user"])

    rows1 = _read_parquet_rows(shard1, ["instance_id", "messages"])
    eval_sessions, _ = _normalize_swesmith_shard(rows1, "swesmith-mini", 800, used, hf_tok, wrapper_lens["user"])

    save_sessions_jsonl(NORMALIZED_DIR / "swesmith_pretrain.jsonl", pretrain)
    save_sessions_jsonl(NORMALIZED_DIR / "swesmith_mini.jsonl", eval_sessions)
    return {
        "pretrain_sessions": len(pretrain),
        "pretrain_turns": sum(len(s.turns) for s in pretrain),
        "eval_pool_sessions": len(eval_sessions),
        "eval_pool_turns": sum(len(s.turns) for s in eval_sessions),
    }


def _parse_openhands_assistant(content: str) -> tuple[tuple[str | None, ...], tuple[dict[str, Any], ...], str] | None:
    """Parse one XML ``<function=...><parameter=...>`` call from an OpenHands turn."""
    match = _OH_FUNC.search(content)
    if not match:
        return None
    tool_name = match.group(1).strip()
    if tool_name == "finish":
        return None
    args = {m.group(1).strip(): m.group(2).strip() for m in _OH_PARAM.finditer(match.group(2))}
    thought = (content[: match.start()] + " " + content[match.end() :]).strip()
    cmd = args.get("command")
    args_raw = cmd if isinstance(cmd, str) else json.dumps(args, sort_keys=True)
    if tool_name == "execute_bash" and isinstance(cmd, str):
        cat: str | None = category_key("swebench-verified", {"kind": "tool", "name": "shell", "args": args})
    else:
        cat = tool_name
    return (cat,), (_make_call(tool_name, args, args_raw),), thought


def build_openhands(hf_tok: Any, wrapper_lens: dict[str, int]) -> dict[str, Any]:
    """Download and normalize SWE-Gym OpenHands SFT trajectories."""
    parquet_path = _download_file(_OPENHANDS_URL, RAW_DIR / "openhands_sft.parquet")
    rows = _read_parquet_rows(parquet_path, ["messages"])
    specs: list[_DialogueSpec] = []
    texts: list[str] = []
    for idx, row in enumerate(rows):
        if len(specs) >= 800:
            break
        messages = row.get("messages")
        if not isinstance(messages, list):
            continue
        turns, init_text = _extract_user_obs_dialogue(messages, texts, _parse_openhands_assistant)
        if len(turns) < 2:
            continue
        specs.append(_DialogueSpec(f"openhands:{idx}", _queue_text(texts, init_text), turns))

    sessions = _build_dialogue_sessions(specs, texts, hf_tok, wrapper_lens["user"], "openhands")
    save_sessions_jsonl(NORMALIZED_DIR / "openhands.jsonl", sessions)
    return {"sessions": len(sessions), "turns": sum(len(s.turns) for s in sessions)}


def _parse_taubench_calls(tool_calls: Sequence[Any]) -> tuple[tuple[str | None, ...], tuple[dict[str, Any], ...]]:
    """Parse OpenAI-style ``tool_calls`` objects from a Tau-bench assistant turn."""
    cats: list[str | None] = []
    calls: list[dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "tool")
        raw_arg = str(fn.get("arguments") or "")
        try:
            parsed = json.loads(raw_arg) if raw_arg else {}
            parsed_arg = parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            parsed_arg = {}
        cats.append(name)
        calls.append(_make_call(name, parsed_arg, raw_arg))
    return tuple(cats), tuple(calls)


def _extract_taubench_dialogue(messages: Sequence[Any], texts: list[str]) -> tuple[tuple[_DialogueTurn, ...], str]:
    """Extract assistant ``tool_calls`` paired with consecutive ``tool`` results."""
    init_parts: list[str] = []
    turns: list[_DialogueTurn] = []
    pos = 0
    while pos < len(messages):
        msg = messages[pos]
        role = msg.get("role") if isinstance(msg, dict) else None
        if pos < 2 and role in ("system", "user"):
            init_parts.append(str(msg.get("content") or ""))
            pos += 1
            continue
        tcalls = msg.get("tool_calls") if isinstance(msg, dict) else None
        if role != "assistant" or not isinstance(tcalls, list) or not tcalls:
            pos += 1
            continue
        obs_indices: list[int] = []
        nxt = pos + 1
        while nxt < len(messages) and isinstance(messages[nxt], dict) and messages[nxt].get("role") == "tool":
            obs_indices.append(_queue_text(texts, str(messages[nxt].get("content") or "")))
            nxt += 1
        cats, calls = _parse_taubench_calls(tcalls)
        if obs_indices and cats:
            asst_content = str(msg.get("content") or "")
            asst_idx = _queue_text(texts, asst_content + " " + json.dumps(tcalls, ensure_ascii=True))
            turns.append(_DialogueTurn(asst_idx, tuple(obs_indices), cats, calls, asst_content.strip() or None))
        pos = nxt
    return tuple(turns), "\n".join(init_parts)


def build_taubench(hf_tok: Any, wrapper_lens: dict[str, int]) -> dict[str, Any]:
    """Download and normalize AgentSuite Tau-bench JSONL trajectories."""
    files = [
        ("qwen3", _download_file(f"{_TAUBENCH_URL}/Qwen3-235B-A22B-FP8.jsonl", RAW_DIR / "taubench_qwen3.jsonl")),
        ("deepseek", _download_file(f"{_TAUBENCH_URL}/DeepSeek-V3-0324.jsonl", RAW_DIR / "taubench_deepseek.jsonl")),
    ]
    specs: list[_DialogueSpec] = []
    texts: list[str] = []
    for model_tag, path in files:
        for row_idx, row in enumerate(util.read_jsonl(path)):
            if len(specs) >= 900:
                break
            messages = row.get("messages") if isinstance(row, dict) else None
            if not isinstance(messages, list):
                continue
            turns, init_text = _extract_taubench_dialogue(messages, texts)
            if len(turns) < 2:
                continue
            sid = f"taubench:{model_tag}:{row.get('task_name') or 'tau'}:{row_idx}"
            specs.append(_DialogueSpec(sid, _queue_text(texts, init_text), turns))

    sessions = _build_dialogue_sessions(specs, texts, hf_tok, wrapper_lens["tool"], "taubench")
    save_sessions_jsonl(NORMALIZED_DIR / "taubench.jsonl", sessions)
    return {"sessions": len(sessions), "turns": sum(len(s.turns) for s in sessions)}


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Return Pearson correlation, or ``0.0`` for small or constant sequences."""
    if len(xs) < 10:
        return 0.0
    ax = np.asarray(xs, dtype=np.float64)
    ay = np.asarray(ys, dtype=np.float64)
    return 0.0 if ax.std() == 0 or ay.std() == 0 else float(np.corrcoef(ax, ay)[0, 1])


def _build_tracelab_turn(
    prev: dict[str, Any],
    cur: dict[str, Any],
    raw_calls: list[dict[str, Any]],
    session_id: str,
    benchmark: str,
    turn_idx: int,
) -> tuple[LabeledTurn, float] | None:
    """Join one consecutive TraceLab round pair into a labeled turn and result char sum."""
    if (cur.get("current_user_message_count") or 0) != 0 or not raw_calls:
        return None
    prev_in = nonneg_int(prev.get("input_tokens_total"))
    prev_out = nonneg_int(prev.get("output_tokens"))
    cur_in = nonneg_int(cur.get("input_tokens_total"))
    if prev_in is None or prev_out is None or cur_in is None:
        return None
    prefix_tok = prev_in + prev_out
    append_tok = cur_in - prefix_tok
    if append_tok <= 0:
        return None

    tcalls = sorted(raw_calls, key=lambda c: int(c.get("tool_index") or 0))
    waits_ms = [float(c["tool_wall_latency_ms"]) for c in tcalls if c.get("tool_wall_latency_ms") is not None]
    wait_s = max(0.0, max(waits_ms) / 1000.0) if waits_ms else None
    cats = tuple(str(tc.get("tool_name") or "tool") for tc in tcalls)
    norm_calls = tuple(
        _make_call(
            str(tc.get("tool_name") or "tool"),
            {"command": str(tc.get("command_skeleton"))} if tc.get("command_skeleton") else {},
            str(tc.get("command_skeleton") or ""),
            input_chars=int(tc["input_chars"]) if tc.get("input_chars") is not None else 0,
            executables=list(tc["executables"]) if tc.get("executables") else [],
            command_skeleton=str(tc.get("command_skeleton") or ""),
        )
        for tc in tcalls
    )
    feat = TurnContext(session_id, turn_idx, benchmark, cats, norm_calls, prefix_tok, prev_out, None)
    result_chars = sum(float(tc.get("result_chars") or 0) for tc in tcalls)
    return LabeledTurn(features=feat, append_tokens=append_tok, wait_s=wait_s), result_chars


def _group_tracelab_rows(
    rounds_rows: Sequence[dict[str, Any]],
    tool_rows: Sequence[dict[str, Any]],
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], dict[int, list[dict[str, Any]]]]:
    """Index TraceLab tool calls by ``round_pk`` and valid rounds by ``(provider, session_id)``."""
    calls_by_pk: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for tc in tool_rows:
        if (pk := nonneg_int(tc.get("round_pk"))) is not None:
            calls_by_pk[pk].append(tc)

    by_session: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rounds_rows:
        prov = str(row.get("provider") or "")
        sid = str(row.get("session_id") or "")
        has_ids = nonneg_int(row.get("round_index")) is not None and nonneg_int(row.get("round_pk")) is not None
        if prov and sid and has_ids:
            by_session[(prov, sid)].append(row)
    return by_session, calls_by_pk


def _tracelab_sessions(
    rounds_rows: Sequence[dict[str, Any]],
    tool_rows: Sequence[dict[str, Any]],
) -> tuple[list[SessionRecord], dict[str, tuple[list[float], list[float]]]]:
    """Group TraceLab rounds into sessions and collect join-alignment correlation pairs."""
    by_session, calls_by_pk = _group_tracelab_rows(rounds_rows, tool_rows)
    log_pairs: dict[str, tuple[list[float], list[float]]] = {"claude": ([], []), "codex": ([], [])}
    sessions: list[SessionRecord] = []
    for (prov, raw_sid), rows in sorted(by_session.items()):
        rows.sort(key=lambda r: int(r["round_index"]))
        counts = Counter(int(r["round_index"]) for r in rows)
        bm = f"tracelab-{prov}"
        sid = f"{bm}:{raw_sid}"
        turns: list[LabeledTurn] = []
        for prev, cur in pairwise(rows):
            pi, ci = int(prev["round_index"]), int(cur["round_index"])
            if counts[pi] != 1 or counts[ci] != 1 or ci != pi + 1:
                continue
            built = _build_tracelab_turn(prev, cur, calls_by_pk.get(int(prev["round_pk"]), []), sid, bm, len(turns))
            if built is None:
                continue
            turn, result_chars = built
            turns.append(turn)
            if prov in log_pairs:
                log_pairs[prov][0].append(math.log1p(max(0.0, result_chars)))
                log_pairs[prov][1].append(math.log1p(turn.append_tokens))
        if len(turns) >= 2:
            sessions.append(
                SessionRecord(
                    session_id=sid,
                    benchmark=bm,
                    initial_tokens=max(1, nonneg_int(rows[0].get("input_tokens_total")) or 1),
                    final_tokens=max(1, nonneg_int(rows[-1].get("output_tokens")) or 32),
                    has_real_waits=True,
                    turns=tuple(turns),
                )
            )
    return sessions, log_pairs


def build_tracelab() -> dict[str, Any]:
    """Download TraceLab v0.0.2 parquet tables, verify join alignment, and normalize."""
    rounds_path = _download_file(f"{_TRACELAB_URL}/rounds/train.parquet", RAW_DIR / "tracelab_rounds.parquet")
    tools_path = _download_file(f"{_TRACELAB_URL}/tool_calls/train.parquet", RAW_DIR / "tracelab_tool_calls.parquet")

    rounds_rows = _read_parquet_rows(
        rounds_path,
        [
            "round_pk",
            "provider",
            "session_id",
            "round_index",
            "input_tokens_total",
            "output_tokens",
            "current_user_message_count",
        ],
    )
    tool_rows = _read_parquet_rows(
        tools_path,
        [
            "round_pk",
            "tool_index",
            "tool_name",
            "tool_wall_latency_ms",
            "input_chars",
            "result_chars",
            "executables",
            "command_skeleton",
        ],
    )

    all_sessions, log_pairs = _tracelab_sessions(rounds_rows, tool_rows)
    claude_corr = _pearson(*log_pairs["claude"])
    codex_corr = _pearson(*log_pairs["codex"])
    if claude_corr < 0.75 or codex_corr < 0.75:
        raise RuntimeError(
            f"TraceLab causal join log1p correlation too low: claude={claude_corr:.4f}, codex={codex_corr:.4f}"
        )

    by_bm: dict[str, list[SessionRecord]] = defaultdict(list)
    for sess in all_sessions:
        by_bm[sess.benchmark].append(sess)

    eval_pool: list[SessionRecord] = []
    pretrain_pool: list[SessionRecord] = []
    for _, group in sorted(by_bm.items()):
        group.sort(key=lambda s: hashlib.sha256(s.session_id.encode("utf-8")).digest())
        eval_take = min(600, len(group) // 2 if len(group) >= 400 else len(group))
        eval_pool.extend(group[:eval_take])
        pretrain_pool.extend(group[eval_take : eval_take + 1500])

    save_sessions_jsonl(NORMALIZED_DIR / "tracelab_eval_pool.jsonl", eval_pool)
    save_sessions_jsonl(NORMALIZED_DIR / "tracelab_pretrain.jsonl", pretrain_pool)
    return {
        "join_mode": "prev_round_causal",
        "claude_log1p_corr": round(claude_corr, 4),
        "codex_log1p_corr": round(codex_corr, 4),
        "eval_pool_sessions": len(eval_pool),
        "eval_pool_turns": sum(len(s.turns) for s in eval_pool),
        "pretrain_sessions": len(pretrain_pool),
        "pretrain_turns": sum(len(s.turns) for s in pretrain_pool),
        "benchmarks": {bm: len(g) for bm, g in sorted(by_bm.items())},
    }


def load_repo_eval_turns(path: Path = REPO_EVAL_TURNS) -> dict[str, list[SessionRecord]]:
    """Load the repository's checked-in ``eval_turns.json`` sessions keyed by benchmark."""
    if not path.is_file():
        return {}
    by_bm: dict[str, list[SessionRecord]] = defaultdict(list)
    for row in json.loads(path.read_text(encoding="utf-8")):
        bm = f"repo-{row['benchmark']}"
        sid = row["session_id"]
        init_tokens = int(row["initial_tokens"])
        prefix = init_tokens
        turns: list[LabeledTurn] = []
        for t in row["turns"]:
            asst_tok = int(t["output_tokens"])
            prefix += asst_tok
            tools = tuple(t["tools"])
            calls = tuple(_make_call(tool, None, "", input_chars=0) for tool in tools)
            feat = TurnContext(sid, int(t["turn_idx"]), bm, tools, calls, prefix, asst_tok, None)
            append_tok = int(t["append_tokens"])
            turns.append(LabeledTurn(features=feat, append_tokens=append_tok, wait_s=float(t["wait_s"])))
            prefix += append_tok
        if turns:
            by_bm[bm].append(SessionRecord(sid, bm, init_tokens, int(row["final_max_tokens"]), True, tuple(turns)))
    return dict(by_bm)


def load_benchmark_file(path: Path, benchmark: str | None = None) -> list[SessionRecord]:
    """Load sessions from either a normalized ``SessionRecord`` JSONL or a trace JSONL."""
    rows = util.read_jsonl(path)
    try:
        first_row = next(rows, None)
    finally:
        rows.close()
    if not isinstance(first_row, dict):
        raise ValueError(f"{path}: expected JSON object rows")
    if "initial_tokens" in first_row and "final_tokens" in first_row:
        return load_sessions_jsonl(path)

    from traces import schema

    bm = benchmark or path.stem
    return [r for r in plan_sessions(schema.load_sessions(path), CAPTURE_SETTINGS, benchmark=bm) if r.turns]


def load_local_captured_traces(traces_dir: Path = LOCAL_TRACES_DIR) -> dict[str, list[SessionRecord]]:
    """Load local captured SWE-bench and BrowseComp-Plus traces when present."""
    out: dict[str, list[SessionRecord]] = {}
    for slug in ("swebench-verified", "browsecomp-plus"):
        trace_path = traces_dir / f"{slug}.jsonl"
        if trace_path.is_file():
            records = load_benchmark_file(trace_path, benchmark=f"local-{slug}")
            if records:
                out[f"local-{slug}"] = records
    return out


def load_all_eval_benchmarks(
    normalized_dir: Path = NORMALIZED_DIR,
    *,
    repo_eval_turns: Path = REPO_EVAL_TURNS,
    traces_dir: Path = LOCAL_TRACES_DIR,
) -> dict[str, list[SessionRecord]]:
    """Load all available normalized public datasets, repo eval turns, and local captures."""
    benchmarks: dict[str, list[SessionRecord]] = {}
    tl_path = normalized_dir / "tracelab_eval_pool.jsonl"
    if tl_path.is_file():
        for sess in load_sessions_jsonl(tl_path):
            benchmarks.setdefault(sess.benchmark, []).append(sess)

    for slug, filename in (
        ("swesmith-mini", "swesmith_mini.jsonl"),
        ("openhands", "openhands.jsonl"),
        ("taubench", "taubench.jsonl"),
    ):
        if (fpath := normalized_dir / filename).is_file():
            benchmarks[slug] = load_sessions_jsonl(fpath)

    benchmarks.update(load_repo_eval_turns(repo_eval_turns))
    benchmarks.update(load_local_captured_traces(traces_dir))
    return benchmarks


def load_pretrain_corpora(normalized_dir: Path = NORMALIZED_DIR) -> dict[str, list[SessionRecord]]:
    """Load normalized pretraining corpora keyed by source name."""
    corpora: dict[str, list[SessionRecord]] = {}
    for key, filename in (
        ("tracelab", "tracelab_pretrain.jsonl"),
        ("swesmith", "swesmith_pretrain.jsonl"),
        ("openhands", "openhands.jsonl"),
        ("taubench", "taubench.jsonl"),
    ):
        if (fpath := normalized_dir / filename).is_file():
            corpora[key] = load_sessions_jsonl(fpath)
    return corpora


def summarize_benchmarks(benchmarks: dict[str, list[SessionRecord]]) -> list[dict[str, Any]]:
    """Compute session, turn, first-seen, and long-tail base rates for each benchmark."""
    rows: list[dict[str, Any]] = []
    for bm, sessions in sorted(benchmarks.items()):
        turns = [t for s in sessions for t in s.turns]
        if not turns:
            continue
        seen_first = 0
        for sess in sessions:
            seen: set[str] = set()
            for turn in sess.turns:
                sig = command_signature(turn.features)
                if sig not in seen:
                    seen_first += 1
                    seen.add(sig)
        n = len(turns)
        rows.append(
            {
                "benchmark": bm,
                "sessions": len(sessions),
                "turns": n,
                "has_real_waits": sessions[0].has_real_waits,
                "first_seen_frac": round(seen_first / n, 4),
                "rate_ge_971": round(sum(t.append_tokens >= 971 for t in turns) / n, 4),
                "rate_ge_1052": round(sum(t.append_tokens >= 1052 for t in turns) / n, 4),
                "rate_ge_1354": round(sum(t.append_tokens >= 1354 for t in turns) / n, 4),
            }
        )
    return rows


def download_all() -> dict[str, Any]:
    """Download and normalize all four public datasets into ``data/external/``."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)
    tl_stats = build_tracelab()
    hf_tok, wrapper_lens = _load_qwen_tokenizer()
    manifest = {
        "tracelab": tl_stats,
        "swesmith": build_swesmith(hf_tok, wrapper_lens),
        "openhands": build_openhands(hf_tok, wrapper_lens),
        "taubench": build_taubench(hf_tok, wrapper_lens),
    }
    (NORMALIZED_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    """Run dataset download or summary inspection from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="Download and normalize public datasets.")
    sub.add_parser("summary", help="Print summary statistics for available datasets.")
    args = parser.parse_args(argv)

    if args.cmd == "download":
        print(json.dumps(download_all(), indent=2))
    for row in summarize_benchmarks(load_all_eval_benchmarks()):
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

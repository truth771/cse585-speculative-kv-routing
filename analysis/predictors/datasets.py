"""Download, normalize, and load public and local agentic trace datasets.

Public Hugging Face traces are stored under ``data/external/raw/`` and
normalized into ``data/external/normalized/*.jsonl`` using ``SessionRecord``.
All paths stay relative to the repository root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from analysis.predictors.base import (
    SessionRecord,
    load_sessions_jsonl,
    save_sessions_jsonl,
)
from common.config import read_model_pin
from proxy.category import category_key
from proxy.predictor import TurnContext
from proxy.predictors.base import LabeledTurn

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


def _ensure_hf_home() -> None:
    """Create the Hugging Face cache directory and point HF_HOME at it."""
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR.resolve()))


def _download_file(url: str, dest: Path) -> Path:
    """Compute the download file.

    Args:
        url: Url passed to stream.
        dest: Destination whose parent is read.

    Returns:
        The destination.
    """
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


def _load_qwen_tokenizer() -> tuple[Any, dict[str, tuple[str, str]], dict[str, int]]:
    """Load the qwen tokenizer.

    Returns:
        The tok hf, the wrappers, and the wrapper lens.
    """
    _ensure_hf_home()

    from replayer.tokens import ChatTokenizer

    model_name, revision = read_model_pin()

    tok = ChatTokenizer(
        model_name,
        revision=revision,
        chat_template_kwargs={"enable_thinking": False},
    )

    wrappers: dict[str, tuple[str, str]] = {}

    wrapper_lens: dict[str, int] = {}

    for role in ("user", "tool"):
        pieces = tok._segment_pieces((role,))

        wrappers[role] = (pieces[0], pieces[1])

        wrapper_lens[role] = len(tok.encode(pieces[0])) + len(tok.encode(pieces[1]))

    return tok.hf, wrappers, wrapper_lens


def _batch_token_lengths(hf_tok: Any, texts: list[str], batch_size: int = 512) -> list[int]:
    """Compute the batch token lengths.

    Args:
        hf_tok: Hf tokens used by this function.
        texts: Texts used by this function.
        batch_size: Batch size as a number.

    Returns:
        The lengths.
    """
    if not texts:
        return []

    lengths: list[int] = []

    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]

        encoded = hf_tok(chunk, add_special_tokens=False, truncation=False)

        lengths.extend(len(ids) for ids in encoded["input_ids"])

    return lengths


def _session_hash_key(session_id: str) -> bytes:
    """Compute the session hash key.

    Args:
        session_id: Session identifier whose encode is read.

    Returns:
        The digest.
    """
    return hashlib.sha256(session_id.encode("utf-8")).digest()


def _parse_bash_command(assistant_content: str) -> tuple[str | None, str]:
    """Parse the bash command.

    Args:
        assistant_content: Assistant content whose strip is read.

    Returns:
        The parse bash command.
    """
    matches = _BASH_BLOCK.findall(assistant_content)

    if not matches:
        return None, assistant_content.strip()

    cmd = matches[-1].strip()

    idx = assistant_content.rfind("```")

    if idx != -1:
        head = assistant_content[: assistant_content.rfind("```", 0, idx)].strip()
    else:
        head = assistant_content.strip()

    if not cmd or _DONE_MARKER in cmd:
        return None, head

    return cmd, head


def _swesmith_message_specs(
    messages: list[Any], texts_to_tokenize: list[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Collect bash turns and the leading prompt texts from one SWE-smith dialogue.

    Args:
        messages: Dialogue messages in order.
        texts_to_tokenize: Buffer that receives assistant and observation text.

    Returns:
        Turn specs that name those buffer indexes, and the leading prompt texts.
    """
    turns_spec: list[dict[str, Any]] = []

    init_texts: list[str] = []

    for pos, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue

        role = msg.get("role")

        content = str(msg.get("content") or "")

        if pos < 2 and role in ("system", "user"):
            init_texts.append(content)

            continue

        if role != "assistant" or pos + 1 >= len(messages):
            continue

        nxt = messages[pos + 1]

        if not isinstance(nxt, dict) or nxt.get("role") != "user":
            continue

        cmd, thought = _parse_bash_command(content)

        if cmd is None:
            continue

        obs_text = str(nxt.get("content") or "")

        asst_idx = len(texts_to_tokenize)

        texts_to_tokenize.append(content)

        obs_idx = len(texts_to_tokenize)

        texts_to_tokenize.append(obs_text)

        turns_spec.append({"cmd": cmd, "thought": thought, "asst_idx": asst_idx, "obs_idx": obs_idx})

    return turns_spec, init_texts


def _swesmith_sessions(
    raw_sessions: list[dict[str, Any]], tok_lens: list[int], user_wrap: int, benchmark: str
) -> list[SessionRecord]:
    """Build session records from tokenized SWE-smith turn specs.

    Args:
        raw_sessions: Parsed sessions with indexes into the token-length list.
        tok_lens: Token length of each queued text.
        user_wrap: Extra tokens wrapped around a user observation.
        benchmark: Benchmark name stored on each session.

    Returns:
        Sessions with labeled shell turns and no recorded waits.
    """
    sessions: list[SessionRecord] = []

    for item in raw_sessions:
        sid = item["session_id"]

        prefix = max(1, tok_lens[item["init_idx"]] + 16)

        labeled: list[LabeledTurn] = []

        for t_idx, spec in enumerate(item["turns_spec"]):
            asst_len = max(1, tok_lens[spec["asst_idx"]])

            append_len = max(1, tok_lens[spec["obs_idx"]] + user_wrap)

            prefix += asst_len

            obs = {"kind": "tool", "name": "shell", "args": {"command": spec["cmd"]}}

            cat = category_key("swebench-verified", obs)

            call_dict = {
                "kind": "tool",
                "name": "shell",
                "args": {"command": spec["cmd"]},
                "args_raw": spec["cmd"],
                "input_chars": len(spec["cmd"]),
                "executables": None,
                "command_skeleton": None,
            }

            feat = TurnContext(
                session_id=sid,
                turn_idx=t_idx,
                benchmark=benchmark,
                categories=(cat,),
                tool_calls=(call_dict,),
                prefix_tokens=prefix,
                assistant_tokens=asst_len,
                assistant_text=spec["thought"],
            )

            labeled.append(LabeledTurn(features=feat, append_tokens=append_len, wait_s=None))

            prefix += append_len

        sessions.append(
            SessionRecord(
                session_id=sid,
                benchmark=benchmark,
                initial_tokens=max(1, tok_lens[item["init_idx"]] + 16),
                final_tokens=32,
                has_real_waits=False,
                turns=tuple(labeled),
            )
        )

    return sessions


def _normalize_swesmith_rows(
    rows: list[dict[str, Any]],
    benchmark: str,
    max_sessions: int,
    exclude_instances: set[str],
    hf_tok: Any,
    wrapper_lens: dict[str, int],
) -> tuple[list[SessionRecord], set[str]]:
    """Normalize the swesmith rows.

    Args:
        rows: Rows used by this function.
        benchmark: Benchmark passed to swesmith sessions.
        max_sessions: Max sessions as a number.
        exclude_instances: Exclude instances used by this function.
        hf_tok: Hf tokens passed to batch token lengths.
        wrapper_lens: Wrapper lens used by this function.

    Returns:
        The sessions and the used instances.
    """
    raw_sessions: list[dict[str, Any]] = []

    used_instances: set[str] = set()

    texts_to_tokenize: list[str] = []

    for idx, row in enumerate(rows):
        if len(raw_sessions) >= max_sessions:
            break

        instance_id = str(row.get("instance_id") or f"row_{idx}")

        if instance_id in exclude_instances:
            continue

        messages = row.get("messages")

        if not isinstance(messages, list):
            continue

        turns_spec, init_texts = _swesmith_message_specs(messages, texts_to_tokenize)

        if len(turns_spec) < 2:
            continue

        init_idx = len(texts_to_tokenize)

        texts_to_tokenize.append("\n".join(init_texts))

        used_instances.add(instance_id)

        raw_sessions.append(
            {
                "session_id": f"{benchmark}:{instance_id}:{idx}",
                "init_idx": init_idx,
                "turns_spec": turns_spec,
            }
        )

    tok_lens = _batch_token_lengths(hf_tok, texts_to_tokenize)

    sessions = _swesmith_sessions(raw_sessions, tok_lens, wrapper_lens["user"], benchmark)

    return sessions, used_instances


def build_swesmith(hf_tok: Any, wrapper_lens: dict[str, int]) -> dict[str, Any]:
    """Download and normalize SWE-smith mini-SWE-agent pretrain and eval shards.

    Args:
        hf_tok: Hf tokens passed to normalize swesmith rows.
        wrapper_lens: Wrapper lens passed to normalize swesmith rows.

    Returns:
        Pretrain sessions, pretrain turns, eval pool sessions, and eval pool turns.
    """
    import pyarrow.parquet as pq

    base_url = (
        "https://huggingface.co/datasets/Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k/resolve/main/data"
    )

    shard0 = _download_file(f"{base_url}/train-00000-of-00047.parquet", RAW_DIR / "swesmith_shard0.parquet")

    shard1 = _download_file(f"{base_url}/train-00001-of-00047.parquet", RAW_DIR / "swesmith_shard1.parquet")

    rows0 = pq.read_table(shard0, columns=["instance_id", "messages"]).to_pylist()

    pretrain_sessions, used = _normalize_swesmith_rows(
        rows0,
        "swesmith-pretrain",
        max_sessions=1200,
        exclude_instances=set(),
        hf_tok=hf_tok,
        wrapper_lens=wrapper_lens,
    )

    rows1 = pq.read_table(shard1, columns=["instance_id", "messages"]).to_pylist()

    eval_sessions, _ = _normalize_swesmith_rows(
        rows1,
        "swesmith-mini",
        max_sessions=800,
        exclude_instances=used,
        hf_tok=hf_tok,
        wrapper_lens=wrapper_lens,
    )

    save_sessions_jsonl(NORMALIZED_DIR / "swesmith_pretrain.jsonl", pretrain_sessions)

    save_sessions_jsonl(NORMALIZED_DIR / "swesmith_mini.jsonl", eval_sessions)

    return {
        "pretrain_sessions": len(pretrain_sessions),
        "pretrain_turns": sum(len(s.turns) for s in pretrain_sessions),
        "eval_pool_sessions": len(eval_sessions),
        "eval_pool_turns": sum(len(s.turns) for s in eval_sessions),
    }


def _parse_openhands_call(assistant_content: str) -> tuple[str | None, dict[str, Any], str, str]:
    """Parse the openhands call.

    Args:
        assistant_content: Assistant content whose strip is read.

    Returns:
        The parse openhands call.
    """
    match = _OH_FUNC.search(assistant_content)

    if not match:
        return None, {}, "", assistant_content.strip()

    tool_name = match.group(1).strip()

    body = match.group(2)

    args: dict[str, Any] = {}

    for p_match in _OH_PARAM.finditer(body):
        key = p_match.group(1).strip()

        val = p_match.group(2).strip()

        args[key] = val

    thought = (assistant_content[: match.start()] + " " + assistant_content[match.end() :]).strip()

    cmd_arg = args.get("command")

    args_raw = cmd_arg if isinstance(cmd_arg, str) else json.dumps(args, sort_keys=True)

    if tool_name == "finish":
        return None, args, args_raw, thought

    return tool_name, args, args_raw, thought


def _openhands_message_specs(
    messages: list[Any], texts_to_tokenize: list[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Collect tool turns and the leading prompt texts from one OpenHands dialogue.

    Args:
        messages: Dialogue messages in order.
        texts_to_tokenize: Buffer that receives assistant and observation text.

    Returns:
        Turn specs that name those buffer indexes, and the leading prompt texts.
    """
    turns_spec: list[dict[str, Any]] = []

    init_texts: list[str] = []

    for pos, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue

        role = msg.get("role")

        content = str(msg.get("content") or "")

        if pos < 2 and role in ("system", "user"):
            init_texts.append(content)

            continue

        if role != "assistant" or pos + 1 >= len(messages):
            continue

        nxt = messages[pos + 1]

        if not isinstance(nxt, dict) or nxt.get("role") != "user":
            continue

        tool_name, args, args_raw, thought = _parse_openhands_call(content)

        if tool_name is None:
            continue

        asst_idx = len(texts_to_tokenize)

        texts_to_tokenize.append(content)

        obs_idx = len(texts_to_tokenize)

        texts_to_tokenize.append(str(nxt.get("content") or ""))

        turns_spec.append(
            {
                "tool_name": tool_name,
                "args": args,
                "args_raw": args_raw,
                "thought": thought,
                "asst_idx": asst_idx,
                "obs_idx": obs_idx,
            }
        )

    return turns_spec, init_texts


def _openhands_raw_sessions(rows: list[dict[str, Any]], texts_to_tokenize: list[str]) -> list[dict[str, Any]]:
    """Collect the first 800 OpenHands dialogues that contain two tool turns.

    Args:
        rows: Parquet message rows.
        texts_to_tokenize: Buffer that receives assistant, observation, and prompt text.

    Returns:
        Session specs with indexes into that buffer.
    """
    raw_sessions: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        if len(raw_sessions) >= 800:
            break

        messages = row.get("messages")

        if not isinstance(messages, list):
            continue

        turns_spec, init_texts = _openhands_message_specs(messages, texts_to_tokenize)

        if len(turns_spec) < 2:
            continue

        init_idx = len(texts_to_tokenize)

        texts_to_tokenize.append("\n".join(init_texts))

        raw_sessions.append({"session_id": f"openhands:{idx}", "init_idx": init_idx, "turns_spec": turns_spec})

    return raw_sessions


def _openhands_sessions(raw_sessions: list[dict[str, Any]], tok_lens: list[int], user_wrap: int) -> list[SessionRecord]:
    """Build session records from tokenized OpenHands turn specs.

    Args:
        raw_sessions: Parsed sessions with indexes into the token-length list.
        tok_lens: Token length of each queued text.
        user_wrap: Extra tokens wrapped around a user observation.

    Returns:
        Sessions with labeled tool turns and no recorded waits.
    """
    sessions: list[SessionRecord] = []

    for item in raw_sessions:
        sid = item["session_id"]

        prefix = max(1, tok_lens[item["init_idx"]] + 16)

        labeled: list[LabeledTurn] = []

        for t_idx, spec in enumerate(item["turns_spec"]):
            asst_len = max(1, tok_lens[spec["asst_idx"]])

            append_len = max(1, tok_lens[spec["obs_idx"]] + user_wrap)

            prefix += asst_len

            tool_name = spec["tool_name"]

            if tool_name == "execute_bash" and isinstance(spec["args"].get("command"), str):
                cat = category_key("swebench-verified", {"kind": "tool", "name": "shell", "args": spec["args"]})
            else:
                cat = tool_name

            call_dict = {
                "kind": "tool",
                "name": tool_name,
                "args": spec["args"],
                "args_raw": spec["args_raw"],
                "input_chars": len(spec["args_raw"]),
                "executables": None,
                "command_skeleton": None,
            }

            feat = TurnContext(
                session_id=sid,
                turn_idx=t_idx,
                benchmark="openhands",
                categories=(cat,),
                tool_calls=(call_dict,),
                prefix_tokens=prefix,
                assistant_tokens=asst_len,
                assistant_text=spec["thought"],
            )

            labeled.append(LabeledTurn(features=feat, append_tokens=append_len, wait_s=None))

            prefix += append_len

        sessions.append(
            SessionRecord(
                session_id=sid,
                benchmark="openhands",
                initial_tokens=max(1, tok_lens[item["init_idx"]] + 16),
                final_tokens=32,
                has_real_waits=False,
                turns=tuple(labeled),
            )
        )

    return sessions


def build_openhands(hf_tok: Any, wrapper_lens: dict[str, int]) -> dict[str, Any]:
    """Download and normalize SWE-Gym OpenHands SFT trajectories.

    Args:
        hf_tok: Hf tokens passed to batch token lengths.
        wrapper_lens: Wrapper lens used by this function.

    Returns:
        Sessions and turns.
    """
    import pyarrow.parquet as pq

    url = (
        "https://huggingface.co/datasets/SWE-Gym/OpenHands-SFT-Trajectories/"
        "resolve/main/data/train.success.oss-00000-of-00001.parquet"
    )

    parquet_path = _download_file(url, RAW_DIR / "openhands_sft.parquet")

    rows = pq.read_table(parquet_path, columns=["messages"]).to_pylist()

    texts_to_tokenize: list[str] = []

    raw_sessions = _openhands_raw_sessions(rows, texts_to_tokenize)

    tok_lens = _batch_token_lengths(hf_tok, texts_to_tokenize)

    sessions = _openhands_sessions(raw_sessions, tok_lens, wrapper_lens["user"])

    save_sessions_jsonl(NORMALIZED_DIR / "openhands.jsonl", sessions)

    return {"sessions": len(sessions), "turns": sum(len(s.turns) for s in sessions)}


def _taubench_dialogue_specs(
    messages: list[Any], texts_to_tokenize: list[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Collect assistant tool turns and the leading prompt texts from one dialogue.

    Args:
        messages: Dialogue messages in order.
        texts_to_tokenize: Buffer that receives tool results and assistant text.

    Returns:
        Turn specs that name those buffer indexes, and the leading prompt texts.
    """
    turns_spec: list[dict[str, Any]] = []

    init_texts: list[str] = []

    pos = 0

    while pos < len(messages):
        msg = messages[pos]

        role = msg.get("role")

        if pos < 2 and role in ("system", "user"):
            init_texts.append(str(msg.get("content") or ""))

            pos += 1

            continue

        tcalls = msg.get("tool_calls") if isinstance(msg, dict) else None

        if role != "assistant" or not isinstance(tcalls, list) or not tcalls:
            pos += 1

            continue

        obs_indices: list[int] = []

        nxt = pos + 1

        while nxt < len(messages) and isinstance(messages[nxt], dict) and messages[nxt].get("role") == "tool":
            obs_indices.append(len(texts_to_tokenize))

            texts_to_tokenize.append(str(messages[nxt].get("content") or ""))

            nxt += 1

        if obs_indices:
            asst_content = str(msg.get("content") or "")

            asst_idx = len(texts_to_tokenize)

            texts_to_tokenize.append(asst_content + " " + json.dumps(tcalls, ensure_ascii=True))

            turns_spec.append(
                {"tcalls": tcalls, "thought": asst_content.strip(), "asst_idx": asst_idx, "obs_indices": obs_indices}
            )

        pos = nxt

    return turns_spec, init_texts


def _taubench_raw_sessions(files: list[tuple[str, Path]], texts_to_tokenize: list[str]) -> list[dict[str, Any]]:
    """Read the first 900 Tau-bench dialogues that contain two tool turns.

    Args:
        files: Model tag and downloaded JSONL path for each shard.
        texts_to_tokenize: Buffer shared with the dialogue parser.

    Returns:
        Session specs with indexes into that buffer.
    """
    raw_sessions: list[dict[str, Any]] = []

    for model_tag, path in files:
        with path.open("r", encoding="utf-8") as handle:
            for row_idx, line in enumerate(handle):
                if len(raw_sessions) >= 900:
                    break

                stripped = line.strip()

                if not stripped:
                    continue

                row = json.loads(stripped)

                messages = row.get("messages")

                if not isinstance(messages, list):
                    continue

                turns_spec, init_texts = _taubench_dialogue_specs(messages, texts_to_tokenize)

                if len(turns_spec) < 2:
                    continue

                init_idx = len(texts_to_tokenize)

                texts_to_tokenize.append("\n".join(init_texts))

                sid = f"taubench:{model_tag}:{row.get('task_name') or 'tau'}:{row_idx}"

                raw_sessions.append({"session_id": sid, "init_idx": init_idx, "turns_spec": turns_spec})

    return raw_sessions


def _taubench_calls(tool_calls: list[Any]) -> tuple[list[str | None], list[dict[str, Any]]]:
    """Parse Tau-bench tool calls into categories and call records.

    Args:
        tool_calls: Tool-call objects from one assistant message.

    Returns:
        Category names and the corresponding call records.
    """
    cats: list[str | None] = []

    calls: list[dict[str, Any]] = []

    for tool_call in tool_calls:
        fn = tool_call.get("function") if isinstance(tool_call, dict) else None

        if not isinstance(fn, dict):
            continue

        name = str(fn.get("name") or "tool")

        raw_arg = str(fn.get("arguments") or "")

        try:
            parsed_arg = json.loads(raw_arg) if raw_arg else {}

            if not isinstance(parsed_arg, dict):
                parsed_arg = {"value": parsed_arg}
        except json.JSONDecodeError:
            parsed_arg = {}

        cats.append(name)

        calls.append(
            {
                "kind": "tool",
                "name": name,
                "args": parsed_arg,
                "args_raw": raw_arg,
                "input_chars": len(raw_arg),
                "executables": None,
                "command_skeleton": None,
            }
        )

    return cats, calls


def _taubench_sessions(raw_sessions: list[dict[str, Any]], tok_lens: list[int], tool_wrap: int) -> list[SessionRecord]:
    """Build session records from tokenized Tau-bench turn specs.

    Args:
        raw_sessions: Parsed sessions with indexes into the token-length list.
        tok_lens: Token length of each queued text.
        tool_wrap: Extra tokens wrapped around tool observations.

    Returns:
        Sessions whose labeled turns all named at least one tool.
    """
    sessions: list[SessionRecord] = []

    for item in raw_sessions:
        sid = item["session_id"]

        prefix = max(1, tok_lens[item["init_idx"]] + 16)

        labeled: list[LabeledTurn] = []

        for t_idx, spec in enumerate(item["turns_spec"]):
            asst_len = max(1, tok_lens[spec["asst_idx"]])

            append_len = max(1, sum(tok_lens[i] for i in spec["obs_indices"]) + tool_wrap)

            prefix += asst_len

            cats, calls = _taubench_calls(spec["tcalls"])

            if not cats:
                continue

            feat = TurnContext(
                session_id=sid,
                turn_idx=t_idx,
                benchmark="taubench",
                categories=tuple(cats),
                tool_calls=tuple(calls),
                prefix_tokens=prefix,
                assistant_tokens=asst_len,
                assistant_text=spec["thought"] or None,
            )

            labeled.append(LabeledTurn(features=feat, append_tokens=append_len, wait_s=None))

            prefix += append_len

        if labeled:
            record = dict(session_id=sid, benchmark="taubench", final_tokens=32, has_real_waits=False)

            record["initial_tokens"] = max(1, tok_lens[item["init_idx"]] + 16)

            record["turns"] = tuple(labeled)

            sessions.append(SessionRecord(**record))

    return sessions


def build_taubench(hf_tok: Any, wrapper_lens: dict[str, int]) -> dict[str, Any]:
    """Download and normalize AgentSuite Tau-bench trajectories.

    Args:
        hf_tok: Hf tokens passed to batch token lengths.
        wrapper_lens: Wrapper lens used by this function.

    Returns:
        Sessions and turns.
    """
    base_url = "https://huggingface.co/datasets/AgentSuite/tau-bench-trajectories/resolve/main"

    files = [
        ("qwen3", _download_file(f"{base_url}/Qwen3-235B-A22B-FP8.jsonl", RAW_DIR / "taubench_qwen3.jsonl")),
        ("deepseek", _download_file(f"{base_url}/DeepSeek-V3-0324.jsonl", RAW_DIR / "taubench_deepseek.jsonl")),
    ]

    texts_to_tokenize: list[str] = []

    raw_sessions = _taubench_raw_sessions(files, texts_to_tokenize)

    sessions = _taubench_sessions(raw_sessions, _batch_token_lengths(hf_tok, texts_to_tokenize), wrapper_lens["tool"])

    save_sessions_jsonl(NORMALIZED_DIR / "taubench.jsonl", sessions)

    return {"sessions": len(sessions), "turns": sum(len(s.turns) for s in sessions)}


def _pearson(xs: list[float], ys: list[float]) -> float:
    """Compute the pearson.

    Args:
        xs: Xs used by this function.
        ys: Ys used by this function.

    Returns:
        Zero.
    """
    if len(xs) < 10:
        return 0.0

    ax = np.asarray(xs, dtype=np.float64)

    ay = np.asarray(ys, dtype=np.float64)

    if ax.std() == 0 or ay.std() == 0:
        return 0.0

    return float(np.corrcoef(ax, ay)[0, 1])


def _as_nonneg_int(value: object) -> int | None:
    """Compute the as nonneg int.

    Args:
        value: Value used by this function.

    Returns:
        The as nonneg int.
    """
    return value if type(value) is int and value >= 0 else None


def _normalize_tracelab_calls(
    raw_calls: list[dict[str, Any]],
) -> tuple[tuple[str | None, ...], tuple[dict[str, Any], ...], float | None, float]:
    """Normalize the tracelab calls.

    Args:
        raw_calls: Raw calls used by this function.

    Returns:
        The normalize tracelab calls.
    """
    tcalls = sorted(raw_calls, key=lambda c: int(c.get("tool_index") or 0))

    waits_ms = [float(c["tool_wall_latency_ms"]) for c in tcalls if c.get("tool_wall_latency_ms") is not None]

    wait_s = max(0.0, max(waits_ms) / 1000.0) if waits_ms else None

    cats: list[str | None] = []

    norm_calls: list[dict[str, Any]] = []

    sum_result_chars = 0.0

    for tc in tcalls:
        tname = str(tc.get("tool_name") or "tool")

        exes = tc.get("executables") or []

        skel = tc.get("command_skeleton") or ""

        inchars = tc.get("input_chars")

        sum_result_chars += float(tc.get("result_chars") or 0)

        cats.append(tname)

        norm_calls.append(
            {
                "kind": "tool",
                "name": tname,
                "args": {"command": skel} if skel else {},
                "args_raw": skel,
                "input_chars": int(inchars) if inchars is not None else 0,
                "executables": list(exes) if exes else [],
                "command_skeleton": skel,
            }
        )

    return tuple(cats), tuple(norm_calls), wait_s, sum_result_chars


def _build_tracelab_turn(
    prev: dict[str, Any],
    cur: dict[str, Any],
    calls_by_pk: dict[int, list[dict[str, Any]]],
    session_id: str,
    benchmark: str,
    turn_idx: int,
) -> tuple[LabeledTurn, float] | None:
    """Build the tracelab turn.

    Args:
        prev: Previous used by this function.
        cur: Cur used by this function.
        calls_by_pk: Calls by pk used by this function.
        session_id: Session identifier passed to Turn Features.
        benchmark: Benchmark passed to Turn Features.
        turn_idx: Turn index passed to Turn Features.

    Returns:
        The Labeled Turn and the sum result chars, or nothing when it is absent.
    """
    if (cur.get("current_user_message_count") or 0) != 0:
        return None

    prev_in = _as_nonneg_int(prev.get("input_tokens_total"))

    prev_out = _as_nonneg_int(prev.get("output_tokens"))

    cur_in = _as_nonneg_int(cur.get("input_tokens_total"))

    if prev_in is None or prev_out is None or cur_in is None:
        return None

    prefix_tok = prev_in + prev_out

    append_tok = cur_in - prefix_tok

    if append_tok <= 0:
        return None

    raw_calls = calls_by_pk.get(int(prev["round_pk"]), [])

    if not raw_calls:
        return None

    cats, norm_calls, wait_s, sum_result_chars = _normalize_tracelab_calls(raw_calls)

    feat = TurnContext(
        session_id=session_id,
        turn_idx=turn_idx,
        benchmark=benchmark,
        categories=cats,
        tool_calls=norm_calls,
        prefix_tokens=prefix_tok,
        assistant_tokens=prev_out,
        assistant_text=None,
    )

    return LabeledTurn(features=feat, append_tokens=append_tok, wait_s=wait_s), sum_result_chars


def _tracelab_sessions(
    sessions_raw: dict[tuple[str, str], list[dict[str, Any]]],
    calls_by_pk: dict[int, list[dict[str, Any]]],
    log_pairs: dict[str, tuple[list[float], list[float]]],
) -> list[SessionRecord]:
    """Join consecutive TraceLab rounds into sessions and record join correlations.

    Args:
        sessions_raw: Round rows keyed by provider and session id.
        calls_by_pk: Tool calls keyed by round primary key.
        log_pairs: Buffers that receive log result size and log append length.

    Returns:
        Sessions that kept at least two joined turns.
    """
    all_sessions: list[SessionRecord] = []

    for (prov, raw_sid), rows in sorted(sessions_raw.items()):
        rows.sort(key=lambda r: int(r["round_index"]))

        index_counts = Counter(int(r["round_index"]) for r in rows)

        bm = f"tracelab-{prov}"

        sid = f"{bm}:{raw_sid}"

        turns: list[LabeledTurn] = []

        for prev, cur in pairwise(rows):
            prev_idx = int(prev["round_index"])

            cur_idx = int(cur["round_index"])

            if index_counts[prev_idx] != 1 or index_counts[cur_idx] != 1 or cur_idx != prev_idx + 1:
                continue

            built = _build_tracelab_turn(prev, cur, calls_by_pk, sid, bm, len(turns))

            if built is None:
                continue

            turn, sum_result_chars = built

            turns.append(turn)

            if prov in log_pairs:
                log_x, log_y = log_pairs[prov]

                log_x.append(math.log1p(max(0.0, sum_result_chars)))

                log_y.append(math.log1p(turn.append_tokens))

        if len(turns) >= 2:
            init_tokens = max(1, _as_nonneg_int(rows[0].get("input_tokens_total")) or 1)

            final_tokens = max(1, _as_nonneg_int(rows[-1].get("output_tokens")) or 32)

            all_sessions.append(
                SessionRecord(
                    session_id=sid,
                    benchmark=bm,
                    initial_tokens=init_tokens,
                    final_tokens=final_tokens,
                    has_real_waits=True,
                    turns=tuple(turns),
                )
            )

    return all_sessions


def build_tracelab() -> dict[str, Any]:
    """Download TraceLab v0.0.2 parquet tables, verify join alignment, and normalize.

    Returns:
        Join mode, both log correlations, and the eval and pretrain session and turn counts.

    Raises:
        RuntimeError: Raised when either causal-join correlation is below 0.75.
    """
    import pyarrow.parquet as pq

    base_url = "https://huggingface.co/datasets/UW-SyFI/TraceLab/resolve/main/data/v0.0.2"

    rounds_path = _download_file(f"{base_url}/rounds/train.parquet", RAW_DIR / "tracelab_rounds.parquet")

    tools_path = _download_file(f"{base_url}/tool_calls/train.parquet", RAW_DIR / "tracelab_tool_calls.parquet")

    round_cols = [
        "round_pk",
        "provider",
        "session_id",
        "round_index",
        "input_tokens_total",
        "output_tokens",
        "current_user_message_count",
    ]

    tool_cols = [
        "round_pk",
        "tool_index",
        "tool_name",
        "tool_wall_latency_ms",
        "input_chars",
        "result_chars",
        "executables",
        "command_skeleton",
    ]

    rounds_table = pq.read_table(rounds_path, columns=round_cols)

    tools_table = pq.read_table(tools_path, columns=tool_cols)

    calls_by_pk: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for tc in tools_table.to_pylist():
        pk = _as_nonneg_int(tc.get("round_pk"))

        if pk is not None:
            calls_by_pk[pk].append(tc)

    sessions_raw: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for row in rounds_table.to_pylist():
        prov = str(row.get("provider") or "")

        sid = str(row.get("session_id") or "")

        if (
            prov
            and sid
            and _as_nonneg_int(row.get("round_index")) is not None
            and _as_nonneg_int(row.get("round_pk")) is not None
        ):
            sessions_raw[(prov, sid)].append(row)

    log_pairs: dict[str, tuple[list[float], list[float]]] = {"claude": ([], []), "codex": ([], [])}

    all_sessions = _tracelab_sessions(sessions_raw, calls_by_pk, log_pairs)

    claude_log1p_corr = _pearson(*log_pairs["claude"])

    codex_log1p_corr = _pearson(*log_pairs["codex"])

    if claude_log1p_corr < 0.75 or codex_log1p_corr < 0.75:
        raise RuntimeError(
            "TraceLab causal join log1p correlation too low: "
            f"claude={claude_log1p_corr:.4f}, codex={codex_log1p_corr:.4f}"
        )

    by_bm: dict[str, list[SessionRecord]] = defaultdict(list)

    for sess in all_sessions:
        by_bm[sess.benchmark].append(sess)

    eval_pool: list[SessionRecord] = []

    pretrain_pool: list[SessionRecord] = []

    for _bm, group in sorted(by_bm.items()):
        group.sort(key=lambda s: _session_hash_key(s.session_id))

        eval_take = min(600, len(group) // 2 if len(group) >= 400 else len(group))

        eval_pool.extend(group[:eval_take])

        pretrain_pool.extend(group[eval_take : eval_take + 1500])

    save_sessions_jsonl(NORMALIZED_DIR / "tracelab_eval_pool.jsonl", eval_pool)

    save_sessions_jsonl(NORMALIZED_DIR / "tracelab_pretrain.jsonl", pretrain_pool)

    return {
        "join_mode": "prev_round_causal",
        "claude_log1p_corr": round(claude_log1p_corr, 4),
        "codex_log1p_corr": round(codex_log1p_corr, 4),
        "eval_pool_sessions": len(eval_pool),
        "eval_pool_turns": sum(len(s.turns) for s in eval_pool),
        "pretrain_sessions": len(pretrain_pool),
        "pretrain_turns": sum(len(s.turns) for s in pretrain_pool),
        "benchmarks": {bm: len(g) for bm, g in sorted(by_bm.items())},
    }


def load_repo_eval_turns(path: Path = REPO_EVAL_TURNS) -> dict[str, list[SessionRecord]]:
    """Load the repository's checked-in ``eval_turns.json`` sessions by benchmark.

    Args:
        path: Path to the exported turns JSON file.

    Returns:
        Mapping from benchmark slug to ``SessionRecord`` lists.
    """
    if not path.is_file():
        return {}

    rows = json.loads(path.read_text(encoding="utf-8"))

    by_bm: dict[str, list[SessionRecord]] = defaultdict(list)

    for row in rows:
        bm = f"repo-{row['benchmark']}"

        sid = row["session_id"]

        prefix = int(row["initial_tokens"])

        turns: list[LabeledTurn] = []

        for t in row["turns"]:
            asst_tok = int(t["output_tokens"])

            prefix += asst_tok

            tools = tuple(t["tools"])

            calls = tuple(
                {
                    "kind": "tool",
                    "name": tool,
                    "args": None,
                    "args_raw": "",
                    "input_chars": 0,
                    "executables": None,
                    "command_skeleton": None,
                }
                for tool in tools
            )

            feat = TurnContext(
                session_id=sid,
                turn_idx=int(t["turn_idx"]),
                benchmark=bm,
                categories=tools,
                tool_calls=calls,
                prefix_tokens=prefix,
                assistant_tokens=asst_tok,
                assistant_text=None,
            )

            append_tok = int(t["append_tokens"])

            turns.append(LabeledTurn(features=feat, append_tokens=append_tok, wait_s=float(t["wait_s"])))

            prefix += append_tok

        if turns:
            record = dict(session_id=sid, benchmark=bm, has_real_waits=True, turns=tuple(turns))

            record["initial_tokens"] = int(row["initial_tokens"])

            record["final_tokens"] = int(row["final_max_tokens"])

            by_bm[bm].append(SessionRecord(**record))

    return dict(by_bm)


def load_local_captured_traces(traces_dir: Path = LOCAL_TRACES_DIR) -> dict[str, list[SessionRecord]]:
    """Load raw local captures with arguments when present under ``data/traces/``.

    Args:
        traces_dir: Filesystem path of the traces directory.

    Returns:
        The loaded local captured traces.
    """
    out: dict[str, list[SessionRecord]] = {}

    for slug in ("swebench-verified", "browsecomp-plus"):
        trace_path = traces_dir / f"{slug}.jsonl"

        if not trace_path.is_file():
            continue

        from replayer.session import DroppedSession, plan_session
        from replayer.tokens import ChatTokenizer
        from traces import schema

        sessions = schema.load_sessions(trace_path)

        if not sessions:
            continue

        first = sessions[0]

        tok = ChatTokenizer(
            first.tokenizer,
            revision=first.meta.get("tokenizer_revision"),
            chat_template_kwargs=first.chat_template_kwargs,
        )

        bm = f"local-{slug}"

        records: list[SessionRecord] = []

        for s in sessions:
            try:
                plan = plan_session(s, tok, 40960, 0)
            except DroppedSession:
                continue

            prefix = len(plan.initial_ids)

            labeled: list[LabeledTurn] = []

            for turn_plan, raw_turn in zip(plan.turns, s.turns, strict=False):
                prefix += turn_plan.max_tokens

                cats = tuple(category_key(s.source, call) for call in turn_plan.tool_calls)

                calls = tuple(
                    {
                        "kind": obs.kind,
                        "name": obs.name,
                        "args": obs.args,
                        "args_raw": obs.args_raw or "",
                        "input_chars": obs.input_chars or len(obs.args_raw or ""),
                        "executables": None,
                        "command_skeleton": None,
                    }
                    for obs in raw_turn.observations
                )

                feat = TurnContext(
                    session_id=s.session_id,
                    turn_idx=turn_plan.turn_idx,
                    benchmark=bm,
                    categories=cats,
                    tool_calls=calls,
                    prefix_tokens=prefix,
                    assistant_tokens=turn_plan.max_tokens,
                    assistant_text=raw_turn.assistant_text,
                )

                append_tok = len(turn_plan.segment_ids)

                labeled.append(LabeledTurn(features=feat, append_tokens=append_tok, wait_s=turn_plan.wait_s))

                prefix += append_tok

            if labeled:
                record = dict(session_id=s.session_id, benchmark=bm, has_real_waits=True)

                record["initial_tokens"] = len(plan.initial_ids)

                record["final_tokens"] = plan.final_max_tokens

                record["turns"] = tuple(labeled)

                records.append(SessionRecord(**record))

        if records:
            out[bm] = records

    return out


def load_all_eval_benchmarks(normalized_dir: Path = NORMALIZED_DIR) -> dict[str, list[SessionRecord]]:
    """Load all available normalized public datasets and repo eval datasets.

    Args:
        normalized_dir: Directory containing normalized JSONL files.

    Returns:
        Mapping from benchmark slug to ``SessionRecord`` lists.
    """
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
        fpath = normalized_dir / filename

        if fpath.is_file():
            benchmarks[slug] = load_sessions_jsonl(fpath)

    benchmarks.update(load_repo_eval_turns())

    benchmarks.update(load_local_captured_traces())

    return benchmarks


def load_pretrain_corpora(normalized_dir: Path = NORMALIZED_DIR) -> dict[str, list[SessionRecord]]:
    """Load disjoint pretraining corpora keyed by source name.

    Args:
        normalized_dir: Filesystem path of the normalized directory.

    Returns:
        The corpora.
    """
    corpora: dict[str, list[SessionRecord]] = {}

    for key, filename in (
        ("tracelab", "tracelab_pretrain.jsonl"),
        ("swesmith", "swesmith_pretrain.jsonl"),
        ("openhands", "openhands.jsonl"),
        ("taubench", "taubench.jsonl"),
    ):
        fpath = normalized_dir / filename

        if fpath.is_file():
            corpora[key] = load_sessions_jsonl(fpath)

    return corpora


def summarize_benchmarks(benchmarks: dict[str, list[SessionRecord]]) -> list[dict[str, Any]]:
    """Compute base rates and repeat statistics for each loaded benchmark.

    Args:
        benchmarks: Benchmarks used by this function.

    Returns:
        The rows.
    """
    from analysis.predictors.base import command_signature

    rows: list[dict[str, Any]] = []

    for bm, sessions in sorted(benchmarks.items()):
        turns = [t for s in sessions for t in s.turns]

        n = len(turns)

        if not n:
            continue

        seen_first = 0

        long_971 = 0

        long_1052 = 0

        long_1354 = 0

        for s in sessions:
            seen: set[str] = set()

            for t in s.turns:
                sig = command_signature(t.features)

                if sig not in seen:
                    seen_first += 1

                    seen.add(sig)

                if t.append_tokens >= 971:
                    long_971 += 1

                if t.append_tokens >= 1052:
                    long_1052 += 1

                if t.append_tokens >= 1354:
                    long_1354 += 1

        rows.append(
            {
                "benchmark": bm,
                "sessions": len(sessions),
                "turns": n,
                "has_real_waits": sessions[0].has_real_waits,
                "first_seen_frac": round(seen_first / n, 4),
                "rate_ge_971": round(long_971 / n, 4),
                "rate_ge_1052": round(long_1052 / n, 4),
                "rate_ge_1354": round(long_1354 / n, 4),
            }
        )

    return rows


def download_all() -> dict[str, Any]:
    """Download and normalize all four public datasets into ``data/external/``.

    Returns:
        The manifest.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)

    tl_stats = build_tracelab()

    hf_tok, _, wrapper_lens = _load_qwen_tokenizer()

    swe_stats = build_swesmith(hf_tok, wrapper_lens)

    oh_stats = build_openhands(hf_tok, wrapper_lens)

    tau_stats = build_taubench(hf_tok, wrapper_lens)

    manifest = {
        "tracelab": tl_stats,
        "swesmith": swe_stats,
        "openhands": oh_stats,
        "taubench": tau_stats,
    }

    (NORMALIZED_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return manifest


def main(argv: list[str] | None = None) -> int:
    """Run dataset download or summary inspection.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        Zero.
    """
    parser = argparse.ArgumentParser(description=__doc__)

    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("download", help="Download and normalize public datasets.")

    sub.add_parser("summary", help="Print summary statistics for normalized datasets.")

    args = parser.parse_args(argv)

    if args.cmd == "download":
        manifest = download_all()

        print("Download & normalization complete:")

        print(json.dumps(manifest, indent=2))

    benchmarks = load_all_eval_benchmarks()

    print("\nBenchmark summary:")

    for row in summarize_benchmarks(benchmarks):
        print(json.dumps(row))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

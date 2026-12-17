"""Generate three synthetic sessions for tests and smoke runs.

    fixture:swe-like      text, one tool call per turn, recorded latencies
    fixture:parallel      parallel tool calls and a user turn, both with explicit waits
    fixture:textless      no text (like sanitized TraceLab), lengths only

Lengths are computed with the serving tokenizer, as a real converter would.

    python -m traces.fixtures.make_fixtures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common.config import read_model_pin
from replayer.tokens import ChatTokenizer
from traces.schema import Observation, Session, Turn, write_sessions

OUT = Path(__file__).with_name("sample_sessions.jsonl")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the repository.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    }
]

TOOLS.extend(
    [
        {
            "type": "function",
            "function": {
                "name": "str_replace_editor",
                "description": "View or edit files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "enum": ["view", "create", "str_replace"]},
                        "path": {"type": "string"},
                        "view_range": {"type": "array", "items": {"type": "integer"}},
                    },
                    "required": ["command", "path"],
                },
            },
        }
    ]
)


def fake_listing(n: int) -> str:
    """Build a synthetic file listing with one path per line.

    Args:
        n: Number of.

    Returns:
        The fake listing.
    """
    return "\n".join(f"/repo/pkg/module_{i:03d}.py" for i in range(n))


def fake_code(n_lines: int) -> str:
    """Build synthetic source output with two lines per function.

    Args:
        n_lines: Number of lines.

    Returns:
        The fake code.
    """
    return "\n".join(f"{i + 1:6d}\tdef helper_{i}(x):\n      \treturn parse_date(x) + {i}" for i in range(n_lines // 2))


def fake_pytest(n_lines: int) -> str:
    """Build a passing test log with a fixed duration.

    Args:
        n_lines: Number of lines.

    Returns:
        The formatted text.
    """
    body = "\n".join(f"tests/test_utils.py::test_case_{i} PASSED" for i in range(n_lines - 2))
    return (
        f"============ test session starts ============\n{body}\n"
        f"============ {n_lines - 2} passed in 1.93s ============"
    )


def tool_turn(
    tok: ChatTokenizer, idx: int, text: str, name: str, args: dict[str, Any], output: str, latency: float | None
) -> Turn:
    """Build one tool turn with token counts from the fixture tokenizer.

    Args:
        tok: Tokens whose count assistant tokens is read.
        idx: Index passed to Turn.
        text: Text passed to Turn.
        name: Name passed to Observation.
        args: Arguments passed to Observation.
        output: Output passed to Observation.
        latency: Latency passed to Observation.

    Returns:
        The Turn.
    """
    call = [{"type": "function", "function": {"name": name, "arguments": args}}]

    return Turn(
        turn_idx=idx,
        assistant_len_tokens=tok.count_assistant_tokens(text, call),
        assistant_text=text,
        observations=[
            Observation(
                kind="tool",
                name=name,
                args=args,
                args_raw=json.dumps(args),
                output_text=output,
                output_chars=len(output),
                output_len_tokens=tok.count_text_tokens(output),
                latency_s=latency,
                latency_source="recorded" if latency is not None else "missing",
            )
        ],
    )


def build(tok: ChatTokenizer) -> list[Session]:
    """Build the sequential, parallel, and textless fixture sessions.

    Args:
        tok: Tokens whose name is read.

    Returns:
        The sessions.
    """
    name = tok.name

    _items_4 = [
        tool_turn(
            tok,
            0,
            "I'll start by exploring the repository.",
            "str_replace_editor",
            {"command": "view", "path": "/repo"},
            fake_listing(40),
            0.15,
        ),
        tool_turn(
            tok,
            1,
            "Let me find where parse_date is defined.",
            "bash",
            {"command": "grep -rn parse_date /repo | head -n 20"},
            "\n".join(f"/repo/pkg/module_{i:03d}.py:{i + 10}: return parse_date(x)" for i in range(12)),
            0.31,
        ),
    ]

    _items_4.extend(
        [
            tool_turn(
                tok,
                2,
                "Now let me read the utils module.",
                "str_replace_editor",
                {"command": "view", "path": "/repo/pkg/utils.py", "view_range": [1, 400]},
                fake_code(400),
                0.16,
            ),
            tool_turn(
                tok,
                3,
                "Let me run the tests.",
                "bash",
                {"command": "python -m pytest tests/test_utils.py -q"},
                fake_pytest(60),
                2.4,
            ),
        ]
    )

    _fields = {
        "session_id": "fixture:swe-like",
        "source": "fixture/swe-agent-like",
        "tokenizer": name,
        "system_prompt": "You are a helpful assistant that can interact with a computer to solve tasks.",
        "initial_user": "Fix the bug: parse_date() in /repo/pkg/utils.py drops the timezone. Make the tests pass.",
        "tools": TOOLS,
        "initial_len_tokens": None,
        "turns": _items_4,
    }

    _fields.update(
        {
            "final_len_tokens": tok.count_assistant_tokens(
                "The fix is complete and all tests pass.",
                [{"type": "function", "function": {"name": "submit", "arguments": {}}}],
            ),
            "meta": {"note": "hand-made fixture"},
        }
    )

    swe = Session(**_fields)

    swe.initial_len_tokens = len(tok.initial_prompt_ids(swe))

    par_calls = [
        {"type": "function", "function": {"name": "bash", "arguments": {"command": "ls tests"}}},
        {"type": "function", "function": {"name": "bash", "arguments": {"command": "git status"}}},
    ]

    _items_2 = [
        Observation(
            kind="tool",
            name="bash",
            args={"command": "ls tests"},
            output_text="test_cli.py\ntest_io.py",
            output_len_tokens=tok.count_text_tokens("test_cli.py\ntest_io.py"),
        )
    ]

    _items_2.extend(
        [
            Observation(
                kind="tool",
                name="bash",
                args={"command": "git status"},
                output_text="On branch main\nnothing to commit, working tree clean",
                output_len_tokens=tok.count_text_tokens("On branch main\nnothing to commit, working tree clean"),
            )
        ]
    )

    _items_3 = [
        Turn(
            turn_idx=0,
            assistant_len_tokens=tok.count_assistant_tokens("Checking the tests and the git state.", par_calls),
            observations=_items_2,
            parallel=True,
            wait_s=0.01,
        )
    ]

    _items_3.extend(
        [
            Turn(
                turn_idx=1,
                assistant_len_tokens=tok.count_assistant_tokens("Should the flag also apply to subcommands?"),
                wait_s=0.02,
                observations=[
                    Observation(
                        kind="user",
                        output_text="Yes, all subcommands.",
                        output_len_tokens=tok.count_text_tokens("Yes, all subcommands."),
                    )
                ],
            )
        ]
    )

    parallel = Session(
        session_id="fixture:parallel",
        source="fixture/openhands-like",
        tokenizer=name,
        system_prompt="You are an autonomous coding agent.",
        initial_user="Add a --verbose flag to the CLI.",
        tools=TOOLS[:1],
        turns=_items_3,
        final_len_tokens=40,
    )

    parallel.initial_len_tokens = len(tok.initial_prompt_ids(parallel))

    _items = [
        Turn(
            turn_idx=0,
            assistant_len_tokens=60,
            observations=[
                Observation(
                    kind="tool",
                    name="Read",
                    input_chars=80,
                    output_chars=200,
                    output_len_tokens=50,
                    latency_s=0.05,
                    latency_source="recorded",
                )
            ],
        )
    ]

    _items.extend(
        [
            Turn(
                turn_idx=1,
                assistant_len_tokens=45,
                observations=[
                    Observation(
                        kind="tool",
                        name="Grep",
                        input_chars=40,
                        output_chars=8000,
                        output_len_tokens=2000,
                        latency_s=0.4,
                        latency_source="recorded",
                    )
                ],
            )
        ]
    )

    _items.extend(
        [
            Turn(
                turn_idx=2,
                assistant_len_tokens=30,
                wait_s=1.2,
                observations=[
                    Observation(
                        kind="tool",
                        name="Bash",
                        input_chars=60,
                        output_chars=40,
                        output_len_tokens=10,
                        latency_s=1.1,
                        latency_source="recorded",
                    )
                ],
            )
        ]
    )

    textless = Session(
        session_id="fixture:textless",
        source="fixture/tracelab-like",
        tokenizer=name,
        initial_len_tokens=3000,
        turns=_items,
        final_len_tokens=120,
        meta={"note": "lengths only, like sanitized TraceLab"},
    )

    sessions = [swe, parallel, textless]
    if tok.revision is not None:
        for session in sessions:
            session.meta["tokenizer_revision"] = tok.revision
    return sessions


def main() -> None:
    """Generate the fixture file with the pinned serving tokenizer."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--output", default=str(OUT))
    args = p.parse_args()
    name, revision = read_model_pin()
    tok = ChatTokenizer(name, revision=revision)
    n = write_sessions(args.output, build(tok))
    print(f"wrote {n} sessions to {args.output}")


if __name__ == "__main__":
    main()

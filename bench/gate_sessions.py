"""Generate the schema-valid, text-less sessions used by the hardware gates.

Each session has a prefix of 4k or 16k tokens and two tool turns whose
observations are 64 tokens, one block plus 32 tokens, or 8k tokens long, each
after a 10 s tool wait. The observation length is the tool output alone; the
replayed append adds the chat-template wrapper around it. Filler token IDs
come from the replayer, so the sessions carry no text.

Sessions name the pinned tokenizer and revision and disable thinking, matching
the captured traces, so they replay through the same planner and proxy.

    python -m bench.gate_sessions OUT.jsonl [--wait-s 10]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common.config import read_model_pin
from traces.schema import Observation, Session, Turn, write_sessions

PREFIX_TOKENS = (4096, 16384)
ASSISTANT_TOKENS = 64

FINAL_TOKENS = 32
WAIT_S = 10.0
TURNS = 2


def append_lengths(block_size: int) -> tuple[int, ...]:
    """Return the gate observation lengths: 64 tokens, one block plus 32, and 8k.

    Args:
        block_size: Block size.

    Returns:
        The computed result.
    """
    return (64, block_size + 32, 8192)


def gate_sessions(block_size: int = 16, wait_s: float = WAIT_S) -> list[Session]:
    """Build one session per prefix and observation length.

    Args:
        block_size: Worker KV block size in tokens.
        wait_s: Recorded tool wait per turn, in seconds.

    Returns:
        Validated sessions whose IDs encode the prefix and observation lengths.
    """
    model, revision = read_model_pin()
    sessions = []

    for prefix in PREFIX_TOKENS:
        for length in append_lengths(block_size):
            tool = "long_output" if length >= 2048 else "short_output"

            turns = [
                Turn(
                    turn_idx=i,
                    assistant_len_tokens=ASSISTANT_TOKENS,
                    observations=[
                        Observation(
                            kind="tool",
                            role="user",
                            name=tool,
                            output_len_tokens=length,
                            latency_s=wait_s,
                            latency_source="recorded",
                        )
                    ],
                    wait_s=wait_s,
                )
                for i in range(TURNS)
            ]

            sessions.append(
                Session(
                    session_id=f"gate:x{prefix}-a{length}",
                    source="gate",
                    tokenizer=model,
                    chat_template_kwargs={"enable_thinking": False},
                    initial_len_tokens=prefix,
                    turns=turns,
                    final_len_tokens=FINAL_TOKENS,
                    meta={"tokenizer_revision": revision, "generator": "bench.gate_sessions"},
                )
            )

    return sessions


def main(argv: list[str] | None = None) -> int:
    """Write the gate sessions to a JSONL file.

    Args:
        argv: Argv.

    Returns:
        The computed result.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--wait-s", type=float, default=WAIT_S)
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args(argv)
    n = write_sessions(args.out, gate_sessions(args.block_size, args.wait_s))
    print(f"wrote {n} sessions to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

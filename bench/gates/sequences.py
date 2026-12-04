"""Build the P/D correctness prompt sequences and their plain-server references.

Prompts are windows of the repository's own documentation text, so greedy
outputs are rarely decided by near-tied logits. The plain server generates
each turn of each sequence with the top-2 logprob margin of every token.
P/D checks build later prompts from the tokens P/D generated, and compare a
turn with the reference only while the prompts agree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from analysis import equivalence
from bench.client import WorkerClient, text_prompt

PREFIX_TOKENS = 4096


GEN_TOKENS = 64


TOOL_WAIT_S = 10.0


# Exact ties in the reference's top-2 logprobs; a divergence there is a tie-break flip.
TIE_MARGIN = 1e-6


def first_divergence(reference: list[int], other: list[int]) -> int | None:
    """Return the first differing token position, or None for equal outputs."""
    return equivalence.first_divergence(reference, other)


@dataclass
class Sequence:
    """A multi-turn prompt sequence and the reference output of each turn.

    Later prompts append each turn's generation and the next tool output, as a
    session does. P/D checks build their prompts from the tokens P/D actually
    generated, so a pull never maps D's KV onto different tokens.

    Attributes:
        name: Check that uses the sequence.
        salt: Cache salt isolating the sequence from other checks.
        prefix: First prompt.
        appends: Token IDs appended after each generation, one per later turn.
        outputs: Reference generations, filled by the single server.
        margins: Reference top-2 logprob margin per generated token.
    """

    name: str
    salt: str
    prefix: list[int]
    appends: list[list[int]]
    outputs: list[list[int]] = field(default_factory=list)
    margins: list[list[float]] = field(default_factory=list)

    def prompt(self, turn: int, generated: list[list[int]] | None = None) -> list[int]:
        """Return the prompt of ``turn`` built from ``generated`` (default: the reference outputs)."""
        generated = self.outputs if generated is None else generated
        tokens = list(self.prefix)
        for i in range(turn):
            tokens += generated[i] + self.appends[i]
        return tokens

    def compare(self, turn: int, generated: list[list[int]]) -> dict[str, Any]:
        """Compare a P/D generation of ``turn`` with the reference for the same prompt.

        Returns:
            ``equal`` (None when an earlier turn diverged, so the prompts differ),
            ``first_divergence``, and the reference's top-2 margin there with ``tie``.
        """
        if self.prompt(turn, generated) != self.prompt(turn):
            return {"equal": None, "first_divergence": None, "note": "prompt differs after an earlier divergence"}
        position = first_divergence(self.outputs[turn], generated[turn])
        margins = self.margins[turn] if turn < len(self.margins) else []
        margin = margins[position] if position is not None and position < len(margins) else None
        return {
            "equal": position is None,
            "first_divergence": position,
            "reference_margin": margin,
            "tie": margin is not None and margin <= TIE_MARGIN,
        }


def sequences(block: int) -> dict[str, Sequence]:
    """Build the correctness sequences deterministically, so references and P/D prompts match."""
    append = block + 32
    specs = {
        "prefix_cache": 1,
        "p_to_d": 0,
        "d_to_p": 1,
        "staged_reuse": 1,
        "direct_d-plain": 2,
        "direct_d-placeholder": 2,
        "probe_p_to_d": 0,
        "probe_d_to_p": 1,
    }
    out = {}
    for i, (name, turns) in enumerate(specs.items()):
        out[name] = Sequence(
            name=name,
            salt=f"gate-{name}",
            prefix=text_prompt(PREFIX_TOKENS, 100 + i),
            appends=[text_prompt(append, 200 + 10 * i + t) for t in range(turns)],
        )
    return out


async def run_references(client: WorkerClient, seqs: dict[str, Sequence]) -> None:
    """Generate every turn of every sequence on the plain server, with logprob margins."""
    for seq in seqs.values():
        seq.outputs, seq.margins = [], []
        for turn in range(len(seq.appends) + 1):
            result = await client.complete(seq.prompt(turn), GEN_TOKENS, cache_salt=seq.salt, logprobs=2)
            seq.outputs.append(result.token_ids)
            seq.margins.append(result.top2_margins)


def outputs_equal(*comparisons: dict[str, Any]) -> bool:
    """Return whether every comparable turn matched and the first turn was comparable."""
    return bool(comparisons) and comparisons[0]["equal"] is True and all(c["equal"] is not False for c in comparisons)


def outputs_equal_or_tied(*comparisons: dict[str, Any]) -> bool:
    """Return whether every turn matched, diverged at an exact tie, or follows such a tie."""
    return all(c["equal"] is not False or c.get("tie") for c in comparisons)

"""Command that pretrains proxy predictors and writes their ``.npz`` checkpoints.

Input turns come from ``proxy.predictors.turns.load_turns``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from proxy.predictors import PREDICTORS, make_predictor
from proxy.predictors.turns import PRETRAIN_SETTINGS, load_turns

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    """Build parser.

    Returns:
        Result of build parser.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--predictor",
        choices=sorted(PREDICTORS.keys()),
        help="Registered predictor name to pretrain.",
    )

    target.add_argument(
        "--all",
        action="store_true",
        help="Pretrain all registered predictors.",
    )

    parser.add_argument("--input", nargs="+", type=Path, required=True, help="Input JSONL file paths.")
    parser.add_argument("--out", type=Path, default=None, help="Output checkpoint path (required with --predictor).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output checkpoint directory (required with --all).",
    )

    parser.add_argument("--min-history", type=int, default=20, help="Cold-start turn cutoff.")
    parser.add_argument("--default-p-long", type=float, default=0.0, help="Cold-start default probability.")

    parser.add_argument("--max-turns", type=int, default=None, help="Optional maximum turns via strided subsampling.")
    parser.add_argument("--latency-scale", type=float, default=1.0, help="Multiplier applied to input waits.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer override for trace-schema inputs.")

    parser.add_argument("--max-model-len", type=int, default=None, help="Context limit for trace-schema planning.")
    parser.add_argument("--margin-tokens", type=int, default=None, help="Reserved margin for trace-schema planning.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run offline pretraining from the command line and write ``.npz`` checkpoints.

    Args:
        argv: Optional command-line argument list.

    Returns:
        Exit status code ``0`` on success.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.predictor is not None:
        if args.out is None:
            parser.error("--out is required with --predictor")
        if args.out_dir is not None:
            parser.error("--out-dir cannot be used with --predictor")
    else:
        if args.out_dir is None:
            parser.error("--out-dir is required with --all")

        if args.out is not None:
            parser.error("--out cannot be used with --all")

    try:
        settings = replace(
            PRETRAIN_SETTINGS,
            max_model_len=PRETRAIN_SETTINGS.max_model_len if args.max_model_len is None else args.max_model_len,
            margin_tokens=PRETRAIN_SETTINGS.margin_tokens if args.margin_tokens is None else args.margin_tokens,
        )
    except ValueError as error:
        parser.error(str(error))

    turns = load_turns(
        args.input,
        latency_scale=args.latency_scale,
        max_turns=args.max_turns,
        tokenizer=args.tokenizer,
        settings=settings,
    )

    if args.predictor is not None:
        jobs = [(args.predictor, args.out)]
    else:
        jobs = [(name, args.out_dir / f"{name}.npz") for name in sorted(PREDICTORS.keys())]

    for name, out_path in jobs:
        predictor = make_predictor(
            name,
            min_history=args.min_history,
            default_p_long=args.default_p_long,
            online_adapt=True,
        )
        predictor.fit_offline(turns)

        predictor.save_checkpoint(out_path)
        print(json.dumps({"predictor": name, "n_turns": len(turns), "checkpoint": str(out_path)}), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

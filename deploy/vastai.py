"""Inspect or rent a Vast.ai offer for a two- or four-GPU A100 benchmark profile."""

from __future__ import annotations

import argparse
import json
import math
import re
from importlib import import_module
from typing import Any

DEFAULT_OFFERS = {2: 63442037, 4: 63424236}

DEFAULT_DISK_GIB = 80


def _client() -> Any:
    """Client.

    Returns:
        The computed result.

    Raises:
        ModuleNotFoundError: Raised when this operation fails.
        SystemExit: Raised when this operation fails.
    """
    try:
        sdk = import_module("vastai")
    except ModuleNotFoundError as exc:
        if exc.name != "vastai":
            raise
        raise SystemExit("Install the Vast.ai SDK using the Vast.ai runbook.") from exc
    # If a create request times out, the operator can inspect their instances before retrying.
    return sdk.VastAI(retry=1)


def _validate_rent_args(args: argparse.Namespace, rent_parser: argparse.ArgumentParser) -> None:
    """Reject an unconfirmed, unpinned, or nonpositive rent request.

    Args:
        args: Args.
        rent_parser: Rent parser.
    """
    if args.command != "rent":
        return
    if not args.yes:
        rent_parser.error("billable rentals require --yes")
    if not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", args.image):
        rent_parser.error("--image must be pinned with @sha256:<64 lowercase hex digits>")
    if not math.isfinite(args.max_hourly) or args.max_hourly <= 0:
        rent_parser.error("--max-hourly must be finite and positive")


def main(argv: list[str] | None = None) -> int:
    """Look up a verified on-demand offer and rent it only with explicit confirmation.

    Args:
        argv: Argv.

    Returns:
        The computed result.

    Raises:
        SystemExit: Raised when this operation fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect_parser = commands.add_parser("inspect", help="Show the current offer and price for the requested disk")
    rent_parser = commands.add_parser("rent", help="Create an SSH instance from the offer")

    for command in (inspect_parser, rent_parser):
        command.add_argument(
            "--gpus", type=int, choices=tuple(DEFAULT_OFFERS), default=4, help="GPU count (default: 4)"
        )
        command.add_argument("--offer-id", type=int, help="Offer ID (default: the reference offer for --gpus)")
        command.add_argument("--disk-gib", type=int, default=DEFAULT_DISK_GIB)
    rent_parser.add_argument("--image", required=True, help="SSH-compatible image pinned by digest")

    rent_parser.add_argument("--max-hourly", type=float, required=True, help="Maximum quoted USD/hour before bandwidth")
    rent_parser.add_argument("--yes", action="store_true", help="Confirm billable rental")
    args = parser.parse_args(argv)
    offer_id = args.offer_id if args.offer_id is not None else DEFAULT_OFFERS[args.gpus]
    if offer_id <= 0 or args.disk_gib <= 0:
        parser.error("--offer-id and --disk-gib must be positive")

    _validate_rent_args(args, rent_parser)
    vast = _client()
    # This query uses the API's raw MB units and the on-demand SDK search defaults.

    offers = vast.search_offers(
        query={
            "id": {"eq": offer_id},
            "gpu_name": {"eq": "A100 SXM4"},
            "num_gpus": {"eq": args.gpus},
            "gpu_ram": {"gte": 39000, "lte": 42000},
            "cuda_max_good": {"gte": 13.0},
            "direct_port_count": {"gte": 1},
            "disk_space": {"gte": args.disk_gib},
        },
        storage=args.disk_gib,
    )

    offer = next((offer for offer in offers if offer.get("id") == offer_id), None)
    if offer is None:
        parser.error(f"offer {offer_id} is unavailable or no longer matches the {args.gpus}x A100 SXM4 40 GB profile")
    if args.command == "inspect":
        print(json.dumps(offer, indent=2))
        return 0
    hourly = offer.get("dph_total")

    if type(hourly) not in (float, int) or not 0 < hourly <= args.max_hourly:
        rent_parser.error(f"quoted hourly rate {hourly!r} is missing, invalid, or above --max-hourly")

    result = vast.create_instance(
        id=offer_id,
        image=args.image,
        disk=args.disk_gib,
        label=f"kv-routing-{offer_id}",
        env={"BENCH_IMAGE": args.image, "BENCH_VAST_OFFER_ID": str(offer_id)},
        ssh=True,
        direct=True,
        cancel_unavail=True,
    )

    if result.get("success") is False or not result.get("new_contract"):
        raise SystemExit(f"Vast.ai did not return a new contract ID: {result}")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

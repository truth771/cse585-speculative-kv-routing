"""Publish a proxy routing table from the spec point or a calibration JSON.

Usage::

    python -m analysis.model.thresholds
    python -m analysis.model.thresholds --calibration PARAMS.json --thresholds TABLE.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.model import calibrate, routing_table, spec


def _publish_calibrated_table(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Publish the routing table stored in a calibration result.

    Args:
        parser: Parser that reports an unreadable calibration file.
        args: Parsed options naming the calibration file, table path, and max load.
    """
    try:
        result = json.loads(args.calibration.read_text(encoding="utf-8"))
        _, revision = spec.load_spec()
        table = routing_table.build_routing_table(
            calibrate.parameters_from(result),
            revision,
            params=result["label"],
            waste=calibrate.waste_from(result),
            max_load=args.max_load,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    routing_table.publish_table(args.thresholds, table)


def main() -> None:
    """Publish a spec or calibrated routing table YAML."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thresholds", type=Path, default=Path(__file__).with_name("thresholds.yaml"))
    parser.add_argument(
        "--calibration", type=Path, help="Publish the table from a calibrate.py result instead of the spec point"
    )
    parser.add_argument(
        "--max-load",
        type=int,
        default=routing_table.ROUTING_LOADS[-1],
        help="Largest decode batch row to publish with --calibration",
    )
    args = parser.parse_args()

    if args.calibration is None and args.max_load != routing_table.ROUTING_LOADS[-1]:
        parser.error("--max-load applies only with --calibration")

    if args.calibration is not None:
        _publish_calibrated_table(parser, args)
        return

    p, revision = spec.load_spec()
    table = routing_table.build_routing_table(p, revision)
    routing_table.publish_table(args.thresholds, table)


if __name__ == "__main__":
    main()

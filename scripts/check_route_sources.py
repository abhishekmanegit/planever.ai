from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.route_sources import RouteSourceStatusStore, refresh_source_checks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check configured route source URLs and cache reachability status."
    )
    parser.add_argument("--timeout", type=float, default=6.0)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Print the cached summary without making network requests.",
    )
    parser.add_argument("--out", help="Override the status cache path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.offline:
        summary = RouteSourceStatusStore(args.out).summary()
    else:
        summary = refresh_source_checks(timeout=args.timeout, path=args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

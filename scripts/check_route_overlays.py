from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.route_overlays import RouteOverlayStore, make_template, overlay_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate local licensed route schedule/fare overlays."
    )
    parser.add_argument("--dir", help="Overlay directory override.")
    parser.add_argument(
        "--make-template",
        metavar="SOURCE_ID",
        help="Write a blank template for this route source id.",
    )
    parser.add_argument("--out", help="Template output path.")
    parser.add_argument("--limit", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.make_template:
        out = (
            Path(args.out)
            if args.out
            else overlay_dir(args.dir) / f"{args.make_template}_template.json"
        )
        path = make_template(args.make_template, out, limit=args.limit)
        print(json.dumps({"template": str(path), "state": "template"}, indent=2))
        return
    summary = RouteOverlayStore(args.dir).status()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

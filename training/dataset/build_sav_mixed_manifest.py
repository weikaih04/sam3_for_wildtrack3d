"""Build a deterministic SA-V manifest containing manual and auto masklets.

The prepared SA-V ``train.jsonl`` references one manual annotation per video.
The extracted shards also contain an ``*_auto.json`` annotation for most
videos.  This utility keeps both as separate dataset records so the standard
VOS sampler can mix the two supervision sources without changing video decode
or mask loss code.
"""

import argparse
import json
from pathlib import Path


def build(root: Path, source: Path, output: Path) -> tuple[int, int]:
    root = root.resolve()
    records = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    mixed = []
    manual_count = auto_count = 0
    for record in records:
        manual = dict(record)
        manual["annotation"] = record["manual"]
        manual["annotation_type"] = "manual"
        mixed.append(manual)
        manual_count += 1

        video_rel = Path(record["video"])
        auto_rel = video_rel.with_name(video_rel.stem + "_auto.json")
        if (root / auto_rel).is_file():
            auto = dict(record)
            auto["annotation"] = auto_rel.as_posix()
            auto["annotation_type"] = "auto"
            mixed.append(auto)
            auto_count += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        for record in mixed:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
    return manual_count, auto_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manual, auto = build(args.root, args.source, args.output)
    print(f"Wrote {manual + auto} records ({manual} manual, {auto} auto) to {args.output}")


if __name__ == "__main__":
    main()

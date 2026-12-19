"""Read the selected EP64 matrix without loading any device libraries."""
import json
from pathlib import Path

CASES = [json.loads(line) for line in Path(__file__).with_name("matrix.jsonl").read_text().splitlines()]

if __name__ == "__main__":
    import sys
    for item in CASES:
        if not sys.argv[1:] or item["id"].startswith(tuple(sys.argv[1:])):
            print(item["id"])

"""Summarize one rank-0 sweep JSONL. Reject incomplete or concatenated cases."""
import argparse
import json
from pathlib import Path


def percentile(values, p):
    ordered = sorted(values)
    x = (len(ordered) - 1) * p
    i = int(x)
    return ordered[i] + (ordered[min(i + 1, len(ordered) - 1)] - ordered[i]) * (x - i)


def summarize(group, raw):
    matrix = Path(__file__).resolve().parent / group / "matrix.jsonl"
    cases = {c["id"]: c for c in map(json.loads, matrix.read_text().splitlines())}
    values = {}
    with raw.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            key = row["id"]
            config = row["warm"], row["rounds"], row["repeat"]
            previous, spans = values.setdefault(key, (config, []))
            if not row["valid"] or previous != config or row["base"] != len(spans):
                raise ValueError(f"{key}: invalid run, duplicate case or missing chunks")
            spans.extend(row["span"])
    if not values:
        raise ValueError("No measurements")
    print("case,path,topology,aivs,bytes_per_aiv,repeat,rounds,p50_us,p95_us,GB_s_per_initiator")
    for key, ((warm, rounds, repeat), spans) in values.items():
        if len(spans) != warm + rounds or rounds <= 0:
            raise ValueError(f"{key}: incomplete measurement")
        c = cases[key]
        p50, p95 = (percentile(spans[warm:], q) for q in (0.50, 0.95))
        gb = c["aiv"] * c["bytes_per_aiv"] * repeat / (1000 * p50)
        print(key, c["path"], c["topology"], c["aiv"], c["bytes_per_aiv"], repeat,
              rounds, f"{p50:.4f}", f"{p95:.4f}", f"{gb:.3f}", sep=",")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["bytes96", "more96", "ports96", "gran96", "ring96"])
    p.add_argument("raw", type=Path)
    args = p.parse_args()
    summarize(args.group, args.raw)

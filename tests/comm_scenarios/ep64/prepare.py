"""Assemble one isolated EP64 test tree from common sources and variant files."""
import argparse
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
GROUPS = {"night96": 0, "focus96": 0, "bytes96": 456, "more96": 248,
          "ports96": 17, "gran96": 44, "ring96": 68}


def prepare(group):
    # build.py locates the repo two levels above TEST_ROOT.
    out = BASE.parent / ("_ep64_run_" + group)
    files = {Path("native/extension.cpp"): BASE / "native/extension.cpp"}
    for src in (BASE / "native/include").rglob("*.hpp"):
        files[src.relative_to(BASE)] = src
    for name in ("build.py", "clock_align.py", "dispatch96.py"):
        files[Path(name)] = BASE / name
    header = Path("native/include/comm_scenario_test/dynamic96.hpp")
    if group == "night96":
        files[Path("dynamic96.py")] = BASE / "dynamic96.py"
    elif group == "focus96":
        files[header] = HERE / group / "dynamic96.hpp"
        files[Path("dynamic96.py")] = HERE / group / "dynamic96.py"
    else:
        impl = "more96" if group == "more96" else "bytes96"
        runner = "ports96" if group == "gran96" else group
        files[header] = HERE / impl / "dynamic96.hpp"
        files[Path("clock_align.py")] = HERE / "bytes96/clock_align.py"
        files[Path("sweep.py")] = HERE / runner / "sweep.py"
        files[Path("matrix.py")] = HERE / "matrix.py"
        files[Path("matrix.jsonl")] = HERE / group / "matrix.jsonl"
        if runner == "ports96":
            files[Path("watch.py")] = HERE / runner / "watch.py"
        cases = [json.loads(line) for line in files[Path("matrix.jsonl")].read_text().splitlines()]
        if not len(cases) == len({c["id"] for c in cases}) == GROUPS[group]:
            raise ValueError(f"Invalid case count or duplicate IDs in {group}")
    for rel, src in files.items():
        target = out / rel
        if target.exists() and target.read_bytes() != src.read_bytes():
            raise SystemExit(f"{target} differs. Archive the generated directory before preparing it again.")
    for rel, src in files.items():
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(src, target)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    prepare(parser.parse_args().group)

# GLM5.5 BS96 Dispatch benchmark

Apply this overlay at the root of the PR #50 checkout at `6323e9b8e462d91be91b9b3bb448982330056821`. Only the isolated test extension and benchmark are affected. The package excludes credentials, lab launchers and native binaries.

## Reproduce

Install the PR's dependencies including the deep-jit submodule, compatible deep_gemm SymmBuffer extension, CANN and torch_npu. The lab used CANN 9.3 beta1 targeting dav-3510. Use eight hosts with eight contiguous ranks per host. Choose a distinct master port, configure the local HCCL interfaces and export the same MASTER_ADDR and MASTER_PORT on each host. On each host, from the repository root, set NODE_RANK to 0 through 7. Use a new output file per run.

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
cd tests/comm_scenarios
python -B dispatch96.py --self-test
python -B -m unittest test_dispatch96
python -B build.py
mkdir -p results
python -B dispatch96.py --node "$NODE_RANK" --output results/trial.jsonl \
  --warmup 10 --rounds 100 --cases pull3 pull8 pull8g push3 push8 push8g \
  read1 read2 read2g write1 write2 write2g read2port write2port mixed g2push
```

For the slot and window sweep use a fresh output path and select `--cases pull3 pull8 pull4w9 pull6w9 pull3w2 pull3w3 pull4w3 pull6w3 pull8w3 pull8w4`. The number after pull is the UB slot count per owner. Window w lets owner e proceed only after local expert e-w is ready. Default w9 has no gate. For example w2 lets e0 and e1 overlap, then gates e2 on e0. A g suffix schedules the local half first without a group barrier. Optional `--full` adds waits and is for diagnosis only.

Rank 0 appends one JSON object per measured iteration (64 rank records) and one statistical summary per completed configuration. Keep all cases and iterations in their launch order. The results archive includes companion *.config.json files with actual job outcome and occupancy. To replay an archive, extract the raw files into results/ and pass the file stems to `python -B report96.py TAG1 TAG2`. This recreates BS96.md, summary.json and BS96-evidence.zip. For a standalone successful run after verifying exit on all eight nodes, the companion file can be generated with

```bash
python - <<'PY'
import json, pathlib
f = pathlib.Path("results/trial.jsonl")
rows = [a for a in map(json.loads, f.open()) if "all_ready" in a]
assert rows and all(x["rounds"]==100 for x in rows)
cfg = dict(cases=[x["case"] for x in rows], rounds=100, warmup=10,
           nodes_ok=[True]*8, full=rows[0]["full"], free_start=None, free_end=None)
f.with_suffix(".config.json").write_text(json.dumps(cfg))
PY
python -B report96.py trial
```

## Interpretation

The benchmark models routing and dispatch, including the TopK scan, count and first route, overflow routes, prefix publication, host-to-host transfers and local progress visibility. Each rank receives 768 rows, including 672 from other hosts. Output layout is synthetic planar Token and Scale. Input generation, buffer poisoning and URMA channel creation are outside timing. The mock data excludes byte 0x7f. The Push check cannot be reused with unrestricted FP8 data without a safe encoding. Pack2 changes the source layout before timing. There is no GMM, weight loading, SwiGLU or Combine. Do not project end-to-end operator speedups from this experiment.

Use e0 ready, all expert readiness, and effective cross-host GB/s/card together. The first issue timestamp includes local transfers and preparation of the descriptor. An expert is ready when the observer sees all four shards at 8. This is the software-visible dispatch gate for that expert. All expert times are measured from the aligned release. Throughput counts each received remote Token and Scale exactly once, independent of any forwarding or staging.

## P0¨CP4 Balanced push suite

Run the same distributed launcher with one of the two argument lists below. Use distinct output names and save each launch's companion configuration with the correct cases, rounds, warmup, full, lead_us (70000), free_start, free_end and nodes_ok as above.

```bash
--cases pull3 pull8 push8 p0 p1ctrl p1 p2 p3 p4 p34 pull8w4
--cases pull3 pull8 p2 p4 p24 p24s3 p24s4 p34 pull8w4
```

After extracting the evidence archive into results/, replay the measurements using `python -B report_push96.py b1218173137 b1218173549`. Use light timing. The P-series report derives e0 wait durations from per-owner timestamps and preserves full samples even for runs with late senders. The first build predates p24 and omits the separate first-row check cost from the p1ctrl check counter, so the report leaves that cell blank. The second build supports both lists. See the report for the experiment definitions. No model output or GMM latency is measured.

## Split-owner e0 and URMA trials

Execute the same eight-host launcher in light mode. Use a fresh output file for each matrix, 10 warmups and 100 measured rounds. Window defaults to 9 except pull8w4. The first batch predates sparse Jetty initialization, so its absolute times may differ slightly when run on the final build. Repeat the baseline on every build.

    --cases pull3 pull8w4 p24 mte_0 mte_8 mte_12 mte_16 mte_20 mte_24 mte_28 dual_pre_24 two_pre_24
    --cases pull8w4 mte_16 dual_16 two_16 two_pre_16 dual_pre_16 cross_16 cross_pre_16 dual_fast_16 two_fast_16 cross_fast_16 dual_fast_24 two_fast_24 cross_fast_24 mte_24 pull3

Suffix 0 keeps all 32 owners on e0 and then e1. Suffix N reserves N owners for e0 and the other 32-N for e1, then all resume the ordinary e2+ loop independently. Each expert retires on four shards with the appropriate number of contributions. Even blocks 9..24 (logical AIV0 indices) are senders after scatter. Their four destinations are sender + 16*j. For dual, lane 1 is selected when sender % 4 equals rank % 4. Two and cross force lane 1. Cross pushes only into the other 32-rank half, pulling the local half. All e1..e8 transfers are MTE2 Pull. The timed URMA path constructs a contiguous 7424-byte packet in the local registered buffer, posts a single WRITE per remote row and rings one checkpoint doorbell per sender. Each staging row remains valid through CQ retirement. Intra-host sends use MTE3 in full push configurations.

Pre runs a separate initialization kernel before each timed invocation. Its per-sender state image is stored only inside the local symmetric allocation for that iteration and never exported to any log. Do not reuse the snapshot across iterations or concurrently with other writers to the same queues. Fast includes setup inside timing and restricts the device peer loop to the four eligible peers. The generic Jetty API retains the full peer loop by default. Logical lane WQE counts are validated per owner. The benchmark does not sample physical port counters.

Replay an extracted evidence archive from results/ using report_split96.py with the recorded run tags as positional arguments. This requires no accelerator. For a new run use the same companion configuration format. The report includes max(e0,e1) per sample, all-expert readiness, and a separate check including sender completion. No GMM or model output is measured.

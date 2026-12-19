# EP64 通信 Benchmark

基于 `codex/pr18-benchmark` 的 `6323e9b`。本分支只扩展测试代码。设备端使用独立扩展，沿用仓库的 SymmBuffer。动态路由测试覆盖 Metadata 和 Dispatch，不含真实 GMM、Combine 或跨轮生产缓冲复用。请用正式算子的 timer 和 PMU 验证端到端收益。

## 选择实验

| 组 | 测试内容 | 入口或用例前缀 |
|---|---|---|
| night96 | GLM5.5 BS96 动态 TopK，三槽 Pull、混合 Push、e1 预读和动态并发 | dynamic96.py，p3 / Uready3 / Mready3 |
| focus96 | 延迟后续专家或增加本地门槛，诊断 e0 竞争 | dynamic96.py，p3 / only0 / only01 / gate0 |
| bytes96 | 456 组，MTE2 / MTE3 / URMA READ / WRITE，512 B 到 128 KiB | A B C D |
| more96 | 248 组，多行、流水深度、端点、稀疏观察及 ACK | ACK F LANE MODEL PERM ROWS SMALL |
| ports96 | 17 组，链路计数器方向及空载对照 | P |
| gran96 | 44 组，连续载荷、指令拆分及对齐 | K |
| ring96 | 68 组，节点轮换、方向对照和填充 | R Pad |

每个组的同名内核可能有不同的参数含义。运行 `prepare.py` 将共用代码与该组的差异组装到独立目录，隔离头文件、构建目录和 JIT 缓存。不要混用不同组的二进制。生成目录已被 Git 忽略，源文件有变动时请先归档旧目录。

## 本地自检

在仓库根目录执行。以下步骤无需 NPU。

```bash
(cd tests/comm_scenarios && python -B -m unittest test_dispatch96 test_cases test_checkpoint test_matrix)
python -B tests/comm_scenarios/dispatch96.py --self-test
python -B tests/comm_scenarios/dynamic96.py --self-test
python -B tests/comm_scenarios/ep64/prepare.py bytes96
python -B tests/_ep64_run_bytes96/matrix.py B0
```

## 运行 EP64

准备好子模块、CANN、匹配版本的 PyTorch、torch_npu、NumPy 和已构建的 deep_gemm 原生扩展。实测环境使用 CANN 9.3 beta、8 节点各 8 卡，按节点连续编号。八台主机设置相同的 MASTER_ADDR、MASTER_PORT，各自设置 NODE_RANK 为 0 到 7 和本机 HCCL 网卡。每台启动一个 Python 进程，脚本自行派生八个 worker。每次使用全新输出目录，八台都成功退出后再采信结果。不要用 python -O 关闭校验。

在每台机器从仓库根目录执行下列命令。若使用共享文件系统，同一份代码只准备一次，确保各节点输出目录独立。

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OUT="$PWD/tests/comm_scenarios/results/bytes-trial-$NODE_RANK"
mkdir -p "$OUT"
python -B tests/comm_scenarios/ep64/prepare.py bytes96
python -B tests/_ep64_run_bytes96/build.py
python -B tests/_ep64_run_bytes96/sweep.py --node "$NODE_RANK" \
  --batches B0 --smoke --output "$OUT/raw.jsonl"
```

正式扫描移除 `--smoke`，用 `--batches A B C D` 选择完整 bytes96。按 ID 前缀匹配，使用 matrix.py 可预览。more96 的端点由矩阵中每条记录的 lane 决定。端口采样组另有下文的观察进程要求。

在节点 0 汇总每个用例，按 ID 拼接分块并剔除预热。用 matrix.py 的 ID 列表核对有无整组缺失。

```bash
python -B tests/comm_scenarios/ep64/summarize.py bytes96 "$OUT/raw.jsonl" > "$OUT/summary.csv"
```

动态 Dispatch 使用另一个独立目录。Balanced 只用于生成输入，动态设备路径从实际 TopK 计算各专家的行数和来源。可切换到 shuffled、uniform 或 skew。早期固定场景另见 [DISPATCH96.md](../DISPATCH96.md)。

```bash
export OUT="$PWD/tests/comm_scenarios/results/dynamic-trial-$NODE_RANK"
mkdir -p "$OUT"
python -B tests/comm_scenarios/ep64/prepare.py night96
python -B tests/_ep64_run_night96/build.py
python -B tests/_ep64_run_night96/dynamic96.py --node "$NODE_RANK" \
  --route balanced --cases p3 Uready3 Mready3 --warmup 4 --rounds 40 \
  --lead-us 140000 --output "$OUT/raw.jsonl"
```

节点 0 的 JSONL 含每轮 64 卡数据和各用例汇总。ready 是逐专家就绪，ready_max64 先取轮内最慢卡，all_ready 取全网九专家完成。focus96 中 only0 和 only01 人为延迟后续专家，只用于诊断。

## 端口采样

ports96 和 gran96 在 rank 16 和 58 通过文件握手读取硬件计数器。先在这两个 rank 所在的宿主机分别启动 watch.py，默认对应节点 2 的设备 0 和节点 7 的设备 2。核实本机物理设备映射以及 hccn_tool 的端口编号，设备映射不同请适配 watch.py 中的 ports。若标记文件位于容器内，在宿主机设置 BENCH_CONTAINER 为对应容器名。OUT 必须是同一节点上运行者可见的绝对路径，采样进程需能访问该目录。下面以完整 ports96 为例，先准备该组再执行，DEVICE 为上述设备号。

```bash
RUN=tests/_ep64_run_ports96
python -B "$RUN/watch.py" "$OUT" "$DEVICE" $(python -B "$RUN/matrix.py" P) > "counters-$DEVICE.jsonl"
```

八节点随后运行该组的 sweep.py，使用 `--batches P`。gran96 对应前缀 K。观察进程与 sweep 必须选择相同用例和顺序，不要使用 smoke 或复用标记文件。缺少观察进程将超时。计数器按批次前后做差，包含背景流量。

## 指标口径

- span 从最早发起到最后完成。MTE2 包含本地写回，单发 read 单列到 UB 的时间。URMA READ 观察 CQ。写入类用接收端观察时间，localspan 为发端排空或 CQ。关注观察器开销和跨卡校时误差。
- 有效 GB/s 按每发起卡的 AIV 数 × 每核字节 × 重复次数 ÷ P50 微秒 ÷ 1000 计算。它包含软件开销，不能解释为物理端口峰值。超过 64 KiB 的 MTE 搬运涉及软件分段。
- 测试载荷排除了保留哨兵。稀疏观察及 ACK 是诊断指标，不能当成生产环境的数据完成协议。每批结束后另做全量正确性验证。
- 原始记录、设备二进制、实验室部署脚本和登录信息不随分支分发。

# EP32 BS32 首专家 Dispatch Push

这个实验来自 `f7e00bd`。发送侧 AIV1 用 MTE3 把发往首专家 e0 的 FP8 activation 和 scale 写入目的 rank 的 inbox。收端等该行 11 个 512B 包的 epoch 匹配，再搬到原 GMM1 输入并上报 `kDispatched`。Count、Route 和前缀仍用原协议。e1–e5 走 Pull，e0 超过 32 行时接收端也走 Pull。

## 实验开关

实测形状为 EP32、每卡 BS32、capacity 32、192 个 routed 专家、1 个 shared 专家、H5120、I2304、top-k 6、低延迟且关闭 Union 分组。对拍时固定 BF16 输出和 URMA Combine，开启时钟对齐。

每个 rank 在同一次调用前把 timer 清零并写入同一个 mode，再把它传给 `fp8_fp4_mega_moe(..., timer=timer)`。

```python
from deep_gemm.mega.timer import M0_DISPATCH_PROBE_ENABLE, allocate_timer

timer = allocate_timer(device)
timer.zero_()
timer[M0_DISPATCH_PROBE_ENABLE] = 10
```

| Mode | Dispatch 路径 |
| --- | --- |
| 2 | Pull，两边共用的 e0 来源直查表 |
| 6 | e0 Push，按源 token 分给 AIV1 |
| 10 | e0 Push，按真实 TopK 路由索引轮转分给 32 个 AIV1 |

同一形状的 Pull 和 Push 都追加 12 MiB/卡对称内存。每次调用按相同顺序在各 rank 上串行执行。生产异步复用还需要远端 inbox 退役信用；当前仅用于独立实验。

## 已测结果

EP32 BS32 balanced，每个 mode 测 8 轮，每轮取最慢 rank，单位 µs。

| Mode | 首个 GMM1 P50 | 整核 P50 | 整核 P95 |
| --- | ---: | ---: | ---: |
| 2 | 21.267 | 77.083 | 78.265 |
| 6 | 20.325 | 77.386 | 78.002 |
| 10 | 20.149 | 77.767 | 78.308 |

Balanced 和 skew 都对拍了 BF16 输出、专家收行和 Combine 跨机写回行数，覆盖了同地址修改并恢复输入。上述结果来自历史设备实测。

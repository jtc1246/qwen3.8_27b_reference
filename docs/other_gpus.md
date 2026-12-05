# 其它 NVIDIA 显卡支持 (Volta / Turing / Ampere / Ada)

CUDA 实现 ([cuda_impl.md](cuda_impl.md)) 最初只针对本机 RTX 6000D (sm_120), 现在也能在 V100 / RTX 2080 Ti / RTX 3090 / RTX 4090 上运行。以下实测在 vast.ai 租用的机器上进行 (2026-12-05)。

## 1. 支持情况

| 显卡 | 架构 | 状态 |
|---|---|---|
| RTX 6000D 等 Blackwell | sm_120 | ✅ 原有, 生成的代码与改动前逐字节相同 |
| RTX 4090 (24G / 48G) | sm_89 | ✅ 实测 24G |
| RTX 3090 / A 系列 | sm_86 | ⚠️ 只编译通过, 未上真卡 (与 sm_89 同一套代码) |
| RTX 2080 Ti (含 22G 魔改) | sm_75 | ✅ 实测 22G |
| V100 (16G / 32G) | sm_70 | ✅ 实测 32G, prefill 慢 (见 3 节) |

## 2. 上下文长度

每槽能加载的最大上下文 (以 1024 为粒度二分, 再加 1024 就初始化失败), 以及按该值加载后跑 10 个请求前后的整卡显存:

| | 1 个槽 (`--nseq 1`) | 4 个槽 (`--nseq 4`) 每槽 | 跑完前后显存 (1 槽 / 4 槽) |
|---|---|---|---|
| V100 32G | 262144 (满原生上下文) | 107520 | — / 32398 → 32400 MiB |
| RTX 4090 24G | 192512 | 44032 | 24052 → 24052 / 24024 → 24024 MiB |
| RTX 2080 Ti 22G | 141312 | 31744 | 22160 → 22160 / 22132 → 22132 MiB |

- 按最大值加载后 6 组都正常跑完, 输出与同一张卡 ctx 8192 时完全一致; 运行时显存除 V100 多 2MiB 外不增长, 没有额外的运行时分配
- 放不下时在初始化阶段就报错退出 (`cuMemAlloc` 或 `cuGraphInstantiate` 显存不足), 不会运行到一半才失败
- **不含视觉塔**: 走 `server.py` 时还要加载视觉塔 (权重约 0.9GB), 单槽约少 3 万 token
- 22G 的 2080 Ti 单槽可以跑 128k, 32G 的 V100 单槽可以跑满 262144 (模型原生上下文)
- 估算公式 (见 [cuda_impl.md](cuda_impl.md) 显存一节): 固定开销约 17.2GiB (权重 16.24GiB + prefill 缓冲 + context), 每槽约 158MiB + 每 token 34KB

## 3. 性能 (tok/s, 短上下文)

prefill 为单请求独占整卡; 并发 decode 为 prompt 512 token 的 B 个请求同时 decode 时的合计速度。

| | prefill 1K / 4K | decode 单请求 | 并发 decode B = 2 / 3 / 4 |
|---|---|---|---|
| RTX 6000D (本机, 对照) | 2418 / 2396 | 66.9 | 118 / 162 / 198 |
| RTX 4090 | 2170 / 2048 | 48.5 | 92 / 130 / 161 |
| RTX 2080 Ti | 443 / 441 | 21.7 | 37 / 44 / 49 |
| V100 | 137 / 129 | 25.7 | 49 / 60 / 67 |

### 3.1 decode 达成率

decode 每个 token 读一遍权重约 16.7GB (短上下文 KV 可忽略), 理论上限 = 显存带宽 / 16.7GB。老卡的带宽是官方规格, 没有实测 (规格值一般只能跑到 80~90%):

| | 显存带宽 | 理论上限 | 实测单请求 | 达成率 | 折算有效带宽 | 4 个请求合计 / 单请求 |
|---|---|---|---|---|---|---|
| RTX 6000D (本机) | 1339GB/s (实测) | 80 | 66.9 | 84% | 1117GB/s | 2.95x |
| RTX 4090 | 1008GB/s (规格) | 60 | 48.5 | 80% | 810GB/s | 3.32x |
| RTX 2080 Ti | 616GB/s (规格) | 37 | 21.7 | 59% | 362GB/s | 2.26x |
| V100 SXM2 | 900GB/s (规格) | 54 | 25.7 | 48% | 429GB/s | 2.61x |

### 3.2 prefill 达成率

每 token 矩阵乘约 48.7 GFLOP (见 [cuda_impl.md](cuda_impl.md)), V100 的 137 tok/s 折合约 6.7 TFLOPS, 是 fp32 FMA 峰值 (约 15.7 TFLOPS) 的 43%。V100 的 sm_70 分支完全没用 tensor core (规格约 125 TFLOPS, fp16 输入 fp32 累加), 用 FMA 模拟时上限也只有约 320 tok/s。

### 3.3 未调优的部分

老卡只做到"能正确运行", 性能没有针对性调优, 以下都有提升空间 (原因是推测, 没有在这些卡上做过 profiling):

- **decode GEMV (2080 Ti / V100 达成率 59% / 48%)**: 参数是按本卡调的。`k_gemv1` 的 `__launch_bounds__(64, 18)` 在 sm_75 上超出范围被忽略, 寄存器上限和每 SM 驻留 block 数与设计时不同; 按读取宽度设计的 xperm 布局在老卡的缓存结构上未必最优; Q4_K / Q6_K 反量化的计算量在算力/带宽比更低的卡上可能从带宽瓶颈变成计算瓶颈 (本卡用 green context 把 SM 限到约 80 个模拟 3090 的比例时也观察到 GEMV 效率下降)。并发时扩展性也比本卡差 (2080 Ti 4 个请求只有 2.26x)
- **V100 prefill**: `mma.m16n8k16` 在 sm_70 上用 shuffle + FMA 模拟。要变快需要给 sm_70 单独写 tensor core 版本 (`mma.m8n8k4` 或 WMMA): prefill GEMM (`gemm_body`) 比较标准, 是 prefill 的大头; prefill attention 的 softmax 直接在 mma 累加器寄存器上做, WMMA 的 fragment 布局不公开, 要借道 smem 重写。按规格估算改完有望到 1000 tok/s 以上 (未验证)
- **V100 decode attention**: 同样走 FMA 模拟, 短上下文占比很小, 上下文越长影响越大
- **sm_75 / sm_70 的 prefill attention**: 为放进 64KB / 96KB smem 去掉了 K/V 双缓冲, 每轮多两次 `__syncthreads` (本卡强制走该分支时 prefill 从约 1086 降到约 736 tok/s, prefill 与 decode 同时运行时测得)
- `ATT_SPLIT` (decode attention 的切段数) 等常量按本卡 156 个 SM 定, 小卡上一波放不下

## 4. 正确性

- logits: 真实文本 (仓库里的 `docs/cuda_impl.md` + `qwen_cuda/qwen.cpp`) 2600 token prefill (跨 3 个 chunk) + 32 步逐 token teacher forcing, 与本卡逐步对比 (各机器的输入 token 序列已核对完全一致)
- 引擎: 4 槽并发 10 个贪心请求 (2 个真实对话 + 8 个随机 token, 长度不同, 槽反复复用)

| | logits KL 平均 / 最大 | logits 最大绝对差 平均 / 最大 | top1 一致 | 引擎输出与本卡一致 |
|---|---|---|---|---|
| V100 | 1.9e-4 / 2.3e-3 | 0.19 / 0.79 | 33/33 | 9/10 |
| RTX 4090 | 1.5e-4 / 1.0e-3 | 0.15 / 0.52 | 33/33 | 9/10 |
| RTX 2080 Ti | 与 4090 逐位相同 | | 33/33 | 9/10 |

- 三张卡不一致的都是同一个随机 token 请求, 第 37 个 token 起分叉 (贪心时接近平局); 两个真实对话输出正常
- 2080 Ti 与 4090 的 logits md5 完全相同, 与本卡 sm_120 有 1e-4 量级差异: 差异来自不同代 tensor core 内部的累加方式, 不是新增分支引入的 (KV q8_0 对比 fp16 的 KL 是 5e-5, 同一量级)
- 上卡前也在本卡上强制走 sm_75 / sm_70 分支 (把阈值改大) 做过同样对比: KL 平均 7.4e-5 / 6.3e-5, top1 33/33

## 5. 运行要求

- **驱动**: 用 nvcc 13.x 编译的 cubin 需要驱动支持 CUDA 13 (≥ 580); V100 最高只有 580 分支 (CUDA 13.0), 能用 (见 7.2 节的兜底)
- **主机内存 ≥ 约 16.3GB**: 加载时把整个 GGUF (16.24GiB) 读进内存再一次性上传显存。vast.ai 上有容器内存上限只有 15GiB 的机器, 直接被 OOM kill (不是显卡的问题; 改成分块上传可以去掉这个要求, 尚未做)
- **`dec_sm`**: C++ 默认 78 是按本卡 156 个 SM 定的, 小卡上会分区失败; `server.py` 按 `--dec-ratio` (默认 0.31) 从实际 SM 数计算, 直接用 `qwen.load` 时要自己传 (测试用 4090: 40, 2080 Ti: 22, V100: 24)

## 6. 构建

`CMakeLists.txt` 目前仍只编 `sm_120` (多架构的编译选项尚未加入)。测试时的做法:

- **sm_75 / sm_86 / sm_89**: 本机 conda 的 nvcc 13.2 即可, 把 `-gencode` 改为 `arch=compute_75,code=sm_75 arch=compute_86,code=sm_86 arch=compute_89,code=sm_89 arch=compute_120,code=sm_120` 编一个多架构 fatbin (约 4.4MB, so 约 5.4MB)
- **sm_70 (V100)**: CUDA 13 已不支持 `compute_70` (`nvcc fatal: Unsupported gpu architecture`), 需要 nvcc 12.x。测试时在 V100 机器上用镜像自带的 nvcc 12.4 编 `kernels.cu` (`-gencode arch=compute_70,code=sm_70`, 无报错无警告), 拷回本机后替换 fatbin 再用 musl 编 host 代码
- sm_75 / sm_86 有一条 ptxas 警告: `k_gemv1` 的 `__launch_bounds__(64, 18)` 超出该架构每 SM 最大 block 数 (16), 被忽略, 只影响性能

## 7. 实现方式

原则: 全部用编译期常量 `__CUDA_ARCH__` 分支, sm_80 及以上编译出的代码与原来完全相同 (已用同名源文件编出 sm_120 cubin 逐字节对比)。

### 7.1 kernel (`kernels.cu`)

| 位置 | sm_80+ | sm_75 | sm_70 |
|---|---|---|---|
| `mma16816` | `mma.m16n8k16` | 两条 `mma.m16n8k8` (k 0-7 用 a0/a1/b0, k 8-15 用 a2/a3/b1, fragment 布局相同) | shuffle 取 A 的行 g / g+8 和 B 的列 2t / 2t+1, fp32 FMA |
| `ldm4` / `ldm4t` | `ldmatrix` (x4 / x4.trans) | 同左 | shuffle 行地址后按元素读 smem |
| `movt` | `movmatrix.trans` | 同左 | 两次 shuffle 取 (2t, g) 和 (2t+1, g) |
| `cp_async` / `CP_COMMIT` / `CP_WAIT` | `cp.async` | 同步拷贝, commit / wait 为空 (DeltaNet 循环末尾本来就有 `__syncthreads`) | 同 sm_75 |
| `k_attn_pf` (prefill attention) | sq + 双缓冲 K/V, 101376 字节 smem | K、V 轮流用同一块 `[32][264]`, 每轮多两次 `__syncthreads`, 50688 字节 | 同 sm_75 |

单 block 动态 smem 上限: sm_86/89 正好 101376 字节 (99KB), sm_75 只有 64KB, sm_70 96KB, 所以 sm_80 以下必须换成小 smem 版本。

### 7.2 host (`qwen.cpp`, `cu.h`)

- `k_attn_pf` 的动态 smem 改为 `G_fa_smem`: 设备 compute capability < 8 时用 `FA_SMEM_S` (50688), 否则 `FA_SMEM` (101376), 与 kernel 的 `__CUDA_ARCH__ < 800` 分支对应
- **驱动兼容**: `cuDevSmResourceSplit` 是新驱动才有的 API, 原来直接链接, 在 580 等老驱动上 so 会因缺符号加载失败。现在用 `cuGetProcAddress` 运行时查找, 找不到时用 12.4 就有的 `cuDevSmResourceSplitByCount` (decode 分 `dec_sm` 个 SM, 其余给 prefill; 粒度向上取整, 本卡上是 76 / 80 而不是 78 / 78)。V100 (580 驱动) 实测走这条路径, green context 可用
- green context 创建失败时不再退出, 而是打印警告, 两个分区 stream 都建在整卡的 primary context 上 (prefill 和 decode 同时运行时不隔离 SM)
- 三条路径 (新 API / 兜底 API / 无 green context) 在本卡上都强制走过一遍, 引擎 10 个请求的输出与改动前逐 token 相同

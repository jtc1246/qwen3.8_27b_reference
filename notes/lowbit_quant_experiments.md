# 低位宽量化精度实验 (GPTQ 2/3/4bit × GGUF k/i-quant, 2026-12-07~08)

目的: 为 310P NPU 的 W2A8/W3A8 路线提供精度证据。Qwen3.8-27B 作为 GLM-5.3 之前的试验场
(官方 bf16 母版可得、规模小一个量级)。NPU kernel 侧的速度结论见第 7 节。
实验脚本 (seq_quant.py / gen_daily.py / eval_daily.py / eval_mix.py / gguf_to_hf.py / check_export.py 等)
保存在仓库外的实验目录, 本文为正式记录。

## 0. 结果总表 (统一标准)

评测方法与指标定义见第 4 节; bf16 基线回答区 ppl 1.401, top1 噪声 ±1.5pp。
命名: "专家" = FFN (GLM 的 NPU 专家位, 占被量化参数 69%), "剩余" = 注意力投影 (GLM 的 CUDA q4_K 位, 31%),
"全部" = 全部被量化 Linear; "直接量化" = RTN 取整无补偿 (与 GPTQ 同格点同 scale); "正负对称" = 2bit 格点用
{−1.5, −0.5, +0.5, +1.5} (对称、无零电平), scale 为逐组 MSE 最优搜索 (0.3~1.3x absmax/1.5, 26 点) 而非 absmax 公式;
"affine s128+b32" = 2bit w = s·u + b (u∈{0..3}), s 按 g128 联合 MSE 搜索 (26 点)、加法偏移 b 按 g32 Lloyd 两轮精化,
对应 310P 的 w2s 档位 (b 走修正路径, 341-380 Gw/s 快于 W4A8, 直接账 2.625 bpw = 2 + s fp16@g128 + b fp16@g32);
"affine wls" = 同格式, (s,b) 搜索升级: 目标逐列乘 Hessian 对角 (列激活二阶矩) + 嵌套交替最小二乘
(固定分配下 s 共享 g128 / b 每 g32 的加权闭式解, 5 起点 x 4 轮), seq_quant.py --affine --aff-wls;
小写 qx/iqx 行为 llama.cpp 全模型量化 (带同批语料 imatrix)。混合行的名义 bpw 按两部分参数量加权。
校准语料: 未标注的行均为第 2 节的 open-perfectblend; 标 "语料=" 的行只换校准语料、其余逐参数同
s128+b32 基线行, 语料说明见第 9 节。按 top1 排序:

| 配置 | 名义 bpw | 回答区 ppl | top1 | 近似 KL |
|---|---|---|---|---|
| bf16 (基准) | 16 | 1.401 | — | — |
| q4_K_M | ~5.0 混合 | 1.422 | 95.29% | 0.014 |
| 专家: 4bit g128 (GPTQ), 剩余: q4_K | ~4.2 | 1.470 | 92.12% | 0.045 |
| 全部: 4bit g128 (GPTQ) | 4.125 | 1.477 | 91.60% | 0.048 |
| 专家: 4bit g128 (直接量化), 剩余: q4_K | ~4.2 | 1.470 | 91.51% | 0.046 |
| 全部: 4bit g128 (AWQ+GPTQ, RedHat 官方) | 4.125 | 1.474 | 90.99% | 0.047 |
| q3_K_M | ~3.9 混合 | 1.479 | 90.15% | 0.056 |
| iq3_XXS | 3.06 | 1.557 | 87.46% | 0.099 |
| q2_K | ~2.6 混合 | 1.641 | 84.58% | 0.163 |
| 专家: 3bit g128 (GPTQ), 剩余: q4_K | ~3.6 | 1.675 | 83.80% | 0.165 |
| 专家: 3bit g128 (直接量化), 剩余: q4_K | ~3.6 | 1.718 | 83.57% | 0.188 |
| 全部: 3bit g128 (GPTQ) | 3.125 | 1.785 | 81.18% | 0.233 |
| 专家: 2bit affine wls (GPTQ, 语料=ShareChat中文约半), 剩余: q4_K | ~3.2 | 1.899 | 79.52% | 0.302 |
| 专家: 2bit affine s128+b32 (GPTQ, 语料=同左问题+qwen自生成 on-policy), 剩余: q4_K | ~3.2 | 1.914 | 78.66% | 0.310 |
| 专家: 2bit affine s128+b32 (GPTQ, 语料=ShareChat中文约半), 剩余: q4_K | ~3.2 | 1.946 | 78.53% | 0.317 |
| 专家: 2bit affine s128+b32 (GPTQ, 语料=ShareChat随机), 剩余: q4_K | ~3.2 | 1.993 | 77.86% | 0.342 |
| 专家: 2bit affine wls (GPTQ), 剩余: q4_K | ~3.2 | 2.052 | 77.35% | 0.393 |
| iq2_XXS | 2.06 | 2.126 | 76.30% | 0.372 |
| 专家: 2bit affine s128+b32 (GPTQ, 语料=个人ChatGPT), 剩余: q4_K | ~3.2 | 2.078 | 76.20% | 0.379 |
| 专家: 2bit affine s128+b32 (GPTQ), 剩余: q4_K | ~3.2 | 2.267 | 74.18% | 0.482 |
| 全部: 2bit affine wls (GPTQ) | 2.625 | 2.358 | 73.09% | 0.515 |
| 专家: 2bit g32 正负对称 (GPTQ), 剩余: q4_K | ~3.1 | 2.739 | 69.37% | 0.672 |
| iq1_M | 1.75 | 2.968 | 67.79% | 0.690 |
| 全部: 2bit affine s128+b32 (GPTQ) | 2.625 | 3.074 | 67.23% | 0.759 |
| 专家: 2bit g32 正负对称 (直接量化), 剩余: q4_K | ~3.1 | 3.051 | 67.02% | 0.751 |
| 专家: 2bit g32 (GPTQ), 剩余: q4_K | ~3.1 | 3.254 | 65.92% | 0.774 |
| 专家: 2bit g32 (直接量化), 剩余: q4_K | ~3.1 | 3.729 | 63.09% | 0.908 |
| 专家: 2bit g64 (GPTQ), 剩余: q4_K | ~2.9 | 4.164 | 61.11% | 1.021 |
| 全部: 2bit g32 (GPTQ) | 2.5 | 5.072 | 58.36% | 1.177 |
| 专家: 2bit g128 (GPTQ), 剩余: q4_K | ~2.9 | 5.757 | 57.61% | 1.316 |
| 全部: 2bit g64 (GPTQ) | 2.25 | 8.076 | 52.46% | 1.632 |
| 全部: 2bit g32 正负对称 (GPTQ) | 2.5 | 12.74 | 48.74% | 2.160 |
| 全部: 2bit g128 (GPTQ) | 2.125 | 13.00 | 46.47% | 2.075 |

核心结论:

- **GLM 现行部署 (专家 int4 GPTQ + 注意力 q4_K) 对应 92.1% top1 档, 健康**。
- **专家纯均匀 2bit 判不可用**: 注意力保 q4_K 的镜像配置下, 最好的 g32 也只有 65.9% top1 / ppl 3.25,
  低于全模型 1.75bpw 的 IQ1_M (67.8%); 组大小 128→64→32 单调改善但斜率远不够。
- **专家 3bit ≈ 83.8% top1 / ppl 1.68**, 可用边缘偏上 (GLM 大 MoE 预计更好); 但 W3A8 kernel 比 W4A8 慢 40%, 价值只在容量。
- **同 bpw 下 VQ/非均匀格点碾压均匀格点** (IQ2_XXS 2.06bpw 76.3% >> int2 g32 2.5bpw 58.4%@全量化口径);
  VQ 在 310P 因向量查表墙不可部署 → 310P 低位的现实出路是**混合位宽分配** (Q2_K 式: 敏感矩阵高位) 或训练类方法。
- **GPTQ 补偿的净价值很小** (RTN 对照: 同格点同 scale, 仅去掉补偿): RTN = int4 91.51 / int3 83.57 / int2 g32 63.09,
  对比 GPTQ 的 92.12 / 83.80 / 65.92 — **净增益 +0.6 / +0.2 / +2.8pp, 4bit/3bit 在噪声内, 2bit 也只有小几 pp**。
  格点与 scale 的选取远比补偿算法重要, 2bit 调参预算应优先投 scale/clip 搜索; RTN+clip 类 checkpoint
  (如 K3.1 的 UVMAX) 方法上没有减分。注意 RTN 对照的 scale 必须与量化器严格一致
  (absmax/((qmax−qmin)/2), 与 CT observer 同), 差一个 qmax vs (qmax−qmin)/2 在低位宽就是数 pp 到崩盘级的偏差。
- **低位宽评测必须 on-policy**: int2 g128 在同分布 held-out 文本上仅 ppl +33%, 在模型自己的贪心路径上 ppl ×9.3 / top1 46%。
- **2bit 均匀格点的终极形态是 affine (s@g128 + 加法偏移 b@g32), 搜索用 Hessian 加权交替 LS:
  GPTQ 镜像 77.35% / ppl 2.05, 超过 VQ 参照 iq2_XXS (76.3%)** (2026-12-09/10)。演进:
  正负对称 s@g32 69.37 → affine v1 (无加权 26 点扫描) 74.18 → **wls 77.35** (全部口径 67.23 → 73.09,
  加权对敏感模块帮助更大; 冒烟时 12/12 模块 Hessian 误差降 9~60%)。要点: ① 自由的每组 b 让"格点形状"
  问题整体消失 (正负对称/标准/带零点全是 (s,b) 搜索空间的特例); ② **g32 的表达力放在加法侧优于放在乘法侧**
  (74.18 vs 69.37), 而加法侧在 310P 上近乎免费 (b·Σx 走修正路径, 不折叠) — 该档位 NPU 实测 341-380 Gw/s
  **快于 W4A8** 且 ~2.625 bpw, "低于 4bit 且不掉速"成立; ③ **qparam 选择必须用加权目标** (朴素 MSE 选 (s,b)
  即使有 GPTQ 补偿也亏 3pp+); ④ affine 对注意力位也友好 (全部口径 73.09%, 此前非 affine 配置最高 58.36%)。
  实现: seq_quant.py --affine [--aff-wls] (b 经 zero_point 通道进 GPTQ 取整原语, symmetric=False 才会向取整
  传 zp), kernel 侧 tests/npu_w2off。剩余已知空间: (s,b) 不随 GPTQ 漂移更新、b@16/s@256 消融、
  b 的 u8 编码 quantize-aware、damp/clip 调参; 再往上是混合位宽分配 (Q2_K 84.6% 仍在前面)。
- **正负对称格点 + 逐组 MSE 最优 scale 优于标准 {−2,−1,0,1}** (2026-12-09, 已被上条 affine 取代):
  纯 RTN 即 67.02% / ppl 3.05 (镜像口径), 超过标准格点 GPTQ 的 65.92%; 搜索 scale 中位 0.66x absmax/1.5,
  内电平 ≈ ±0.48σ ≈ 高斯 Lloyd 最优 (±0.45σ); 权重 MSE 也全面更优 (各自最优 scale 下 0.79x)。
  **GPTQ 版 (seq_quant.py --half-grid --half-grid-opt) = 69.37% / ppl 2.74, 专家位 2bit 均匀格点新最优**
  (GPTQ 在此净增 +2.35pp, 比标准格点组合最高 +3.45pp); 与 VQ 的差距大幅收窄但未逆转 (iq2_XXS 2.06bpw 76.3%)。
  注意力位不适用此配置 (全部口径 48.74% < 标准 58.36%, scale 收缩的削顶对注意力投影伤害大) — 部署中注意力保 q4_K, 不受影响。
  **前提是 scale 必须适配格点**: CT observer 的 absmax/((qmax−qmin)/2) 对正负对称格点严重失配 (内电平被顶到 ±0.73σ,
  产生放大型增益 1.02-1.06 + silu 组合后的相干偏置, 跨 64 层累积), 它必须配 MSE/Lloyd 方向的 scale 搜索。
  标准格点靠零电平容忍 absmax scale (收缩型误差, 鲁棒), 但上限就是 65.92; 它反而配不了 MSE 最优 scale
  (格点非对称 +1s/−2s, scale 收缩 → 正侧大权重削顶 → 强相干负偏置 → 彻底崩溃, 实测 top1 0%)。
  教训: ① 换格点必须连 scale 一起适配, 固定 scale 的"单变量格点对照"无效 — scale 偏好会混进格点结论;
  ② 相干偏置 (信号增益≠1、非对称 clip) 跨层累积是 2bit 头号杀手, 权重 MSE 和单矩阵输出误差都看不到它;
  ③ 实现链已全面排查无 bug (产物 400/400 精确落格点、零 fallback、后端 eager 与正式产物逐位一致、
  单矩阵真实激活误差实测)。

## 1. 量化环境

独立 python 3.13 环境: llmcompressor 0.15.0 + compressed-tensors 0.20.1 + torch 2.14.1 (CUDA 13 构建) +
transformers 5.21.0 + torchvision 0.29.2。注意: llmcompressor 的依赖钉死 torch≤2.14.1 / transformers≤5.21.0,
不要装进推理引擎的环境 (会把引擎的 torch/transformers 降级), 必须单独建环境。
容器内若 libcuda.so.1 不在 ldconfig 缓存, triton 会报 "libcuda.so cannot found", 需设 TRITON_LIBCUDA_PATH
指向其所在目录; 另外 triton 的 @jit 函数不能定义在 stdin/heredoc 里 (inspect 拿不到源码), 测试要写成 .py 文件。
母版 = 官方 Qwen/Qwen3.8-27B bf16 (逐分片 sha256 校验)。

## 2. GPTQ 管线 (自写断点驱动 seq_quant.py)

设计动机: llm-compressor 的 oneshot 无断点, 小时级任务一崩全丢, 不满足"任何时刻中断损失 ≤5 分钟"的硬性要求。

**结构**: 复用 llm-compressor 的全部数值语义 (session.initialize → calibration_start →
每层 [pass1 喂样本积累 Hessian → sequential_epoch_end 压缩本层 → disable_hooks pass2 用量化后权重产生下层输入]
→ calibration_end → finalize), 自己只拥有层循环与落盘。进层前的 prelude (embed/rope/双 mask 按 layer_types 选)
自复刻自 Qwen3_5TextModel.forward。每层落盘三件套 (原子写): 层 state_dict + 边界激活 (A/B 槽交替) + 进度标记;
恢复只需边界激活 + 进度 (已完成层产物仅导出时用), 秒级恢复, 损失 ≤ 正在算的一层 (全量规格 ~40-80s/层)。

**验收 (双重逐位)**: ① 2 层截断模型上与库版 sequential 管线对比, 全部量化张量逐位一致
(仅 offset-norm 快照约定差常数 1, 自洽); ② 层 2 处 kill -9 后续跑, 与一次跑完的全部产物+激活逐位一致。

**配方** (对齐 RedHat INT4 官方复现脚本, 唯一变量是位宽/组): GPTQModifier, int 对称, group 128
(g64/g32 走 config_groups), actorder=static (求解期列重排, checkpoint 列序不变), damp 0.01,
无 AWQ (v1; AWQ 是位宽感知的 — 格点搜索用模块上挂的 W{bits}A16 scheme 做假量化, 平滑产物不能跨位宽共用)。
ignore: 视觉塔 / lm_head / embed_tokens / linear_attn.in_proj_a / in_proj_b。

**校准数据来源**: HuggingFace 数据集 `mlabonne/open-perfectblend` (多来源 SFT 对话混合, 即 RedHat 官方
量化 Qwen3.8-27B 时用的同一数据集), 取 train split 前 512 条, shuffle(seed=42), 每条按官方 chat 模板渲染为
完整多轮对话 token 流 (add_generation_prompt=False, add_special_tokens=False), 截断到 4096 token, batch=1。
与 RedHat 复现脚本逐行一致, 使自制 int4 与 RedHat int4 可直接对标。
每档 64 层 ~80 分钟 (全 Linear) / ~60 分钟 (仅 FFN)。

**踩坑** (全部已修): ① session.initialize 后参数被 offload 机制收回 CPU, 自己 to(cuda) 无效,
必须 set_onload_device + subgraph_onload/offload_modules 按库方式管理; ② offset-norm 转换新建的模块在 CPU;
③ **offload 托管下 load_state_dict 静默不生效** (续跑后导出变成原始权重的 RTN + 垃圾 scale → NaN),
必须 update_offload_parameter 写入; ④ 导出要先 modify_save_pretrained(model) 再 save_pretrained(save_compressed=True),
否则存成未打包的假量化 bf16 且无 quantization_config。离线校验工具 check_export.py (解包 int × scale vs 断点权重逐位)。

产物 (compressed-tensors pack-quantized, nibble=q+2^(b-1) 偏移存储):
int4 18.12 / int3 15.28 / int2 12.45 / int2-g64 12.81 / int2-g32 13.51 GiB。

## 3. GGUF 管线 (llama.cpp master 8b8662c3)

构建: 旧 binutils 不认 gcc -march=native 在新 CPU 上发出的 AVX-VNNI 指令 → `-DGGML_NATIVE=OFF -DGGML_AVX2=ON` 等;
无完整 CUDA toolkit 时可用 conda 的 nvcc + pip nvidia cu13 包的头/库拼一个合并 toolkit 目录
(include 与 lib64 都做软链合并; .cu 编译还要把两处 include 加进 CMAKE_CUDA_FLAGS), nvml.h 取自 conda-forge
的 cuda-nvml-dev, 链接驱动自带的 libnvidia-ml.so.1。

流程: convert_hf_to_gguf → bf16 GGUF (54.7GB) → llama-imatrix (GPU, 校准文本 = 与 GPTQ 完全同批的 512 条
对话渲染文本, 1.2M 字符) → llama-quantize 五档 (Q3_K_M / Q2_K / IQ3_XXS / IQ2_XXS / IQ1_M),
**必须带两个 tensor-type 覆盖**:

- `--tensor-type ssm_beta_alpha=bf16`: **该版转换器把 DeltaNet 门控 (in_proj_b/a) 融合成一个 bf16 张量且
  默认量化规则不保护它** (旧版转换器拆成 ssm_alpha/beta 两个 F32 天然安全, 社区 Q4_K_M 即旧版且 ssm_out 还保 Q8/Q6);
  不保护则任何默认量化都量到门控链 (= RedHat/GPTQ 口径里不量化的张量)。
  实测该保护对 Q3_K_M 仅改善 KLD 0.402→0.390 — 架构整体敏感是主因, 但口径上必须与 GPTQ 的 ignore 对齐。
- `--tensor-type blk.64=q8_0`: GGUF 带 MTP 层 (blk.64), 前向不经过它 → imatrix 无数据 → 超低位 iq 档直接拒绝。

## 4. 评测方法 (演进后统一为单一标准)

初版用了两套口径 (transformers held-out 回答区近似 KL / llama.cpp 全文精确 KL), 用 4bit top1 锚定 —
不是同一标准, **已作废** (教训: 跨家族对比必须同覆盖、同指标、同参考)。以下为终版统一标准。

### 4.1 评测集: 12 个日常问题 + bf16 贪心基准

12 个自拟日常问题 (中英混合, 与校准语料完全无关), 每题一条单轮 user 消息:

```json
[
  "早上起床总觉得很困, 有什么改善睡眠质量的实用建议?",
  "周末想做一顿简单又好吃的晚餐, 推荐两个家常菜做法, 步骤简短些。",
  "我想开始跑步锻炼, 完全没基础, 前四周该怎么安排?",
  "手机电池一天就没电了, 有哪些省电的办法?",
  "给朋友写一段简短温馨的生日祝福, 他刚换了新工作。",
  "解释一下为什么天空是蓝色的, 用小学生能听懂的话。",
  "家里五岁小孩总问\"为什么月亮跟着我走\", 该怎么回答比较好?",
  "推荐三类适合通勤路上听的轻松有声书, 并说明理由。",
  "What are some tips for keeping houseplants alive if I often forget to water them?",
  "My laptop fan is very loud lately. What could be the reasons and what should I check first?",
  "Plan a relaxed one-day itinerary for visiting a new city, assuming I like food and museums.",
  "How do I politely decline a meeting invitation at work without sounding rude? Give a short example email."
]
```

基准文本: 官方 bf16 模型按官方 chat 模板 (add_generation_prompt=True, 默认思考模式) 对每题**贪心生成**
(do_sample=False, max_new_tokens=512), 得到 12 条固定 token 序列 (prompt + 回答, 回答含思考段, 共 4760 个
回答区 token), 固化落盘 —— 即 on-policy 评测: 衡量的是量化模型在 bf16 自己的贪心路径上的分布保真度。

### 4.2 运行与指标采集 (eval_daily.py, 所有模型同一代码路径)

每个被测模型 (bf16 加载, compressed-tensors checkpoint 由 transformers 解压) 对 12 条固化序列各做一次
整段 forward (teacher-forcing, 无生成), 取 logits 的 f32 log_softmax, **只统计回答区** (prompt 之后的全部
预测位置, 共 4760 个):

- **ppl**: 回答区逐位置 NLL = −log p(目标 token) 的平均值取 exp。
- **top1 一致率**: 本模型 argmax 与 bf16 参考 argmax 相同的位置占比。
- **近似 KL** (对 bf16): 参考侧预先为每个位置存 top-128 的 token id 与 logprob, 以及尾部质量
  log(1−Σ p_top128); 被测模型在参考 top-128 的 id 上取 logprob q_i, 近似
  KL ≈ Σ_{i∈top128} p_i(log p_i − log q_i) + p_tail(log p_tail − log q_tail), 其中 q_tail = 1 − Σ q_i
  (截断 + 尾桶归并; 系统性略低估真 KL, 但所有模型同一定义, 族间可比)。

### 4.3 GGUF 桥接 (gguf_to_hf.py)

GGUF 模型反量化 (gguf-py 官方实现) 并逆转换重建为 HF bf16 checkpoint, 从而进同一评测器。
逆转换要点 (qwen3_5, K=16 key 头 / V=48 value 头 / D=128): V 头交织→分组重排的逆置换
(作用于 in_proj_qkv 的 V 行段 / in_proj_z / b / a / conv1d V 通道 / out_proj 列 / A_log / dt_bias);
融合拆分 attn_qkv_gate=[qkv;z]、ssm_beta_alpha=[b;a] (cat dim0); `ssm_a = -exp(A_log)` 反解 log(−a);
offset-norm (input/post/final/q_norm/k_norm 共 161 个) GGUF 存 w+1, 逆向减 1; conv [10240,4]→[10240,1,4]。
**自检**: bf16 GGUF 往返重建 vs 原始 HF, 851 张量中 825 逐位一致, 26 个 norm 差 ≤1 个 f32 ulp
(正向 (1+w) 的 f32 吸收, GGUF 侧信息已丢, 运行时同值, 不可恢复也无影响)。

### 4.4 GLM 部署镜像 (eval_mix.py)

现有 GPTQ 导出原样加载 (CompressedTensorsConfig(run_compressed=False), 否则量化模块无裸 .weight),
显存内把注意力位权重替换为 q4_K(原始母版) —— 编码用 GLM CUDA 侧同款 llama.cpp b80ec40d 编译的
libggml (ggml_quantize_chunk, 无 imatrix), 解码用 gguf-py。零重量化。
模块对应 (qwen→GLM): mlp.gate/up/down (占被量化参数 69%) ↔ 路由/共享专家 = NPU W4A8 位;
self_attn.q/k/v/o + linear_attn.in_proj_qkv/z/out (31%) ↔ MLA 投影 = GPU q4_K 位;
in_proj_a/b/conv/A_log/dt_bias/norm/embed/lm_head ↔ GLM 保高精度清单。

### 4.5 RTN 对照 (无补偿直接取整)

"RTN 无补偿"三档 = 不做任何校准: 加载 bf16 母版, FFN 权重按与 GPTQ 完全相同的格点与 scale 就地取整
(int 对称, scale = 组内 absmax/((qmax−qmin)/2), 与 CT observer 一致; RNE 取整, clamp 到 [−2^(b−1), 2^(b−1)−1]),
注意力照旧替换 q4_K(母版), eval_mix.py --rtn-bits/--rtn-group/--rtn-variant 实现 (std15 = 上述标准格点;
halfopt = 正负对称格点 + 逐组 MSE 最优 scale 搜索 0.3~1.3x 26 点)。与镜像配置严格同口径,
差值即 GPTQ 误差补偿的净收益。scale 公式必须与量化器逐项一致, absmax/qmax 这类近似在低位宽会造成
数 pp 到崩盘级偏差 (偏差比 2^b/(2^b−1)·... int2 达 1.5x), 不可用作对照。

## 5. 结果读法 (总表见第 0 节)

1. 注意力位换 q4_K 把 2bit 档救回 8~11pp ("全 2bit"口径夸大了专家低位的损伤), 但专家纯 2bit 仍不可用。
2. 均匀 GPTQ 3bit 输同 bpw 的 IQ3_XXS ~6pp; 混合位宽效率惊人 (Q2_K ~2.6bpw 的 84.6% 超过纯 int3 3.125bpw) —
   NPU 按矩阵选 kernel (W2/W3/W4 共存) 天然支持 Q2_K 式分配, 是下一个值得做的实验。
3. 自制 GPTQ-only int4 全面不输 RedHat 的 AWQ+GPTQ → 管线可信; 4bit 档 int 系各方案 90~92% 收敛。
4. q4_K_M (约 5.0bpw, q4/q6 混合 + imatrix) 以 95.3%/KL 0.014 全场最佳 — 比 int4 g128 系高 3pp,
   代价是 ~0.9bpw 预算; 再次印证"混合分配 + 非均匀格点"的效率, 也给 GLM 的 CUDA 侧 (纯 q4_K, 4.5bpw 无
   imatrix) 一个上下界参照。

## 6. 保留项 / 误差条

- 评测集小 (4760 tok), top1 ±1.5pp; 12 题覆盖日常中英场景, 不覆盖代码/数学重任务。
- 镜像配置的 FFN 权重是当初与"GPTQ 化注意力"一起逐层校准的 (非 q4_K 注意力), 严格镜像应重校准 (二阶效应, 方向略好)。
- qwen3_5 混合线性注意力对量化显著比 dense 敏感 (Q3_K_M 全文口径 ppl +13.6%, 两家族都有 ~1% 位置灾难重尾),
  绝对数对 GLM (MoE+MLA) 偏悲观, 家族间相对排序预计可迁移; GLM 上的最终数字待 GLM 管线实测。
- 2bit 的 GPTQ 未做调参轮 (damp/clip 搜索/asym/AWQ), 以上是下界 — 但与 VQ 的差距 (10pp 级) 预计调参补不齐。

## 7. 310P kernel 速度背景 (独立原型单芯实测, 2026-12-07)

### 7.1 实现方式

三种格式共享生产 W4A8 decode gemv 的全部骨架 (W4 基线就是生产 kernel 原样去掉 doorbell):
量化组恒为 g128 = mmad 的 k; 激活为 u8 (per-128 amax 对称量化, 存 q+128); 权重包字节在向量单元用 And
位掩码就地提取成 u8 平面, 喂 (s32, u8, u8) mmad; f32 epilogue 做 per-组 scale 与零点修正
(修正项 = D·s·sx/因子 + s·(−Z·Sx·sx) + W·(−128·sx), W = s·Σ存储值, Z 为零点);
fractal 布局每 sp = [4t][NI][512B 包字节] + meta (fp16 原始 s + f32 W 修正和);
双缓冲乒乓 + 五队列事件流水 (MTE2/V/MTE3/MTE1/M), x 的 4 相位旋转副本常驻 L0A。区别只在字节打包:

- **W4A8** (基线, 4.375 bpw 含 meta): 1 字节 = 相邻 2 组同 k 位置的 nibble (q+8),
  And 0x0F0F / 0xF0F0 两平面; hi 平面自带 ×16, 由 scale 在 f32 域除 16 补偿。每组 1 And + 1 mmad(k=128)。
- **W2A8** (2.375 bpw): 1 字节 = 4 组的 crumb (q+2), And 0x0303/0x0C0C/0x3030/0xC0C0 四平面,
  平面 j 值 = crumb·4^j, epilogue 乘 1/4^j; 零点修正把 8 换成 2, 结构同构。
  关键性质: And 输出恒为 1 字节/权重, 故每权重的向量/搬运/mmad 量与 W4 完全相同, 只有 DRAM 读减半。
- **W3A8** (3.375 bpw): 3bit 无字节对齐, 拆 2bit 面 + 1bit 面双缓冲 (存储值 v = q+4 = crumb + 4·bit):
  每 sp 8 组 (1024 k), GM 布局 [crumbA 4组][crumbB 4组][bits 8组/字节] + meta;
  bits 面 And 掩码 0x0101<<j 八平面 (值 bit·2^j, epilogue 乘 4/2^j), 每组 2 次 mmad (crumb+bit) 分别 drain 相加
  → 每权重向量/cube/搬运 ×2, 而字节只省 23%。

### 7.2 测量标准

单芯 8 核, 独立 ACL 原型程序 (非引擎内)。正确性: 随机权重 (格点全范围) + 随机 fp16 可表示 scale + 随机激活,
与 host f64 参考 y = Σ_g s·sx·Σ(q·xq) 对比, 最大相对误差 (按参考最大值归一) 三格式 6 形状全部 ≤5e-6。
速度: **4 份权重副本轮换** (单份重复读会被 16MB 片上共享缓存抬高数字, 实测教训), warmup 4 次后计时 300-500 次
取平均; 指标 = 含 meta 的权重流量 GB/s 与权重吞吐 Gw/s; 形状覆盖 17408×5120 / 5120×17408 / 16384×5120 /
5120×6144 及 GLM 专家形状 4096×6144 / 6144×2048。

### 7.3 结果

W4A8 基线 303-352 Gw/s (166-192 GB/s, 复现生产数字); **W2A8 = 422-478 Gw/s, 每权重仅快 1.36-1.40x**
(非字节比例 1.84x — 每权重恒定的 And→UB→L1→L0B→mmad 链 ~480 Gw/s/芯成为新墙, W4 时它藏在更长的 DRAM 读下);
**W3A8 = 228-253 Gw/s, 比 W4 慢 ~40%, 速度判死**。结合精度结论: W2A8 速度收益实、精度不过线;
W3A8 精度边缘、速度无收益 — 纯低位两条路都不成立, 混合位宽是唯一值得继续的方向。

## 8. W2 + 折叠子 scale (层级 scale 格式) kernel 验证 (310P 单芯, 2026-12-09)

格式设想: 2bit + 行级 fp16 scale + 每 32 权重 u6 子 scale (mmad 前折叠进 u8 操作数) + i8 min, ~2.5-2.9bpw,
目的是把 2bit 档精度从 g128 均匀格点拉向 Q2_K 一族。kernel 侧验证 (tests/npu_wrapmul 语义 + tests/npu_w2fold 速度):

- **语义全部成立**: int16 vmul 为严格 mod 2^16 回绕 (乘 2 的幂回绕可当移位, 这是 310P 无右移下归一化 4^j
  位置因子的唯一整数手段); And→Mul(m/4^j)→Add((128−2m)·0x0101) 原地折叠逐字节精确 (lane 两字节=同行同子组),
  v' = m·q+128 走恒 128 零点, 修正项结构与生产 kernel 完全一致; 6 形状 vs f64 ≤3e-6。
- **速度不成立**: 整数折叠版 (m 受"平面 j 的 m 是 4^j 倍数"限制) = **193-226 Gw/s = W4A8 的 0.63-0.65x**;
  fp16 归一化版 (m 任意) = 132-145 Gw/s (0.41-0.44x)。pass 串行模型拟合极好 (单 pass ~1078 Gw/s/芯,
  其余链 ~833): n 个逐权重向量 pass → 1/(n/1078+1/833), n=1/3/6.4 → 480/251/139 vs 实测 470/224/143 —
  **每个逐权重 V pass 都是裸成本, 流水藏不住**。去 Add pass (零点改挂 per-子组修正) 预测也只回到 ~300 = W4 持平。
- **结论**: 折叠子 scale 格式在 310P 上只能是"纯换容量" (−34% 显存, decode FFN ×1.55 时间);
  "低于 4bit 且不掉速"的形态不存在 — 快的只有无折叠纯 W2A8 (470), 而它精度不过线。低位路线的重心
  因此退回: 按矩阵混合位宽 (W2/W4 共存) + 子 scale 只用在"愿意付 W4 速度"的容量场景。
- **加法偏移 (min) 的运行时代价已实测 (2026-12-09, tests/npu_w2off, 5 变体 vs f64 ≤2.1e-6)**:
  偏移走 f32 修正路径 (aux 加激活子段和 + drain 加 meta Cast/Mul/Add), **计算成本 ≈0, 减速几乎全是 meta
  字节流量** (GB/s 含 meta 口径: g128 偏移 −1%, g32 偏移 −4~5%, 折叠版持平)。每权重吞吐:
  W2+g128 偏移 399-451 Gw/s (原型字节 2.5, 直接账 2.25 bpw), **W2+g32 偏移 341-380 Gw/s (原型字节 2.875
  含测试冗余 f32 平面因子, 直接账 2.625 = 2 + s fp16@g128 + b fp16@g32) — 仍快于
  W4A8 的 303-352**; 折叠 g32 scale + g32 偏移 175-198 (原型 3.875, 直接账 2.8125)。
  **部署亮点: "g128 乘法 scale + g32 加法偏移"组合把 g32 粒度的表达力放在便宜的加法侧, 速度反超 W4A8 ~10%
  且显存 −35%+** — 若精度侧 (正负对称 + 最优 scale(g128) + g32 min) 过线, "低于 4bit 且不掉速"在此成立, 待评测。

## 9. 校准语料对比 (2026-12-23)

其它条件逐参数不变 (2bit affine s128+b32 量化配方、注意力 q4_K 镜像评测、12 题日常集、同一 bf16 参考),
只换 GPTQ 校准语料, 以第 0 节 "专家: 2bit affine s128+b32 (GPTQ), 剩余: q4_K" (74.18%) 为基线。
三套新语料均为 512 条真实用户对话, 语料文件 (ShareChat 两套)、选取规则、统计分布与生成代码见
[calib_corpus/](calib_corpus/) (个人语料为私人数据不随仓库分发, 仅公开规则/统计/代码):

- **个人 ChatGPT 2023-24**: 本人 ChatGPT 导出, 2024-12 (账号注入式 custom instructions 出现) 之前,
  剔 GPTs 与注入式设定, 中文对话约半, 670k token。
- **ShareChat 随机**: HF sharechat-corpus/ShareChat 的 ChatGPT 子集 (真实用户公开分享的对话) 随机 512,
  语言自然分布 (英 62% / 日 22%, 中文仅 2.5%), 1.16M token。
- **ShareChat 中文约半**: 同候选池, 中文对话全部 (1654) + 等量随机非中文中抽 512, 中文 50.2%, 1.29M token。
- **on-policy (同池问题+自生成回复)**: 同一候选池的用户问题, 助手回复全部换成 qwen3.8-27b 自己生成
  (OpenRouter Cerebras fp16, temperature 0, 思考关闭, 该端点已验证并发下逐字节确定;
  已完成轮渲染 >=4608 才停, 比使用时 4096 截断多留 512 token 余量), 中文 48.4%, 1.51M token。

| 校准语料 | token 总数 | 回答区 ppl | top1 | 近似 KL |
|---|---|---|---|---|
| open-perfectblend (基线, RedHat 同款 SFT 混合) | 289k | 2.267 | 74.18% | 0.482 |
| 个人 ChatGPT 2023-24 | 670k | 2.078 | 76.20% | 0.379 |
| ShareChat 随机 | 1.16M | 1.993 | 77.86% | 0.342 |
| ShareChat 中文约半 | 1.29M | 1.946 | 78.53% | 0.317 |
| on-policy (同池问题+自生成回复) | 1.51M | 1.914 | 78.66% | 0.310 |
| ShareChat 中文约半 × **affine wls** | 1.29M | 1.899 | 79.52% | 0.302 |

结论与保留项:

1. **三套真实用户语料全面超过 perfectblend 基线**: top1 +2.0 ~ +4.4pp, KL −21% ~ −34%, 远超评测噪声
   (±1.5pp)。在 2bit 档语料选取是实打实的杠杆, 量级与 GPTQ 补偿本身的净收益 (+2.8pp, 第 0 节 RTN 对照)
   相当甚至更大; 最好的 78.53% 也刷新了该格式 (affine v1, 无 wls) 的记录, 已接近 wls+旧语料的 77.35%。
2. **混杂因素未解耦**: 三套新语料间的排序与校准 token 总数单调一致 (670k < 1.16M < 1.29M),
   相邻差距 (1.7 / 0.7pp) 在噪声边缘 — "内容贴近使用分布"与"token 量更大"两个因素尚未分离,
   需要 token 对齐的控制组才能归因。
3. ShareChat 中文约半 (语言分布最接近 12 题中英混合评测集) 在非生成语料中最好, 方向符合
   "校准分布贴近评测分布"的预期, 但受第 2 条限制不能下定论。
4. **on-policy 回复不是关键变量**: 同一批问题把回复换成模型自己生成的 (严格 on-policy 激活分布),
   相对 ShareChat 中文约半仅 +0.13pp / KL −0.007, 完全在噪声内 (且其 token 总数还更大) —
   真实用户问题 + 语言配比的收益在校准语料维度已基本吃满。
5. **搜索算法与语料两个杠杆部分叠加**: wls (Hessian 加权交替 LS) 在旧语料上 +3.17pp (74.18→77.35),
   在好语料上只剩 +0.99pp (78.53→79.52, 噪声边缘但方向一致) — 收益重叠、递减, 但
   wls × ShareChat 中文约半 = **79.52% / ppl 1.899 为该格式 (2.625bpw, 310P 可部署) 当前纪录**,
   与"专家 3bit g128"(83.8%) 的差距缩到 4.3pp。

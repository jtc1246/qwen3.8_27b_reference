# 性能对比: 本实现 vs llama.cpp vs vLLM

同一张 GPU、同一个模型 (Qwen3.8-27B, 4bit 权重), 单序列 (batch = 1) 的 prefill / decode 速度对比, 以及 llama.cpp 为了速度在精度上的"偷工减料"。测试日期 2026-11-10。第 8 节是华为 NPU (Atlas 300I Duo) 上的框架对比, 测试日期 2026-11-24。

## 1. 结论

- **decode**: 按每 token 实际读取的字节数换算后, 本实现在 16bit 和 8bit KV 下、所有上下文长度都最快。短上下文比 llama.cpp 快约 2%, 比 vLLM 快约 5%; 64K 上下文 + 8bit KV 时比 llama.cpp 快 13%
- **prefill**: 本实现最慢 (约 2400 tok/s)。llama.cpp 快约 50% (约 3600), vLLM 快约 12% (约 2700)
- **llama.cpp 的 prefill 优势来自降低精度**: 所有量化权重的矩阵乘都先把激活量化成 int8 (q8_1), 再用 int8 tensor core 计算 (本卡 int8 吞吐是 fp16 的约 2 倍)。以全 fp32 的 CPU 实现为基准, llama.cpp 的 logits KL 散度是本实现的约 100 倍 (见第 6 节)

## 2. 测试环境

| 项目 | 版本 / 参数 |
|---|---|
| GPU | NVIDIA RTX 6000D, 85651 MiB 显存, sm_120, 156 SM, L2 112MB; 最大 SM 频率 2430 MHz, 显存频率 12481 MHz, 功耗上限 600W, PCIe 5.0 x16 |
| GPU 实测能力 | 只读带宽 1339 GB/s; tensor core fp16 输入 fp32 累加 142~148 TFLOPS, int8 273 TOPS |
| 驱动 | 595.58.03 (支持 CUDA 13.2) |
| CPU / 内存 | AMD EPYC 9115 16 核 32 线程, 124GB |
| 系统 | Rocky Linux 9.3, 内核 5.14.0-570.58.1.el9_6.x86_64 |
| conda | 25.9.1, 环境 `local_llm`: python 3.13.18, cmake 4.4.3, cuda-nvcc 13.2.86 (conda-forge) |
| local_llm 的 pip 包 | torch 2.15.0+cu132, transformers 5.22.2, tokenizers 0.23.3, numpy 2.5.4, nvidia-cublas 13.4.1.3 |
| 编译器 | 系统 gcc/g++ 11.5.0 (Red Hat 11.5.0-11); musl gcc/g++ 11.2.1 (本实现的 host 代码) |

测试期间同一张卡上还有另一个本实现的服务进程, 一直空闲 (占约 22GB 显存, GPU 利用率 0%), 三家测试都一样。

## 3. 参与对比的实现

### 3.1 本实现

| 版本 | 提交 | KV cache |
|---|---|---|
| KV 16bit | `1bcf3f8` (2026-11-10 14:55 UTC) | fp16 |
| KV 8bit | `7814e25` (2026-11-10 15:58 UTC) | q8_0 |

编译方式见 [README](../README.md) (`./qwen_cuda/compile.sh`, nvcc 13.2.86, 只编译 sm_120)。两个提交只有 KV cache 相关的 kernel 不同, 精度规则见 [cuda_impl.md](cuda_impl.md)。

### 3.2 llama.cpp

- 源码: https://github.com/ggml-org/llama.cpp, 提交 `a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5` (2026-11-09 15:48 +0200), 版本 0.9.0 / ggml 0.29.0
- 编译: CUDA 13.2.86 (conda 的 nvcc + cudart), cuBLAS 13.4.1.3 (pip 包 nvidia-cublas), host 编译器系统 g++ 11.5

```bash
cmake -S llama.cpp -B llama_build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
    -DCUDAToolkit_ROOT=$CONDA_PREFIX -DCUDA_cublas_LIBRARY=<libcublas.so> -DCUDA_cublasLt_LIBRARY=<libcublasLt.so> \
    -DCMAKE_CUDA_FLAGS="-I<cublas 头文件目录>" -DCMAKE_CXX_FLAGS="-I<cublas 头文件目录>"
cmake --build llama_build -j 32 --target llama-bench
```

- 生效的 CUDA 选项: `GGML_CUDA_GRAPHS=ON` (默认), `GGML_CUDA_FORCE_MMQ=OFF`, `GGML_CUDA_FORCE_CUBLAS=OFF`
- `GGML_NATIVE=OFF` 只影响 CPU 后端: 系统 binutils 的汇编器不认识 `-march=native` 生成的 AVX-VNNI 指令 (`vpdpbusd`)。模型全部层都在 GPU 上, 对测试没有影响
- cuBLAS 在 pip 包里的布局不是标准 CUDA 目录, 所以用软链接把头文件和库接给 CMake; conda 激活时 `NVCC_PREPEND_FLAGS` 带的 `-ccbin` 指向没安装的 conda 编译器, 编译前 `unset`

### 3.3 vLLM

- vLLM 0.33.0 (PyPI), 装在独立的 venv 里 (用 `local_llm` 的 python 3.13.18 创建), 不和 `local_llm` 共用
- 主要依赖: torch 2.14.0 (cu130), flashinfer-python 0.7.2.post1, triton 3.8.0, transformers 5.20.2, compressed-tensors 0.17.0, nvidia-cuda-runtime 13.0.96, nvidia-cublas 13.1.1.3
- 实际使用的 kernel (见启动日志): 线性层 `MarlinLinearKernel` (W4A16), attention 后端 `FLASHINFER` (decode 用 `xqa`), DeltaNet prefill 用 FlashInfer GDN kernel, V2 Model Runner, CUDA Graph (PIECEWISE)

能运行起来需要的环境修正 (都只在这个 venv 内):

| 问题 | 原因 | 处理 |
|---|---|---|
| `libcuda.so cannot found!` | 容器里的 ldconfig 缓存没有收录驱动的 libcuda (文件在 /usr/lib64) | `TRITON_LIBCUDA_PATH=/usr/lib64` |
| `Could not find nvcc` | FlashInfer 需要 JIT 编译 kernel, 默认找 /usr/local/cuda | `CUDA_HOME` 指向 pip 包 `nvidia/cu13` 拼成的目录, PATH 加上它的 bin 和 venv 的 bin (ninja) |
| `CUDA compiler and CUDA toolkit headers are incompatible` | vLLM 的依赖装了 nvcc 13.5.37, 但 runtime 头文件是 13.0.96 | venv 内把 nvidia-cuda-nvcc / nvidia-cuda-crt / nvidia-nvvm 降到 13.0.88 (同时也不超过驱动支持的 13.2) |
| `cannot find -lcudart` | FlashInfer 用 `-L$CUDA_HOME/lib64 -lcudart` 链接, pip 包是 `lib/libcudart.so.13` | 用软链接拼出 `lib64/libcudart.so` 的标准布局 |

## 4. 模型

| | 本实现 / llama.cpp | vLLM |
|---|---|---|
| 来源 | [bartowski/Qwen3.8-27B-GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF) 的 `Qwen3.8-27B-Q4_K_M.gguf` (仓库 revision `87410e7b`) | [RedHatAI/Qwen3.8-27B-INT4](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4) (revision `e45c27e8f463817db788d141a73a3c235a0a7c0c`) |
| 校验 | sha256 `880a52af8317974f7b4b064a6bc29ff49e188b91aa218e08eea3078b6b1cc673` (与 HF 上的 LFS oid 一致) | — |
| 量化 | Q4_K_M 混合精度 + imatrix: 主体 q4_k, 部分 q5_k / q6_k / q8_0 (分布见 [model.md](model.md) 第 13 节) | compressed-tensors W4A16: AWQ + GPTQ, int4 对称, group 128; lm_head、embedding、DeltaNet 的 in_proj_a/b、视觉塔不量化 (bf16) |
| 文件大小 | 17.431 GB (含 MTP 层) | 19.453 GB (含视觉塔和 MTP 层) |
| **decode 每 token 读取的权重** | **16.477 GB** (lm_head q6_k 1.043 GB) | **15.139 GB** (lm_head bf16 2.543 GB) |
| 参数量 | 27.32B (llama-bench 报告, 不含视觉塔) | 同一个模型 |

"decode 每 token 读取的权重" = 文本主干的全部权重 (含 lm_head), 不含 token embedding (每 token 只读一行)、视觉塔和 MTP 层; 按 GGUF / safetensors 头里每个 tensor 的实际字节数统计。vLLM 的模型少读 8.1% (int4 group128 约 4.13 bit/权重, 比 Q4_K_M 的混合精度省, 抵消了 bf16 lm_head 多出的 1.5GB)。

RedHat 这个模型的量化配置自带 `kv_cache_scheme` (fp8, 每个 tensor 一个静态 scale), **vLLM 用默认的 `kv_cache_dtype=auto` 时实际是 fp8 KV**。16bit 测试要显式指定 `kv_cache_dtype=bfloat16` (启动日志 `GPU KV cache size` 的 token 数会减半, 可以据此确认)。

## 5. 速度

### 5.1 测试方法

三家用同一套口径:

- **prefill n**: 从空上下文开始处理 n 个 token, n = 512 / 4096 / 16384 / 65536
- **decode @n**: 先 prefill n 个 token, 再在这个上下文上生成 128 个 token
- 单序列 (batch = 1), prompt 用随机 token, flash attention 开启, 全部层在 GPU 上

| 实现 | 工具与参数 |
|---|---|
| 本实现 | `tests/bench.py --lens 512,4096,16384,65536 --decode 128`: 预热 64 token 后, 每个长度测 1 次。decode 包含 python ctypes 调用和贪心采样 |
| llama.cpp | `llama-bench -ngl 99 -fa 1 -ctk <kv> -ctv <kv> -r 2`: prefill 用 `-p 512,4096,16384,65536 -n 0`, decode 用 `-p 0 -n 128 -d 512,4096,16384,65536`。n_batch 2048 / n_ubatch 512 (默认; ubatch 试过 512 / 1024 / 2048 / 4096, pp4096 分别是 3609 / 3600 / 3511 / 3278, 默认最快)。decode 不做采样 |
| vLLM | offline `LLM` API: `max_num_seqs=1`, `enable_prefix_caching=False`, `gpu_memory_utilization=0.6`, `max_model_len=65728`, `limit_mm_per_prompt={"image": 0, "video": 0}`; 调度默认 chunked prefill, `max_num_batched_tokens=16384`。prefill = n / (`max_tokens=1` 的耗时), decode = 128 / (`max_tokens=129` 的耗时 − `max_tokens=1` 的耗时), 每次用新的随机 prompt, 各测 2 次取最好。包含调度和采样 (temperature = 0) |

KV cache 分两组, 每组内三家都是同样的位数:

| 组 | 本实现 | llama.cpp | vLLM |
|---|---|---|---|
| 16bit | fp16 | f16 | bf16 |
| 8bit | q8_0 (每 32 个元素一个 fp16 scale) | q8_0 (同左) | fp8 e4m3 (每个 tensor 一个静态 scale) |

**换算方法**: decode 是显存带宽瓶颈, 换算到本实现的读取量:

换算后速度 = 实测 × (该实现每 token 读取字节 / 本实现每 token 读取字节)

每 token 读取字节 = 权重 + 每位置 KV 字节 × 上下文长度。每位置 KV 字节 (16 层 × 4 个 kv 头 × 256 维 × K/V): 16bit 65536, q8_0 34816, fp8 32768。

本实现与 llama.cpp 用同一个 GGUF, 每 token 读取字节相同, 换算后不变。有效带宽 = 实测速度 × 每 token 读取字节, 是最直接的可比指标。

prefill 是计算瓶颈, 三家计算量相同 (同一个模型), 不按字节换算, 只给实测值。

### 5.2 KV 16bit

| 实现 | prefill 512 / 4K / 16K / 64K (tok/s) | decode @512 / 4K / 16K / 64K 实测 (tok/s) | decode 换算后 (tok/s) | decode 有效带宽 (GB/s) |
|---|---|---|---|---|
| 本实现 (fp16) | 2315 / 2409 / 2292 / 1920 | **66.1** / **65.5** / **62.6** / 53.1 | **66.1 / 65.5 / 62.6** / 53.1 | 1091 / 1096 / 1100 / 1103 |
| llama.cpp (f16) | **3616 / 3610 / 3325 / 2517** | 64.9 / 64.0 / 61.6 / 52.7 | 64.9 / 64.0 / 61.6 / 52.7 | 1071 / 1072 / 1081 / 1094 |
| vLLM (bf16) | 2619 / 2702 / 2586 / 2195 | 68.5 / 67.8 / 65.7 / 56.9 | 62.9 / 62.3 / 60.7 / **53.3** | 1039 / 1044 / 1066 / 1107 |

### 5.3 KV 8bit

| 实现 | prefill 512 / 4K / 16K / 64K (tok/s) | decode @512 / 4K / 16K / 64K 实测 (tok/s) | decode 换算后 (tok/s) | decode 有效带宽 (GB/s) |
|---|---|---|---|---|
| 本实现 (q8_0) | 2320 / 2408 / 2297 / 1921 | 66.1 / 65.7 / 64.1 / 58.7 | **66.1 / 65.7 / 64.1 / 58.7** | 1091 / 1091 / 1092 / 1101 |
| llama.cpp (q8_0) | **3645 / 3609 / 3325 / 2509** | 64.2 / 63.6 / 61.0 / 52.1 | 64.2 / 63.6 / 61.0 / 52.1 | 1060 / 1057 / 1040 / 978 |
| vLLM (fp8 e4m3) | 2623 / 2703 / 2581 / 2180 | 67.7 / 68.0 / 67.3 / 62.9 | 62.2 / 62.5 / 61.8 / 57.9 | 1026 / 1038 / 1054 / 1087 |

### 5.4 说明

- llama.cpp 把 KV 换成 q8_0 后 decode 反而略慢 (64K 时有效带宽从 1094 降到 978 GB/s), 本实现和 vLLM 换成 8bit 后长上下文明显变快
- vLLM 的实测 decode 最高, 是因为它的模型每 token 少读 8%, 按读取量换算后低于本实现
- 本实现的 decode 计时包含 python 调用和采样, llama-bench 不做采样, 这一项对本实现不利 (约 0.4ms/token, 见 [cuda_impl.md](cuda_impl.md) 第 6 节)

## 6. llama.cpp 的"偷工减料"

### 6.1 做法

llama.cpp 在 CUDA 上对**所有量化权重**的矩阵乘, 都先把输入激活 (fp32) 量化成 q8_1 (每 32 个元素一个 scale, int8), 再做整数点积:

- **prefill** (token 数较多): `ggml_cuda_should_use_mmq` 在有 tensor core 的卡上 (`turing_mma_available`) 对 q4_k / q5_k / q6_k / q8_0 等全部返回 true (`ggml/src/ggml-cuda/mmq.cu:389-443`); `mmq.cu:285` 的 `quantize_mmq_q8_1_cuda` 把激活量化成 q8_1, kernel 里用 int8 tensor core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`mma.cuh:1096`)
- **decode** (token 数 ≤ 5~8, Blackwell 上 q4_k 是 ≤ 5): 走 MMVQ (`mmvq.cu:319-347`), 同样先 `quantize_row_q8_1_cuda` (`mmvq.cu:1558`) 再做 int8 点积 (dp4a)
- **KV 为 q8_0 时**, decode attention 的 vec kernel 还会把 Q 也量化成 q8_1 再和 K 做点积 (`fattn-vec.cuh:99`)

int8 tensor core 在本卡的吞吐是 fp16 的约 2 倍 (273 TOPS vs 145 TFLOPS), 这就是 llama.cpp prefill 比本实现快 50% 的主要原因。decode 是带宽瓶颈, 激活量化不带来速度优势, 只带来误差。

作为对比, 本实现的 matmul 输入激活是 fp16 (prefill: 权重解成 fp16, tensor core fp16 输入、fp32 累加; decode: half2 乘加, 规则见 [cuda_impl.md](cuda_impl.md) 第 2 节); vLLM 的 Marlin W4A16 激活也是 16bit, 不做激活量化。

### 6.2 精度实测

基准: 本实现的 CPU 版本。它读同一个 GGUF, 权重反量化后全部用 fp32 计算, 与 CUDA 版逐层对比的误差在 1e-6 量级 (全 fp32 的 CUDA 版), 可以当作"这个 GGUF 的精确结果"。

输入: 真实文本 (llama.cpp 的 docs/*.md + 本仓库 docs/*.md, 用 HF tokenizer 分词, 取第 5000 个 token 起的一段)。一次 prefill 1100 个 token (本实现跨过 1024 的 chunk 边界), 再 teacher forcing 逐个 decode 32 个 token, 每一步都比较最后位置的 logits。

llama.cpp 用 libllama 的 API 跑同样的 token: 全部层在 GPU, flash attention 开启, n_batch / n_ubatch 为默认的 2048 / 512, prefill 一次 `llama_decode` 提交。

| 实现 | prefill 后: KL / logits 相对误差 / top1 | decode 32 步 KL: 平均 (最大) | decode 32 步 logits 相对误差: 平均 (最大) | decode top1 一致 |
|---|---|---|---|---|
| 本实现 CUDA (KV fp16) | **2.45e-5** / **4.6e-3** / ✅ | **5.5e-6** (3.4e-5) | **5.3e-3** (1.8e-2) | 32/32 |
| llama.cpp CUDA (KV f16) | 2.78e-3 / 4.2e-2 / ✅ | 4.9e-4 (2.8e-3) | 2.8e-2 (5.5e-2) | 31/32 |
| 本实现 CUDA (KV q8_0) | 8.6e-5 / 7.8e-3 / ✅ | 2.2e-5 (1.5e-4) | 9.2e-3 (3.3e-2) | 32/32 |
| llama.cpp CUDA (KV q8_0) | 2.74e-3 / 5.5e-2 / ✅ | 6.1e-4 (4.0e-3) | 3.1e-2 (5.3e-2) | 31/32 |

KL = KL(p_cpu ‖ p_x), 相对误差 = ‖logits_x − logits_cpu‖ / ‖logits_cpu‖。

- 同为 16bit KV, llama.cpp 的 KL 散度是本实现的约 100 倍 (prefill 后 113 倍, decode 平均 89 倍), logits 误差是 5~9 倍
- 本实现即使用 q8_0 KV, 误差也只有 llama.cpp 用 f16 KV 时的约 1/20 到 1/30
- 绝对值上, llama.cpp 的 KL 散度 (约 5e-4 ~ 3e-3) 仍远小于 4bit 权重量化本身带来的损失, 日常使用不一定能察觉; 但它的 prefill 速度优势是用这部分精度换来的, 不是同等精度下的比较

## 7. 其他注意事项

- 两种 4bit 权重的量化方法不同 (Q4_K_M + imatrix vs AWQ + GPTQ int4 group128), 模型质量也会不同, 本文只比较速度; 第 6 节的精度对比只在本实现和 llama.cpp 之间进行 (同一个 GGUF, 有共同的 fp32 基准)
- vLLM 的 8bit KV 是 fp8 e4m3 + 每 tensor 静态 scale, 本实现和 llama.cpp 是 q8_0 (每 32 个元素一个 scale), 位数相同但格式不同
- 只测了单序列; vLLM 的强项 (连续批处理、多请求并发、prefix cache) 不在本次对比范围
- 没有测投机解码 (MTP), 三家都没开

## 8. 华为 NPU (Atlas 300I Duo) 上的框架对比

同一张 Atlas 300I Duo (2x Ascend 310P3) 上, Qwen3.8-27B 的现有推理框架调研与速度对比。测试日期 2026-11-24。

### 8.1 结论

- **310P 上 Qwen3.8-27B 的 4bit 推理, 现有框架没有一个真正可用**: llama.cpp CANN 后端是唯一能加载 4bit 权重的, 但 310P 上所有量化类型的矩阵乘都不支持 (回退 CPU), 开 NPU 反而比它自己纯 CPU 慢一半 (decode 2.75 vs 5.35 tok/s)
- 官方路线 (vLLM-Ascend) 在 310P 上只有 W8A8 (且 DeltaNet 整块不量化、保持 fp16), 没有 4bit; 权重量化位数不同, 速度不可直接对比, 数字仅列作参考: 同硬件社区实测单流 decode 2~8.6 tok/s、冷 prefill 1k~2k 上下文约 450 tok/s
- 本实现 (W4A8, 双芯 TP2): prefill 1024 = 564 tok/s, decode 21.3 tok/s @ctx1024 / 20.9 @ctx3100

### 8.2 框架支持情况调研

| 框架 | Qwen3.8-27B | 310P 支持 | 4bit (310P) | 说明 |
|---|---|---|---|---|
| vLLM-Ascend | ✅ [官方教程](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen3.8-27B.html) | ✅ 专用 310p 镜像 + [w8a8-310p 权重](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8-310p) | ❌ 只有 W8A8 | W4A8/W4A4 只在 910B/950 系列; FP8 权重在 300I Duo 直接拒绝加载 (无 FP8 matmul) |
| MindIE | ❌ | — | — | Qwen3.5/3.6 都尚未支持 ([昇腾社区答复](https://www.hiascend.com/developer/blog/details/02177215341346233233)), 3.8 更没有 |
| SGLang | ✅ 仅 910B (官方 [4x910B3 测试](https://github.com/sgl-project/sglang/issues/50478)) | ❌ ([feature request](https://github.com/sgl-project/sglang/issues/13917) 无人响应自动关闭) | — | |
| llama.cpp (CANN) | ✅ | ✅ 可编译运行 | ⚠️ 名义上 | 310P 上量化 MUL_MAT 全部不支持, 实际 CPU 在算 (见 8.4) |
| [ascend310p-llm](https://github.com/ychy7001/ascend310p-llm) (社区) | ❌ 只有 MoE (Qwen3.8-Flash-Next / Qwen3.6-35B-A3B) | ✅ | W4A8 仅 MoE | 基于 vllm-ascend 社区 fork + 自定义算子 (310P cube 无原生 INT4, 用两组 INT4 limb 模拟) |

### 8.3 测试环境

与第 2 节同一台机器 (EPYC 9115 16 核)。NPU: Atlas 300I Duo, 2x Ascend 310P3 (2026-11-22 更换的新卡, 关 DDR ECC 后每芯约 46GB 显存, 纯读带宽实测 204 GB/s/芯), 驱动 26.1.1, CANN toolkit 9.0.0。两芯之间 P2P 不可用, 芯间数据交换走 host 中转 (详见 [npu_hw.md](npu_hw.md))。

| 实现 | 版本 | 模型 / 量化 |
|---|---|---|
| 本实现 | `6ed9e3b` (NPU v10), `libqwen_npu2.so` 双芯 TP2 | RedHatAI INT4 safetensors (同 3.3 节), decode W4A8 / prefill W8 |
| llama.cpp | `a4d4f2f` (与第 3 节同一提交), `-DGGML_CANN=ON -DSOC_TYPE=Ascend310P3` | 同一个 Q4_K_M GGUF (同 4 节) |

llama.cpp 编译脚本: `bench_cmp/build_llama_cann.sh` (仓库外)。运行必须设 `ACLNN_CACHE_LIMIT=0`, 否则第一个 kernel 就报 `BinaryGetFunction failed (AsStrided)` 崩溃。

### 8.4 速度实测

口径: prefill = 空上下文处理 1024 token; decode = 指定上下文深度下连续生成 (本实现 20 token x 2 轮取稳定值, llama-bench 64 token x 2 次重复)。单序列, 随机 token。

| 配置 | prefill 1024 (tok/s) | decode @0 / @1024 / @3072 (tok/s) |
|---|---|---|
| **本实现 (TP2, W4A8)** | **564** | — / **21.3** / **20.9** |
| llama.cpp CANN `-ngl 99` (双芯) | 28.2 | 2.75 / 2.73 / 2.69 |
| llama.cpp 同一二进制 `-ngl 0` (纯 CPU) | 28.4 | 5.35 / 5.33 / 5.19 |

- 本实现比 llama.cpp CANN 快: prefill **20 倍**, decode **7.7~7.8 倍**; 而且 llama.cpp 开 NPU 比它自己纯 CPU 还慢 (decode 慢 48%, prefill 持平), NPU offload 是负收益
- 原因: ggml-cann 在 310P 上对所有量化类型 (q4_0/q8_0, q4_k 更不在支持列表) 的 MUL_MAT 都返回不支持 (`ggml/src/ggml-cann/ggml-cann.cpp` 的 `supports_op`, 注释 "Q4 && Q8 per group is not support on 310p device"), 权重根本不进显存 (运行中 npu-smi 显存只涨约 0.4GB), 全部矩阵乘回退 CPU, NPU 只跑 norm/rope 等小算子, 还要来回搬激活
- llama.cpp 纯 CPU 的 5.35 tok/s 高于本实现 CPU 版的 3.6 (第 2 节年代), 一部分原因是本编译 `GGML_NATIVE=OFF` 下 llama.cpp 仍用手写 AVX512 kernel, 且其 CPU 后端多年优化; 这不影响 NPU 结论
- 本实现本次 doorbell 走 memcpy 回退 (新卡 BAR resource4 当前只暴露 1GB, 8GB 窗口映射不成立), 即便如此 decode 仍比旧卡 BAR 直访版的 20.55 略好

### 8.5 vLLM-Ascend W8A8 参考数据 (未本机复测, 量化位数不同)

官方在 300I Duo 上的推荐配置是 ModelSlim W8A8 (W4 不可用), 其中 **48 层 DeltaNet 整块不量化** (in_proj_qkv/z/a/b、out_proj、conv1d 全 fp16, 权重合计约 34GiB, 本实现约 17GB), 所以它读的权重字节数约为本实现 2 倍, 速度天然不可直接对比。同硬件 (Atlas 300I Duo, TP2, eager) 的社区完整实测 ([tsii42/Qwen3.8-27B-W8A8-Dynamic-Ascend-310P-vLLM](https://huggingface.co/tsii42/Qwen3.8-27B-W8A8-Dynamic-Ascend-310P-vLLM), CANN 9.1 / vLLM-Ascend 0.27.1rc 310p 镜像):

- 单流 decode: 短上下文 8.2~8.6 tok/s, 长上下文 2~7 (2k: 4.0, 32k: 5.5, 128k: 3.2, 192k: 2.5); 开满优化 (MTP 投机 + decode graph + cpu binding) 10.7
- 冷 prefill: 2k 上下文 454 tok/s, 32k 160, 192k 81 (随长度大幅下降; 本实现 prefill 564 @1k, 33k 长上下文实测 408)
- 并发吞吐 (vLLM 强项): offered 32 req/s 时合计输出 111.65 tok/s (本实现 B=4 batch decode 原型为 51 tok/s; 原型代码未入库, 正式代码仍是单序列)
- 稳定性: 需 `VLLM_ASCEND_310P_GDN_WY=torch` 规避 GDN native WY 路径引擎崩溃, 另有 prefix-caching + MTP 同开输出损坏、长上下文引擎卡死等已知 issue

### 8.6 DeltaNet (GDN) 实现差异

vLLM-Ascend 310P 路径 (`vllm_ascend/_310p/ops/fla/`, 自定义算子 `csrc/moe/chunk_gated_delta_rule_fwd_h_vllm` 等) 与本实现 (qwen_npu v7 `k_dnc`) 的核心差异:

| | vLLM-Ascend 310P | 本实现 |
|---|---|---|
| GDN 权重 | 不量化 (fp16) | INT4 (decode W4A8) |
| chunk WY 前缀 | AscendC 普通 fp16 mmad (native, 实测会崩) 或 torch fp32 (验证配方强制此路径, 慢) | split-fp16 (hi+lo 双 fp16 残差) mmad, 全部约 23 个小 mmad |
| 块间状态链 | **fp16** (kernel 模板 `ElementH = half`, 每个 chunk 状态写回 GM 都截断一次; fp32 只在出入口) | fp32 全程 |
| decode 递推 | fp16 输入 + fp16 存储的 SSM 状态 (torch_npu 算子不支持 fp32 state) | fp32 向量递推, 状态 fp32 常驻 |
| 数值异常处理 | isfinite 日志开关 (只记日志不切换), WY 路径靠环境变量人工定死 | 无需 (split-fp16 下 KL 增量 ~1e-5/层) |

本实现当年实测过: delta rule 的 v−u 抵消会把进入 u 的 fp16 噪声放大几个量级, 普通 fp16 mmad 的 KL 直接崩到 1+ (见 [npu_impl.md](npu_impl.md) v7), 这与 vLLM-Ascend native WY 路径跑崩、被迫退回 torch fp32 的现象一致 — 同一个数值问题, 两边的解法分别是 "split-fp16 留在 cube" 和 "退出 cube 用真 fp32"。

### 8.7 其他注意事项

- llama.cpp 在 310P 上的糟糕表现有公开佐证 ([issue #22271](https://github.com/ggml-org/llama.cpp/issues/22271): gemma4-26b-a4b 6~8 tok/s, 双 NPU 无加速, 比笔记本 CPU 还慢)
- vLLM-Ascend 的 FP8 权重 (Qwen3.8-27B-FP8) 在 300I Duo 上明确拒绝加载 (无 FP8 matmul, 见其量化文档)
- W8A8 数字来自社区仓库自述, 协议与本文不同 (如 decode 含服务端调度), 仅供量级参考; 按用户要求未在本机复跑 (量化位数不同, 对比无意义)

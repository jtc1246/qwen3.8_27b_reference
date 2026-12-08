# Qwen3.8-27B 参考实现 (CPU / CUDA / NPU)

从零实现的 Qwen3.8-27B 推理。C++ 部分没有第三方依赖, 直接读取 GGUF 量化模型 (目前使用 [bartowski/Qwen3.8-27B-GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF) 的 `Q4_K_M`), 完成文本主干的前向和采样; python 部分负责 tokenizer、图片和 OpenAI 兼容服务。

## 性能测试

### CUDA

测量全部通过 OpenAI 兼容服务的流式接口完成 (`tests/bench_api.py`, 客户端计时, 服务端代码零改动), commit `bc62b8f`, RTX 6000D, Q4_K_M, 服务默认采样 (enable_thinking=false, seed 固定)。问题设计为连续书写整数 (模型会一直续写不停), 保证输出不会提前结束。

输出 (decode): 客户端逐 SSE 事件计时 (每个事件恰好一个 token), 收满目标数量后主动断开:

| 上下文 | 输出 token 数 | decode 速度 |
|---|---|---|
| 64 | 64 / 256 / 1024 | 73.0 / 67.7 / 66.8 tok/s |
| 1024 | 64 / 256 / 1024 | 75.6 / 68.2 / 67.0 tok/s |
| 4096 | 1024 | 66.6 tok/s |
| 16384 | 1024 | 67.2 tok/s |
| 65536 | 1024 | 65.0 tok/s |
| 240k (245768) | 1024 | 46.3 tok/s |

首 token 延迟 (现场 prefill, 不经缓存; 请求体大头先发好、最后 1 字节发出时开始计时, 到收到第一个输出 token, 取 3 次中位; 输入规格故意取不到 1024 整数倍, 避免多出一个小 chunk):

| 输入 token 数 | 首 token 延迟 | 折合 tok/s (整段平均) |
|---|---|---|
| 960 | 0.413s | 2325 |
| 4000 | 1.691s | 2366 |

输入 (prefill): 240 条恰好 1024 token 的 user 消息, 单个请求从空上下文一路 prefill 到 240k; 每条消息边界即一个前缀缓存点 (恰好对齐 k×1024), 下图逐 chunk 速度取自各缓存点文件的落盘时刻, 原始计时数据 (缓存点落盘时刻 + 逐 token 到达时刻) 在 [resources/pf_curve_240k.json](resources/pf_curve_240k.json):

![Qwen3.8-27B CUDA prefill 速度曲线 (0→240k)](resources/pf_curve_240k.png)

### NPU (昇腾 310P 双芯)

服务端 `--type npu` (RedHatAI INT4, Atlas 300I Duo 双芯张量并行), 测量方式与 CUDA 相同 (同一客户端与问题设计, 服务端代码同一状态)。NPU 后端不支持前缀缓存, 没有逐 chunk 曲线, 每次请求现场整段 prefill, 输入速度取服务端日志的 prefill 速率:

| 上下文 | 输入 (prefill) 速度 (整段平均) | 输出 token 数 | decode 速度 |
|---|---|---|---|
| 64 | 329 tok/s | 64 / 256 / 1024* | 21.1 / 21.1 / 21.0 tok/s |
| 1024 | 563 tok/s | 64 / 256 / 1024 | 20.9 / 20.9 / 20.8 tok/s |
| 4096 | 543 tok/s | 1024 | 20.3 tok/s |
| 16384 | 478 tok/s | 1024 | 18.4 tok/s |
| 32768 | 412 tok/s | 1024 | 16.4 tok/s |

\* ctx 64 输出 1024 的组 8 个 seed 都提前结束 (最多实收 1016 个), 该格取实收 1016 的那次; 其余组都收满。

首 token 延迟 (测法同 CUDA 小节, 取 3 次中位):

| 输入 token 数 | 首 token 延迟 | 折合 tok/s (整段平均) |
|---|---|---|
| 960 | 1.719s | 559 |
| 4000 | 7.355s | 544 |

### CPU

随手短测 (AVX-512, 16 线程), 方式同上:

| 上下文 | 输入 (prefill) 速度 (整段平均) | 输出 token 数 | decode 速度 |
|---|---|---|---|
| 64 | 21.1 tok/s | 64 | 3.5 tok/s |
| 1024 | 20.9 tok/s | 64 | 3.4 tok/s |

## 文档

- [docs/model.md](docs/model.md): 模型结构、计算公式、GGUF 格式与 Q4_K_M 量化方式
- [docs/cpu_impl.md](docs/cpu_impl.md): C++ 实现细节
- [docs/cuda_impl.md](docs/cuda_impl.md): CUDA 实现 (`qwen_cuda/`, 只依赖驱动的 driver API) 与 CPU 版的差异、验证和性能
- [docs/other_gpus.md](docs/other_gpus.md): 支持 V100 / 2080 Ti / 3090 / 4090 等老显卡的改动、构建方式和实测 (正确性、性能、上下文上限)
- [docs/npu_impl.md](docs/npu_impl.md): 华为昇腾 310P 实现 (`qwen_npu/`, W4A8 + cube attention + 双芯张量并行, 服务的 `npu` 后端)
- [docs/benchmark.md](docs/benchmark.md): 与 llama.cpp、vLLM 的速度对比 (环境、版本、方法), 以及 llama.cpp 激活量化的精度实测
- [docs/python_impl.md](docs/python_impl.md): python 部分 (服务、路由、tokenizer、拼 prompt、缓存) 的完整实现和内部机制
- [docs/custom_sampler.md](docs/custom_sampler.md): 自定义采样 (CUDA) 的使用方式 (接口、代码写法、token 范围、样例) 和内部实现
- [docs/npu_hw.md](docs/npu_hw.md): 昇腾 310P 硬件特性与 NPU 实现的设计约束
- `notes/`: 开发过程中的调研与实验记录 (并行 decode、状态缓存/量化、tokenization、大 MoE 可行性、低位宽量化精度实验), 不是使用文档

## 环境准备

以下假设是一台普通的 x86_64 Linux, 没有 musl, 已安装 conda。

**1. 确认 CPU 支持 AVX-512** (只有 `cpu` 后端需要, 需要 avx512f/bw/dq/vl, 输出 4 行即可; `cuda` 后端只需 AVX2, `npu` 后端运行时检测, 没有 AVX-512 时用 AVX2):

```bash
grep -o -w -E 'avx512f|avx512bw|avx512dq|avx512vl' /proc/cpuinfo | sort -u
```

**2. musl 工具链** (gcc 11.2.1 + musl libc, 编译器本身是静态链接的, 解压即可用, 不依赖系统 glibc 版本):

- 下载: https://musl.cc/x86_64-linux-musl-native.tgz (约 85MB)

```bash
mkdir -p ~/opt && cd ~/opt
wget https://musl.cc/x86_64-linux-musl-native.tgz
tar -xzf x86_64-linux-musl-native.tgz
echo 'export MUSL_BIN=$HOME/opt/x86_64-linux-musl-native/bin' >> ~/.bashrc
source ~/.bashrc
$MUSL_BIN/g++ --version
```

`compile.sh` 通过环境变量 `MUSL_BIN` 找编译器, CMake 中写的是 `$ENV{MUSL_BIN}/g++`。

**3. conda 环境** (环境名需要是 `local_llm`, `compile.sh` 会激活它; 用 conda-forge, 不需要 Anaconda 默认 channel; conda 可用 [Miniforge](https://github.com/conda-forge/miniforge)):

```bash
conda create -n local_llm -c conda-forge --override-channels python=3.13 cmake
conda activate local_llm
# 二选一:
pip install -r requirements_cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu # 只用 --type cpu
pip install -r requirements_cuda.txt --extra-index-url https://download.pytorch.org/whl/cu132 # 要用 --type cuda (也能跑 cpu)
```

只编译 C++ 和跑冒烟测试只需要 cmake; python 包是 OpenAI 服务 (tokenizer、图片) 用的。

两个 requirements 文件是实际测试通过的环境的 `pip freeze`, 版本全部固定。区别只在 torch:

- `requirements_cpu.txt`: `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, 视觉塔只能在 CPU 上跑
- `requirements_cuda.txt`: `torch==2.15.0+cu132`, `torchvision==0.29.2+cu132`, 外加 CUDA 运行时相关的 `nvidia-*`、`cuda-*`、`triton` (约 2.5GB)。cu132 对应 CUDA 13.2, 不能高于驱动支持的 CUDA 版本 (`nvidia-smi` 右上角), 驱动较旧时要换成对应版本的 torch

`+cpu` / `+cu132` 版本只在 PyTorch 自己的源上有, 所以需要 `--extra-index-url`。其余主要版本: python 3.13, transformers 5.22.2, tokenizers 0.23.3, safetensors 0.8.0, numpy 2.5.4, pillow 13.0.0。

**4. 自定义采样 (可选, 只有 cuda)**: 不用这个功能可以跳过, 其余功能不受影响。需要两样东西:

- WAMR 源码: 仓库里的 `resources/WAMR-2.4.5.tar.gz` (编译 CUDA 版时用; 上游 [WAMR-2.4.5](https://github.com/bytecodealliance/wasm-micro-runtime/releases/tag/WAMR-2.4.5))
- 编译镜像: [sampler_rootfs.tar.7z](https://github.com/jtc1246/qwen3.8_27b_reference/releases/download/wasm/sampler_rootfs.tar.7z) (运行服务时用, 解压后是 `sampler_rootfs.tar`, 需要 `7z` 命令)

```bash
# 在仓库根目录执行
mkdir -p ~/opt
tar -xzf resources/WAMR-2.4.5.tar.gz -C ~/opt
echo 'export WAMR_DIR=$HOME/opt/wasm-micro-runtime-WAMR-2.4.5' >> ~/.bashrc
wget https://github.com/jtc1246/qwen3.8_27b_reference/releases/download/wasm/sampler_rootfs.tar.7z
7z x sampler_rootfs.tar.7z
```

运行服务的机器需要有 `tar`、`chroot`、`unshare` 命令, 并且有权限使用 `chroot` 和 `unshare --net`。

## 编译

```bash
./qwen_cpu/compile.sh
```

产物是 `qwen_cpu/cmake_build/libqwen.so` (musl 全静态, 无外部 so 依赖)。

CUDA 版本 (需要 NVIDIA 驱动, 编译时还需要 nvcc, 版本不能高于驱动支持的 CUDA 版本; 目前 kernel 只编译 sm_120):

```bash
conda install -n local_llm --override-channels -c conda-forge cuda-nvcc=13.2.86
export WAMR_DIR=/path/to/wasm-micro-runtime-WAMR-2.4.5 # 可选 (环境准备第 4 步), 不设置则编译出的 so 不支持自定义采样
./qwen_cuda/compile.sh
```

产物是 `qwen_cuda/cmake_build/libqwen_cuda.so`, 唯一的动态依赖是驱动的 `libcuda.so.1`。

NPU 版本 (需要昇腾驱动和 CANN toolkit + ops 包, 用系统 g++ 而不是 musl, 详见 [docs/npu_impl.md](docs/npu_impl.md); CANN 环境搭建与纯 C++ 用法的最小示例见 [ascend_usage](https://github.com/jtc1246/ascend_usage)):

```bash
export CANN_HOME=/path/to/ascend-toolkit/latest
export CMAKE_BIN=cmake # compile.sh 里的默认值是本人本机的 cmake 路径, 其它环境必须设置 (cmake ≥ 3.16)
./qwen_npu/compile.sh
```

产物是 `qwen_npu/cmake_build/libqwen_npu2.so` (双芯张量并行, 用 device 和 device+1 两颗, 服务的 `npu` 后端用它) 和 `libqwen_npu.so` (单芯, 只用于测试验证, 不接服务), 运行前需 `source $CANN_HOME/set_env.sh`。NPU 后端不用 GGUF, 模型是 [RedHatAI/Qwen3.8-27B-INT4](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4) 的 `model.safetensors` (服务里用 `--st` 指定)。

## 运行

### 需要的文件

- GGUF: `Qwen3.8-27B-Q4_K_M.gguf` (cpu / cuda 后端; npu 后端用 [RedHatAI/Qwen3.8-27B-INT4](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4) 的 `model.safetensors`, `--st` 指定)
- 官方仓库 [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 的 tokenizer/processor 配置文件 (`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`、`preprocessor_config.json`、`config.json`、`model.safetensors.index.json` 等), 以及包含视觉塔权重的 `model-00001-of-00018.safetensors` (只需要这一个分片)

### OpenAI 兼容服务

```bash
python -u server.py --type cuda --gguf /path/to/Qwen3.8-27B-Q4_K_M.gguf --hf-dir /path/to/Qwen3.8-27B --port 8000
python -u server.py --type npu --st /path/to/Qwen3.8-27B-INT4/model.safetensors --hf-dir /path/to/Qwen3.8-27B --port 8000 # NPU (昇腾双芯)
python -u tests/test_server.py --base http://127.0.0.1:8000/v1
```

`--type` 选择后端: `cpu` (默认, `--threads` 指定线程数)、`cuda` (`--device` 指定 GPU, 文本主干和视觉塔都在 GPU 上) 或 `npu` (昇腾双芯张量并行, `--device` 指定 NPU 编号, 用 device 和 device+1 两颗; 模型用 `--st` 指定, 运行前需 `source $CANN_HOME/set_env.sh`; 视觉塔有 CUDA 用 CUDA, 否则 CPU; 请求串行处理, 并发的在 python 排队; 不支持前缀缓存和自定义采样)。`--port 0` 由系统自动分配端口, 实际端口打印在启动完成的日志里。`--ctx` 默认 cpu 32768, cuda / npu 262144 (cuda 是每个槽的上下文, 启动时分配 4 个槽的 KV, 约 52GB 显存; npu 的 KV 在 256k 时每芯约 5.4GB)。`--cache-dir <目录>` 启用磁盘前缀缓存 (cpu 和 cuda 都支持, 直接使用该目录, 见 docs/cpu_impl.md 9.1 节和 docs/cuda_impl.md 4.2 节); 通过 router 启动时由 router 统一传入。`--sampler-rootfs` 见下面的自定义采样。完整的参数和行为见 [docs/python_impl.md](docs/python_impl.md)。

### 自定义采样 (只有 cuda)

请求里带一段 C++ 代码 (`sampler_cpp`, 可选二进制参数 `sampler_data`), 每生成一个 token 调用一次, 代替内置采样。启动时加 `--sampler-rootfs /path/to/sampler_rootfs.tar` (镜像见环境准备第 4 步), 同时需要 `--cache-dir`; 经 router 启动时同样直接传给 router。没有配置时只有带 `sampler_cpp` 的请求报错, 其余请求不受影响。

接口、代码写法、token 范围和样例见 [docs/custom_sampler.md](docs/custom_sampler.md)。

```bash
python -u tests/test_wasm_sampler.py --base http://127.0.0.1:8000/v1 --hf-dir /path/to/Qwen3.8-27B
```

### 多后端路由

```bash
python -u router.py --mask 111 --port 8000 --gguf /path/to/Qwen3.8-27B-Q4_K_M.gguf --st /path/to/Qwen3.8-27B-INT4/model.safetensors --hf-dir /path/to/Qwen3.8-27B --cache-dir /path/to/cache_root # mask 三位依次是 cpu/cuda/npu
python -u tests/test_router.py --base http://127.0.0.1:8000/v1
python -u tests/test_server.py --base http://127.0.0.1:8000/v1 --model qwen3.8-27b-cuda # 经路由测某个后端
```

同时启动多个后端, 对外是一个 OpenAI 兼容服务, 按请求里的 `model` 转发。

### 冒烟测试 (只用标准库)

```bash
python -u tests/smoke_test.py --type cuda --gguf /path/to/Qwen3.8-27B-Q4_K_M.gguf --think --temp 1.0
```

## python 部分

python 代码在仓库根目录, 与具体后端无关 (各后端只有 C++ 库, C 接口相同)。完整的实现和内部机制见 [docs/python_impl.md](docs/python_impl.md)。

- `server.py`: OpenAI 兼容服务 (单个后端), 用法见上面的"运行"
  - 接口: `POST /v1/chat/completions` (支持 `stream`), `GET /v1/models`, `GET /health`; 模型名是 `qwen3.8-27b-{cpu,cuda,npu}`
  - 支持的参数: `messages` (system / user / assistant / tool, 文本 + `image_url` 图片, 只支持 base64 的 data URL), `tools` (函数调用, 见 [docs/python_impl.md](docs/python_impl.md)), `temperature`, `seed`, 思考控制 (`enable_thinking` 或 `chat_template_kwargs.enable_thinking`; `reasoning_effort`: none / minimal 关闭思考, low / medium / high / xhigh), 自定义采样 (`sampler_cpp` / `sampler_data`, 只有 cuda), 其余参数忽略
  - 返回: 思考内容在 `reasoning_content`, 正文在 `content`, 都是模型原样生成的文本 (不做 strip); `usage` 里另有前缀缓存的命中 / 写入统计
  - 续写: 最后一条消息是 assistant 时从提交的内容往后继续生成 (有 `content` 从正文继续, 只有 `reasoning_content` 在思考内继续; 此时 `enable_thinking` 被忽略, 详见 [docs/python_impl.md](docs/python_impl.md))
  - 默认采样参数与官方推荐一致, `temperature` 只覆盖温度; cuda 最多 `--nseq` (默认 4) 个请求同时进行, 更多的排队; cpu / npu 串行处理
- `router.py`: 同时启动多个后端, 对外是一个服务, 按请求里的 `model` 转发 (用法见上面的"多后端路由")
- `qwen.py`: C++ 库的 ctypes 封装, 可以不起服务直接在 python 里推理: `qwen.load(gguf, backend)` 后用 `qwen.generate(token 序列, thinking=...)` 逐个得到输出 token (例子见 `tests/smoke_test.py`)
- `qwen_tok.py`: tokenizer, 只用标准库: `qwen_tok.load("tokenizer.json")`, `encode(text)` / `decode(ids)` / `token_bytes(id)`
- `wasm_sampler.py`: 自定义采样代码的编译和缓存 (server 内部使用)
- 测试 (都需要先启动对应的服务, `--base` 指定地址; 经路由测单个后端时用 `--model` 指定模型名):
  - `tests/test_server.py`: 服务端到端测试
  - `tests/test_router.py`: 路由测试
  - `tests/test_wasm_sampler.py`: 自定义采样测试 (另需 `--hf-dir`)
  - `tests/test_continue.py` (续写)、`tests/test_tools.py` (函数调用)、`tests/test_wasm_output.py` (自定义采样的输出通道)
  - `tests/bench_api.py`: 上面性能测试的客户端 (只用标准库)
- 其他测试 (直接加载 C++ 库, 不需要服务): `tests/smoke_test.py` (冒烟测试), `tests/cuda_vs_cpu.py` (CPU 与 CUDA 逐层数值对比), `tests/bench.py` (prefill / decode 速度), `tests/bench_engine.py` (cuda 引擎模式速度), `tests/doorbell_cmp.py` (NPU doorbell 与 sync 路径逐 token 对比)
- 测试脚本的模型默认路径是本人本机的 `/root/local_llm/models`, 可用环境变量 `QWEN_MODELS` 改权重根目录 (目录下按 `qwen38_27b_q4km/`、`qwen38_27b_redhat_int4/`、`qwen38_27b_hf/` 放置), 或用各脚本的命令行参数直接指定

#!/bin/bash
# 本人本地使用的启动脚本, 模型/缓存路径写死为本机配置, 其它环境按需修改 (或直接按 README 用 python -u server.py / router.py)

source ~/.bashrc
export CANN_HOME="${CANN_HOME:-/root/ascend-npu-test/cann/ascend-toolkit/latest}" # 默认值是本机安装路径, 按需修改或用环境变量覆盖
source "$CANN_HOME/set_env.sh" # npu 后端需要 CANN 环境

set -e
set -o pipefail

cd "$(readlink -f "$(dirname "$0")")"
conda activate local_llm

log_file="logs/$(date +%Y%m%d_%H%M%S_%3N).txt"

python -u router.py --gguf ../models/qwen38_27b_q4km/Qwen3.8-27B-Q4_K_M.gguf --st ../models/qwen38_27b_redhat_int4/model.safetensors --hf-dir ../models/qwen38_27b_hf --cache-dir ../kv_cache/ > "$log_file" 2>&1
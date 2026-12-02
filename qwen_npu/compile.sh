#!/bin/bash
set -e
set -o pipefail
cd "$(readlink -f "$(dirname "$0")")"
export CANN_HOME="${CANN_HOME:-/root/ascend-npu-test/cann/ascend-toolkit/latest}" # 默认值是本机安装路径, 按需修改或用环境变量覆盖
CMAKE_BIN="${CMAKE_BIN:-/root/ascend-npu-test/cmake-venv/bin/cmake}" # 同上, 默认值是本机的 cmake, 按需修改或覆盖
set +u
source "$CANN_HOME/set_env.sh"
set -u
rm -rf cmake_build
"$CMAKE_BIN" -S . -B cmake_build -DCMAKE_BUILD_TYPE=Release
"$CMAKE_BIN" --build cmake_build --parallel 8

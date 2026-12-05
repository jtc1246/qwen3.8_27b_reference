#!/usr/bin/env python3
# cuda 引擎模式性能测试: 与 server.py 的服务路径完全同一套调用 (engine_prefill 按 ticket + engine_next 批量取, decode 在 C++ 线程, 每 token 零 python 调用)
# 输出量精确控制: stop_ids 传空 (不会提前结束), max_new 即输出 token 数; 采样参数用服务默认值 (top_k 20 等), 口径与 server 日志一致
import os, sys, time, ctypes, argparse
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import qwen

p = argparse.ArgumentParser()
p.add_argument("--gguf", default=os.environ.get("QWEN_MODELS", "/root/local_llm/models") + "/qwen38_27b_q4km/Qwen3.8-27B-Q4_K_M.gguf")
p.add_argument("--device", type=int, default=0)
p.add_argument("--lens", default="512,4096,16384,65536")
p.add_argument("--decode", type=int, default=128)
args = p.parse_args()
lens = [int(x) for x in args.lens.split(",")]
qwen.load(args.gguf, "cuda", device=args.device, max_ctx=max(lens) + args.decode + 16)
qwen.engine_start()
rng = np.random.default_rng(0)
buf = (ctypes.c_int * 256)()
G_ticket = 0


def run(n, dec, tag):
    global G_ticket
    toks = rng.integers(0, 248000, n).tolist()
    a = qwen.engine_args(toks, max_new=dec, stop_ids=(), seed=0, thinking=False)  # stop_ids 空: 恰好生成 dec 个
    t0 = time.time()
    qwen.engine_prefill(0, G_ticket, a)  # 返回时 prefill 完成且已采样出第一个 token
    G_ticket += 1
    t1, got = time.time(), 0
    while True:
        out = qwen.engine_next(0, buf)
        if not out:
            break
        got += len(out)
    t2 = time.time()
    if got != dec:
        qwen.log(f"❌ 输出 {got} 个 token, 预期 {dec}")
        os._exit(1)
    if tag:
        qwen.log(f"ℹ️ [engine] 上下文 {n}: prefill {n / (t1 - t0):.1f} tok/s ({t1 - t0:.2f}s, 含首 token 采样), decode {dec} 个 {(got - 1) / (t2 - t1):.2f} tok/s")


run(64, 8, None)  # 预热
for n in lens:
    run(n, args.decode, True)

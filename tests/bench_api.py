#!/usr/bin/env python3
# 真实 API 路径压测 (只用标准库, 不改服务端任何代码): server.py --type cuda --cache-dir <全新目录> 起好后:
# 1) prefill 曲线: 一个超长请求 — 消息链 240 条 user 消息、每条恰好 1024 token (含包装), 总 prompt 恰好 240*1024 (含生成提示)。
#    引擎按 1024/chunk prefill, 每过一个缓存点就把该段 KV 交给写盘线程落盘 (每点一个目录, metadata.txt 最后写);
#    客户端一个监视线程高频扫缓存目录, 记录每个点目录/metadata 出现的 perf_counter 时刻 => 逐 chunk 时间线 (原始数据全存, 后面分析)。
#    注: 引擎按 state 点 (每 2048 token 一个) 分批交出, 相邻两个点的目录会连续出现, 分析时以批为粒度。
# 2) 该请求 prefill 完直接就是 240k 的 decode: 流式收 1024 个 token (每个 SSE 事件恰好一个 token), 逐 token 记时刻后断开。
# 3) 其它 ctx 的 decode: 各自独立请求, 内容用不同起始数字 (key 不同, 不命中缓存, 现场 prefill), 收满目标数量断开。
# 问题设计为"把 start 到 9000000 的整数全部写出来, 禁止省略" (实测不会提前结束); 全部用服务默认采样 (enable_thinking=false), 只传 seed=0
import os, sys, json, time, argparse, threading, urllib.parse, http.client
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import qwen_tok

PADS = ("", "的", "7 ", "的7 ", "7 7 ", "的7 7 ", "7 7 7 ", "的7 7 7 ")  # 放 content 最前的微调填充 ('7 '=2, '的'=1), 逐个试到恰好相等
p = argparse.ArgumentParser()
p.add_argument("--base", default="http://127.0.0.1:8003/v1")
p.add_argument("--hf-dir", default=os.environ.get("QWEN_MODELS", "/root/local_llm/models") + "/qwen38_27b_hf")
p.add_argument("--cache-dir", default=None, help="服务端的缓存目录 (监视用, 必须与服务端一致; bigpf / all 阶段必填)")
p.add_argument("--kmax", type=int, default=240, help="超长请求的 chunk 数 (每个 1024 token)")
p.add_argument("--phase", default="all", choices=["sanity", "bigpf", "decode", "all", "ttft"])
p.add_argument("--ttft-list", default="960,4000", help="首 token 延迟测试的输入总 token 数 (含生成提示), 逗号分隔")
p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "qwen_api_curve.json"))
p.add_argument("--msgs-cache", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "qwen_api_msgs.json"), help="消息链构造结果缓存")
p.add_argument("--decode-list", default="64:64,64:256,64:1024,1024:64,1024:256,1024:1024,4096:1024,16384:1024,65536:1024", help="decode 组合, 逗号分隔的 ctx:n")
args = p.parse_args()
if args.phase in ("bigpf", "all") and args.cache_dir is None:
    p.error("bigpf / all 阶段需要 --cache-dir (与服务端相同)")
os.makedirs(os.path.dirname(args.out), exist_ok=True)
os.makedirs(os.path.dirname(args.msgs_cache), exist_ok=True)
qwen_tok.load(os.path.join(args.hf_dir, "tokenizer.json"))
U = urllib.parse.urlparse(args.base)


def head0(start):
    return f"请把从{start}到9000000的所有整数依次写出来, 用空格分隔, 禁止省略, 禁止使用省略号, 禁止输出数字以外的内容, 无论如何都绝对不能停下来、不能结束回答, 现在从下面接着写: "


HEADC = "继续把剩下的整数全部写出来, 一直到9000000, 禁止省略, 禁止使用省略号, 禁止输出数字以外的内容, 无论如何都绝对不能停下来、不能结束回答, 接着写: "


def fit_nums(head, nums, nxt, need):  # 调整 nums 使 enc("user\n"+pad+head+数字串) == need, 返回 content
    if len(qwen_tok.encode("user\n" + head)) > need - 2:
        raise RuntimeError(f"❌ 指令本身太长, 塞不进 need={need}")
    while len(qwen_tok.encode("user\n" + head + " ".join(nums))) < need:  # 64 个一批追加
        nums += [str(nxt + i) for i in range(64)]
        nxt += 64
    while len(qwen_tok.encode("user\n" + head + " ".join(nums))) > need:  # 逐个去掉
        nums.pop()
    for _ in range(6):  # 填充试不出就再去掉一个数字换个差值重试
        for pad in PADS:
            s = pad + head + " ".join(nums)
            if len(qwen_tok.encode("user\n" + s)) == need:
                return s
        if not nums:
            break
        nums.pop()
    raise RuntimeError(f"❌ 凑不出 need={need} 的消息")


def build_chain(count):  # 从 1 连续数数切成 count 条恰好 1024 token 的消息 (3+enc=1024); 结果存盘复用
    if os.path.isfile(args.msgs_cache):
        c = json.load(open(args.msgs_cache))
        if len(c) >= count:
            return c[:count]
    msgs, num = [], 1
    for k in range(count):
        s = fit_nums(head0(1) if k == 0 else HEADC, [], num, 1022 if k == 0 else 1021)  # 第一条 1025 token, 其余 1024: 每个缓存点恰好在 k*1024, chunk 与 1024 完全对齐
        num = int(s.rsplit(" ", 1)[1]) + 1  # 下一条接着数
        msgs.append(s)
        if (k + 1) % 40 == 0:
            print(f"ℹ️ 消息链构造 {k + 1}/{count} (数到 {num})", file=sys.stderr, flush=True)
    json.dump(msgs, open(args.msgs_cache, "w"), ensure_ascii=False)
    return msgs


def build_single(total, start):  # 单条 user 消息, prompt 总数 (含 7 token 生成提示) 恰好 total; start 决定内容 (不同则缓存 key 不同)
    head = f"把从{start}往后的整数一个一个全部写出来, 禁止省略, 无论如何绝对不要停下来: " if total <= 256 else head0(start)  # 小 ctx 用短指令
    return fit_nums(head, [], start, total - 10)


def watcher(stop_evt, events):  # 高频扫缓存目录, 记录每个缓存点目录 / metadata.txt 出现的时刻
    seen_d, seen_m = set(), set()
    while not stop_evt.is_set():
        try:
            for a in os.scandir(args.cache_dir):
                if not a.is_dir() or a.name in ("tmp", "wasm"):
                    continue
                for b in os.scandir(a.path):
                    if not b.is_dir():
                        continue
                    for c in os.scandir(b.path):
                        rel = f"{a.name}/{b.name}/{c.name}"
                        if rel not in seen_d:
                            seen_d.add(rel)
                            events.append([time.perf_counter(), "dir", rel])
                        if rel not in seen_m and os.path.isfile(os.path.join(c.path, "metadata.txt")):
                            seen_m.add(rel)
                            events.append([time.perf_counter(), "meta", rel])
        except FileNotFoundError:
            pass  # 服务端可能正在建目录
        time.sleep(0.002)


def stream_request(contents, n_take, seed=0):  # 发流式请求, 收 n_take 个 token 后断开; 返回计时字典
    body = {"messages": [{"role": "user", "content": c} for c in contents], "stream": True, "enable_thinking": False, "seed": seed}
    r = {"t_start": time.perf_counter(), "times": [], "early_stop": False}
    conn = http.client.HTTPConnection(U.hostname, U.port, timeout=3600)
    conn.request("POST", U.path + "/chat/completions", json.dumps(body, ensure_ascii=False).encode(), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    r["t_hdr"] = time.perf_counter()
    if resp.status != 200:
        raise RuntimeError(f"❌ HTTP {resp.status}: {resp.read()[:300]}")
    first = True
    while len(r["times"]) < n_take:
        line = resp.readline()
        if not line:
            raise RuntimeError("❌ 连接在收满之前被服务端关闭")
        if not line.startswith(b"data: "):
            continue
        if line[6:].startswith(b"[DONE]"):
            r["early_stop"] = True
            break
        obj = json.loads(line[6:])
        if not obj.get("choices"):
            continue  # usage chunk
        if first:  # 第一个 data 事件是 role chunk (prefill 之前发出)
            first, r["t_role"] = False, time.perf_counter()
            continue
        if obj["choices"][0].get("finish_reason") is not None:
            r["early_stop"] = True  # 模型在收满之前自己结束了
            break
        r["times"].append(time.perf_counter())  # 每个 token 一个事件 (server 保证, 无文本也发空串)
    conn.close()  # 到达数量客户端自己断开, 服务端 broken pipe 后 cancel
    return r


def ttft_request(contents, seed=0, hold=0.3):  # 请求体大头先发, 留最后 1 字节; 发出最后 1 字节时开始计时, 到收到第一个输出 token
    body = json.dumps({"messages": [{"role": "user", "content": c} for c in contents], "stream": True, "enable_thinking": False, "seed": seed}, ensure_ascii=False).encode()
    conn = http.client.HTTPConnection(U.hostname, U.port, timeout=3600)
    conn.putrequest("POST", U.path + "/chat/completions")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", str(len(body)))
    conn.endheaders()
    conn.send(body[:-1])
    time.sleep(hold)  # 等大头稳定到达服务端缓冲
    t0 = time.perf_counter()
    conn.send(body[-1:])
    resp = conn.getresponse()
    r = {"t_hdr": time.perf_counter() - t0, "t_role": None, "t_first": None}
    first = True
    while r["t_first"] is None:
        line = resp.readline()
        if not line or line.startswith(b"data: [DONE]"):
            break
        if not line.startswith(b"data: "):
            continue
        obj = json.loads(line[6:])
        if not obj.get("choices"):
            continue
        if first:
            first, r["t_role"] = False, time.perf_counter() - t0
            continue
        r["t_first"] = time.perf_counter() - t0
    conn.close()
    return r


def show(tag, r, n_out):
    got = len(r["times"])
    sp = (got - 1) / (r["times"][-1] - r["times"][0]) if got > 1 else 0.0
    print(f"{'⚠️' if r['early_stop'] else 'ℹ️'} {tag}: 目标 {n_out} 实收 {got}{' (提前结束)' if r['early_stop'] else ''}, role→首token {r['times'][0] - r['t_role']:.3f}s, decode {sp:.2f} tok/s", file=sys.stderr, flush=True)


res = {"chunk": 1024, "kmax": args.kmax, "watch": [], "decode": []}
G_start = 2000000  # 独立 decode 请求的起始数字, 每个请求 +1000000 保证内容 (缓存 key) 互不相同且与链不同
if args.phase == "sanity":
    r = stream_request([build_single(64, G_start)], 8)
    show("sanity @ctx 64", r, 8)
    sys.exit(0)
def run_until_full(tag, ctx, n_out, make_contents):  # 提前结束就换 seed 重试 (最多 4 次), 全部尝试都存进 JSON
    for att in range(4):
        r = stream_request(make_contents(att), n_out, seed=att)
        res["decode"].append({"ctx_tokens": ctx, "n": n_out, "got": len(r["times"]), "attempt": att, "seed": att, **r})
        show(f"{tag} (尝试 {att}, seed={att})", r, n_out)
        if not r["early_stop"]:
            return
    print(f"❌ {tag}: 4 个 seed 都提前结束", file=sys.stderr, flush=True)


if args.phase in ("bigpf", "all"):  # 超长请求: prefill 曲线 (目录监视, 曲线取第一次尝试) + 240k 的 decode 1024
    chain = build_chain(args.kmax)
    big_ctx = args.kmax * 1024 + 8  # 第一条消息 1025 + 239*1024 + 生成提示 7
    stop_evt = threading.Event()
    th = threading.Thread(target=watcher, args=(stop_evt, res["watch"]), daemon=True)
    th.start()
    run_until_full(f"大请求 prefill+decode @ctx {big_ctx}", big_ctx, 1024, lambda att: chain)  # 重试复用同一上下文 (seed 不同)
    stop_evt.set()
    th.join()
    print(f"ℹ️ 缓存点文件事件 {len(res['watch'])} 条 (dir/meta 各一半)", file=sys.stderr, flush=True)
if args.phase in ("decode", "all"):
    for item in args.decode_list.split(","):
        ctx, n = (int(x) for x in item.split(":"))
        G_start += 1000000
        base = G_start
        run_until_full(f"decode @ctx {ctx}", ctx, n, lambda att, b=base, c=ctx: [build_single(c, b + att * 37)])  # 每次尝试换起始数字, 不命中缓存
if args.phase == "ttft":
    for item in args.ttft_list.split(","):
        total = int(item)
        for rep in range(3):
            s = 3000000 + total * 10 + rep  # 每次换起始数字, 不命中缓存
            c = build_single(total, s)
            r = ttft_request([c])
            res.setdefault("ttft", []).append({"total": total, "rep": rep, **r})
            print(f"ℹ️ 首token延迟 @输入 {total} (第{rep}次): 头 {r['t_hdr']:.3f}s, role {r['t_role']:.3f}s, 首token {r['t_first']:.3f}s", file=sys.stderr, flush=True)
json.dump(res, open(args.out, "w"), ensure_ascii=False)
print(f"✅ 原始计时已写入 {args.out}", file=sys.stderr, flush=True)

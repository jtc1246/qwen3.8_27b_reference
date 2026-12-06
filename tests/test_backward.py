# 自定义采样回退 (sample_options.enable_backward + backward_max_steps, sample 返回 -n 表示回退 n 个) 的端到端测试 (只用标准库, websocket 客户端自己实现)
# 覆盖: 参数检查、openai 响应不带 sampler_* 字段、回退后 logits 与该位置原来的逐位相同、回退后重新生成与不回退的参考一致 (含跨输出缓存刷写的 1100 token、满额回退 100 个)、
# 流式只发已确认的 token (超过 backward_max_steps 个之前的 / 状态变化 / 结束, 滞后量取自请求)、越界 (没开回退 / 超过 backward_max_steps / 超过可回退数) 报错、
# sampler_output 经 websocket (连上前排队、与 request_user_action 按调用顺序)、只开回退不连 websocket 照常完成、websocket 关闭取消
# 用法: python tests/test_backward.py [--base http://127.0.0.1:8000/v1] [--model qwen3.8-27b-cuda] (经 router 时要给 model)
import argparse, base64, http.client, json, os, socket, struct, sys, threading, time, urllib.parse

PF, END, THINK_END, N_TEXT = "qs", "QS_IM_END", "QS_THINK_END", "QS_N_TEXT" # 本仓库 prelude 的前缀 / 结束 token / 思考结束 / 文本 token 数
ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:8000/v1")
ap.add_argument("--model", default="", help="请求的 model (经 router 时用来选后端)")
args = ap.parse_args()
U = urllib.parse.urlparse(args.base)
MSG = [{"role": "user", "content": "写一段 300 字左右的文字介绍北京的历史。"}]


def check(cond, msg):
    if not cond:
        print(f"❌ {msg}", file=sys.stderr)
        os._exit(1)
    print(f"✅ {msg}", file=sys.stderr)


def post(body):
    if args.model:
        body = {**body, "model": args.model}
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=600)
    c.request("POST", U.path + "/chat/completions", json.dumps(body, ensure_ascii=False).encode(), {"Content-Type": "application/json"})
    return c, c.getresponse()


def err_of(r): # 非流式: 400 或 200 + error 正文 -> 错误信息, 没出错返回 None
    o = json.loads(r.read())
    return o["error"]["message"] if "error" in o else None


class Sse(threading.Thread): # 后台读流式响应: 记录每个 token chunk
    def __init__(self, r):
        super().__init__(daemon=True)
        self.r, self.toks, self.ev, self.done, self.lock = r, [], [], False, threading.Lock()
        self.start()

    def run(self):
        try:
            for line in self.r:
                line = line.strip()
                if line == b"data: [DONE]":
                    self.done = True
                elif line.startswith(b"data: "):
                    e = json.loads(line[6:])
                    with self.lock:
                        self.ev.append(e)
                        if e.get("choices") and e["choices"][0].get("finish_reason") is None and "role" not in e["choices"][0]["delta"]: # 开头的 role 预告不是 token
                            self.toks.append(e["choices"][0]["delta"])
        except (OSError, http.client.HTTPException):
            pass

    def n(self):
        with self.lock:
            return len(self.toks)

    def err(self):
        return next((e["error"]["message"] for e in self.ev if "error" in e), None)


class Ws:
    def __init__(self, url):
        u = urllib.parse.urlparse(url)
        self.s = socket.create_connection((u.hostname, u.port), timeout=600)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall(f"GET {u.path} HTTP/1.1\r\nHost: {u.netloc}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        self.f = self.s.makefile("rb")
        self.status = int(self.f.readline().split()[1])
        while self.f.readline() not in (b"\r\n", b""):
            pass
        self.outs = [] # 收到的 sampler_output
        self.seq = [] # 收到的消息类型 (按顺序)

    def send_raw(self, payload, op=1):
        m = os.urandom(4)
        n = len(payload)
        h = struct.pack(">BB", 0x80 | op, 0x80 | n) if n < 126 else struct.pack(">BBH", 0x80 | op, 0xfe, n)
        self.s.sendall(h + m + bytes(b ^ m[i & 3] for i, b in enumerate(payload)))

    def reply(self, data):
        self.send_raw(json.dumps({"type": "user_response", "data_base64": base64.b64encode(data).decode()}).encode())

    def recv(self): # 返回 (类型, 数据); 关闭 / 断开返回 (None, b"")
        h = self.f.read(2)
        if len(h) < 2:
            return None, b""
        n = h[1] & 127
        if n == 126:
            n = struct.unpack(">H", self.f.read(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self.f.read(8))[0]
        p = self.f.read(n)
        if h[0] & 15 != 1:
            return None, b""
        o = json.loads(p)
        t, d = o["type"], base64.b64decode(o["data_base64"] if o["type"] == "request_user_action" else o["output_base64"])
        self.seq.append(t)
        if t == "sampler_output":
            self.outs.append(d)
        return t, d

    def request(self): # 读到下一个 request_user_action (途中的 sampler_output 收进 outs); 连接结束返回 None
        while (m := self.recv())[0] == "sampler_output":
            pass
        return m[1] if m[0] else None

    def drain(self): # 读到连接结束
        while self.recv()[0] is not None:
            pass

    def close(self):
        self.send_raw(struct.pack(">H", 1000), 8)
        self.s.shutdown(socket.SHUT_RDWR)


ASK = f'''
#include <cstring>
int ask(const void* d, uint64_t n, void* r, uint64_t cap, uint64_t& sz, uint64_t wait_us) {{
    uint64_t t0 = {PF}_time_us();
    while (true) {{
        int rc = get_user_action((void*)d, n, r, cap, sz);
        if (rc != -2 || {PF}_time_us() - t0 > wait_us) return rc;
        {PF}_sleep_us(10000);
    }}
}}
'''
COMMON = f'''
#include <cstring>
int greedy(const float* h) {{
    int b = 0;
    for (int i = 1; i < {N_TEXT}; i++) if (h[i] > h[b]) b = i;
    return b;
}}
uint64_t fnv(const float* h) {{ // 全词表 logits 的 FNV-1a (逐字节)
    const uint8_t* p = (const uint8_t*)h;
    uint64_t x = 1469598103934665603ull;
    for (int i = 0; i < {PF.upper()}_VOCAB * 4; i++) x = (x ^ p[i]) * 1099511628211ull;
    return x;
}}
'''
# SCRIPT: custom_data = [总 token 数, 回退条数, (在生成了 k 个时回退 n 个) * 条数, 是否先等客户端连上 (要开用户交互)]; 回退时返回 -n; 每次调用输出 [k, 回退数, 返回值, 0, 哈希]
SCRIPT = COMMON + f'''
int G_tot, G_np, G_rb[64][2], G_wait, G_k;
bool G_used[64];
void sampler_init(bool, bool, void* d, uint64_t n, void* out, int& out_len) {{
    memcpy(&G_tot, d, 4);
    memcpy(&G_np, (char*)d + 4, 4);
    memcpy(G_rb, (char*)d + 8, G_np * 8);
    memcpy(&G_wait, (char*)d + 8 + G_np * 8, 4);
    memcpy(out, "init", 4);
    out_len = 4;
}}
int sample(void* data, void* out, int& out_len) {{
    const float* h = (const float*)data;
    int rec[4] = {{G_k, 0, 0, 0}};
    uint64_t hs = fnv(h);
    int t = 0;
    bool done = false;
    for (int j = 0; j < G_np && !done; j++)
        if (!G_used[j] && G_rb[j][0] == G_k) {{
            G_used[j] = done = true;
            rec[1] = G_rb[j][1];
            t = -G_rb[j][1]; // 回退: 返回负数
            G_k -= G_rb[j][1];
        }}
    if (!done && G_k >= G_tot) t = {END};
    else if (!done) {{
        t = greedy(h);
        G_k++;
    }}
    rec[2] = t;
    memcpy(out, rec, 16);
    memcpy((char*)out + 16, &hs, 8);
    out_len = 24;
    return t;
}}
'''
SCRIPT_UA = ASK + SCRIPT.replace("int sample(void* data, void* out, int& out_len) {", '''int sample(void* data, void* out, int& out_len) {
    if (G_wait) { // 第一次 sample 先等客户端连上 websocket (之后的输出都能实时收到)
        char r[8];
        uint64_t sz;
        if (ask("w", 1, r, 8, sz, 30000000) != 0) return 1 << 30;
        G_wait = 0;
    }''')
# DRIVE: 每步把已生成数 k 发给客户端, 回复 int32: 0 贪心, n>0 回退 n (返回 -n), -1 结束, -2 结束思考; 输出 [k, 指令]
DRIVE = ASK + COMMON + f'''
int G_k;
void sampler_init(bool, bool, void*, uint64_t, void*, int&) {{}}
int sample(void* data, void* out, int& out_len) {{
    int cmd = 0;
    uint64_t sz = 0;
    if (ask(&G_k, 4, &cmd, 4, sz, 30000000) != 0 || sz != 4) return 1 << 30;
    memcpy(out, &G_k, 4);
    memcpy((char*)out + 4, &cmd, 4);
    out_len = 8;
    if (cmd > 0) {{
        G_k -= cmd;
        return -cmd;
    }}
    G_k++;
    if (cmd == -1) return {END};
    if (cmd == -2) return {THINK_END};
    return greedy((const float*)data);
}}
'''


def body(src, data=b"", stream=False, ua=False, back=True, bw=20, thinking=False):
    so = {"enable_user_action": ua, "enable_backward": back}
    if bw is not None:
        so["backward_max_steps"] = bw
    b = {"messages": MSG, "enable_thinking": thinking, "sampler_cpp": src, "stream": stream, "sample_options": so}
    if data:
        b["sampler_data"] = base64.b64encode(data).decode()
    return b


def script_data(tot, rbs, wait):
    return struct.pack("<ii", tot, len(rbs)) + b"".join(struct.pack("<ii", k, n) for k, n in rbs) + struct.pack("<i", wait)


def run_script(tot, rbs, bw=20): # 开用户交互 (只用来等连上) + 回退, 非流式; 返回 (响应, 每次 sample 调用的 (k, 回退数, 返回值, 0, 哈希))
    c, r = post(body(SCRIPT_UA, script_data(tot, rbs, 1), ua=True, bw=bw))
    ws = Ws(r.getheader("sampler-ws-url"))
    ws.request()
    ws.reply(b"go")
    ws.drain()
    o = json.loads(r.read())
    check("error" not in o and ws.outs and ws.outs[0] == b"init", f"sampler_output: 第一条是 sampler_init 的输出, 共 {len(ws.outs)} 条" + (f" (出错: {o['error']['message']})" if "error" in o else ""))
    return o, [struct.unpack("<4iQ", x) for x in ws.outs[1:]]


def check_replay(tot, rbs, bw, tag): # 回退后 logits 与本请求该位置原来的逐位相同, 重新生成的 token 相同, 最终输出与不回退的参考相同
    ref, _ = run_script(tot, [], bw)
    o, calls = run_script(tot, rbs, bw)
    first = {} # 每个位置第一次正常生成 (不是回退) 时的 (哈希, 返回值)
    for k, rb, t, _, hs in calls:
        if not rb:
            first.setdefault(k, (hs, t))
    after_rb = [calls[i + 1] for i, c_ in enumerate(calls) if c_[1]]
    check(len(after_rb) == len(rbs) and all(first[c_[0]][0] == c_[4] for c_ in after_rb), f"{tag}: 回退后立即调用的 sample 拿到的 logits 与该位置原来的逐位相同 ({len(after_rb)} 次回退)")
    check(all(first[k][1] == t for k, rb, t, _, hs in calls if not rb), f"{tag}: 回退后重新生成的每一步与该位置原来的相同 ({len(calls)} 次调用)")
    nr = [c_ for c_ in calls if not c_[1]]
    print(f"ℹ️ {tag}: {len(nr)} 次非回退调用中 logits 与该位置第一次逐位相同的 {sum(1 for c_ in nr if first[c_[0]][0] == c_[4])} 次", file=sys.stderr)
    check(o["choices"][0]["message"]["content"] == ref["choices"][0]["message"]["content"] and o["usage"]["completion_tokens"] == tot + 1, f"{tag}: 最终输出与不回退的参考完全相同 ({tot + 1} 个 token)")


# 1. 参数检查
for bw, why in ((None, "没给"), (0, "0"), (101, "101"), (True, "bool"), (3.0, "小数")):
    c, r = post(body(SCRIPT, script_data(4, [], 0), bw=bw))
    check(r.status == 400 and "backward_max_steps" in err_of(r), f"enable_backward 时 backward_max_steps {why}: 400")
c, r = post(body(SCRIPT, script_data(4, [], 0), back=False, bw=20))
check(r.status == 400 and "backward_max_steps" in err_of(r), "没开 enable_backward 却给了 backward_max_steps: 400")
c, r = post({"messages": MSG, "sample_options": {"enable_backward": True, "backward_max_steps": 20}})
check(r.status == 400 and "sampler_cpp" in err_of(r), "enable_backward 没有 sampler_cpp: 400")
c, r = post(body(SCRIPT, script_data(10, [(3, 2)], 0), back=False, bw=None))
e = err_of(r)
check(e and "enable_backward" in e, f"没开回退时 sample 返回负数: 请求报错 ({e[:90] if e else e})")

# 2. 只开回退、不连 websocket: 照常完成, 有 websocket 地址, openai 响应不带 sampler_* 字段
c, r = post(body(SCRIPT, script_data(12, [(6, 2)], 0)))
url = r.getheader("sampler-ws-url")
o = json.loads(r.read())
check(url and "error" not in o and o["usage"]["completion_tokens"] == 13 and not any(k.startswith("sampler") for k in o), f"只开回退不连 websocket: 正常完成 {o['usage']['completion_tokens']} 个 token, 响应头有地址, 响应没有 sampler_* 字段")
c, r = post(body(SCRIPT, script_data(12, [(6, 2)], 0), stream=True))
sse = Sse(r)
sse.join()
check(sse.done and not any(k.startswith("sampler") for e in sse.ev for k in e) and sse.n() == 13, f"流式: 没有 sampler_* 字段, {sse.n()} 个 token chunk")

# 3. 越界: 超过 backward_max_steps / 超过当前可回退数 (还没生成那么多) 都报错
c, r = post(body(SCRIPT, script_data(30, [(25, 21)], 0)))
e = err_of(r)
check(e and "backward_max_steps" in e, f"回退 21 个超过 backward_max_steps 20: 报错 ({e[:90] if e else e})")
c, r = post(body(SCRIPT, script_data(10, [(3, 4)], 0)))
e = err_of(r)
check(e and "可回退" in e, f"只生成了 3 个却回退 4 个: 报错 ({e[:90] if e else e})")

# 4. 回退正确性
check_replay(40, [(10, 5), (12, 3), (30, 20), (30, 1), (40, 7)], 20, "backward_max_steps 20")
check_replay(150, [(120, 100), (150, 3)], 100, "backward_max_steps 100, 满额回退 100 个")

# 5. 流式只发已确认的 token (滞后 backward_max_steps), 回退不影响已确认的, 结束时全部确认; 消息顺序
c, r = post(body(DRIVE, stream=True, ua=True))
url = r.getheader("sampler-ws-url")
sse = Sse(r)
time.sleep(1.5) # 晚连: sampler_init 的输出在连上前排队
ws = Ws(url)
def step(cmd, k_exp, n_exp, tag): # 回复上一个请求, 等下一个请求, 检查已生成数与流里已发的 token 数
    if cmd is not None:
        ws.reply(struct.pack("<i", cmd))
    q = ws.request()
    k = struct.unpack("<i", q)[0]
    if n_exp is not None:
        time.sleep(0.3)
        check(k == k_exp and sse.n() == n_exp, f"{tag}: 已生成 {k}, 流里已发 {sse.n()} 个 token")
    return k
step(None, 0, 0, "开始")
for k in range(1, 26):
    step(0, k, max(0, k - 20) if k in (10, 20, 21, 25) else None, f"已生成 {k} (确认 max(0, {k} - 20))")
step(3, 22, 5, "回退 3 个 (已确认的 5 个不动)")
step(17, 5, 5, "回退到已确认处 (17 个)")
for k in range(6, 31):
    step(0, k, None, "")
ws.reply(struct.pack("<i", -1))
sse.join()
check(sse.done and sse.n() == 31 and sse.err() is None, f"结束 token 之后全部确认: 流里共 {sse.n()} 个 token, 正常结束")
ws.drain()
types = ws.seq
check(types[0] == "sampler_output" and all(types[i] != types[i + 1] for i in range(len(types) - 1)) and types[-1] == "sampler_output", f"websocket 消息顺序: 连上前排队的 init 输出先到, 之后 request_user_action 与 sampler_output 严格交替 ({len(types)} 条)")

# 6. 滞后量取自请求: backward_max_steps 5; 回退超过当前可回退数 (但不超过 5) 报错
c, r = post(body(DRIVE, stream=True, ua=True, bw=5))
ws = Ws(r.getheader("sampler-ws-url"))
sse = Sse(r)
step(None, 0, 0, "backward_max_steps 5 开始")
for k in range(1, 11):
    step(0, k, max(0, k - 5) if k in (5, 6, 10) else None, f"backward_max_steps 5, 已生成 {k} (确认 max(0, {k} - 5))")
step(4, 6, 5, "回退 4 个")
ws.reply(struct.pack("<i", 2)) # 已生成 6, 已确认 5, 只能回退 1
sse.join()
check(sse.err() and "可回退" in sse.err(), f"回退 2 个超过当前可回退的 1 个: 报错 ({sse.err()[:90] if sse.err() else None})")

# 7. 状态变化的 token 不能回退: 思考结束后它及之前的全部确认
c, r = post(body(DRIVE, stream=True, ua=True, thinking=True))
ws = Ws(r.getheader("sampler-ws-url"))
sse = Sse(r)
step(None, 0, 0, "thinking 开始")
for k in range(1, 4):
    step(0, k, None, "")
step(-2, 4, 4, "第 4 个 token 是思考结束: 全部确认")
step(0, 5, 4, "之后再生成 1 个")
ws.reply(struct.pack("<i", 2))
sse.join()
check(sse.err() and "可回退" in sse.err(), "越过思考结束回退: 报错")

# 8. 只开回退, websocket 晚连: 连上前的输出排队, 连上后一次发完, 之后实时发
c, r = post(body(SCRIPT, script_data(200, [(50, 10), (120, 20)], 0), stream=True))
url = r.getheader("sampler-ws-url")
sse = Sse(r)
time.sleep(1)
ws = Ws(url)
ws.drain()
sse.join()
check(ws.status == 101 and ws.outs[0] == b"init" and len(ws.outs) == 1 + 200 + 30 + 1 + 2 and sse.n() == 201, f"只开回退晚连: 收到 {len(ws.outs)} 条 sampler_output (init + 230 次生成 (含回退后重新生成的 30 个) + 结束 + 2 次回退), 流里 {sse.n()} 个 token")

# 9. 跨输出缓存刷写 (每 1024 token 一段) 的长输出
check_replay(1100, [(1030, 15), (1050, 20), (1100, 5)], 20, "1100 个 token、在 1024 附近回退")

# 10. 只开回退时 websocket 关闭: 请求取消, openai 连接被断开
c, r = post(body(SCRIPT, script_data(3000, [], 0), stream=True))
ws = Ws(r.getheader("sampler-ws-url"))
sse = Sse(r)
time.sleep(1)
ws.close()
t0 = time.time()
sse.join()
check(not sse.done and time.time() - t0 < 10, f"只开回退时关闭 websocket: openai 连接 {time.time() - t0:.2f}s 内断开 (流里 {sse.n()} 个 token)")
print("✅ 全部通过", file=sys.stderr)
os._exit(0)

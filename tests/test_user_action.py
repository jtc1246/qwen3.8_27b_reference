# 自定义采样用户交互 (sample_options.enable_user_action) 的端到端测试 (只用标准库, websocket 客户端自己实现)
# 另测断开到停止之间的状态: 大消息发送阻塞 (客户端不读) 时断开 openai 连接 / 关闭 websocket, 回复与断开同时发生
# 覆盖: 编译开关 / 参数检查、响应头、-2 轮询 (不发消息, 连上后只发一条) + 非流式、逐步让客户端选 token (流式, 等待超过原 sample 超时)、提前发消息与一轮多次调用、
# -1 丢弃该消息、只能连接一次 (404)、init 里调用报错、取消 (非法消息 / websocket 关闭 / openai 连接关闭) 时服务端立即关闭另一个连接、纯死循环被取消打断、没有超时 (忙等 3s)、取消后服务照常
# 用法: python tests/test_user_action.py [--base http://127.0.0.1:8000/v1] [--model qwen3.8-27b-cuda] (经 router 时要给 model; 直连 cuda 后端的 server.py 也可以)
import argparse, base64, http.client, json, os, socket, struct, sys, threading, time, urllib.parse

PF, END, VOCAB, N_TEXT = "qs", "QS_IM_END", "QS_VOCAB", "QS_N_TEXT" # 本仓库 prelude 的前缀 / 结束 token / 常量名
ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:8000/v1")
ap.add_argument("--model", default="", help="请求的 model (经 router 时用来选后端)")
args = ap.parse_args()
U = urllib.parse.urlparse(args.base)
MSG = [{"role": "user", "content": "用一句话介绍一下北京。"}]


def check(cond, msg):
    if not cond:
        print(f"❌ {msg}", file=sys.stderr)
        os._exit(1)
    print(f"✅ {msg}", file=sys.stderr)


def post(body): # 返回 (连接, 响应): 只读到响应头
    if args.model:
        body = {**body, "model": args.model}
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=600)
    c.request("POST", U.path + "/chat/completions", json.dumps(body, ensure_ascii=False).encode(), {"Content-Type": "application/json"})
    return c, c.getresponse()


def sse(r): # 读完流式响应, 返回全部事件
    return sse2(r)[0]


def sse2(r): # 返回 (事件, 是否正常结束 (收到 [DONE]))
    ev, done = [], False
    try:
        for line in r:
            line = line.strip()
            if line == b"data: [DONE]":
                done = True
            elif line.startswith(b"data: "):
                ev.append(json.loads(line[6:]))
    except (OSError, http.client.HTTPException):
        pass
    return ev, done


class Ws: # 最小 websocket 客户端
    def __init__(self, url):
        u = urllib.parse.urlparse(url)
        self.s = socket.create_connection((u.hostname, u.port), timeout=600)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall(f"GET {u.path} HTTP/1.1\r\nHost: {u.netloc}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        self.f = self.s.makefile("rb")
        line = self.f.readline()
        self.status = int(line.split()[1])
        while self.f.readline() not in (b"\r\n", b""):
            pass

    def send_raw(self, payload, op=1):
        m = os.urandom(4)
        n = len(payload)
        h = struct.pack(">BB", 0x80 | op, 0x80 | n) if n < 126 else struct.pack(">BBH", 0x80 | op, 0xfe, n) if n < 65536 else struct.pack(">BBQ", 0x80 | op, 0xff, n)
        self.s.sendall(h + m + bytes(b ^ m[i & 3] for i, b in enumerate(payload)))

    def reply(self, data):
        self.send_raw(json.dumps({"type": "user_response", "data_base64": base64.b64encode(data).decode()}).encode())

    def recv(self): # 返回 (opcode, payload); 连接断开返回 (None, b"")
        h = self.f.read(2)
        if len(h) < 2:
            return None, b""
        n = h[1] & 127
        if n == 126:
            n = struct.unpack(">H", self.f.read(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self.f.read(8))[0]
        return h[0] & 15, self.f.read(n)

    def closed(self): # 读到关闭帧, 返回 (关闭码, 原因); 先读到的消息会被丢弃
        while True:
            op, p = self.recv()
            if op in (None, 8):
                return (struct.unpack(">H", p[:2])[0], p[2:].decode()) if len(p) >= 2 else (None, "")

    def request(self): # 等服务端的 request_user_action, 返回数据; 收到关闭帧返回 None
        op, p = self.recv()
        if op != 1:
            return None
        o = json.loads(p)
        assert o["type"] == "request_user_action", o
        return base64.b64decode(o["data_base64"])

    def close(self):
        self.send_raw(struct.pack(">H", 1000), 8)
        self.s.close()


ASK = f'''
#include <cstring>
int ask(const void* d, uint64_t n, void* r, uint64_t cap, uint64_t& sz, uint64_t wait_us) {{ // 客户端还没连上 (-2) 时睡 10ms 重试, 最多等 wait_us
    uint64_t t0 = {PF}_time_us();
    while (true) {{
        int rc = get_user_action((void*)d, n, r, cap, sz);
        if (rc != -2 || {PF}_time_us() - t0 > wait_us) return rc;
        {PF}_sleep_us(10000);
    }}
}}
int greedy(const float* h) {{
    int b = 0;
    for (int i = 1; i < {N_TEXT}; i++) if (h[i] > h[b]) b = i;
    return b;
}}
'''
CHOOSE = ASK + f''' // 前 n_ask 步把 [步数, top5 id] 发给客户端, 客户端回一个 int32 token; 之后贪心; 共 n_tot 个 token 后结束; 每步输出所选 token
int G_ask = 0, G_tot = 0, G_step = 0;
void sampler_init(bool, bool, void* d, uint64_t n, void*, int&) {{ memcpy(&G_ask, d, 4); memcpy(&G_tot, (char*)d + 4, 4); }}
int sample(void* data, void* out, int& out_len) {{
    const float* h = (const float*)data;
    if (G_step == G_tot) return {END};
    int t;
    if (G_step < G_ask) {{
        int q[6] = {{G_step, -1, -1, -1, -1, -1}};
        for (int k = 1; k <= 5; k++) {{
            int b = -1;
            for (int i = 0; i < {N_TEXT}; i++) {{
                bool used = false;
                for (int j = 1; j < k; j++) used |= q[j] == i;
                if (!used && (b < 0 || h[i] > h[b])) b = i;
            }}
            q[k] = b;
        }}
        uint64_t sz = 0;
        if (ask(q, sizeof(q), &t, 4, sz, 30000000) != 0 || sz != 4) return -12345;
    }} else t = greedy(h);
    memcpy(out, &t, 4);
    out_len = 4;
    G_step++;
    return t;
}}
'''
MULTI = ASK + f''' // 第一步连续取 3 条消息 (各发一次请求), 输出 [长度 + 内容]..., 然后结束
void sampler_init(bool, bool, void*, uint64_t, void*, int&) {{}}
int sample(void* data, void* out, int& out_len) {{
    char r[64], *o = (char*)out;
    for (int k = 0; k < 3; k++) {{
        uint64_t sz = 0;
        if (ask(&k, 4, r, sizeof(r), sz, 30000000) != 0) return -1;
        o[out_len++] = (char)sz;
        memcpy(o + out_len, r, sz);
        out_len += sz;
    }}
    return {END};
}}
'''
SMALL = ASK + f''' // 第一步: 先用 10 字节缓冲 (应 -1, 该消息丢弃), 再用 200 字节 (应拿到下一条); 输出 rc1, sz1, rc2, sz2 和前 4 字节
void sampler_init(bool, bool, void*, uint64_t, void*, int&) {{}}
int sample(void* data, void* out, int& out_len) {{
    char r[200];
    uint64_t s1 = 0, s2 = 0;
    int r1 = ask("a", 1, r, 10, s1, 30000000);
    int r2 = get_user_action((void*)"b", 1, r, sizeof(r), s2);
    int v[4] = {{r1, (int)s1, r2, (int)s2}};
    memcpy(out, v, 16);
    memcpy((char*)out + 16, r, 4);
    out_len = 20;
    return {END};
}}
'''
SPIN = ASK + f''' // 第一步: 问一次 (确认连上), 然后纯计算死循环 (不调用任何 native)
void sampler_init(bool, bool, void*, uint64_t, void*, int&) {{}}
int sample(void* data, void* out, int& out_len) {{
    char r[8];
    uint64_t sz;
    ask("s", 1, r, 8, sz, 30000000);
    volatile unsigned x = 0;
    while (true) x = x * 3 + 1;
}}
'''
BUSY = f''' // 第一步忙等 3 秒 (只调 time, 远超原来的 sample 超时 / 指令数上限), 然后结束
void sampler_init(bool, bool, void*, uint64_t, void*, int&) {{}}
int sample(void* data, void* out, int& out_len) {{
    uint64_t t0 = {PF}_time_us();
    volatile unsigned x = 0;
    while ({PF}_time_us() - t0 < 3000000) x = x * 3 + 1;
    return {END};
}}
'''
BIG = ASK + f''' // 第一步发一条 64MB 的请求 (base64 后约 85MB, 客户端不读时服务端发送会阻塞), 然后结束
uint8_t G_big[64 << 20];
void sampler_init(bool, bool, void*, uint64_t, void*, int&) {{}}
int sample(void* data, void* out, int& out_len) {{
    char r[8];
    uint64_t sz;
    ask(G_big, sizeof(G_big), r, 8, sz, 30000000);
    return {END};
}}
'''
IN_INIT = f'''
char G_r[8];
void sampler_init(bool, bool, void*, uint64_t, void*, int&) {{ uint64_t sz; get_user_action((void*)"x", 1, G_r, 8, sz); }}
int sample(void* data, void* out, int& out_len) {{ return {END}; }}
'''
SLEEP_INIT = f'''
void sampler_init(bool, bool, void*, uint64_t, void*, int&) {{ {PF}_sleep_us(1000); }}
int sample(void* data, void* out, int& out_len) {{ return {END}; }}
'''


def body(src, data=b"", stream=False, ua=True):
    b = {"messages": MSG, "enable_thinking": False, "sampler_cpp": src, "stream": stream}
    if ua is not None:
        b["sample_options"] = {"enable_user_action": ua}
    if data:
        b["sampler_data"] = base64.b64encode(data).decode()
    return b


def plain_ok(tag): # 取消之后服务照常: 一个普通的贪心请求能正常完成
    c, r = post({"messages": MSG, "enable_thinking": False, "temperature": 0, "stream": False})
    o = json.loads(r.read())
    check(r.status == 200 and o["choices"][0]["message"]["content"], f"{tag}: 之后普通请求正常完成 ({o['usage']['completion_tokens']} tokens)")


# 1. 编译开关与参数检查
c, r = post(body(IN_INIT, ua=None))
check(r.status == 400 and "get_user_action" in json.loads(r.read())["error"]["message"], "没开 enable_user_action: 用 get_user_action 编译失败")
c, r = post({"messages": MSG, "sample_options": {"enable_user_action": True}})
check(r.status == 400 and "sampler_cpp" in json.loads(r.read())["error"]["message"], "enable_user_action 没有 sampler_cpp: 400")
c, r = post(body(IN_INIT, ua="yes"))
check(r.status == 400, "enable_user_action 不是 bool: 400")
c, r = post({"messages": MSG, "enable_thinking": False, "temperature": 0, "stream": False})
check(r.status == 200 and r.getheader("sampler-ws-url") is None, "普通请求没有 sampler-ws-url 头")
r.read()

# 2. 非流式 + 客户端晚连 (-2 轮询): 响应头一开始就有地址, 2 秒后才连 websocket
c, r = post(body(CHOOSE, struct.pack("<ii", 1, 4)))
url = r.getheader("sampler-ws-url")
check(r.status == 200 and url and url.split("/sampler_ws/")[1].isalnum() and len(url.split("/")[-1]) == 32, f"非流式: 一开始就返回响应头 sampler-ws-url = {url}")
time.sleep(2)
ws = Ws(url)
check(ws.status == 101, "websocket 握手 101")
check(Ws(url).status == 404, "同一个地址第二次连接 404")
q = ws.request()
st, ids = struct.unpack("<i", q[:4])[0], struct.unpack("<5i", q[4:])
ws.reply(struct.pack("<i", ids[2]))
o = json.loads(r.read())
outs = [struct.unpack("<i", base64.b64decode(x))[0] for x in o["sampler_outputs"] if x] # 最后的结束 token 没有输出
check(st == 0 and outs[0] == ids[2] and len(outs) == 4 and o["usage"]["completion_tokens"] == 5, f"非流式: -2 轮询后拿到回复, 第一个 token = 客户端选的第 3 候选 {ids[2]}, 共 {len(outs)} 个 token: {o['choices'][0]['message']['content']!r}")
check(ws.recv()[0] == 8, "请求结束后服务端关闭 websocket (-2 期间没有发消息, 连上后只发了一条, 下一帧就是关闭帧)")
check(Ws(url).status == 404, "请求结束后地址 404")
check(Ws(url[:-4] + "0000").status == 404, "不存在的 id 404")

# 3. 流式, 连续 3 步让客户端选 (第 2 步故意晚 2 秒回复, 超过原 sample 超时), 选的 token 原样输出
c, r = post(body(CHOOSE, struct.pack("<ii", 3, 6), stream=True))
ws = Ws(r.getheader("sampler-ws-url"))
picks = []
for k in range(3):
    q = ws.request()
    ids = struct.unpack("<5i", q[4:])
    picks.append(ids[k % 2])
    if k == 1:
        time.sleep(2)
    ws.reply(struct.pack("<i", picks[-1]))
ev = sse(r)
outs = [struct.unpack("<i", base64.b64decode(e["sampler_output"]))[0] for e in ev if e.get("sampler_output")]
check(outs[:3] == picks and len(outs) == 6 and not any("error" in e for e in ev), f"流式: 3 步都按客户端选择输出 {picks}, 等待 2 秒没有超时")

# 4. 提前发 3 条消息, 一轮里连续调用 3 次: 直接按顺序拿到, 服务端也发了 3 次请求
c, r = post(body(MULTI))
ws = Ws(r.getheader("sampler-ws-url"))
for m in (b"a", b"bb", b"ccc"):
    ws.reply(m)
reqs = [ws.request() for _ in range(3)]
o = json.loads(r.read())
out = base64.b64decode(o["sampler_outputs"][0])
check(out == b"\x01a\x02bb\x03ccc" and reqs == [struct.pack("<i", k) for k in range(3)], "提前发的消息按顺序消费, 每次调用都发出了请求")

# 5. -1: 消息比缓冲大时丢弃 (从队列拿掉), 再取拿到下一条
c, r = post(body(SMALL))
ws = Ws(r.getheader("sampler-ws-url"))
ws.reply(b"WXYZ" + b"." * 96)
ws.reply(b"next")
reqs = [ws.request() for _ in range(2)]
o = json.loads(r.read())
v = struct.unpack("<4i", base64.b64decode(o["sampler_outputs"][0])[:16])
check(v == (-1, 100, 0, 4) and base64.b64decode(o["sampler_outputs"][0])[16:] == b"next" and reqs == [b"a", b"b"], f"-1 时 result_size = 100 且丢弃该消息, 再取拿到下一条: {v}, 两次调用各发出一条请求")

# 6. init 里调用 get_user_action / 睡眠: 报错
for src, name in ((IN_INIT, "get_user_action"), (SLEEP_INIT, f"{PF}_sleep_us")):
    c, r = post(body(src))
    o = json.loads(r.read())
    check("error" in o and "sampler_init" in o["error"]["message"], f"sampler_init 里调用 {name} 报错 (200 + error 正文): {o.get('error', {}).get('message', '')[:120]}")

# 7. 客户端消息不合法: 取消, 两个连接都被服务端关闭
c, r = post(body(CHOOSE, struct.pack("<ii", 1, 3), stream=True))
ws = Ws(r.getheader("sampler-ws-url"))
ws.request()
ws.send_raw(b'{"type": "oops"}')
cl = ws.closed()
ev, done = sse2(r)
check(cl[0] == 1001 and "不合法" in cl[1] and not done and not any("error" in e for e in ev), f"客户端消息不合法: websocket 关闭 {cl}, openai 连接被直接断开 (没有 [DONE])")

# 8. websocket 关闭: 取消, openai 连接被服务端立即断开 (流式和非流式)
for st in (True, False):
    c, r = post(body(CHOOSE, struct.pack("<ii", 2, 5), stream=st))
    ws = Ws(r.getheader("sampler-ws-url"))
    ws.request()
    t0 = time.time()
    ws.close()
    if st:
        ev, done = sse2(r)
        ok = not done and not any("error" in e for e in ev)
    else:
        try:
            ok = r.read() == b""
        except (OSError, http.client.HTTPException):
            ok = True
    check(ok and time.time() - t0 < 5, f"websocket 关闭 ({'流式' if st else '非流式'}): openai 连接 {time.time() - t0:.2f}s 内被断开, 没有正常结束")
plain_ok("websocket 关闭")

# 9. openai 连接关闭 (阻塞在 get_user_action 时): 取消, websocket 被服务端关闭
c, r = post(body(CHOOSE, struct.pack("<ii", 2, 5)))
ws = Ws(r.getheader("sampler-ws-url"))
ws.request()
t0 = time.time()
r.fp.raw._sock.shutdown(socket.SHUT_RDWR) # HTTP/1.0 响应: 连接已交给 response (c.sock 是 None)
r.close()
cl = ws.closed()
check(cl[0] == 1001, f"openai 连接关闭: websocket 收到关闭帧 ({time.time() - t0:.2f}s) {cl}")
plain_ok("openai 连接关闭")

# 10. 纯计算死循环 (不调用 native) 也能被取消打断
c, r = post(body(SPIN, stream=True))
ws = Ws(r.getheader("sampler-ws-url"))
ws.request()
ws.reply(b"go")
time.sleep(1)
t0 = time.time()
ws.close()
ev, done = sse2(r)
check(not done and time.time() - t0 < 10, f"死循环中关闭 websocket: openai 连接 {time.time() - t0:.2f}s 内被断开")
plain_ok("死循环取消")

# 11. 没有超时: 忙等 3 秒 (不连 websocket 也不调用 get_user_action)
t0 = time.time()
c, r = post(body(BUSY))
o = json.loads(r.read())
check("error" not in o and time.time() - t0 >= 3, f"用户交互模式 sample 没有超时: 忙等 3 秒正常结束 ({time.time() - t0:.2f}s)")

# 12. 并发: 一个请求阻塞等用户时, 另一个普通请求排队 (或并行), 用户回复后两个都完成
c, r = post(body(CHOOSE, struct.pack("<ii", 1, 3)))
ws = Ws(r.getheader("sampler-ws-url"))
ws.request()
res = {}
th = threading.Thread(target=lambda: res.update(o=json.loads(post({"messages": MSG, "enable_thinking": False, "temperature": 0})[1].read())))
th.start()
time.sleep(2)
ws.reply(struct.pack("<i", 100))
o = json.loads(r.read())
th.join()
check(struct.unpack("<i", base64.b64decode(o["sampler_outputs"][0]))[0] == 100 and res["o"]["choices"][0]["message"]["content"], "阻塞等用户期间的其它请求在回复后也完成")
# 13. 服务端正在发大消息 (客户端 websocket 不读, 发送阻塞) 时断开 openai 连接: 请求及时结束, websocket 被服务端关掉
c, r = post(body(BIG))
ws = Ws(r.getheader("sampler-ws-url"))
time.sleep(3) # 让服务端的发送阻塞在满的缓冲区上
r.fp.raw._sock.shutdown(socket.SHUT_RDWR)
r.close()
time.sleep(3) # 仍然不读: 服务端必须自己打断阻塞的发送并关掉 websocket (一读就会把阻塞解开, 测不到)
ws.s.settimeout(30)
got, how = 0, "EOF"
try:
    while (d := ws.s.recv(1 << 20)):
        got += len(d)
except OSError as e:
    how = repr(e)
full = (64 << 20) // 3 * 4 + 4 # 整条请求消息至少这么长 (base64)
check(how == "EOF" and got < full, f"发送阻塞时断开 openai 连接: 服务端打断了发送并关闭 websocket (只读到 {got} 字节, 整条消息 > {full}, 然后 {how})")
plain_ok("发送阻塞时断开 openai 连接")

# 14. 服务端正在发大消息时客户端直接关闭 websocket (不发关闭帧): openai 连接被断开
c, r = post(body(BIG, stream=True))
ws = Ws(r.getheader("sampler-ws-url"))
time.sleep(3)
t0 = time.time()
ws.s.shutdown(socket.SHUT_RDWR) # 有 makefile 引用时 close 不会真正关闭, 用 shutdown
ev, done = sse2(r)
check(not done and time.time() - t0 < 20, f"发送阻塞时关闭 websocket: openai 连接 {time.time() - t0:.2f}s 内被断开")
plain_ok("发送阻塞时关闭 websocket")

# 15. 回复与断开同时发生 (撞竞争窗口): 回复后立刻关 websocket / 立刻断 openai 连接, 各 5 次, 之后服务照常
for k in range(10):
    c, r = post(body(CHOOSE, struct.pack("<ii", 3, 6), stream=True))
    ws = Ws(r.getheader("sampler-ws-url"))
    q = ws.request()
    ws.reply(struct.pack("<i", struct.unpack("<5i", q[4:])[0]))
    time.sleep(k % 5 * 0.002)
    if k < 5:
        ws.s.shutdown(socket.SHUT_RDWR)
        sse2(r)
    else:
        r.fp.raw._sock.shutdown(socket.SHUT_RDWR)
        r.close()
        ws.closed()
plain_ok("回复与断开同时发生 10 次")
print("✅ 全部通过", file=sys.stderr)
os._exit(0)

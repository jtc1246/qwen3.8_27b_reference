#!/usr/bin/env python3
# 自定义采样的用户交互 (请求的 sample_options.enable_user_action 为 true): sample 里调用 get_user_action, 服务端经 websocket 把数据发给客户端, 阻塞到收到客户端的消息
# 回退 (sample_options.enable_backward 为 true, sample 返回 -n 表示回退 n 个): 每次 sampler_init / sample 返回后, 其自定义输出立即经同一个 websocket 发出 {"type": "sampler_output", "output_base64": ...} (纯发送, 客户端不回复);
# 没连上时一直排队, 连上后一次发完; 两种模式开了任意一种就有 websocket, 共用一个连接, 按 type 区分, 消息顺序与调用顺序一致
# 每个请求一个 Session: 响应头 sampler-ws-url 给出 ws://<Host>/sampler_ws/<随机 id>, 只能连接一次 (之后、请求结束后都是 404), 没有认证
# 消息都是 websocket 文本帧 (JSON, 数据 base64): 服务端发 {"type": "request_user_action", "data_base64": ...}, 客户端发 {"type": "user_response", "data_base64": ...}
# 客户端的消息进接收队列 (可以提前发, 不按 id 匹配), get_user_action 每次先发出请求再按顺序取一条; openai 接口本身完全不变, 外部看来只是 sample 很慢
# 任何一个连接断开 (客户端关闭、连接出错、发送出错) 或客户端消息不合法: 整个请求取消, 服务端立即关闭另一个连接; 没有收到断开 / 出错通知的连接一律视为正常
# C++ 侧每个槽一个通道 (只有原子变量 + futex; qwen 的 so 是 musl, python 线程里不能用它的锁和 malloc, 见 wasm_sampler.h 的 UserAction):
# native 提交请求后阻塞, 这里的服务线程直接读写 wasm 线性内存 (地址由 native 给出) 后标记完成
import os, json, base64, select, socket, struct, hashlib, secrets, threading, ctypes
from collections import deque

WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
F_CONN, F_CLOSED, F_UA, F_BACK = 2, 4, 8, 16
S_POSTED, S_BUSY, S_WAIT = 1, 2, 3 # 通道状态, 与 C++ 一致
G_fn = None # C 函数: bind / unbind / conn / close / wait / req / cas / done / owait / out
G_lock = threading.Lock()
G_pending = {} # id -> Session: 还没被连接过、请求也还没结束的 (websocket 只能连接一次)


def setup(lib, prefix): # 服务启动时调用一次: lib 是引擎的 ctypes 库, C 函数名是 <prefix>_ua_*
    global G_fn
    sig = {"bind": ([ctypes.c_int, ctypes.c_uint32, ctypes.c_int], None), "unbind": ([ctypes.c_int], None), "conn": ([ctypes.c_int], None), "close": ([ctypes.c_int], None),
           "wait": ([ctypes.c_int, ctypes.c_uint32], ctypes.c_uint32), "req": ([ctypes.c_int, ctypes.c_void_p], ctypes.c_uint32),
           "cas": ([ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32], ctypes.c_int), "done": ([ctypes.c_int, ctypes.c_int64, ctypes.c_uint64], None),
           "owait": ([ctypes.c_int, ctypes.c_uint32], ctypes.c_uint32), "out": ([ctypes.c_int, ctypes.c_int, ctypes.c_void_p], ctypes.c_int64)}
    G_fn = {}
    for k, (a, r) in sig.items():
        f = getattr(lib, f"{prefix}_ua_{k}")
        f.argtypes, f.restype = a, r
        G_fn[k] = f


def frame(op, payload): # 服务端发的帧 (不加掩码, 不分片)
    n = len(payload)
    if n < 126:
        h = struct.pack(">BB", 0x80 | op, n)
    elif n < 65536:
        h = struct.pack(">BBH", 0x80 | op, 126, n)
    else:
        h = struct.pack(">BBQ", 0x80 | op, 127, n)
    return h + payload


def unmask(d, m): # 整段异或 (大整数运算, 比逐字节快得多)
    k = (m * (len(d) // 4 + 1))[:len(d)]
    return (int.from_bytes(d, "little") ^ int.from_bytes(k, "little")).to_bytes(len(d), "little")


class Session:
    def __init__(self, host, ua, back, bw_max): # ua / back: 请求开了用户交互 / 回退; bw_max: 回退模式的 backward_max_steps
        self.ua, self.back, self.bw_max = ua, back, bw_max
        self.id = secrets.token_hex(16)
        self.url = f"ws://{host}/sampler_ws/{self.id}"
        self.cv = threading.Condition() # 保护下面全部状态
        self.inbox = deque() # 客户端消息 (bytes)
        self.reason = None # 非空 = 请求已取消, 内容是原因
        self.ended = False
        self.slot = None # 绑定的引擎槽 (生成期间)
        self.sock = None # websocket 连上之后的 socket
        self.conn = None # openai 请求的 socket (watch 之后)
        self.wlock = threading.Lock() # 写 websocket
        self.ws_closed = False
        self.th = None # 用户交互的服务线程 (绑定期间)
        self.fth = None # 回退模式的输出转发线程 (绑定期间)
        self.olock = threading.Lock() # 发往客户端的消息排队 / 发送顺序 (锁顺序: olock -> cv -> wlock)
        self.outq = [] # websocket 连上之前排队的消息
        self.seen = 0 # 回退模式: 下一个要转发的输出序号 (0 是 sampler_init)
        self.obuf = ctypes.create_string_buffer(4 << 20) if back else None
        self.watch_th = None
        self.stop_r, self.stop_w = os.pipe() # 结束 openai 连接的监视线程
        with G_lock:
            G_pending[self.id] = self

    def watch(self, conn): # 监视 openai 连接 (请求的 socket): 对端关闭 / 出错就取消请求 (阻塞在 get_user_action 时不写数据, 靠写失败发现不了)
        self.conn = conn
        def run():
            p = select.poll()
            p.register(conn.fileno(), select.POLLRDHUP) # POLLHUP / POLLERR 总会报告
            p.register(self.stop_r, select.POLLIN)
            if any(fd != self.stop_r for fd, _ in p.poll()):
                self.cancel("openai 连接已断开, 请求取消")
        self.watch_th = threading.Thread(target=run, daemon=True)
        self.watch_th.start()

    def cancel(self, reason): # 任何一方断开 / 出错: 停止生成, 立即关闭 websocket 和 openai 连接 (已经断开的那个关了也无妨)
        with self.cv:
            if self.ended or self.reason:
                return
            self.reason = reason
            self.cv.notify_all()
            if self.slot is not None: # 在锁内调用: 与解绑互斥, 不会取消到之后绑定同一槽的别的请求
                G_fn["close"](self.slot)
        self.close_ws(1001, reason)
        if self.conn is not None: # 请求线程之后的写入会失败, 按客户端断开处理
            try:
                self.conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def bind(self, slot): # 生成开始前 (拿到槽之后) 调用; 已取消时也照常绑定 (带上取消标志), C++ 加载 wasm 时直接失败, 不做 prefill
        with self.cv:
            self.slot = slot
            G_fn["bind"](slot, (F_CONN if self.sock is not None else 0) | (F_CLOSED if self.reason else 0) | (F_UA if self.ua else 0) | (F_BACK if self.back else 0), self.bw_max)
        if self.ua:
            self.th = threading.Thread(target=self.serve, args=(slot,), daemon=True)
            self.th.start()
        if self.back:
            self.fth = threading.Thread(target=self.forward, args=(slot,), daemon=True)
            self.fth.start()

    def unbind(self): # 生成完全结束之后 (槽复用之前) 调用
        with self.cv:
            slot, self.slot = self.slot, None # 先置空再唤醒: 服务线程被唤醒后一定看到已解绑, 不会再等一个不会再变的 ev
            if slot is None:
                return
            self.cv.notify_all()
            G_fn["unbind"](slot)
        for th in (self.th, self.fth):
            if th is not None:
                th.join()

    def serve(self, slot): # 服务线程: 等 native 提交请求 -> 发给客户端 -> 从接收队列取一条写回线性内存
        ev = 0xffffffff
        o = (ctypes.c_uint64 * 4)()
        while True:
            ev = G_fn["wait"](slot, ev)
            if self.slot != slot:
                return
            if G_fn["req"](slot, o) != S_POSTED or not G_fn["cas"](slot, S_POSTED, S_BUSY):
                continue
            data, cap = ctypes.string_at(o[0], o[1]), o[3] # 拷出来之后 native 就可以放弃了
            G_fn["cas"](slot, S_BUSY, S_WAIT)
            with self.olock: # 回退模式: 之前调用的输出先发 (都已发布), 保持与调用顺序一致
                if self.back:
                    self.drain(slot)
                ok = self.emit({"type": "request_user_action", "data_base64": base64.b64encode(data).decode()})
            if not ok:
                continue # 发送失败 = 已取消, native 会自己放弃
            with self.cv:
                self.cv.wait_for(lambda: self.inbox or self.reason or self.slot != slot)
                if not self.inbox or self.slot != slot or not G_fn["cas"](slot, S_WAIT, S_BUSY):
                    continue
                msg = self.inbox.popleft() # 放不下 (-1) 也从队列拿掉, 丢弃
                ret = -1
                if len(msg) <= cap:
                    ctypes.memmove(o[2], msg, len(msg))
                    ret = 0
            G_fn["done"](slot, ret, len(msg))

    def forward(self, slot): # 回退模式的输出转发线程: 每有调用返回就把新输出发出 (或排队); 解绑后再转发一遍剩下的再退出
        oc = 0xffffffff
        while True:
            oc = G_fn["owait"](slot, oc)
            with self.olock:
                self.drain(slot)
            if self.slot != slot:
                return

    def drain(self, slot): # 持有 olock 调用: 转发所有已发布、还没转发的输出
        while (n := G_fn["out"](slot, self.seen, self.obuf)) >= 0:
            self.seen += 1
            self.emit({"type": "sampler_output", "output_base64": base64.b64encode(self.obuf.raw[:n]).decode()})

    def emit(self, obj): # 持有 olock 调用: websocket 已连上就发, 否则排队; 发送失败 (= 已取消) 返回 False
        payload = json.dumps(obj).encode()
        if self.sock is None:
            self.outq.append(payload)
            return True
        return self.send(payload)

    def send(self, payload):
        with self.wlock:
            try:
                self.sock.sendall(frame(1, payload))
                return True
            except OSError:
                pass
        self.cancel("websocket 发送失败, 请求取消")
        return False

    def close_ws(self, code, why): # 发关闭帧并关掉 socket (只做一次); 读线程随之退出
        with self.cv:
            if self.sock is None or self.ws_closed:
                return
            self.ws_closed = True
        got = self.wlock.acquire(blocking=False) # 正在发送 (可能因为客户端不读而一直阻塞) 时不等它: 直接 shutdown 让那次发送出错退出, 关闭帧也插不进半个数据帧
        try:
            if got:
                self.sock.sendall(frame(8, struct.pack(">H", code) + why.encode()[:120].decode(errors="ignore").encode())) # 关闭原因最多 123 字节, 截断不能切坏 utf-8
        except OSError:
            pass
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        if got:
            self.wlock.release()

    def end(self): # 请求结束 (do_POST 的 finally): 之后 websocket 地址 404
        with self.cv:
            self.ended = True
            self.cv.notify_all()
        with G_lock:
            G_pending.pop(self.id, None)
        self.unbind()
        os.write(self.stop_w, b"x")
        if self.watch_th is not None:
            self.watch_th.join()
        os.close(self.stop_r)
        os.close(self.stop_w)
        self.close_ws(1000, "请求已结束")

    def read_loop(self, f): # websocket 读循环 (在连接的 handler 线程里): 消息进接收队列; 连接结束即取消请求
        why, msg, op0 = "websocket 已断开, 请求取消", b"", 0
        try:
            while True:
                h = f.read(2)
                if len(h) < 2:
                    break
                fin, op, n = h[0] >> 7, h[0] & 15, h[1] & 127
                if n == 126:
                    n = struct.unpack(">H", f.read(2))[0]
                elif n == 127:
                    n = struct.unpack(">Q", f.read(8))[0]
                mask = f.read(4) if h[1] & 0x80 else None
                data = f.read(n)
                if len(data) < n:
                    break
                if mask:
                    data = unmask(data, mask)
                if op == 8: # 关闭
                    break
                if op == 9: # ping -> pong
                    with self.wlock:
                        self.sock.sendall(frame(10, data))
                    continue
                if op == 10:
                    continue
                if op in (1, 2):
                    msg, op0 = data, op
                elif op == 0:
                    msg += data
                else:
                    why = f"websocket 帧不合法 (opcode {op}), 请求取消"
                    break
                if not fin:
                    continue
                try:
                    o = json.loads(msg)
                    if not isinstance(o, dict) or o.get("type") != "user_response" or not isinstance(o.get("data_base64"), str):
                        raise ValueError("必须是 {\"type\": \"user_response\", \"data_base64\": \"...\"}")
                    d = base64.b64decode(o["data_base64"], validate=True)
                except ValueError as e:
                    why = f"websocket 消息不合法 ({e}), 请求取消"
                    break
                with self.cv:
                    self.inbox.append(d)
                    self.cv.notify_all()
        except OSError:
            pass
        self.cancel(why)
        self.close_ws(1000, "连接结束")


def ws_handle(h, sid): # do_GET 里 /sampler_ws/<id>: 返回 False 表示没有这个会话 (已连接过 / 请求已结束 / 不存在), 由调用方回 404
    key = h.headers.get("Sec-WebSocket-Key")
    if h.headers.get("Upgrade", "").lower() != "websocket" or not key:
        with G_lock:
            if sid not in G_pending:
                return False
        h.send_error_json(400, "需要 websocket 握手 (Upgrade: websocket, Sec-WebSocket-Key)")
        return True
    with G_lock:
        s = G_pending.pop(sid, None)
    if s is None:
        return False
    acc = base64.b64encode(hashlib.sha1(key.encode() + WS_GUID).digest())
    h.close_connection = True
    with s.olock: # 握手、连上之前排队的消息一次发完, 期间不会插入新消息
        with s.cv:
            if s.ended or s.reason: # 刚好结束了 (pop 之前还在表里)
                return False
            h.wfile.write(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + acc + b"\r\n\r\n")
            s.sock = h.connection
        for payload in s.outq:
            if not s.send(payload):
                break
        s.outq = []
    with s.cv:
        if s.slot is not None and not s.reason:
            G_fn["conn"](s.slot)
    s.read_loop(h.rfile)
    return True

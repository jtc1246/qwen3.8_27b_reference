# 自定义采样 (CUDA)

请求里带一段 C++ 代码, 服务端编译成 wasm 后代替内置采样: 每生成一个 token 调用一次, 拿到本步的全部 logits, 自己决定输出哪个 token、何时结束思考、何时结束生成。只有 cuda 后端支持。

第一部分是使用方式, 第二部分是内部实现。

## 一、使用

### 1. 启用

需要两样资源 (见 README 环境准备第 4 步): 编译 CUDA 版时的 WAMR 源码 (`WAMR_DIR`), 运行服务时的编译镜像 `sampler_rootfs.tar`。启动参数:

| 参数 | 说明 |
| --- | --- |
| `--sampler-rootfs <tar>` | 编译镜像, 不传则自定义采样不可用 |
| `--cache-dir <目录>` | 必须同时有; 编译结果缓存在 `<cache-dir>/wasm/` (经 router 启动时是 `<根目录>/cuda/wasm/`) |
| `--wasm-tmp-dir <目录>` | 编译用的临时目录, 默认 `/dev/shm`, 每次编译约占 360MB, 用完删除 |

```bash
python -u server.py --type cuda --gguf ... --hf-dir ... --cache-dir /path/to/cache --sampler-rootfs /path/to/sampler_rootfs.tar
python -u router.py --gguf ... --hf-dir ... --cache-dir /path/to/cache_root --sampler-rootfs /path/to/sampler_rootfs.tar # router 原样转发给后端
```

没有配置、镜像不存在、或 so 编译时没有 WAMR 时, 服务照常启动, 只有带 `sampler_cpp` 的请求报错。运行服务的机器需要 `tar`、`chroot`、`unshare` 命令和使用它们的权限。

### 2. API

在普通的 `POST /v1/chat/completions` 请求里加两个字段, 其余用法不变 (messages、图片、`enable_thinking` / `reasoning_effort`、`stream` 等):

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sampler_cpp` | string | C++ 源码, 最多 1MB (utf-8) |
| `sampler_data` | string, 可选 | base64, 解码后最多 1MB, 原样交给 `sampler_init` (`custom_data`); 只能和 `sampler_cpp` 一起用 |

- 有 `sampler_cpp` 时内置采样不起作用: `temperature`、`seed` 等都被忽略, 随机数需要自己生成 (种子可以放在 `sampler_data` 里)
- **自定义输出** (采样代码写进 `out` 的二进制, 见下一节) 以 base64 原样返回, 没写就是空字符串; 没有 `sampler_cpp` 的请求完全没有这些字段:
  - 非流式: 响应顶层 `sampler_init_output` (string, `sampler_init` 的输出) 和 `sampler_outputs` (string 数组, 每个 token 一条, 条数等于 `usage.completion_tokens`)
  - 流式: 每个 token 的 chunk 顶层带 `sampler_output`; `sampler_init` 的输出作为 `sampler_init_output` 挂在**第一个 token 的 chunk** 上 (不单独造消息, 依赖消息数统计 token 数的客户端不受影响); 开头的 role 预告 chunk 和收尾 chunk 没有这些字段
- 经 router 请求时 `model` 要选 cuda 后端 (如 `qwen3.8-27b-cuda`); 发给 cpu 后端返回 400
- 返回格式与普通请求相同: 开 thinking 时思考结束 token 之前的内容在 `reasoning_content`, 之后在 `content`; 以 im_end 结束时 `finish_reason` 是 `stop`, 上下文用完是 `length`; `usage` 照常统计
- 出错时 (编译失败、函数缺失或签名不对、运行时越界 / 死循环 / trap、返回值不合法): 非流式返回 400 `{"error": {"message": "..."}}`; 流式在已经发出的 token 之后发一个 `data: {"error": {...}}` 事件。错误信息里有编译器输出或出错原因, 以及出错前已生成的 token 数
- 相同源码 (字符串完全相同) 只编译一次, 之后直接用缓存; 第一次编译约 0.3~2s

### 3. 代码怎么写

实现两个函数:

```cpp
void sampler_init(bool is_thinking_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len);
int sample(void* data, void* out, int& out_len);
```

- `sampler_init`: 每个请求开始时调用一次。`is_thinking_mode` 是本次是否开了 thinking (开了的话生成从思考中开始); `custom_data` / `custom_data_len` 是 `sampler_data` 解码后的二进制, 整个请求内有效, 不传时是 nullptr / 0
- `out` / `out_len`: 自定义输出通道 (返回给客户端, 见上面的响应字段)。`out` 是固定的 4MB 缓冲 (加载时就在, 调用之间不清零), 往里写任意二进制 (可以含 `\0`) 并把字节数写进 `out_len` 即可; `out_len` 每次调用前被清零, 不写就是没有输出。**额度**: `sampler_init` 1MB, 之后每个 token `2 * (QS_VOCAB + 1000)` 字节 (正好够全词表 fp16 概率 + 2000 字节调试信息), 没用完的累积不作废。`sample` 单次写入超过剩余额度 (但没超 4MB 缓冲) 时: 本 token 照常返回, 其输出**截断到剩余额度**, 紧接着本请求以出错结束 (流式在该 token 的 chunk 之后发 error 事件); `sampler_init` 超额度则直接报错 (没有承载它输出的消息)。`out_len` 超过 4MB 缓冲或为负数是**输出本身不合法** (内容无从读取), 该次调用直接失败、token 不返回; 真往缓冲外写则是越界 trap
- `sample`: 每生成一个 token 调用一次 (包括第一个), `data` 是本步的 `QS_VOCAB` (248320) 个 logits, 每个是 float32 (引擎的原始输出, 小端); 返回本步的 token id
- 每个请求一个全新的实例: 全局变量从初值开始, 在请求内一直保持, 不跨请求。已经输出了哪些 token、是否还在思考、随机数状态、计数器等都由代码自己用全局变量维护 (服务端不再传入历史)
- 何时结束完全由代码决定: 返回 im_end (`QS_IM_END`) 结束生成; thinking 模式下返回思考结束 token (`QS_THINK_END`) 结束思考、开始正文, 思考中不能直接返回 im_end (要先结束思考)。没有其他结束信号, 也没有长度限制, 一直不返回 im_end 就生成到上下文用完
- 以下内容已自动包含 ([wasm_sampler/prelude.h](../wasm_sampler/prelude.h)), 不需要也不应该自己声明:
  - 常量 `QS_VOCAB` (248320)、`QS_N_TEXT` (248044)、`QS_IM_END` (248046)、`QS_THINK_END` (248069)
  - `bool qs_allowed(int id, bool in_thinking)`: 返回值是否合法 (见下面的 token 范围)
  - `float qs_half_to_float(uint16_t h)`: fp16 转 float (工具, 比如解析自己以 fp16 压缩的输出)
- 编译: wasm32 (wasi-sdk, clang, C++23, `-O2`, 无异常、无 RTTI)。可以 include 标准 C / C++ 头文件, 用 STL 容器和算法、`new` / `malloc`; 不能调用需要系统接口的函数 (printf、文件、time、clock 等), 用了会编译失败 ("编译结果有导入")
- `sample` 和 `sampler_init` 必须是普通的 C++ 函数, 签名完全一致; 不能写成 `extern "C"`, 参数或返回值类型不对会编译失败并提示要求的签名
- 运行限制: 内存最多 1GB, 每次 `sample` / `sampler_init` (以及全局构造函数) 最多约 20 亿条 wasm 指令 (约 2s), 超出、越界访问、`__builtin_trap` 都会让本请求出错

### 4. token 范围

| id | 内容 |
| --- | --- |
| `[0, 248044)` | 普通文本 token (BPE 词表), 可以返回 |
| 248044 | endoftext, 不能返回 |
| 248045 | im_start, 不能返回 |
| 248046 | im_end, 不在思考中时可以返回: 结束本次生成; 思考中不能返回 |
| 248069 | 思考结束, 只有 thinking 模式下、思考还没结束时可以返回 |
| 248044 ~ 248076 中的其余 | 控制 token (图片、工具调用、思考开始等), 不能返回 |
| `[248077, 248320)` | 输出层的填充位, 没有对应的 token, 不能返回 |

`data` 里 248320 个位置都有值 (填充位的 logits 没有意义)。返回其他值, 在思考中返回 im_end, 或在非 thinking 模式 / 思考已经结束后返回思考结束 token, 本请求报错 (与内置采样的可采样集合相同, 开 thinking 的回复总是 思考 → 思考结束 → 正文 → im_end)。`qs_allowed(id, in_thinking)` 就是这条规则, `in_thinking` 需要自己维护 (初值是 `is_thinking_mode`, 返回思考结束 token 后变成 false)。

普通文本 token 是 byte-level BPE: 一个 token 是若干字节, 一个汉字 (3 字节) 可能被拆在两个 token 里。要按内容挑选 token (比如禁用某种文字) 时, 在客户端用仓库的 `qwen_tok` 查每个 id 的字节: `qwen_tok.load("tokenizer.json")` 之后 `qwen_tok.token_bytes(id)`; 文本转 id 用 `qwen_tok.encode(text)` (只产生普通文本 token)。

### 5. 样例

下面的 python 例子都用这个函数发请求 (只用标准库; 直连 server 时 `model` 会被忽略):

```python
import json, base64, struct, urllib.request, urllib.error

def chat(question, sampler_cpp, sampler_data=b"", thinking=False, base="http://127.0.0.1:8000/v1"):
    body = {"model": "qwen3.8-27b-cuda", "messages": [{"role": "user", "content": question}], "enable_thinking": thinking, "sampler_cpp": sampler_cpp}
    if sampler_data:
        body["sampler_data"] = base64.b64encode(sampler_data).decode()
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        return json.load(e) # 400: {"error": {"message": ...}}
```

#### 5.1 贪心

每步取 logit 最大的合法 token:

```cpp
// 样例: 贪心
bool G_think = false; // 还在思考中

void sampler_init(bool is_thinking_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len) { G_think = is_thinking_mode; }

int sample(void* data, void* out, int& out_len) {
    const float* h = (const float*)data;
    int best = -1;
    float bv = 0;
    for (int i = 0; i < QS_VOCAB; i++) {
        if (!qs_allowed(i, G_think)) continue;
        float v = h[i];
        if (best < 0 || v > bv) best = i, bv = v;
    }
    if (best == QS_THINK_END) G_think = false;
    return best;
}
```

```python
r = chat("用一句话介绍一下北京。", GREEDY)
print(r["choices"][0]["message"]["content"])
```

#### 5.2 top-k + 温度 + 随机种子

完整代码见 [wasm_sampler/examples/top_k.cpp](../wasm_sampler/examples/top_k.cpp): top-k 20、温度 0.7、对已输出 token 的 presence penalty 1.5, 自己实现 splitmix64 随机数, 种子是 `sampler_data` 的前 8 字节。同一个种子输出相同:

```python
r = chat("用一句话介绍一下北京。", open("wasm_sampler/examples/top_k.cpp").read(), struct.pack("<Q", 12345))
```

#### 5.3 限制思考长度

思考超过给定的 token 数就强制结束思考 (`sampler_data` 是 int32 小端的上限), 其余同贪心:

```cpp
// 样例: 限制思考长度
#include <cstring>

bool G_think = false;
int G_budget = 0, G_n = 0; // 思考 token 上限, 已生成的思考 token 数

void sampler_init(bool is_thinking_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len) {
    G_think = is_thinking_mode;
    if (custom_data_len >= 4) memcpy(&G_budget, custom_data, 4);
}

int sample(void* data, void* out, int& out_len) {
    if (G_think && G_n >= G_budget) {
        G_think = false;
        return QS_THINK_END;
    }
    const float* h = (const float*)data;
    int best = -1;
    float bv = 0;
    for (int i = 0; i < QS_VOCAB; i++) {
        if (!qs_allowed(i, G_think)) continue;
        float v = h[i];
        if (best < 0 || v > bv) best = i, bv = v;
    }
    if (G_think) G_n++;
    if (best == QS_THINK_END) G_think = false;
    return best;
}
```

```python
r = chat("一个三位数, 各位数字之和是 16, 百位比个位大 3, 十位是 5, 求这个数。", BUDGET, struct.pack("<i", 64), thinking=True)
print(r["usage"]["completion_tokens"], r["choices"][0]["message"]["content"]) # 思考在第 64 个 token 处截断, 正文照常给出 754
```

#### 5.4 禁用一批 token

`sampler_data` 是 `QS_VOCAB / 8` 字节的位图, 第 i 位为 1 表示禁用 token i。这里在客户端把所有可能组成汉字、中文标点的 token 都禁掉, 中文问题通常会改用英文回答; 但问题很短时, 贪心下第一步最大的合法 token 可能就是 im_end (例如只问 "你叫什么名字？" 且不开 thinking 时直接返回空回答), 开 thinking 时更稳定 (思考会先变成英文):

```cpp
// 样例: 禁用一批 token
bool G_think = false;
const uint8_t* G_ban = nullptr; // 位图, 整个请求内有效

void sampler_init(bool is_thinking_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len) {
    G_think = is_thinking_mode;
    if (custom_data_len >= QS_VOCAB / 8) G_ban = (const uint8_t*)custom_data;
}

int sample(void* data, void* out, int& out_len) {
    const float* h = (const float*)data;
    int best = -1;
    float bv = 0;
    for (int i = 0; i < QS_VOCAB; i++) {
        if (!qs_allowed(i, G_think) || (G_ban && (G_ban[i >> 3] >> (i & 7) & 1))) continue;
        float v = h[i];
        if (best < 0 || v > bv) best = i, bv = v;
    }
    if (best == QS_THINK_END) G_think = false;
    return best;
}
```

```python
import qwen_tok
qwen_tok.load("/path/to/Qwen3.8-27B/tokenizer.json")
ban = bytearray(248320 // 8)
for i in range(248044):
    if any(0xE3 <= b <= 0xE9 or b == 0xEF for b in qwen_tok.token_bytes(i)): # 汉字、中文标点、假名的 utf-8 首字节, 全角符号; 碎片 token 也禁, 拼不出中文
        ban[i >> 3] |= 1 << (i & 7)
r = chat("你叫什么名字？你能做什么？", BAN, bytes(ban))
print(r["choices"][0]["message"]["content"]) # Hello! I am Qwen (Tongyi Qianwen), ...
```

#### 5.5 输出指定内容

按 `sampler_data` 里的 token 序列 (int32 小端) 逐个返回, 用完返回 im_end (开 thinking 时序列里要有思考结束 token, 否则用完时还在思考中, 返回 im_end 会报错)。输出的文本与给定文本逐字节相同 (可以用来构造固定回复、测试客户端):

```cpp
// 样例: 输出指定内容
const int* G_tok = nullptr;
uint64_t G_n = 0, G_i = 0;

void sampler_init(bool is_thinking_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len) {
    G_tok = (const int*)custom_data;
    G_n = custom_data_len / 4;
}

int sample(void* data, void* out, int& out_len) { return G_i < G_n ? G_tok[G_i++] : QS_IM_END; }
```

```python
ids = qwen_tok.encode("你好，世界！")
r = chat("随便说点什么", REPLAY, b"".join(struct.pack("<i", t) for t in ids))
print(r["choices"][0]["message"]["content"]) # 你好，世界！
```

开 thinking 时在序列中间放一个思考结束 token (248069), 之前的进 `reasoning_content`, 之后的进 `content`。

#### 5.6 输出全词表概率和调试信息

完整代码见 [wasm_sampler/examples/dump_probs.cpp](../wasm_sampler/examples/dump_probs.cpp): 贪心采样, 每步把全词表 softmax 概率 (fp16, `QS_VOCAB*2` 字节) 加一行调试文本写进 `out`, `sampler_init` 输出初始化信息; `sampler_data` 前 4 字节 (int32 小端) 是步数上限。客户端从 `sampler_outputs` (或流式的 `sampler_output`) base64 解码后按 fp16 解析:

```python
import numpy as np
r = chat("用一句话介绍一下北京。", open("wasm_sampler/examples/dump_probs.cpp").read(), struct.pack("<i", 8))
print(base64.b64decode(r["sampler_init_output"]).decode()) # init: thinking=0 data_len=4
for o in r["sampler_outputs"]:
    raw = base64.b64decode(o)
    probs = np.frombuffer(raw[:248320 * 2], dtype=np.float16) # 全词表概率, 和 ≈ 1
    print(raw[248320 * 2:].decode(), "sum=", probs.sum()) # |step=0 tok=98116 p=0.999634 ...
```

#### 5.7 常见错误

| 写法 | 结果 |
| --- | --- |
| 没写 `sample`, 或写成 `int sample(float*)` | 编译失败: "缺少 int sample(void* data, void* out, int& out_len) 的定义" |
| `float sample(void*)` | 编译失败: "返回值类型不对" |
| 调用 printf / time | 编译失败: "编译结果有导入" |
| 死循环 | "instruction limit exceeded" (约 2s 后) |
| 访问越界 / `__builtin_trap()` | "out of bounds memory access" / "unreachable" |
| 返回 endoftext (248044) 等控制 token | "sample 返回了不允许的 token 248044" |
| 非 thinking 模式返回思考结束 token | "sample 返回了思考结束 token 248069, 但本次不是 thinking 模式" |
| 思考中直接返回 im_end | "sample 在思考还没结束时返回了 im_end 248046 (要先返回思考结束 token 248069)" |

### 6. 用户交互 (sample_options.enable_user_action)

让 `sample` 把信息发给客户端、等客户端回复后再继续, 比如每一步能自己判断就自己选, 判断不了就把候选交给用户选。OpenAI 接口本身完全不变 (请求、响应、流式格式都一样), 外部看来只是一个 sample 很慢的采样器。

**开启**: 在带 `sampler_cpp` 的请求里加 `"sample_options": {"enable_user_action": true}` (必须是 bool, 没有 `sampler_cpp` 时 400)。只有开启时 prelude 才声明下面三个函数, 否则用到它们编译失败; 也只有开启时 `sample` 没有任何超时 (原来的指令数上限取消; `sampler_init` 的限制不变)。

```cpp
int get_user_action(void* data, uint64_t data_len, void* result, uint64_t result_buf_size, uint64_t& result_size);
uint64_t qs_time_us();         // 单调时钟 (微秒), 任何时候可用
void qs_sleep_us(uint64_t us); // 睡眠, 只能在 sample 里调用
```

- `get_user_action`: 把 `data` 发给客户端, 阻塞到从接收队列取到客户端的一条消息, 写进 `result`。只能在 `sample` 里调用 (在 `sampler_init` 里调用请求报错), 一轮里调用次数不限, 每次调用都先发出一条请求
  - 返回 `0`: 成功, `result_size` = 消息字节数
  - 返回 `-1`: 消息比 `result_buf_size` 大, **这条消息被丢弃** (已从队列拿掉), `result_size` = 它的字节数; 本次的 `data` 已经发出
  - 返回 `-2`: 客户端还没连上 websocket, 什么都没发 (轮询到连上后第一次调用才发出一条)
- 客户端的消息按到达顺序进接收队列, 不按 id 匹配: 默认是一问一答, 但客户端可以提前发 (包括连上之后、wasm 还没调用 `get_user_action` 时), 之后的调用直接按顺序拿到; 服务端的请求消息照常发出, 发出后立刻从队列取, 有就立即返回
- 没有超时。任何一个连接断开 (客户端主动关闭、连接出错、服务端发送时出错) 或客户端消息不合法, 都是**整个请求取消**, 服务端立即关闭另一个连接 (openai 连接直接断开, 不再发 error 事件 / 正文; websocket 发关闭帧 1001, 原因是取消原因); 没有收到断开 / 出错通知的连接一律视为正常 (不加 keepalive 等额外检测)。正在阻塞的 `get_user_action` / `qs_sleep_us` 不再返回, 正在执行的 wasm (包括纯计算的死循环) 也被直接终止
- **`-2` 必须自己处理**: 请求刚开始时客户端可能真的还没连上 (prompt 短、算得快时很常见), 需要自己轮询, 用 `qs_time_us` / `qs_sleep_us` 控制等待, 等太久就返回一个不存在的 token 让请求报错:

```cpp
int ask(const void* d, uint64_t n, void* r, uint64_t cap, uint64_t& sz) { // 最多等客户端连上 30 秒
    uint64_t t0 = qs_time_us();
    while (true) {
        int rc = get_user_action((void*)d, n, r, cap, sz);
        if (rc != -2 || qs_time_us() - t0 > 30000000) return rc;
        qs_sleep_us(10000);
    }
}
// sample 里: if (ask(...) != 0) return -12345; // 不合法的 token, 请求报错结束
```

**websocket**:

- 响应头 `sampler-ws-url: ws://<请求的 Host>/sampler_ws/<32 位十六进制随机 id>`, 一开始就返回 (流式和非流式都是, 排队期间就已经有)
- 只能连接一次: 第二次连接、请求结束之后、不存在的 id 都是 404; 没有认证, id 对就行
- 都是文本帧 (JSON, 二进制数据用 base64): 服务端发 `{"type": "request_user_action", "data_base64": "..."}`, 客户端发 `{"type": "user_response", "data_base64": "..."}`; 其它内容视为不合法 (请求取消)
- 请求正常结束时服务端关闭 websocket (1000), 请求取消时 1001
- 通过 `router.py` 时, router 把客户端的 Host 透传给后端, 所以地址本来就是 router 的地址; `/sampler_ws/` 的连接由 router 原样转发给 cuda 后端 (同样只能连接一次)

**注意**:

- 非流式请求的响应头也是一开始就发出 (状态码 200, 没有 Content-Length, 连接关闭表示正文结束), 所以之后的出错 (wasm 出错、返回值不合法等) 只能是 **200 + `{"error": {...}}` 正文**, 不是 400 (取消则是直接断开连接); 发响应头之前的错误 (参数、编译失败) 仍是 400
- 阻塞期间引擎停在这一步, 与普通 sample 走完全相同的路径: 该槽的 decode 停住, 其它槽的 decode 和后面请求的 prefill 也一起等, 回复后照常继续

```python
# 客户端示意 (websocket 用任意库, 这里假设 ws 有 send / recv 文本): 每收到一个请求就回一条消息
resp = requests.post(base + "/chat/completions", json={..., "sampler_cpp": src, "sample_options": {"enable_user_action": True}, "stream": True}, stream=True)
ws = websocket.create_connection(resp.headers["sampler-ws-url"])
# 另一个线程: for m in ws: req = base64.b64decode(json.loads(m)["data_base64"]); ws.send(json.dumps({"type": "user_response", "data_base64": base64.b64encode(answer(req)).decode()}))
for line in resp.iter_lines(): ...  # 与普通流式请求相同
```

### 7. 回退 (sample_options.enable_backward)

让 `sample` 撤回最近已经输出的若干个 token 再重新选。OpenAI 接口的内容和格式完全不变, 只是**只发出已经确认、不会再被回退的 token**, 所以发送进度会比生成慢。prelude (采样代码能用的接口) 不变。

**开启**: 带 `sampler_cpp` 的请求里加 `"sample_options": {"enable_backward": true, "backward_max_steps": 20}` (可与 `enable_user_action` 同时开):

| 字段 | 说明 |
| --- | --- |
| `enable_backward` | `true` 开启回退 |
| `backward_max_steps` | 最多回退的 token 数, 整数 1 ~ 100, 开启回退时**必须给** (建议 20); 也是确认的滞后量, 越大发送越慢、占用越多 |

没给 `backward_max_steps`、不是整数、超出 1 ~ 100, 或没开回退却给了它, 都是 400。

**回退**: `sample` 返回负数 `-n` 表示撤回最近 n 个 token (`sample` 的返回值是有符号 `int`, 负数本来不合法, 没有其它含义)。服务端撤回之后, **立即用回退后那个位置的 logits 再调用一次 `sample`** (与当初在这个位置拿到的逐位相同)。采样代码要自己维护状态 (比如自己记录的已输出 token 数要减 n)。

以下情况整个请求报错结束 (非流式 200 + error 正文, 流式 error 事件):

- 没开 `enable_backward` 却返回了负数
- n 超过 `backward_max_steps`
- n 超过当前可回退的数量: 可回退的只有还没确认的 token (见下), 所以也**不能越过使状态变化的 token** (思考结束 token、`<tool_call>` / `</tool_call>` 以及 `</tool_call>` 之后的那个 token (换行或其它, 状态都会变))

**确认**: 一个 token 在以下任一情况确认, 确认后才发到 openai 接口 (流式逐个发出, 非流式本来就是最后一起返回), 也才写进前缀缓存:

- 它之后已经又生成了超过 `backward_max_steps` 个 token
- 它本身或它之后有使状态变化的 token
- 生成结束 (结束 token、上下文用完、出错、取消), 剩下的全部确认

**自定义输出**: 回退模式下 `out` 的内容**不进 openai 响应** (没有 `sampler_init_output` / `sampler_outputs` / `sampler_output` 字段), 而是每次 `sampler_init` / `sample` 返回后立即经 websocket 发出 `{"type": "sampler_output", "output_base64": "..."}`, 不等确认, 回退的那次调用也有。纯发送, 客户端不回复; 没连上时一直排队, 连上后一次发完。服务端不会主动把最新的 (未确认的) token 发到 websocket, 需要的话由采样代码自己写进输出。websocket 与用户交互共用同一个 (开了任意一种就有 `sampler-ws-url`), 按 `type` 区分; 消息顺序与调用顺序一致 (一次调用里先是它的 `request_user_action`, 返回后是它的 `sampler_output`); 断开规则相同: 任何一个连接断开都取消整个请求。

没有开用户交互时 `sample` 的超时照旧 (指令数上限)。

```cpp
// 样例 (backward_max_steps 20): 贪心, 生成到第 10 个 token 时撤回 4 个 (重新生成的结果与不回退时相同, 只是演示接口)
int G_k = 0; // 已输出的 token 数 (自己维护)
bool G_done = false;
void sampler_init(bool, bool, void*, uint64_t, void*, int&) {}
int sample(void* data, void* out, int& out_len) {
    if (G_k == 10 && !G_done) {
        G_done = true;
        G_k -= 4;
        return -4; // 回退 4 个, 之后立即用输出了 6 个 token 时的 logits 再调用一次
    }
    if (G_k >= 30) return QS_IM_END;
    const float* h = (const float*)data;
    int b = 0;
    for (int i = 1; i < QS_N_TEXT; i++) if (h[i] > h[b]) b = i;
    G_k++;
    return b;
}
```

## 二、内部实现

涉及的文件: `server.py` (请求字段)、[wasm_sampler.py](../wasm_sampler.py) (编译和缓存)、[wasm_sampler/prelude.h](../wasm_sampler/prelude.h) (强制包含的头文件)、[qwen_cuda/wasm_sampler.h](../qwen_cuda/wasm_sampler.h) (运行时)、`qwen_cuda/qwen.cpp` (接入采样和 decode 循环)、[tests/test_wasm_sampler.py](../tests/test_wasm_sampler.py)。

### 1. 请求处理 (server.py)

`build_prompt` 里: `sampler_data` 严格 base64 解码 (有非法字符直接 400), 检查不超过 1MB; `wasm_sampler.compile(sampler_cpp)` 得到 wasm 字节 (编译错误转成 400)。这些都在拿到槽位之前完成, 之后 wasm 和 `sampler_data` 作为 `qwen_prefill` 的最后两组参数传给 C++ (`qwen.engine_args(..., wasm=, wasm_data=)`)。请求结束 (`engine_next` 读到空) 后用 `qwen_slot_error(槽)` 查是否出错, 出错时抛 `BadRequest`: 非流式返回 400, 流式在已发出的 token 后发 error 事件。

### 2. 编译 (wasm_sampler.py)

- 不检查源码内容, 只限制大小。编译期的隔离靠 chroot: 编译器能读到的只有镜像里的文件, `#include` / `#embed` 任意路径都只能看到镜像
- 缓存: `<cache-dir>/wasm/<源码字符串 utf-8 的 sha256>.wasm`, 命中直接返回, 永不删除; 先写临时名再改名, 并发编译同一份源码不会读到半个文件。key 只有源码, 改了 prelude、镜像或编译参数要手动清空这个目录。前缀缓存的后台线程只扫描两位十六进制的子目录, 不受 `wasm/` 影响
- 每次编译: 在 `--wasm-tmp-dir` 下建 `qwen_wasm_<pid>_<uuid>`, 把镜像 tar 整个解压进去, 写入 `work/user.cpp` 和 `work/prelude.h`, 然后

  ```bash
  ulimit -v 8388608 -f 262144 -t 60; exec unshare --net chroot <目录> /usr/bin/env -i LD_LIBRARY_PATH=/opt/wasi-sdk/lib /bin/sh -c 'cd /work && clang++ <CFLAGS> -include prelude.h -c user.cpp -o user.o && exec clang++ <LDFLAGS> user.o -o out.wasm'
  ```

  以 root 编译, 没有网络 (`unshare --net`), 不带服务端的环境变量 (`env -i`); 内存 8GB、输出文件 256MB、CPU 60s, 另有 70s 墙钟超时 (杀掉整个进程组)。chroot 里没有 /proc, ld.so 解析不了 RPATH 的 `$ORIGIN`, 所以用 `LD_LIBRARY_PATH`。编译和链接分开, 中间文件留在 `/work`, 不进系统临时目录; 全部相对路径, 编译输出里不出现服务端目录
- 编译参数: `--target=wasm32-wasip1 -std=c++23 -O2 -fno-exceptions -fno-rtti`; 链接 `-mexec-model=reactor` (导出 `_initialize` 做全局构造)、`-fno-exceptions` (用 noeh 版 libc++)、栈 1MB、线性内存最大 1GB
- 编译失败时把编译器输出 (最多 8000 字符) 返回给客户端; 输出里有 "undefined symbol: sample(void*)" 等特征时在前面加上中文提示和要求的签名
- 编译成功后解析 wasm 的 import 段, 有任何导入就拒绝 (运行时也会再检查一次)
- 用完 `shutil.rmtree` 删除整个目录, 编译之间不共享任何文件。启动时清理 `--wasm-tmp-dir` 下所属进程已不存在的 `qwen_wasm_*` (临时目录可能被多个服务共用, 不删其他进程的)
- 镜像 (`sampler_rootfs.tar`, 约 356MB): Rocky 9 官方容器镜像 (Container-Minimal) 的 rootfs, 加上精简的 wasi-sdk 34 (放在 `/opt/wasi-sdk`: clang / lld、libLLVM / libclang-cpp / libedit、clang 资源目录、wasm32-wasip1 的头文件和 noeh 库) 和空的 `/work`。由 `python wasm_sampler.py build-rootfs <Rocky 镜像 tar.xz> <wasi-sdk 目录> <输出 tar>` 生成: 从 OCI 包里流式读出唯一的 rootfs 层写进新 tar, 不解压到磁盘

### 3. prelude.h

用 `-include` 强制包含在用户代码之前, 提供常量、`qs_allowed`、`qs_half_to_float`、两个函数的声明, 以及服务端调用的导出函数:

| 导出 | 作用 |
| --- | --- |
| `_initialize` | reactor 模块的全局构造 (链接器生成) |
| `qs_logits_ptr()` | logits 缓冲 `float qs_logits[QS_VOCAB]` 的地址 |
| `qs_alloc(n)` | `malloc(n)`, 服务端用它在线性内存里放 custom_data |
| `qs_output_ptr()` | 自定义输出缓冲 `uint8_t qs_output[4MB]` 的地址 |
| `qs_output_len_ptr()` | 输出长度 `int qs_output_len` 的地址 (服务端调用后读取) |
| `qs_init(thinking, p, n)` | 清零 `qs_output_len` 后调用 `sampler_init` |
| `qs_sample()` | 清零 `qs_output_len` 后调用 `sample(qs_logits, qs_output, qs_output_len)` |

另外替换了 libc++ 的 `__libcpp_verbose_abort` 和全部 `operator new` / `delete`: libc++.a 里预编译的 `std::sort` 等带断言, 默认的断言失败处理和 `operator new` 的 new_handler 路径都会经 `fprintf(stderr)` 引入 WASI 导入; 替换成直接 `__builtin_trap()` (运行时报 unreachable) 和 `malloc` / `free` 后, 用 STL 不会产生任何导入。

### 4. 运行时 (qwen_cuda/wasm_sampler.h)

- WAMR 2.4.5 (Bytecode Alliance 的 wasm 运行时) 用 musl 静态编译进 `libqwen_cuda.so`, 只开 fast interpreter 和指令计数, 关掉 WASI / libc-builtin / 线程 / SIMD / AOT / JIT, 关掉硬件边界检查 (不安装信号处理函数, 不影响 python 进程)。不注册任何 native 函数, 有导入的模块直接拒绝。编译时没有 `WAMR_DIR` 则不定义 `QWEN_WAMR`, 接口照常存在, 加载时报错
- 线程: python 的 prefill / decode 线程是 glibc 创建的, 里面不能用 musl 的 malloc / errno / 锁, 所以 WAMR 的所有调用都放在本 so 自己创建的 musl 线程里: 每个槽一个 worker (共 8 个, 16MB 栈)。第一次加载模块时才创建线程并初始化 WAMR (在按 ticket 串行的 prefill 里, 不会并发), 不用自定义采样就不占任何资源
- 内存: WAMR 内部分配全部来自初始化时 mmap 的 1GB 内存池 (`Alloc_With_Pool`, 带锁, 多个 worker 同时用没问题), 线性内存由 WAMR 自己 mmap
- 调用方式: 每个槽一个 `Job` (`seq` / `done` 两个计数), 调用方写好参数后 `seq + 1` 并 futex 唤醒该槽的 worker, worker 做完 `done = seq` 并唤醒; 等待都是直接 futex syscall。采样可以先提交 (`sample_post`) 再等 (`sample_wait`)
- 加载 (每个请求一次, 在 `qwen_prefill` 开头): 卸载该槽上一个实例 → 复制 wasm 字节 (WAMR 要求模块存续期间 buffer 有效) → `wasm_runtime_load` → 检查没有导入 → 实例化 (wasm 栈 1MB) → 调 `_initialize` → 取 `qs_logits_ptr` / `qs_output_ptr` / `qs_output_len_ptr` 并检查整个缓冲区在线性内存内 → 有 custom_data 时 `qs_alloc` 后复制进去 → 重置输出额度 (1MB) 和输出 store → 调 `qs_init` 并收取输出。任何一步失败, 这个请求不做 prefill, 直接以 done 4 结束 (没有 token)。下一个请求不用自定义采样时卸载旧实例
- 采样: fp32 logits 原样 memcpy 进线性内存 (引擎原始输出不降精度; 每次重新换算地址, 用户代码可能 memory.grow), 调 `qs_sample`。每次调用前设置指令上限 20 亿条, 超过时 WAMR 报 "instruction limit exceeded"; trap、越界等异常的信息原样写进错误
- 自定义输出: 每次 `qs_init` / `qs_sample` 返回后读 `qs_output_len`, 做额度检查 (init 1MB, 每次 sample 前 += `2*(VOCAB+1000)`, 超过剩余额度或 4MB 报错), 从线性内存拷进该槽的输出 store (worker 的 mmap 区, 按 max_new 的总额度上限预留 virtual, 追加写永不搬移, 以原子计数发布); python 在拿到 token 后用 `qwen_wasm_out(槽, idx, buf)` 随机读 (0 是 init, i+1 是第 i 个 token), 与 worker 无锁并发安全
- 返回值检查 (`qwen.cpp` 的 `wasm_check`): 只接受 `[0, 248044)`、思考中的思考结束 token、不在思考中时的 im_end (与内置采样相同); 思考状态由服务端按实际输出维护 (本请求开了 thinking 且还没输出思考结束 token)。不合法、或 wasm 出错时该槽以 done 4 结束, 原因写进槽的 `err`, `qwen_slot_error` 返回给 python
- 结束: im_end 在停止 token 列表里, 遇到即结束 (与内置采样相同, 会写输出缓存点); 生成上限是上下文 (`max_new` = ctx - prompt 长度)

### 5. 与 decode 循环的配合 (qwen.cpp)

- 第一个 token 在 prefill 线程上同步采样 (`sample_slot`)
- decode 每步所有槽一起算完之后采样: 这一批里没有自定义采样的槽时, 走原来的逐槽内置采样, 代码路径与没有这个功能时相同; 有至少一个时, 先给所有自定义采样的槽提交 `sample_post` (各自的 worker 线程并行执行), 内置采样的槽在 decode 线程上算, 最后逐个 `sample_wait` 收齐, 再按原来的逻辑处理停止、输出缓存等
- 慢的自定义采样会拖慢整批 decode (各槽进度对齐), 但多个自定义采样之间互不串行: 实测两个每步都做大量空循环的采样器同时跑, 总耗时 1.8s, 单个是 1.6s

### 6. 测试

`tests/test_wasm_sampler.py --base ... --hf-dir <tokenizer.json 所在目录>` (经 router 时加 `--model qwen3.8-27b-cuda`), 覆盖: 编译错误和各种签名错误的提示、include 宿主机文件 (chroot 里不存在)、调用 WASI 函数、源码 / sampler_data 超过 1MB、`sample` / `sampler_init` / 全局构造的死循环、越界、各种不合法返回值、第 6 次 sample 时 trap (非流式和流式)、按给定 token 序列输出 (开 / 关 thinking, 逐字节相同)、f32 贪心与内置 temperature=0 输出相同、top_k 示例同一种子输出相同、与内置采样混合并发、两个慢采样器并行; 输出通道的测试在 `tests/test_wasm_output.py` (全词表概率+调试信息、流式/非流式一致、空输出、额度累积、init 超额、超 4MB 缓冲); `--long` 另测一直不返回 im_end 时生成到上下文用完。

### 7. 用户交互的实现

涉及 [user_action.py](../user_action.py) (会话 / websocket / 服务线程, 两个仓库同一份)、`server.py`、[wasm_sampler.py](../wasm_sampler.py)、prelude、[qwen_cuda/wasm_sampler.h](../qwen_cuda/wasm_sampler.h) 的 `UserAction` 与 native 函数、`qwen_cuda/qwen.cpp` 的 `qwen_ua_*`、`router.py`、[tests/test_user_action.py](../tests/test_user_action.py)。

- **编译**: `compile(src, user_action)` 开启时在 prelude 前加 `#define QS_USER_ACTION 1` (缓存 key 含 prelude, 两种模式各自缓存), 编译后完整解析导入表, 只放行 `env.get_user_action / env.qs_time_us / env.qs_sleep_us`; 运行时加载再按同样的白名单检查一次 (加载时通道已绑定才算用户交互模式)
- **native 函数**: WAMR 初始化时 `wasm_runtime_register_natives("env", ...)` 注册, 只有用户交互模式的模块能导入; 实例的 custom data 是槽号; 地址自己检查范围, 出错 `wasm_runtime_set_exception` 终止 wasm
- **通道** (每槽一个, 只有原子变量 + futex, futex 直接 syscall: python 的 glibc 线程会调用这些函数, 不能碰 musl 的锁 / errno / malloc): `get_user_action` 写好 native 地址后置状态 1 并唤醒 python 的服务线程; 服务线程 1→2 (读走 data) →3 (发给客户端) → 等接收队列 →2 (写进 result 或判断 -1) →4 完成; native 等到 4 返回。取消时 native 把 1 / 3 改成 5 (放弃) 后抛异常, 2 时等 python 做完 (python 只在 2 时读写线性内存, 阻塞期间 wasm 不运行, 线性内存不会变)
- **绑定**: python 在生成开始前 `bind` (已取消也照常绑定并带上取消标志, 加载 wasm 时直接失败, 不做 prefill) (拿到槽之后、`qwen_prefill` 之前, 槽释放之前解绑), 生成完全结束后 `unbind`; 未绑定或已取消时 native 一律抛异常, 不会卡住
- **取消** (`qwen_ua_close`): 置取消标志并唤醒全部等待方, 置该槽的 `cancel` 结束 decode; 正在执行的 wasm 由一个专门的 musl 线程 (killer) `wasm_runtime_terminate` 打断 (python 线程不能调用 WAMR), 为此 WAMR 打开了 thread-mgr; worker 与 killer 之间用自旋锁保护 `in_call`, worker 置 `in_call` 之后再检查取消标志, 两边不会互相错过; `qwen_cancel` 在通道已绑定时也走这里 (否则排空队列时会一直等阻塞的 native)
- **超时**: 用户交互模式的 `sample` 调用时指令数上限设为 -1 (不限); 开 thread-mgr 后 20 亿条指令的死循环测试耗时与之前相同 (2.3s, 之前 2.4~3.2s)
- **openai 连接**: 阻塞期间不写数据, 靠写失败发现不了断开, 所以每个会话一个线程 `poll(POLLRDHUP)` 监视请求的 socket (POLLHUP / POLLERR 也算), 对端关闭即取消; 写失败也取消; 不加 keepalive 等额外检测, 只认正式的断开 / 出错通知
- **取消即关闭两个连接**: `cancel` 发 websocket 关闭帧并 shutdown, 同时 shutdown openai 连接 (请求线程之后的写入失败, 按断开处理), 不等生成收尾 (qwen 的 prefill 中途不能打断, 不能等它)
- **router**: 没有自定义采样专用的逻辑: 请求头除逐跳头外全部透传 (含 Host, 后端据此生成的 `sampler-ws-url` 就指向 router), 响应头原样转回; `GET /sampler_ws/...` 一律原样转给 cuda 后端 (握手头全部透传, 之后双向搬字节, id 是否有效由后端判断), 没启动 cuda 则 404; 每个转发的请求都有线程监视客户端连接, 关闭时 shutdown 上游连接 (后端长时间不出数据时也能发现断开)

### 8. 回退的实现

涉及 `server.py` (参数检查)、[user_action.py](../user_action.py) (绑定时把模式和 `backward_max_steps` 交给引擎, 输出转发)、[qwen_cuda/wasm_sampler.h](../qwen_cuda/wasm_sampler.h) (输出发布后唤醒)、`qwen_cuda/qwen.cpp`、[tests/test_backward.py](../tests/test_backward.py)。prelude 和编译不变。

- **模式**: python 绑定通道时带 `F_UA` / `F_BACK` 和 `backward_max_steps` (开了任意一种才绑定、才有 websocket); 回退模式的输出 store 调用次数上限放到 2^26 (回退会让调用次数多于 token 数, virtual 预留)
- **回退**: `sample` 返回负数时 检查后把该位置的 DeltaNet / conv 槽状态从主机环直接拷回显存原位置 (H2D 后同步), 退回 `n_past` / `next_pos` (KV 按位置覆盖), 从 logits 环取回该位置的 logits, 在 decode 线程里立即同步再采样一次 (其它槽等它)。状态环放**主机内存**, 显存占用完全不变、没有第二份: 每个回退请求分配 (backward_max_steps + 1) × 149.6MB (100 时约 15GB, 匿名 mmap 按写入占物理内存), 请求结束释放; 每步 decode 的 graph 之后在同一 stream 上同步把新状态 D2H 拷进 `[n_past % 项数]`, prefill 结束时存 prompt 末尾的状态。每步多约 150MB 的 D2H, decode 会变慢 (测试采样器下约 35 tok/s, 其中还有采样器自己对全词表做哈希的开销); 实测回退后重新 decode 的 logits 与第一次逐位相同
- **确认**: 引擎记两个数, 已生成 (含可能被回退的) 与已确认; 每个新 token 后: 非回退模式或状态 (思考 / 工具调用状态机) 变化 → 全部确认, 否则确认到 "已生成 - backward_max_steps"; 结束时全部确认。可回退数 = 已生成 - 已确认。槽的 `n_gen` 是已生成数, 原来的 `n_out` 只表示已确认 (python 的 `qwen_next` 只读到它为止, 读取逻辑不用改); 非回退模式两者始终相同。输出 KV 的定期写盘只写到已确认的位置, 结束时的输出缓存点照常 (此时全部已确认)
- **输出转发**: 每次调用的输出发布后 bump 通道的 `oc` (futex), python 转发线程醒来读新输出 (`<lib>_ua_out`), 转成 `sampler_output` 发出或排队; 发 `request_user_action` 前先把已发布的输出转发完 (同一把锁), 保证顺序。通道另有 `ld` 标志: 绑定时清零, wasm 加载并重置输出 store 后才置 1, 之前转发线程读不到 (否则会读到同一槽上一个请求留下的输出)

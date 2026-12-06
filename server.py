#!/usr/bin/env python3
# OpenAI 兼容 chat completions 服务: 支持图片、system、函数调用 (tools, 它的存在与否是唯一开关)、temperature、seed、thinking 控制, 其余参数忽略
# cpu / npu: C++ 推理是单序列全局状态, 请求用全局锁串行处理, 并发请求在 python 排队等待而不报错 (npu 是昇腾双芯张量并行, 模型用 --st 指定, 不支持前缀缓存和自定义采样; 视觉塔有 CUDA 用 CUDA, 否则 CPU)
# cuda: 引擎模式, 最多 qwen.nseq() (--nseq, 默认 4) 个请求同时进行: 超出的在 python 按到达顺序排队; prefill 在 C++ 里按顺序逐个算, decode 所有序列每步一起算, 两者同时跑时按 SM 分区
# --type 选择后端 (qwen.LIBS), cuda 时视觉塔也在 GPU 上; 视觉塔输出按图片原始字节的 sha256 缓存在内存 (LRU)
import os, re, sys, io, json, time, uuid, codecs, fcntl, shlex, base64, random, ctypes, shutil, sqlite3, hashlib, argparse, threading, contextlib
from collections import OrderedDict, deque
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoImageProcessor, AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
import qwen
import qwen_tok
import wasm_sampler
import user_action

IMAGE_TOKEN = 248056
THINK_END = 248069
BW_MAX_LIMIT = 100 # backward_max_steps 的上限 (暂定)
SAMPLING = { # 官方推荐参数 (README Best Practices), 客户端只能覆盖 temperature
    True: dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0),
    False: dict(temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5),
}
EFFORT_MAP = {"low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh"} # OpenAI reasoning_effort -> 模板支持的取值
TOK_VER = "jtc.qwen35.v1_0" # 函数调用 raw_token_ids 的 tokenizer 版本标识 (版本一致才能直接用回传的 token 重建)
TPL_VER = "jtc.raw_xml.qwen35.v1_0" # raw_output 的模板层协议标识: [块内原文字符串, 是否尾随换行]
TPL_GLM = "jtc.one_name_then_paired_key_value_key_first.v1_0" # 也接受的协议 ([函数名, 参数名, 参数值, ...]): 信息完整, 可还原成本模板的 XML

G_args = None
G_imgproc = None # 图片预处理 (transformers 的 image processor); 分词全部用自己的 qwen_tok
G_vis = None
G_dev = "cpu" # 视觉塔所在的 torch device
G_img_cache = OrderedDict() # sha256 -> 该图的视觉输出 (n_tok, 5120) float32, 只在 G_lock 内访问
G_img_cache_bytes = 0
G_lock = threading.Lock() # cpu: 整个推理; cuda: 只用于视觉塔和图片缓存
G_queue_lock = threading.Lock()
G_waiting = 0
G_pool = None # cuda 的 SlotPool
G_cache_dir = None # 前缀缓存目录 (--cache-dir), None 表示不启用
G_cache_lock = None # 缓存目录锁文件的 fd, 进程生命周期内一直持有
G_tokdb = None # 输出 token 缓存 (sqlite3, 在缓存目录里): 文本的 sha256 -> 生成时的 token 序列; 进程内只打开一次, 所有线程共用
G_tokdb_lock = threading.Lock()


class BadRequest(Exception):
    pass


class SlotPool: # cuda 引擎的槽位: 最多 n 个请求同时进入 C++, 其余按到达顺序 (FIFO) 在这里等; 分配时按顺序发 ticket, C++ 按 ticket 顺序逐个 prefill
    def __init__(self, n):
        self.lock = threading.Lock()
        self.free = list(range(n))
        self.waiters = deque() # [Event, (槽, ticket)]
        self.ticket = 0

    def take(self, slot): # 锁内调用
        self.ticket += 1
        return slot, self.ticket - 1

    def acquire(self, rid): # 返回 (槽, ticket)
        with self.lock:
            if self.free and not self.waiters:
                return self.take(self.free.pop(0))
            w = [threading.Event(), None]
            self.waiters.append(w)
            log(f"⏳ {rid} 槽位已满, 排队等待, 前面 {len(self.waiters) - 1} 个请求")
        w[0].wait()
        return w[1]

    def release(self, slot):
        with self.lock:
            if not self.waiters:
                self.free.append(slot)
                return
            w = self.waiters.popleft()
            w[1] = self.take(slot)
            w[0].set()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def load_vision(hf_dir):
    cfg = AutoConfig.from_pretrained(hf_dir)
    vis = Qwen3_5VisionModel._from_config(cfg.vision_config, dtype=torch.float32)
    idx = json.load(open(os.path.join(hf_dir, "model.safetensors.index.json")))["weight_map"]
    sd = {}
    for shard in sorted({v for k, v in idx.items() if k.startswith("model.visual.")}):
        with safe_open(os.path.join(hf_dir, shard), "pt") as f:
            for k in f.keys():
                if k.startswith("model.visual."):
                    sd[k[len("model.visual."):]] = f.get_tensor(k).float()
    missing, unexpected = vis.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"❌ 视觉塔权重不匹配, missing={missing}, unexpected={unexpected}")
    return vis.eval().to(G_dev)


def load_image(url): # 只支持 base64 的 data URL (data:<类型>;base64,<数据>), 不支持链接, 不会因为图片产生网络请求; 返回 (RGB 图片, 原始字节的 sha256)
    head, sep, b64 = url.partition(",")
    if not head.startswith("data:") or not head.endswith(";base64") or not sep:
        raise BadRequest(f"图片只支持 base64 的 data URL (data:<类型>;base64,<数据>), 收到的开头是 {url[:64]!r}")
    try:
        data = base64.b64decode(b64, validate=True) # 严格解码: 有非 base64 字符直接报错, 不悄悄跳过
    except ValueError as e:
        raise BadRequest(f"图片的 base64 数据不合法: {e}")
    return Image.open(io.BytesIO(data)).convert("RGB"), hashlib.sha256(data).hexdigest()


REASONING = { # 与 chat_template.jinja 的 reasoning_instructions 相同 (medium 没有指令)
    "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
    "medium": None,
    "low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
}


def open_tokdb(d): # 输出 token 缓存: 表里每行是 (文本 utf-8 的 sha256, token 序列每个 3 字节小端), 不存类型 (思考和正文各存一行)
    global G_tokdb
    G_tokdb = sqlite3.connect(os.path.join(d, "output_tokens.sqlite3"), check_same_thread=False, isolation_level=None) # autocommit, 各线程用 G_tokdb_lock 串行
    G_tokdb.execute("CREATE TABLE IF NOT EXISTS output_tokens (key BLOB PRIMARY KEY, tokens BLOB NOT NULL) WITHOUT ROWID")


def tokdb_get(text): # 查到返回 token 列表, 否则 None; 没启用缓存时总是 None
    if G_tokdb is None:
        return None
    with G_tokdb_lock:
        r = G_tokdb.execute("SELECT tokens FROM output_tokens WHERE key = ?", (hashlib.sha256(text.encode("utf-8")).digest(),)).fetchone()
    return None if r is None else [int.from_bytes(r[0][i:i + 3], "little") for i in range(0, len(r[0]), 3)]


def tokdb_put(text, ids): # 已有同样的文本就覆盖
    with G_tokdb_lock:
        G_tokdb.execute("INSERT OR REPLACE INTO output_tokens (key, tokens) VALUES (?, ?)", (hashlib.sha256(text.encode("utf-8")).digest(), b"".join(t.to_bytes(3, "little") for t in ids)))


def save_output(dec, p): # 生成结束 (含客户端断开) 时把这次的输出存进输出 token 缓存: 开 thinking 时思考和正文各一行, 否则只有正文
    # 续写时被续的字段存 已提交部分 + 生成部分 拼接的整体 (key 是拼接后的文本, token 是 prompt 里续写段用的 + 生成的), 将来回传完整内容可以逐 token 还原
    if G_tokdb is None:
        return
    r_text, r_ids = dec.reasoning, dec.ids["reasoning_content"]
    c_text, c_ids = dec.content, dec.ids["content"]
    if p["cont"] == "reasoning":
        r_text, r_ids = p["cont_text"] + r_text, p["cont_ids"] + r_ids
    elif p["cont"] == "content":
        c_text, c_ids = p["cont_text"] + c_text, p["cont_ids"] + c_ids
    if dec.thinking:
        tokdb_put(r_text, r_ids)
    tokdb_put(c_text, c_ids)


def render_content(content, is_system): # 同模板的 render_content, 但不做 trim (正文原样): 返回片段列表, ("u", 字符串) 是正文, int 是控制 token id
    if isinstance(content, str):
        parts = [("u", content)]
    elif content is None:
        parts = []
    elif isinstance(content, list):
        parts = []
        for it in content:
            if it.get("type") == "image":
                if is_system:
                    raise BadRequest("System message cannot contain images.")
                parts += [qwen_tok.CTL["<|vision_start|>"], qwen_tok.CTL["<|image_pad|>"], qwen_tok.CTL["<|vision_end|>"]]
            else:
                parts.append(("u", it["text"])) # convert_messages 已保证是字符串
    else:
        raise BadRequest("Unexpected content type.")
    return parts


TOOLS_HEAD = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
INST_PRE = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
INST_MID = "\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n"
INST_IMP1 = "\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within "
INST_IMP2 = " XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>"


def tool_fn(tool): # OpenAI 的 {"type": "function", "function": {...}} 或直接函数对象 -> 函数对象 (取 schema 用; 渲染时模板用整个对象, 不解包)
    return tool["function"] if isinstance(tool.get("function"), dict) else tool


def tools_block(tools, ri, sys_content): # 开头的 tools 系统块 (与官方模板渲染逐字一致): reasoning 指令、tools 定义、格式指令、用户 system 内容合并为同一个 system 块
    # 工具 JSON 是整个对象 (含 type/function 外壳) 按插入顺序 json.dumps(ensure_ascii=False) (transformers 的 tojson); 指令里的 <tool_call> 结构 token 按 id 插入 (官方整段编码也会得到控制 token)
    C = qwen_tok.CTL
    seq = [C["<|im_start|>"], "system\n" + (ri + "\n\n" if ri is not None else "") + TOOLS_HEAD + "".join("\n" + json.dumps(t, ensure_ascii=False) for t in tools) + INST_PRE,
           C["<tool_call>"], INST_MID, C["</tool_call>"], INST_IMP1, C["<tool_call>"], C["</tool_call>"], INST_IMP2]
    if sys_content is not None: # 有 system 消息就拼 (不判断是否为空, 与非 tools 路径的处理一致)
        seq += ["\n\n"] + sys_content
    return seq + [C["<|im_end|>"], "\n"]


def tool_props(tools): # {函数名: {参数名: schema 类型}}, 生成侧参数值按它解析类型 (string / 未声明 -> 原样字符串, 其它 -> json.loads 失败则原样)
    out = {}
    for t in tools or []:
        f = tool_fn(t)
        params = f.get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        if isinstance(f.get("name"), str):
            out[f["name"]] = {k: v.get("type") if isinstance(v, dict) else None for k, v in (props if isinstance(props, dict) else {}).items()}
    return out


def ids_b64(ids): # token 序列 -> int24 小端 base64
    return base64.b64encode(b"".join(t.to_bytes(3, "little") for t in ids)).decode()


def b64_ids(s): # int24 小端 base64 -> token 列表, 不合法时 BadRequest
    try:
        b = base64.b64decode(s, validate=True)
    except (ValueError, TypeError) as e:
        raise BadRequest(f"raw_token_ids 的 base64 不合法: {e}")
    if len(b) % 3:
        raise BadRequest(f"raw_token_ids 解码后 {len(b)} 字节, 不是 3 的倍数 (int24 小端)")
    return [int.from_bytes(b[i:i + 3], "little") for i in range(0, len(b), 3)]


def xml_inner(name, pairs): # 函数名 + [k, v, k, v, ...] -> <tool_call> 块内的 XML 文本 (与官方模板一致)
    return f"\n<function={name}>\n" + "".join(f"<parameter={pairs[j]}>\n{pairs[j + 1]}\n</parameter>\n" for j in range(0, len(pairs), 2)) + "</function>\n"


def tool_call_seq(tc, last): # 历史 assistant 的一个 tool_call -> seq 片段: raw_token_ids (tokenizer_match_version 匹配) > raw_output (template_level_protocol 匹配) > name/arguments; 文本都不查输出 token 缓存
    # 调用间的分隔换行: raw_token_ids 整段自带, raw_xml 协议由 bool 指明, 其余按模板规则 (不是最后一个就补 "\n"); 正文与第一个调用之间不插分隔 (分隔在 content 原文里)
    C = qwen_tok.CTL
    if isinstance(tc.get("raw_token_ids"), str) and tc.get("tokenizer_match_version") == TOK_VER:
        return [("t", b64_ids(tc["raw_token_ids"]))] # 从 <tool_call> 到 </tool_call> 的完整原 token (含可选的尾随换行)
    raw, tpl = tc.get("raw_output"), tc.get("template_level_protocol")
    if isinstance(raw, list) and tpl == TPL_VER:
        if len(raw) != 2 or not isinstance(raw[0], str) or not isinstance(raw[1], bool):
            raise BadRequest("raw_output (jtc.raw_xml.qwen35.v1_0) 必须是 [块内原文字符串, 是否尾随换行]")
        return [C["<tool_call>"], raw[0], C["</tool_call>"]] + (["\n"] if raw[1] else [])
    if isinstance(raw, list) and tpl == TPL_GLM:
        if not raw or len(raw) % 2 == 0 or any(not isinstance(x, str) for x in raw):
            raise BadRequest("raw_output (one_name_then_paired_key_value_key_first) 必须是奇数个 (≥1) 字符串的列表 [函数名, 参数名, 参数值, ...]")
        return [C["<tool_call>"], xml_inner(raw[0], raw[1:]), C["</tool_call>"]] + ([] if last else ["\n"])
    f = tool_fn(tc)
    name = f.get("name")
    if not isinstance(name, str):
        raise BadRequest("tool_calls 的 function 必须有字符串 name (或提供 raw_output / raw_token_ids)")
    args = f.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError as e:
            raise BadRequest(f"tool_calls 的 arguments 不是合法 JSON: {e}")
    if not isinstance(args, (dict, type(None))):
        raise BadRequest("tool_calls 的 arguments 必须是 JSON 对象 (或其字符串)")
    pairs = []
    for k, v in (args or {}).items():
        pairs += [k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)] # 模板规则: string 原样, 其它 tojson
    return [C["<tool_call>"], xml_inner(name, pairs), C["</tool_call>"]] + ([] if last else ["\n"])


def check_tool_flow(msgs): # 带 tool_calls 的 assistant 后面必须紧跟数量相等、顺序一致的 tool 结果 (双方都有 id 时按位置比对); 不跟在 tool_calls 后面的游离 tool 消息块维持原有的宽松渲染
    for i, m in enumerate(msgs):
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        if not isinstance(m["tool_calls"], list):
            raise BadRequest("tool_calls 必须是列表")
        if i == len(msgs) - 1:
            raise BadRequest("最后一条消息是带 tool_calls 的 assistant: 函数调用不支持续写, 必须先回传全部调用结果")
        j = i + 1
        while j < len(msgs) and msgs[j]["role"] == "tool":
            j += 1
        n, want = j - (i + 1), m["tool_calls"]
        if n != len(want):
            raise BadRequest(f"第 {i + 1} 条消息 (assistant) 有 {len(want)} 个函数调用, 后面必须紧跟同样数量的 tool 结果 (收到 {n} 条)")
        for k in range(n):
            a, b = want[k].get("id"), msgs[i + 1 + k].get("tool_call_id")
            if isinstance(a, str) and isinstance(b, str) and a != b:
                raise BadRequest(f"第 {i + 2 + k} 条消息 (tool) 的 tool_call_id ({b}) 与调用顺序不符 (这个位置应是 {a})")


def parse_xml_call(inner, props): # <tool_call> 块内文本 -> (函数名, 参数 dict, 解析错误或 None): 一次性 best-effort, 永不报错; 名字/值原文不 strip (只摘参数值两侧模板结构的各一个换行)
    m = re.search(r"<function=([^>]*)>", inner)
    if m is None:
        return "__unparsed__", {}, "无法从 <tool_call> 块解析出 <function=函数名>, 原文在 raw_output 里"
    name = m.group(1)
    body = inner[m.end():]
    end = body.rfind("</function>")
    if end >= 0:
        body = body[:end]
    pr = props.get(name) or {}
    args = {}
    for pm in re.finditer(r"<parameter=([^>]*)>\n?(.*?)\n?</parameter>(?=\s*<parameter=|\s*$)", body, re.DOTALL): # 值的结束要求后面紧跟下一个参数或块尾 (带前瞻, 值里单独出现 </parameter> 不截断)
        k, v = pm.group(1), pm.group(2)
        if pr.get(k) not in (None, "string"): # 声明了非 string 类型才尝试解析, 失败保持字符串; 未声明的参数一律字符串
            try:
                v = json.loads(v)
            except ValueError:
                pass
        args[k] = v # 重复参数名后者覆盖前者 (JSON 对象装不下重复)
    return name, args, None


def parse_tool_calls(toks, props): # 生成的函数调用段 (从第一个 <tool_call> 起的全部 token) -> OpenAI tool_calls; 外壳由采样状态机保证, 块内文本 best-effort 解析, 永不报错
    # 每个调用带 4 个自定义 key: raw_output ([块内原文, 是否尾随换行]) + template_level_protocol, raw_token_ids (<tool_call> 到 </tool_call> 及可选尾随换行的完整 token, int24 小端 base64) + tokenizer_match_version
    C = qwen_tok.CTL
    TC, TCE = C["<tool_call>"], C["</tool_call>"]
    calls, span, i = [], None, 0
    while i < len(toks):
        t = toks[i]
        if span is None:
            if t == TC:
                span = [t]
            i += 1
            continue
        span.append(t)
        if t == TCE: # 一个调用完整结束 (长度上限截断的未完成调用直接丢弃); 后面的分隔换行归属本调用
            nl = i + 1 < len(toks) and toks[i + 1] == 198
            if nl:
                span.append(198)
                i += 1
            inner = b"".join(qwen_tok.token_bytes(x) for x in span[1:len(span) - (2 if nl else 1)]).decode("utf-8", "replace")
            name, args, err = parse_xml_call(inner, props)
            call = {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                    "raw_output": [inner, nl], "template_level_protocol": TPL_VER, "raw_token_ids": ids_b64(span), "tokenizer_match_version": TOK_VER}
            if err is not None:
                call["parse_error"] = err
            calls.append(call)
            span = None
        i += 1
    return calls


def build_tokens(msgs, enable_thinking, effort, grids, cont=None, cont_out=None, tools=None): # 按 chat_template.jinja 的结构直接拼 token, 但正文不 trim, 也不补模板为 trim 加的换行: 正文只用 qwen_tok.encode 按文本分词 (不可能产生控制 token), 控制 token 由这里按 id 插入; <|image_pad|> 按 grid 展开
    # 每段正文先查输出 token 缓存, 查到就直接用生成时的 token 序列 (不论在哪种消息里)
    # cont: 续写 ("content" / "reasoning", build_prompt 算好): 结尾的 assistant 轮不闭合、不加生成提示, 模型从提交的内容往后继续
    # cont_out: 续写时传入 dict, 返回被续字段的文本 (text) 和它在 prompt 里的 token (ids), 结束后与生成部分拼接存回输出 token 缓存
    if cont_out is None:
        cont_out = {}
    C = qwen_tok.CTL
    seq = [] # str: 结构文本, ("u", str): 正文, int: 控制 token
    if cont is not None: # 续写时忽略 enable_thinking: 是否有 reasoning 指令按结尾 assistant 是否有 reasoning_content 推断 (与产生该轮的请求一致)
        enable_thinking = isinstance(msgs[-1].get("reasoning_content"), str)
    ri = REASONING[effort if effort is not None else "xhigh"] if enable_thinking else None # None: 没有 reasoning 指令
    if tools: # tools 块与 reasoning 指令、用户 system 内容合并为开头同一个 system 块 (与官方模板一致)
        seq += tools_block(tools, ri, render_content(msgs[0]["content"], True) if msgs[0]["role"] == "system" else None)
    elif msgs[0]["role"] == "system": # 有 system 消息就有 system 块, 内容原样 (不判断是否为空)
        seq += [C["<|im_start|>"], "system\n" + (ri + "\n\n" if ri is not None else "")] + render_content(msgs[0]["content"], True) + [C["<|im_end|>"], "\n"]
    elif ri is not None:
        seq += [C["<|im_start|>"], "system\n" + ri, C["<|im_end|>"], "\n"]
    if not any(m["role"] == "user" for m in msgs): # 模板要求至少有一条 user 消息; 不按正文内容判断 (正文一律是普通文本)
        raise BadRequest("No user query found in messages.")
    for i, m in enumerate(msgs):
        c = render_content(m["content"], False)
        if m["role"] == "system":
            if i:
                raise BadRequest("System message must be at the beginning.")
        elif m["role"] == "user":
            seq += [C["<|im_start|>"], "user\n"] + c + [C["<|im_end|>"], "\n"]
        elif m["role"] == "assistant": # 还原成当时的生成提示 + 模型原样生成的内容 (本服务返回的 reasoning_content / content 都是原样的)
            rc = m.get("reasoning_content")
            if cont is not None and i == len(msgs) - 1: # 续写: 本轮不闭合, 从提交的内容往后继续生成; 格式同下面两种历史轮次, 只是截掉续写点之后的部分; 被续的字段合并成一个续写段 ("c")
                if cont == "content":
                    if any(not isinstance(x, tuple) for x in c):
                        raise BadRequest("续写的 assistant content 只支持文本")
                    cont_out["text"] = "".join(x[1] for x in c)
                    if isinstance(rc, str):
                        seq += [C["<|im_start|>"], "assistant\n", C["<think>"], "\n", ("u", rc), C["</think>"], ("c", cont_out["text"])]
                    else: # 没有 reasoning_content: 非思考轮次
                        seq += [C["<|im_start|>"], "assistant\n", C["<think>"], "\n\n", C["</think>"], "\n\n", ("c", cont_out["text"])]
                else:
                    cont_out["text"] = rc
                    seq += [C["<|im_start|>"], "assistant\n", C["<think>"], "\n", ("c", rc)]
            else:
                if isinstance(rc, str): # 有 reasoning_content (不管是否为空) 就是开 thinking 的轮次: 生成提示到思考开始 token + "\n", 之后 (含思考结束 token 前后的换行) 都是模型生成的
                    seq += [C["<|im_start|>"], "assistant\n", C["<think>"], "\n", ("u", rc), C["</think>"]] + c
                else: # 没有 reasoning_content 字段: 不开 thinking 的轮次, 生成提示是 思考开始 "\n\n" 思考结束 "\n\n", 之后是正文
                    seq += [C["<|im_start|>"], "assistant\n", C["<think>"], "\n\n", C["</think>"], "\n\n"] + c
                tcl = m.get("tool_calls") or []
                for j, tc in enumerate(tcl): # 函数调用紧跟正文 (正文与第一个调用间不插分隔, 分隔在 content 原文里), 按 tool_call_seq 的优先级重建
                    seq += tool_call_seq(tc, j == len(tcl) - 1)
                seq += [C["<|im_end|>"], "\n"]
        elif m["role"] == "tool":
            if i and msgs[i - 1]["role"] != "tool":
                seq += [C["<|im_start|>"], "user"]
            seq += ["\n", C["<tool_response>"], "\n"] + [x[1] if isinstance(x, tuple) else x for x in c] + ["\n", C["</tool_response>"]] # 结果文本不查输出 token 缓存 (纯结构文本分词)
            if i == len(msgs) - 1 or msgs[i + 1]["role"] != "tool":
                seq += [C["<|im_end|>"], "\n"]
        else:
            raise BadRequest("Unexpected message role.")
    if cont is None:
        seq += [C["<|im_start|>"], "assistant\n", C["<think>"]] + (["\n\n", C["</think>"], "\n\n"] if not enable_thinking else ["\n"])
    ids, buf, gi, merge = [], [], 0, G_imgproc.merge_size ** 2
    for x in seq + [None]:
        if isinstance(x, str):
            buf.append(x)
            continue
        if isinstance(x, tuple): # 正文: 输出 token 缓存里有就用存下的 token 序列 (之前的文本先单独分词); 没有就和两边的结构文本一起整段分词
            if x[0] == "t": # 函数调用的 raw_token_ids 段: 原样拼接, 不查输出 token 缓存
                ids += qwen_tok.encode("".join(buf)) + x[1]
                buf = []
                continue
            hit = tokdb_get(x[1])
            if x[0] == "c": # 续写段: 一定在开头切开单独分词 (与生成时的边界一致, 缓存里有就用生成时的 token), 记进 cont_out
                cont_out["ids"] = hit if hit is not None else qwen_tok.encode(x[1])
                ids += qwen_tok.encode("".join(buf)) + cont_out["ids"]
                buf = []
                continue
            if hit is None:
                buf.append(x[1])
                continue
            ids += qwen_tok.encode("".join(buf)) + hit
            buf = []
            continue
        ids += qwen_tok.encode("".join(buf)) # 两个控制 token 之间的文本整段分词 (与官方在 added token 处切开后各段分词相同)
        buf = []
        if x is None:
            break
        if x != IMAGE_TOKEN:
            ids.append(x)
            continue
        if gi >= len(grids):
            raise BadRequest("图片占位多于图片数")
        ids += [IMAGE_TOKEN] * (int(np.prod(grids[gi])) // merge)
        gi += 1
    if gi != len(grids):
        raise BadRequest(f"图片数 {len(grids)} 与图片占位数 {gi} 不一致")
    return ids


def convert_messages(messages): # OpenAI 格式 -> chat 模板格式, 图片和 sha256 单独取出
    out, images, hashes = [], [], []
    for m in messages:
        role = "system" if m.get("role") == "developer" else m.get("role")
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if p.get("type") == "text":
                    if not isinstance(p.get("text"), str):
                        raise BadRequest("text 类型的 content 必须有字符串 text 字段")
                    parts.append({"type": "text", "text": p["text"]})
                elif p.get("type") == "image_url":
                    iu = p.get("image_url")
                    url = iu if isinstance(iu, str) else (iu.get("url") if isinstance(iu, dict) else None)
                    if not isinstance(url, str):
                        raise BadRequest("image_url 必须是字符串或带字符串 url 字段的对象")
                    img, h = load_image(url)
                    images.append(img)
                    hashes.append(h)
                    parts.append({"type": "image"})
                else:
                    raise BadRequest(f"不支持的 content 类型: {p.get('type')}")
            content = parts
        msg = {"role": role, "content": content}
        if isinstance(m.get("reasoning_content"), str):
            msg["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"): # 空列表等同没有
            msg["tool_calls"] = m["tool_calls"]
        if "tool_call_id" in m:
            msg["tool_call_id"] = m["tool_call_id"]
        out.append(msg)
    return out, images, hashes


def lock_holder(path): # 从 /proc/locks 按 inode 找持有 flock 的进程, 返回 "pid N, 命令 ..." 或找不到的说明
    st = os.stat(path)
    dev = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    pids = [l.split()[4] for l in open("/proc/locks") if " FLOCK " in l and l.split()[5] == dev] # 格式: 序号: FLOCK ADVISORY WRITE pid 主:次:inode 起 止
    if not pids:
        return "在 /proc/locks 里找不到持有者"
    out = []
    for pid in pids:
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
            out.append(f"pid {pid}, 命令 {shlex.join(x.decode(errors='replace') for x in cmd if x)}")
        except OSError:
            out.append(f"pid {pid} (找不到该进程, 可能在其他 pid 命名空间)")
    return "; ".join(out)


def open_cache_dir(d): # 前缀缓存目录: 必须是 (不存在且上级存在) / 空目录 / 有 cache.lock (空文件, 只用来 flock) 的目录之一, 否则退出; 加文件锁, 已被占用时打印占用者并退出
    global G_cache_lock
    d = os.path.abspath(d)
    lock = os.path.join(d, "cache.lock")
    if not os.path.exists(d):
        if not os.path.isdir(os.path.dirname(d)):
            log(f"❌ 缓存目录 {d} 的上级目录不存在")
            os._exit(1)
        os.mkdir(d)
    elif not os.path.isdir(d) or (os.listdir(d) and not os.path.isfile(lock)):
        log(f"❌ 缓存目录 {d} 不是空目录, 也没有 cache.lock, 不是本程序的缓存目录, 拒绝使用")
        os._exit(1)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f"❌ 缓存目录 {d} 已被其他进程占用: {lock_holder(lock)}")
        os._exit(1)
    G_cache_lock = fd
    shutil.rmtree(os.path.join(d, "tmp"), ignore_errors=True) # 上次进程没写完的输出缓存
    os.mkdir(os.path.join(d, "tmp"))
    return d


def thinking_options(body): # 返回 (enable_thinking, reasoning_effort)
    ctk = body.get("chat_template_kwargs") or {}
    enable = body.get("enable_thinking", ctk.get("enable_thinking", True))
    effort = body.get("reasoning_effort", ctk.get("reasoning_effort"))
    if effort in ("none", "minimal"):
        return False, None
    if effort is not None and effort not in EFFORT_MAP:
        raise BadRequest(f"不支持的 reasoning_effort: {effort}")
    if not isinstance(enable, bool):
        raise BadRequest("enable_thinking 必须是 true / false")
    return enable, (EFFORT_MAP[effort] if effort is not None else None)


def rope_positions(ids, grids): # 与 HF Qwen3_5Model.get_rope_index 一致 (只处理图片)
    n = len(ids)
    pos = np.zeros((n, 3), dtype=np.int32) # (n, 3) t/h/w
    cur, i, gi = 0, 0, 0
    while i < n:
        if ids[i] != IMAGE_TOKEN:
            pos[i] = cur
            cur += 1
            i += 1
            continue
        t, h, w = grids[gi]
        gi += 1
        lh, lw = h // 2, w // 2 # spatial_merge_size = 2
        cnt = t * lh * lw
        tt, hh, ww = np.meshgrid(np.arange(t), np.arange(lh), np.arange(lw), indexing="ij") # 各 (t, lh, lw)
        pos[i:i + cnt, 0] = tt.ravel() + cur
        pos[i:i + cnt, 1] = hh.ravel() + cur
        pos[i:i + cnt, 2] = ww.ravel() + cur
        cur += max(lh, lw)
        i += cnt
    return pos


def build_prompt(body): # 锁外执行: 解析消息、下载图片、拼 token (build_tokens)、图片预处理
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages 不能为空")
    msgs, images, hashes = convert_messages(messages)
    tools = body.get("tools") # tools 的存在与否是函数调用的唯一开关 (tool_choice 等一律忽略); 带了就必须是非空列表
    if tools is not None and (not isinstance(tools, list) or not tools or any(not isinstance(t, dict) for t in tools)):
        raise BadRequest("tools 必须是非空的对象列表 (不需要函数调用就不要带这个 key)")
    check_tool_flow(msgs)
    enable_thinking, effort = thinking_options(body)
    cont = None # 续写: 最后一条是 assistant 就一定是续写, 有 content (含空串) 从正文继续, 否则有 reasoning_content (含空串) 在思考内继续; 此时 enable_thinking 被忽略 (全貌由提交内容确定)
    if msgs[-1]["role"] == "assistant":
        if msgs[-1]["content"] is not None:
            cont = "content"
        elif "reasoning_content" in msgs[-1]:
            cont = "reasoning"
        else:
            raise BadRequest("最后一条 assistant 消息没有 content 也没有 reasoning_content, 无法续写")
        enable_thinking = cont == "reasoning" # is_thinking: 正文续写已过思考, 思考内续写从思考中继续
    out = None
    if images:
        size = {"longest_edge": G_args.max_image_pixels, "shortest_edge": 65536} if G_args.max_image_pixels > 0 else None
        out = G_imgproc(images=images, return_tensors="pt", **({"size": size} if size else {})) # pixel_values (patch 总数, 1536), image_grid_thw (n_img, 3)
    cont_out = {}
    ids = build_tokens(msgs, enable_thinking, effort, out["image_grid_thw"].tolist() if images else [], cont, cont_out, tools)
    temp = body.get("temperature")
    sp = dict(SAMPLING[enable_thinking])
    if temp is not None:
        if not isinstance(temp, (int, float)) or temp < 0:
            raise BadRequest("temperature 必须是非负数")
        sp["temperature"] = float(temp)
    seed = body.get("seed")
    if seed is not None and not isinstance(seed, int):
        raise BadRequest("seed 必须是整数")
    cache = qwen.cache_plan(ids, list(zip(hashes, out["image_grid_thw"].tolist() if images else []))) if G_cache_dir is not None else None
    so = body.get("stream_options")
    wasm, wasm_data = None, None
    sopt = body.get("sample_options") # 自定义采样的选项; enable_user_action: 允许 sample 里调用 get_user_action (经 websocket 让客户端参与, 见 user_action.py)
    if sopt is not None and not isinstance(sopt, dict):
        raise BadRequest("sample_options 必须是对象")
    ua, back = (sopt or {}).get("enable_user_action", False), (sopt or {}).get("enable_backward", False) # enable_backward: sample 返回 -n 表示回退 n 个 (openai 只发已确认的 token, 自定义输出改经 websocket 发)
    for k, v in (("enable_user_action", ua), ("enable_backward", back)):
        if not isinstance(v, bool):
            raise BadRequest(f"sample_options.{k} 必须是 true / false")
        if v and body.get("sampler_cpp") is None:
            raise BadRequest(f"sample_options.{k} 只能和 sampler_cpp 一起用")
    bw_max = (sopt or {}).get("backward_max_steps") # 回退模式必填: 最多回退的 token 数 [1, BW_MAX_LIMIT], 也是确认的滞后量
    if back and (bw_max is None or isinstance(bw_max, bool) or not isinstance(bw_max, int) or not 1 <= bw_max <= BW_MAX_LIMIT):
        raise BadRequest(f"开了 sample_options.enable_backward 时必须给 sample_options.backward_max_steps (整数, 1 ~ {BW_MAX_LIMIT}), 当前 {bw_max!r}")
    if not back and bw_max is not None:
        raise BadRequest("sample_options.backward_max_steps 只能和 enable_backward 一起用")
    if body.get("sampler_cpp") is not None: # 自定义采样: C++ 源码 (接口见 wasm_sampler/prelude.h), 服务端编译成 wasm (有缓存), 代替内置采样; sampler_data: 交给 sampler_init 的二进制 (base64)
        if G_args.type != "cuda":
            raise BadRequest("自定义采样 (sampler_cpp) 只有 cuda 后端支持")
        sd = body.get("sampler_data")
        if sd is not None:
            if not isinstance(sd, str):
                raise BadRequest("sampler_data 必须是 base64 字符串")
            try:
                wasm_data = base64.b64decode(sd, validate=True)
            except ValueError as e:
                raise BadRequest(f"sampler_data 的 base64 不合法: {e}")
            if len(wasm_data) > wasm_sampler.MAX_DATA:
                raise BadRequest(f"sampler_data 解码后 {len(wasm_data)} 字节, 超过上限 {wasm_sampler.MAX_DATA}")
        t0 = time.time()
        try:
            wasm = wasm_sampler.compile(body["sampler_cpp"], ua)
        except wasm_sampler.CompileError as e:
            raise BadRequest(f"自定义采样编译失败: {e}")
        log(f"ℹ️ 自定义采样模块 {len(wasm)} 字节, 编译 (或读缓存) {time.time() - t0:.2f}s, sampler_data {len(wasm_data) if wasm_data else 0} 字节")
    elif body.get("sampler_data") is not None:
        raise BadRequest("sampler_data 只能和 sampler_cpp 一起用")
    return {"ids": ids, "out": out, "hashes": hashes, "thinking": enable_thinking, "cont": cont, "cont_text": cont_out.get("text", ""), "cont_ids": cont_out.get("ids", []),
            "tools": tools is not None, "tool_props": tool_props(tools),
            "sampling": sp, "seed": seed, "n_images": len(images), "cache": cache, "cache_stats": (0, 0, 0, 0),
            "include_usage": bool(isinstance(so, dict) and so.get("include_usage")), "wasm": wasm, "wasm_data": wasm_data, "user_action": ua, "backward": back, "bw_max": bw_max or 0, "wout": wasm is not None and not back}


def make_usage(p, n_out): # OpenAI 格式的 usage; 有的字段用 OpenAI 的名字 (cached_tokens), 其余是前缀缓存的统计, 所有字段始终存在
    hit, kv_in, st_in, st_out = p["cache_stats"]
    n_in = len(p["ids"])
    return {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out,
            "prompt_tokens_details": {"cached_tokens": hit, "uncached_tokens": n_in - hit, "cache_written_tokens": kv_in, "cache_written_states": st_in},
            "completion_tokens_details": {"cache_written_states": st_out}}


def vision_embeds(p): # 锁内执行: 命中缓存的图片直接取, 其余图片一起过视觉塔, 返回 (所有图片 token 数, 5120) 和命中数
    global G_img_cache_bytes
    grids = p["out"]["image_grid_thw"] # (n_img, 3) t/h/w (patch 数)
    pv = p["out"]["pixel_values"] # (所有图片 patch 总数, 1536), 按图片顺序拼接
    offs = np.cumsum([0] + grids.prod(-1).tolist()) # 每张图 patch 的起止位置
    embs = [G_img_cache.get(h) for h in p["hashes"]]
    for h, e in zip(p["hashes"], embs):
        if e is not None:
            G_img_cache.move_to_end(h)
    miss = [i for i, e in enumerate(embs) if e is None]
    if miss:
        with torch.no_grad():
            pv_m = torch.cat([pv[offs[i]:offs[i + 1]] for i in miss]).to(G_dev) # (未命中 patch 数, 1536)
            out = G_vis(pv_m, grid_thw=grids[miss].to(G_dev)).pooler_output.float().cpu().numpy() # (未命中图片 token 数, 5120), spatial_merge 后每 4 个 patch 一个 token
        cnt = np.cumsum([0] + [int(grids[i].prod()) // 4 for i in miss])
        for j, i in enumerate(miss):
            e = out[cnt[j]:cnt[j + 1]].copy() # (该图 token 数, 5120)
            embs[i] = e
            if p["hashes"][i] in G_img_cache or e.nbytes > G_args.image_cache_mb << 20:
                continue
            G_img_cache[p["hashes"][i]] = e
            G_img_cache_bytes += e.nbytes
            while G_img_cache_bytes > G_args.image_cache_mb << 20:
                G_img_cache_bytes -= G_img_cache.popitem(last=False)[1].nbytes
    return np.concatenate(embs), len(p["hashes"]) - len(miss)


def run_vision(p): # 锁内执行: 视觉塔前向 (带缓存), 生成图片 token 的 embedding (只含图片位置, 按顺序) / mask / 3D 位置
    if p["out"] is None:
        return None, None, None
    ids = p["ids"]
    t0 = time.time()
    emb, hit = vision_embeds(p)
    mask = (np.array(ids) == IMAGE_TOKEN).astype(np.uint8) # (n,)
    log(f"ℹ️ 视觉塔 {p['n_images']} 张图 (缓存命中 {hit}), {int(mask.sum())} 个图片 token, {time.time() - t0:.2f}s, 缓存 {len(G_img_cache)} 张 {G_img_cache_bytes / 1048576:.0f}MB")
    if int(mask.sum()) != emb.shape[0]:
        raise RuntimeError(f"❌ 图片 token 数 {int(mask.sum())} 与视觉输出 {emb.shape[0]} 不一致")
    pos3 = rope_positions(ids, p["out"]["image_grid_thw"].tolist()) # (n, 3)
    return np.ascontiguousarray(emb, dtype=np.float32), mask, pos3 # emb: (图片 token 数, 5120)


def generate_engine(p): # cuda 引擎模式的生成器: 视觉塔 (G_lock 内) -> 等槽位 (python FIFO) -> prefill (C++ 里 FIFO) -> 逐个返回 token; 中途关闭 (客户端断开) 时取消
    with G_lock:
        embd, mask, pos3 = run_vision(p)
    seed = p["seed"] if p["seed"] is not None else random.getrandbits(63)
    args = qwen.engine_args(p["ids"], embd, mask, pos3, seed=seed, max_new=G_args.ctx - len(p["ids"]), cache=p["cache"], wasm=p["wasm"], wasm_data=p["wasm_data"], tools=p["tools"], thinking=p["thinking"], **p["sampling"]) # 拿到槽位前准备好, 之后不能再出错
    slot, ticket = G_pool.acquire(p["rid"])
    buf = (ctypes.c_int * 256)()
    wbuf = ctypes.create_string_buffer(4 << 20) if p["wout"] else None # 自定义输出的取数缓冲 (单次 ≤ 4MB)
    started, done = False, False
    ua = p.get("ua")
    try:
        t0 = time.time()
        if ua is not None: # 用户交互: 生成期间绑定该槽的通道 (槽释放之前解绑)
            ua.bind(slot)
        qwen.engine_prefill(slot, ticket, args)
        started = True
        if p["wout"]:
            p["wasm_init_out"] = qwen.engine_wasm_out(slot, 0, wbuf) # sampler_init 的输出 (加载失败时为 None, 此时也没有任何 token)
        t1, n = time.time(), 0
        log(f"ℹ️ {p['rid']} 槽 {slot}: 拿到槽位到第一个 token {t1 - t0:.2f}s (含等待前面的 prefill)")
        while True:
            toks = qwen.engine_next(slot, buf)
            if not toks:
                break
            for tok in toks:
                n += 1
                yield tok, qwen.engine_wasm_out(slot, n, wbuf) if p["wout"] else None # 第 i 个 token 是第 i+1 次调用
        done = True
        p["cache_stats"] = qwen.engine_cache_stats(slot) # 此时缓存已全部写完, 槽还没释放
        log(f"ℹ️ {p['rid']} 槽 {slot}: 生成 {n} tokens, decode {time.time() - t1:.2f}s, {max(n - 1, 0) / max(time.time() - t1, 1e-9):.2f} tok/s, 缓存 (命中 / 写入 KV / 输入 state / 输出 state) {p['cache_stats']}")
        if ua is not None and ua.reason: # websocket / openai 连接关闭导致的取消
            raise BadRequest(f"{ua.reason} (已生成 {n} 个 token)")
        err = qwen.engine_error(slot)
        if err is not None:
            raise BadRequest(f"自定义采样出错 (已生成 {n} 个 token): {err}")
    finally:
        if started and not done:
            qwen.engine_cancel(slot)
            while qwen.engine_next(slot, buf): # 读到结束, 之后槽才能复用
                pass
        if ua is not None:
            ua.unbind()
        G_pool.release(slot)


def generate_tokens(p): # 生成器, 逐个返回 (token id, 自定义采样输出 bytes 或 None); cpu 在锁内执行, cuda 走引擎模式
    if len(p["ids"]) >= G_args.ctx:
        raise BadRequest(f"prompt 长度 {len(p['ids'])} 超出上下文 {G_args.ctx}")
    if G_args.type == "cuda":
        yield from generate_engine(p)
        return
    embd, mask, pos3 = run_vision(p)
    qwen.reset()
    qwen.seed(p["seed"] if p["seed"] is not None else random.getrandbits(63))
    for tok in qwen.generate(p["ids"], G_args.ctx - len(p["ids"]), embd=embd, embd_mask=mask, pos3=pos3, cache=p["cache"], tools=p["tools"], thinking=p["thinking"], **p["sampling"]):
        yield tok, None
    if p["cache"] is not None:
        p["cache_stats"] = qwen.cache_stats() # 缓存已全部写完


class Decoder: # 增量解码 (按字节, 标准库 utf-8 增量解码器), 遇到 </think> 切换到正文; 文本原样, 不去掉任何字符
    def __init__(self, thinking):
        self.thinking = thinking
        self.in_reasoning = thinking
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace") # 多字节字符不完整时暂缓, 非法字节换成 U+FFFD (与 HF 解码相同)
        self.reasoning = ""
        self.content = ""
        self.ids = {"reasoning_content": [], "content": []} # 每个字段生成的 token (不含划分两段的思考结束 token 和停止 token), 存进输出 token 缓存
        self.tool_toks = [] # 函数调用段的全部 token (从第一个 <tool_call> 起, 不含最后的停止 token); 不进上面的文本和 ids (不进输出 token 缓存)

    def add(self, field, new):
        if field == "reasoning_content":
            self.reasoning += new
        else:
            self.content += new
        return field, new

    def push(self, tok): # 返回 (字段名, 新增文本): 每个 token 都返回一次, 没有新增文本 (</think>、停止 token、字符还不完整) 时是空串; 函数调用段的 token 一律返回空串 (流式借此保活)
        if not self.tool_toks and tok == qwen_tok.CTL["<tool_call>"]: # 进入函数调用段 (状态机保证此时思考已结束): 正文还不完整的字节先吐出来
            self.tool_toks.append(tok)
            new = self.dec.decode(b"", final=True)
            self.dec.reset()
            return self.add("content", new)
        if self.tool_toks:
            if tok not in qwen.EOS_IDS:
                self.tool_toks.append(tok)
            return "content", ""
        field = "reasoning_content" if self.in_reasoning else "content"
        if tok in qwen.EOS_IDS or (self.in_reasoning and tok == THINK_END): # 停止 token / </think> 本身不进文本, 之前还不完整的字节吐出来 (U+FFFD), 不丢
            new = self.dec.decode(b"", final=True)
            self.dec.reset()
            self.in_reasoning = self.in_reasoning and tok != THINK_END
            return self.add(field, new)
        self.ids[field].append(tok)
        return self.add(field, self.dec.decode(qwen_tok.token_bytes(tok)))

    def finish(self): # 输出没有以停止 token 结束 (长度上限) 时, 剩下不完整的字节; 返回 (字段名, 文本)
        return self.add("reasoning_content" if self.in_reasoning else "content", self.dec.decode(b"", final=True))


class Handler(BaseHTTPRequestHandler):
    hdr_sent = False # 非流式的用户交互请求一开始就回了响应头 (要带 sampler-ws-url), 之后 send_json 只写正文

    def log_message(self, fmt, *args):
        pass

    def send_json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        if not self.hdr_sent: # 已经回过响应头时 (状态码已是 200) 只写正文
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
        self.wfile.write(data)

    def send_error_json(self, code, msg):
        self.send_json(code, {"error": {"message": msg, "type": "invalid_request_error" if code == 400 else "server_error"}})

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self.send_json(200, {"object": "list", "data": [{"id": G_args.model_name, "object": "model", "created": int(time.time()), "owned_by": "local"}]})
            return
        if self.path.rstrip("/") == "/health":
            self.send_json(200, {"status": "ok"})
            return
        if self.path.startswith("/sampler_ws/") and user_action.ws_handle(self, self.path[len("/sampler_ws/"):]): # 用户交互的 websocket, 连接期间一直在这里
            return
        self.send_error_json(404, f"未知路径 {self.path}")

    def do_POST(self):
        global G_waiting
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self.send_error_json(404, f"未知路径 {self.path}")
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            p = build_prompt(body)
        except (BadRequest, json.JSONDecodeError) as e:
            self.send_error_json(400, str(e))
            return
        except Exception as e:
            log(f"❌ 预处理失败: {e!r}")
            self.send_error_json(400, f"请求处理失败: {e}")
            return
        stream = bool(body.get("stream"))
        rid = f"chatcmpl-{uuid.uuid4().hex}"
        p["rid"] = rid[-8:]
        with G_queue_lock:
            G_waiting += 1
            ahead = G_waiting - 1
        if ahead > 0 and G_args.type != "cuda": # cuda 的排队在 SlotPool 里打印
            log(f"⏳ {rid[-8:]} 排队等待, 前面 {ahead} 个请求")
        ua = None
        if p["user_action"] or p["backward"]: # 用户交互 / 回退: 响应头一开始就带 websocket 地址 (非流式也提前回头, 之后出错也只能是 200 + error 正文)
            ua = p["ua"] = user_action.Session(self.headers.get("Host") or "%s:%d" % self.connection.getsockname()[:2], p["user_action"], p["backward"], p["bw_max"])
        if stream or ua: # 先回响应头, 客户端排队期间也不会超时报错
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8" if stream else "application/json; charset=utf-8")
            if stream:
                self.send_header("Cache-Control", "no-cache")
            if ua:
                self.send_header("sampler-ws-url", ua.url)
            self.end_headers()
            self.hdr_sent = not stream
            if ua:
                ua.watch(self.connection)
        try:
            with G_lock if G_args.type != "cuda" else contextlib.nullcontext():
                log(f"ℹ️ {rid[-8:]} 开始: prompt {len(p['ids'])} tokens, 图片 {p['n_images']}, thinking={p['thinking']}{', 续写 ' + p['cont'] if p['cont'] else ''}{f', tools {len(p['tool_props'])}' if p['tools'] else ''}, {'自定义采样 (wasm)' if p['wasm'] else p['sampling']}, seed={p['seed']}")
                if stream:
                    self.handle_stream(p, rid)
                else:
                    self.handle_normal(p, rid)
        except BadRequest as e:
            if ua and ua.reason: # 用户交互已取消: 两个连接都已被关闭, 不再写回
                log(f"⚠️ {rid[-8:]} {e}")
            elif stream:
                self.write_sse({"error": {"message": str(e), "type": "invalid_request_error"}})
            else:
                self.send_error_json(400, str(e))
        except (BrokenPipeError, ConnectionResetError):
            log(f"⚠️ {rid[-8:]} 客户端断开, 停止生成")
            if ua: # 用户交互: openai 连接发送失败也是取消, 关闭 websocket
                ua.cancel("openai 连接发送失败, 请求取消")
        except Exception as e:
            log(f"❌ {rid[-8:]} 推理失败: {e!r}")
            if not stream and not (ua and ua.reason): # 用户交互已取消时连接已被关闭, 不再写回
                self.send_error_json(500, f"推理失败: {e}")
        finally:
            if ua:
                ua.end()
            with G_queue_lock:
                G_waiting -= 1

    def write_sse(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
        self.wfile.flush()

    def handle_normal(self, p, rid):
        dec = Decoder(p["thinking"])
        n_out, last, souts = 0, None, []
        for tok, sout in generate_tokens(p):
            n_out += 1
            last = tok
            dec.push(tok)
            if p["wout"]:
                souts.append(base64.b64encode(sout or b"").decode())
        dec.finish()
        save_output(dec, p)
        calls = parse_tool_calls(dec.tool_toks, p["tool_props"]) if dec.tool_toks else []
        msg = {"role": "assistant", "content": dec.content}
        if calls:
            msg["tool_calls"] = calls
        if p["thinking"]:
            msg["reasoning_content"] = dec.reasoning
        resp = {
            "id": rid, "object": "chat.completion", "created": int(time.time()), "model": G_args.model_name,
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else ("stop" if last in qwen.EOS_IDS else "length")}],
            "usage": make_usage(p, n_out),
        }
        if p["wout"]: # 自定义采样的输出: init 一条 + 每 token 一条 (base64, 没写就是空串)
            resp["sampler_init_output"] = base64.b64encode(p.get("wasm_init_out") or b"").decode()
            resp["sampler_outputs"] = souts
        self.send_json(200, resp)

    def handle_stream(self, p, rid):
        base = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()), "model": G_args.model_name}
        self.write_sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
        dec = Decoder(p["thinking"])
        last, n_out = None, 0
        gen = generate_tokens(p)
        try:
            for tok, sout in gen: # 每个输出 token (含停止 token) 发一次, 没有新增文本时发空串
                last = tok
                n_out += 1
                field, new = dec.push(tok)
                chunk = {**base, "choices": [{"index": 0, "delta": {field: new}, "finish_reason": None}]}
                if p["wout"]: # 自定义采样的输出 (base64, 没写就是空串); init 的输出挂在第一个 token 上 (不人造多余的消息)
                    chunk["sampler_output"] = base64.b64encode(sout or b"").decode()
                    if n_out == 1:
                        chunk["sampler_init_output"] = base64.b64encode(p.get("wasm_init_out") or b"").decode()
                self.write_sse(chunk)
        finally:
            gen.close() # 客户端断开时也会走到这里, 结束生成并释放锁
            field, rest = dec.finish()
            save_output(dec, p) # 客户端断开时也存 (客户端可能保留了已收到的部分)
        calls = parse_tool_calls(dec.tool_toks, p["tool_props"]) if dec.tool_toks else []
        if calls: # 函数调用不逐 token 流式 (段内每个 token 已发过空串保活), 攒完整后一次性发
            self.write_sse({**base, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": k, **c} for k, c in enumerate(calls)]}, "finish_reason": None}]})
        fin = {**base, "choices": [{"index": 0, "delta": {field: rest}, "finish_reason": "tool_calls" if calls else ("stop" if last in qwen.EOS_IDS else "length")}]} # rest: 截断时剩下的不完整字节 (U+FFFD), 一般为空串
        if p["include_usage"]: # OpenAI: stream_options.include_usage 时在 [DONE] 前单独发一个 choices 为空、带 usage 的 chunk
            self.write_sse(fin)
            self.write_sse({**base, "choices": [], "usage": make_usage(p, n_out)})
        else: # 没要求时附在最后一个 chunk 上 (不会让只读 choices[0] 的客户端出错)
            self.write_sse({**fin, "usage": make_usage(p, n_out)})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main():
    global G_args, G_imgproc, G_vis, G_dev, G_pool, G_cache_dir
    p = argparse.ArgumentParser(description="Qwen3.8-27B OpenAI 兼容服务")
    p.add_argument("--gguf", default=None, help="Q4_K_M GGUF 路径 (cpu / cuda 后端必填)")
    p.add_argument("--st", default=None, help="RedHatAI INT4 的 model.safetensors 路径 (npu 后端必填; 运行前需 source CANN 的 set_env.sh)")
    p.add_argument("--hf-dir", required=True, help="官方 HF 仓库目录: tokenizer/processor 配置 + 含 model.visual.* 的 safetensors 分片")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000, help="0 表示由系统自动分配, 实际端口见启动完成的日志")
    p.add_argument("--type", default="cpu", choices=list(qwen.LIBS), help="推理后端; cuda 时文本主干和视觉塔都在 GPU 上; npu 时主干在昇腾 NPU (双芯), 视觉塔在 CUDA (可用时) 或 CPU")
    p.add_argument("--threads", type=int, default=16, help="cpu 后端的推理线程数, 以及 torch (CPU 上的视觉塔、预处理) 的线程数")
    p.add_argument("--device", type=int, default=0, help="cuda 的 GPU 编号 / npu 的 NPU 编号 (用 device 和 device+1 两颗)")
    p.add_argument("--ctx", type=int, default=None, help="最大上下文 (prompt + 输出), 默认 cpu 32768, cuda / npu 262144; cuda 是每个槽的上下文, 启动时分配全部槽的 KV")
    p.add_argument("--nseq", type=int, default=4, help="cuda: 槽数 (最多同时进行的请求数, 1 ~ 4, 更多的排队), 每个槽都按 --ctx 预分配 KV (262144 时约 8.65GB / 槽)")
    p.add_argument("--dec-ratio", type=float, default=0.31, help="cuda: prefill 和 decode 同时运行时 decode 分区占的 SM 比例 (其余给 prefill), 取最近的可用值 (偶数个, 两边都至少 8 个), 本卡 156 SM 时 0.31 为 48 个")
    p.add_argument("--max-image-pixels", type=int, default=16777216, help="单张图片最大像素数 (约每 1024 像素 1 个 token), 默认与官方 preprocessor_config 相同 (16777216), 0 也表示用官方配置")
    p.add_argument("--model-name", default="qwen3.8-27b", help="模型名前缀, 对外返回的名称是 {model-name}-{type}; 请求里的 model 不校验")
    p.add_argument("--image-cache-mb", type=int, default=4096, help="视觉塔输出缓存上限 (MB, 只在内存, LRU 淘汰), 0 表示不缓存")
    p.add_argument("--cache-dir", default=None, help=f"前缀缓存 (磁盘) 目录, 不指定则不启用; 支持的后端 {list(qwen.CACHE_BACKENDS)}; 通过 router 启动时由 router 传入 <router 的 --cache-dir>/<type>")
    p.add_argument("--cache-threads", type=int, default=8, help="前缀缓存后台量化 state 的线程数")
    p.add_argument("--sampler-rootfs", default=None, help="自定义采样的编译镜像 (tar, 由 wasm_sampler.py build-rootfs 生成), 与 --cache-dir 一起指定后才能用请求的 sampler_cpp (只有 cuda); 编译结果缓存在 <cache-dir>/wasm")
    p.add_argument("--wasm-tmp-dir", default="/dev/shm", help="自定义采样编译用的临时目录, 每次编译在这里解压一份编译镜像 (约 360MB), 用完删除")
    G_args = p.parse_args()
    G_args.model_name = f"{G_args.model_name}-{G_args.type}"
    model_path = G_args.st if G_args.type == "npu" else G_args.gguf
    if model_path is None:
        p.error(f"❌ {G_args.type} 后端必须指定 {'--st' if G_args.type == 'npu' else '--gguf'}")
    if G_args.ctx is None:
        G_args.ctx = 32768 if G_args.type == "cpu" else 262144
    t0 = time.time()
    torch.set_num_threads(G_args.threads)
    if G_args.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"❌ --type cuda 需要 CUDA 版 torch, 当前 torch {torch.__version__} 不支持 CUDA")
        G_dev = f"cuda:{G_args.device}"
        n_sm = torch.cuda.get_device_properties(G_args.device).multi_processor_count
        dec_sm = min(max(round(n_sm * G_args.dec_ratio / 2) * 2, 8), n_sm - 8) # green context 按 2 个 SM 分, 每个分区至少 8 个
    elif G_args.type == "npu" and torch.cuda.is_available(): # 图片不上 NPU: 视觉塔有 CUDA 用 CUDA, 否则留在 CPU
        G_dev = "cuda:0"
    if G_args.cache_dir is not None and G_args.type not in qwen.CACHE_BACKENDS:
        log(f"⚠️ {G_args.type} 后端暂不支持前缀缓存, 忽略 --cache-dir")
    elif G_args.cache_dir is not None:
        G_cache_dir = open_cache_dir(G_args.cache_dir)
        open_tokdb(G_cache_dir)
    if G_args.type == "cuda": # 这里不检查镜像 / 目录, 收到自定义采样请求时才用到, 有问题只让那个请求报错
        wasm_sampler.init(G_args.sampler_rootfs, os.path.join(G_cache_dir, "wasm") if G_cache_dir else None, G_args.wasm_tmp_dir) # 编译缓存放在前缀缓存目录里 (前缀缓存只认两位十六进制的子目录, 不受影响)
        if G_args.sampler_rootfs:
            log(f"ℹ️ 自定义采样: 编译镜像 {wasm_sampler.G_image}, 编译缓存 {wasm_sampler.G_dir}, 临时目录 {wasm_sampler.G_tmp}")
    qwen.load(model_path, G_args.type, G_args.threads, G_args.device, G_args.ctx, dec_sm if G_args.type == "cuda" else None, G_cache_dir, G_args.cache_threads, G_args.nseq if G_args.type == "cuda" else None)
    if G_args.type == "cuda":
        G_pool = SlotPool(qwen.nseq())
        qwen.engine_start()
        user_action.setup(qwen.G_lib, "qwen")
    G_imgproc = AutoImageProcessor.from_pretrained(G_args.hf_dir)
    qwen_tok.load(os.path.join(G_args.hf_dir, "tokenizer.json"))
    log("✅ 图片预处理 / tokenizer (qwen_tok) 加载完成")
    G_vis = load_vision(G_args.hf_dir)
    log(f"✅ 视觉塔加载完成 ({G_dev}), 参数 {sum(x.numel() for x in G_vis.parameters()) / 1e6:.1f}M")
    server = ThreadingHTTPServer((G_args.host, G_args.port), Handler)
    server.daemon_threads = True
    log(f"✅ 全部加载完成 ({time.time() - t0:.1f}s), 模型 {G_args.model_name}, 服务已启动 http://{G_args.host}:{server.server_address[1]}/v1") # router.py 靠这一行获取实际端口
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("⚠️ 收到中断, 退出")
        os._exit(0)


if __name__ == "__main__":
    main()

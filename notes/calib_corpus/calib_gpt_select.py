#!/usr/bin/env python3
# 方案1 语料选取: 2023导出全部 + 2026导出中真实时间在2024-12之前的, 剔除GPTs;
# 设定处理: 新格式 user_editable_context (系统注入包装为主) 和空标记的剔除;
# 老格式 metadata.user_context_message_data (2023, 全是用户写的原文) 保留,
# 长度过滤时设定字节并入第一条用户消息, 存储时作为单独的 system 条目放在最前;
# 消息树取最长链 (消息数最多, 并列取字节多), 首问>1600字节或整链<2048字节的不要;
# 随机512条, json 存对话全文 (运行时各模型自己按4096截断, 不同模型用到的不一样没关系);
# 唯一的存储处理: 超过40960字节的只存前40960字节 — 1 token 无论如何抵不了10字节, 40960字节
# 在任何模型下都必然>=4096 token, 所以截掉的部分任何模型都用不到。输出分布 (--export 时写 json)
import argparse, json, glob, time, random, sys

p = argparse.ArgumentParser()
p.add_argument("--data-dir", default="/root/local_llm/webui_data/20261223")
p.add_argument("--model", default="/root/local_llm/models/qwen38_27b_hf")
p.add_argument("--samples", type=int, default=512)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--export", default="", help="输出 parquet 路径, 为空只看分布")
a = p.parse_args()

def B(s): return len(s.encode("utf-8"))

def node_msg(nd): # 清洗单节点 -> (role, text) 或 None
    msg = nd.get("message")
    if not msg: return None
    role = msg["author"]["role"]
    if role not in ("user", "assistant"): return None
    cont = msg.get("content") or {}
    if cont.get("content_type") not in ("text", "multimodal_text"): return None
    if (msg.get("metadata") or {}).get("is_visually_hidden_from_conversation"): return None
    txt = "".join(x for x in (cont.get("parts") or []) if isinstance(x, str))
    if txt == "": return None
    return (role, txt)

def longest_chain(c): # 最长链(消息数, 字节)并清洗 -> [(role, text)]
    m = c["mapping"]
    kids = {k: [] for k in m} # 2026导出children为空, 统一从parent反推
    roots = []
    for k, nd in m.items():
        par = nd.get("parent")
        if par in m: kids[par].append(k)
        else: roots.append(k)
    vals = {k: node_msg(m[k]) for k in m}
    best = {} # k -> (msg数, 字节, 链list)  自底向上DP
    order = [] # 后序
    stack = [(r, False) for r in roots]
    while stack:
        k, done = stack.pop()
        if done:
            order.append(k); continue
        stack.append((k, True))
        for ch in kids[k]:
            stack.append((ch, False))
    for k in order:
        v = vals[k]
        n0, b0 = (1, B(v[1])) if v else (0, 0)
        sub = max((best[ch] for ch in kids[k]), key=lambda t: (t[0], t[1]), default=(0, 0, []))
        best[k] = (n0 + sub[0], b0 + sub[1], [k] + sub[2])
    top = max((best[r] for r in roots), key=lambda t: (t[0], t[1]), default=(0, 0, []))
    out = []
    for k in top[2]:
        v = vals[k]
        if not v: continue
        if out and out[-1][0] == v[0]: out[-1] = (v[0], out[-1][1] + "\n" + v[1]) # 连续同角色合并
        else: out.append(v)
    return out

def real_time(c): # 最早消息时间 (对话级create_time有被改成导出日的)
    ts = [msg["create_time"] for nd in c["mapping"].values() if (msg := nd.get("message")) and msg.get("create_time")]
    return min(ts) if ts else (c.get("create_time") or 0)

def ctx_info(c): # 设定情况 -> ("new"|"old"|"empty"|"none", 老格式设定原文)
    new = False; old = None; marker = False
    for nd in c["mapping"].values():
        msg = nd.get("message")
        if not msg: continue
        meta = msg.get("metadata") or {}
        if (msg.get("content") or {}).get("content_type") == "user_editable_context": new = True
        u = meta.get("user_context_message_data")
        if u:
            s = "\n".join(x for x in (u.get("about_user_message") or "", u.get("about_model_message") or "") if x)
            if s: old = s
        if meta.get("is_user_system_message"): marker = True
    if new: return ("new", None)
    if old: return ("old", old)
    return ("empty", None) if marker else ("none", None)

CUT = time.mktime((2024, 12, 1, 0, 0, 0, 0, 0, 0))
convs = [(c, "2023导出") for c in json.load(open(f"{a.data_dir}/export_2023/conversations.json"))]
for f in sorted(glob.glob(f"{a.data_dir}/export_2026/conversations-*.json")):
    convs += [(c, "2026导出") for c in json.load(open(f))]
cnt = {"总数": len(convs), "时间不符": 0, "GPTs": 0, "带注入设定": 0, "链不足2轮/首条非user": 0, "首问>1600B": 0, "整链<2048B": 0, "老设定进池": 0}
cands = []
for c, src in convs:
    if src == "2026导出" and real_time(c) >= CUT:
        cnt["时间不符"] += 1; continue
    if c.get("conversation_template_id") or c.get("gizmo_id"):
        cnt["GPTs"] += 1; continue
    kind, S = ctx_info(c)
    if kind in ("new", "empty"):
        cnt["带注入设定"] += 1; continue
    t = longest_chain(c)
    if len(t) < 2 or t[0][0] != "user":
        cnt["链不足2轮/首条非user"] += 1; continue
    sb = B(S) if S else 0 # 老格式设定: 长度过滤时并入首问
    if sb + B(t[0][1]) > 1600:
        cnt["首问>1600B"] += 1; continue
    tb = sb + sum(B(x) for _, x in t)
    if tb < 2048:
        cnt["整链<2048B"] += 1; continue
    if S:
        t = [("system", S)] + t; cnt["老设定进池"] += 1 # 存储单独为 system 条目
    cands.append((t, src, real_time(c), tb))
print("筛选:", cnt, f"-> 候选 {len(cands)}", file=sys.stderr, flush=True)

from transformers import AutoProcessor
import torch
processor = AutoProcessor.from_pretrained(a.model)
def cut_bytes(t, budget=40960): # 只存前40960字节: 1 token 抵不了10字节, 截掉的部分任何模型都用不到
    out = []; used = 0
    for role, txt in t:
        b = B(txt)
        if used + b <= budget:
            out.append((role, txt)); used += b
            continue
        rem = budget - used # 对跨界消息按字符二分, 截到剩余字节预算
        lo, hi = 0, len(txt)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if B(txt[:mid]) <= rem: lo = mid
            else: hi = mid - 1
        if lo > 0: out.append((role, txt[:lo]))
        break
    return out
random.seed(a.seed)
sel = random.sample(cands, a.samples) if len(cands) >= a.samples else cands
nlong = 0
for i, (t, src, ts, tb) in enumerate(sel):
    if tb > 40960:
        t2 = cut_bytes(t); nlong += 1
        sel[i] = (t2, src, ts, sum(B(x) for _, x in t2))
print(f"存储截断: 超过40960字节、只存前40960字节的 {nlong} 条, 其余全文", file=sys.stderr, flush=True)
lens = []; firstq = []; cn = 0; tot_b = 0; src_cnt = {}; yr_cnt = {}; cn_conv = 0; cn_user = 0; cn_asst = 0
def cn_ratio(s): return sum(1 for ch in s if "一" <= ch <= "鿿") / max(len(s), 1)
for t, src, ts, tb in sel:
    messages = [{"role": r, "content": [{"type": "text", "text": x}]} for r, x in t]
    enc = processor.apply_chat_template(messages, tokenize=True, return_dict=True, add_generation_prompt=False,
        processor_kwargs={"return_tensors": "pt", "padding": False, "truncation": True, "max_length": 4096, "add_special_tokens": False})
    lens.append(torch.as_tensor(enc["input_ids"]).numel())
    firstq.append(B(next(x for r, x in t if r == "user")))
    tot_b += tb
    for _, x in t: cn += sum(1 for ch in x if "一" <= ch <= "鿿")
    ru = cn_ratio("".join(x for r, x in t if r == "user")); ra = cn_ratio("".join(x for r, x in t if r == "assistant"))
    cn_user += ru >= 0.4; cn_asst += ra >= 0.4; cn_conv += ru >= 0.4 or ra >= 0.4 # 中文对话: 任一侧中文字符占比>=40%
    src_cnt[src] = src_cnt.get(src, 0) + 1
    y = time.strftime("%Y", time.localtime(ts)); yr_cnt[y] = yr_cnt.get(y, 0) + 1

def dist(name, v):
    s = sorted(v); n = len(s)
    print(f"{name}: 最短 {s[0]}, p10 {s[n//10]}, 中位 {s[n//2]}, p90 {s[n*9//10]}, 最长 {s[-1]}")
print(f"选中 {len(sel)} 条, token 总数 {sum(lens)}, 截断到4096的 {sum(1 for x in lens if x >= 4096)} 条")
dist("单条 token", lens)
dist("首问字节", firstq)
chars = sum(len(x) for t, _, _, _ in sel for _, x in t)
print(f"文本总字节 {tot_b/1e6:.2f}MB, 中文字符占比 {cn/max(chars,1)*100:.1f}%")
print(f"中文对话 (用户侧>=40% 或 回复侧>=40%): {cn_conv} 条 ({cn_conv/max(len(sel),1)*100:.1f}%), 其中用户侧达标 {cn_user}, 回复侧达标 {cn_asst}")
print("来源:", src_cnt, "| 按年:", dict(sorted(yr_cnt.items())), "| 带老设定(system条目):", sum(1 for t, _, _, _ in sel if t[0][0] == "system"))

if a.export:
    R = {"user": "human", "assistant": "gpt", "system": "system"}
    rows = [{"conversations": [{"from": R[r], "value": x} for r, x in t]} for t, _, _, _ in sel]
    json.dump(rows, open(a.export, "w"), ensure_ascii=False, indent=1)
    tot = 0 # 重新从文件解析并渲染, 核对与内存中选取结果一致
    for ex in json.load(open(a.export)):
        messages = [{"role": {"human": "user", "gpt": "assistant", "system": "system"}[m["from"]], "content": [{"type": "text", "text": m["value"]}]} for m in ex["conversations"]]
        enc = processor.apply_chat_template(messages, tokenize=True, return_dict=True, add_generation_prompt=False,
            processor_kwargs={"return_tensors": "pt", "padding": False, "truncation": True, "max_length": 4096, "add_special_tokens": False})
        tot += torch.as_tensor(enc["input_ids"]).numel()
    assert tot == sum(lens), f"❌ JSON 回读渲染 token {tot} != 选取时 {sum(lens)}"
    print(f"✅ 已写出 {a.export} ({len(rows)} 条), JSON 回读渲染 token 总数 {tot} 一致")

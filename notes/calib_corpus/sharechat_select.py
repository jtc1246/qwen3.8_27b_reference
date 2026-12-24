#!/usr/bin/env python3
# ShareChat ChatGPT 子集语料选取, 过滤标准与 calib_gpt_select.py 一致 (无消息树/设定概念):
# 连续同角色合并后: 链>=2条且首条user, 首问<=1600字节, 整链>=2048字节 -> 候选池;
# 语料A: 候选池随机512; 语料B: 候选池按中文标准(假名>全部字符2%直接判日语不算中文;
# 否则用户侧或回复侧中文字符占比>=40%算中文)分两类, 中文全部+等量随机非中文为新池, 随机512。
# 存储: 超过40960字节只存前40960字节; json 格式与 gpt_2023_2024_512.json 相同
import argparse, csv, sys, json, random
csv.field_size_limit(sys.maxsize)

p = argparse.ArgumentParser()
p.add_argument("--csv", default="/root/local_llm/corpus_dataset_search/sharechat_data/data/chatgpt.csv")
p.add_argument("--model", default="/root/local_llm/models/qwen38_27b_hf")
p.add_argument("--samples", type=int, default=512)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--export-all", default="", help="语料A输出路径 (.json)")
p.add_argument("--export-cn50", default="", help="语料B输出路径 (.json)")
a = p.parse_args()

def B(s): return len(s.encode("utf-8"))
def cn(s): return sum(1 for ch in s if "一" <= ch <= "鿿")
def kana(s): # 平假名/片假名/片假名扩展/半角片假名
    return sum(1 for ch in s if "぀" <= ch <= "ヿ" or "ㇰ" <= ch <= "ㇿ" or "ｦ" <= ch <= "ﾟ")

raw = {} # cid -> [(message_index, role, text)]
order = []
with open(a.csv, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        cid = r["conversation_id"]; txt = r["plain_text"] or ""
        if txt == "": continue
        if cid not in raw: raw[cid] = []; order.append(cid)
        raw[cid].append((int(r["message_index"]), "user" if r["role"] == "user" else "assistant", txt))
cnt = {"总数": len(order), "链不足2轮/首条非user": 0, "首问>1600B": 0, "整链<2048B": 0}
cands = []
for cid in order:
    msgs = sorted(raw[cid])
    t = []
    for _, role, txt in msgs: # 连续同角色合并
        if t and t[-1][0] == role: t[-1] = (role, t[-1][1] + "\n" + txt)
        else: t.append((role, txt))
    if len(t) < 2 or t[0][0] != "user":
        cnt["链不足2轮/首条非user"] += 1; continue
    if B(t[0][1]) > 1600:
        cnt["首问>1600B"] += 1; continue
    tb = sum(B(x) for _, x in t)
    if tb < 2048:
        cnt["整链<2048B"] += 1; continue
    cands.append((t, tb))
print("筛选:", cnt, f"-> 候选 {len(cands)}", file=sys.stderr, flush=True)

def is_cn(t): # 前面的中文标准
    chars = sum(len(x) for _, x in t)
    if kana("".join(x for _, x in t)) > 0.02 * max(chars, 1): return False
    ru = "".join(x for r, x in t if r == "user"); ra = "".join(x for r, x in t if r == "assistant")
    return cn(ru) >= 0.4 * max(len(ru), 1) or cn(ra) >= 0.4 * max(len(ra), 1)
cn_pool = [c for c in cands if is_cn(c[0])]
other_pool = [c for c in cands if not is_cn(c[0])]
print(f"候选池中文 {len(cn_pool)}, 非中文 {len(other_pool)}", file=sys.stderr, flush=True)

from transformers import AutoProcessor
import torch
processor = AutoProcessor.from_pretrained(a.model)
def cut_bytes(t, budget=40960): # 只存前40960字节 (同 calib_gpt_select.py)
    out = []; used = 0
    for role, txt in t:
        b = B(txt)
        if used + b <= budget:
            out.append((role, txt)); used += b
            continue
        rem = budget - used
        lo, hi = 0, len(txt)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if B(txt[:mid]) <= rem: lo = mid
            else: hi = mid - 1
        if lo > 0: out.append((role, txt[:lo]))
        break
    return out

def report_and_export(name, sel, path):
    sel = list(sel)
    nlong = 0
    for i, (t, tb) in enumerate(sel):
        if tb > 40960:
            t2 = cut_bytes(t); nlong += 1
            sel[i] = (t2, sum(B(x) for _, x in t2))
    lens = []; firstq = []; ncn = 0
    for t, tb in sel:
        messages = [{"role": r, "content": [{"type": "text", "text": x}]} for r, x in t]
        enc = processor.apply_chat_template(messages, tokenize=True, return_dict=True, add_generation_prompt=False,
            processor_kwargs={"return_tensors": "pt", "padding": False, "truncation": True, "max_length": 4096, "add_special_tokens": False})
        lens.append(torch.as_tensor(enc["input_ids"]).numel())
        firstq.append(B(t[0][1]))
        ncn += is_cn(t)
    def dist(nm, v):
        s = sorted(v); n = len(s)
        print(f"  {nm}: 最短 {s[0]}, p10 {s[n//10]}, 中位 {s[n//2]}, p90 {s[n*9//10]}, 最长 {s[-1]}")
    print(f"== {name}: {len(sel)} 条, token 总数 {sum(lens)}, 运行时截断 {sum(1 for x in lens if x >= 4096)} 条, 存储截到40960B {nlong} 条, 中文对话 {ncn} ({ncn/len(sel)*100:.1f}%)")
    dist("单条 token", lens)
    dist("首问字节", firstq)
    if path:
        rows = [{"conversations": [{"from": "human" if r == "user" else "gpt", "value": x} for r, x in t]} for t, _ in sel]
        json.dump(rows, open(path, "w"), ensure_ascii=False, indent=1)
        tot = 0 # 回读核验
        for ex in json.load(open(path)):
            messages = [{"role": {"human": "user", "gpt": "assistant"}[m["from"]], "content": [{"type": "text", "text": m["value"]}]} for m in ex["conversations"]]
            enc = processor.apply_chat_template(messages, tokenize=True, return_dict=True, add_generation_prompt=False,
                processor_kwargs={"return_tensors": "pt", "padding": False, "truncation": True, "max_length": 4096, "add_special_tokens": False})
            tot += torch.as_tensor(enc["input_ids"]).numel()
        assert tot == sum(lens), f"❌ JSON 回读渲染 token {tot} != 选取时 {sum(lens)}"
        print(f"  ✅ 已写出 {path}, JSON 回读渲染 token 总数 {tot} 一致")

random.seed(a.seed) # 语料A: 全候选池随机
report_and_export("语料A (全部)", random.sample(cands, a.samples), a.export_all)
random.seed(a.seed) # 语料B: 中文全部 + 等量随机非中文 -> 新池随机512
pool_b = cn_pool + random.sample(other_pool, len(cn_pool))
sel_b = random.sample(pool_b, a.samples)
print(f"语料B新池: 中文 {len(cn_pool)} + 非中文 {len(cn_pool)} = {len(pool_b)}", file=sys.stderr, flush=True)
report_and_export("语料B (中文约半)", sel_b, a.export_cn50)

#!/usr/bin/env python3
# on-policy 语料生成: ShareChat cn50 候选池 (3308) 的用户问题 + qwen3.8-27b 自己生成回复
# (OpenRouter Cerebras 端点, fp16, temperature 0, 思考关闭, 并发下已验证完全确定)。
# 多轮 = 把下一条用户问题接在已生成回复后面; 前缀 (已完成轮) 渲染 >=4096 token 后停止生成后续轮。
# 批次: 池子按 seed 固定顺序打乱, 每批 64 个对话全并行; 每批结束统计合格 (全部调用成功且整链>=2048字节),
# 累计 >=512 停止, 最后一批按批内顺序取前 X 个。全部请求/响应逐条记录 api_log.jsonl,
# 重跑时回放日志里已成功的结果, 不重复调 API (任何时刻中断损失 <= 正在进行的调用)。
import csv, sys, json, random, time, threading, os, urllib.request
csv.field_size_limit(sys.maxsize)

DIR = os.path.dirname(os.path.abspath(__file__))
CSV = "/root/local_llm/corpus_dataset_search/sharechat_data/data/chatgpt.csv"
MODEL_DIR = "/root/local_llm/models/qwen38_27b_hf"
POOL_FILE = f"{DIR}/gen_pool.json"
LOG_FILE = f"{DIR}/api_log.jsonl"
OUT_CORPUS = f"{DIR}/sharechat_cn50_onpolicy_512.json"
OUT_MANIFEST = f"{DIR}/manifest.json"
KEY = open(f"{DIR}/or_key.txt").read().strip()
URL = "https://openrouter.ai/api/v1/chat/completions"
BATCH = 64
WORKERS = 16 # 实测 64 并发会被 429 限流打死, 降并发 + 长重试
TARGET = 512
CAP_TOKENS = 4096 + 512 # 已完成轮渲染达到此数后不再生成后续轮: 比使用时的4096截断多留512余量, 保证截停对话在任何渲染微差下都填满窗口
MIN_BYTES = 2048 # 合格: 整链 (用到的用户问题+生成回复) 字节下限

def B(s): return len(s.encode("utf-8"))
def cn(s): return sum(1 for ch in s if "一" <= ch <= "鿿")
def kana(s):
    return sum(1 for ch in s if "぀" <= ch <= "ヿ" or "ㇰ" <= ch <= "ㇿ" or "ｦ" <= ch <= "ﾟ")

def build_pool(): # 与 sharechat_select.py 完全一致地重建 cn50 候选池, 再按 seed 打乱处理顺序
    raw = {}; order = []
    with open(CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cid = r["conversation_id"]; txt = r["plain_text"] or ""
            if txt == "": continue
            if cid not in raw: raw[cid] = []; order.append(cid)
            raw[cid].append((int(r["message_index"]), "user" if r["role"] == "user" else "assistant", txt))
    cands = []
    for cid in order:
        t = []
        for _, role, txt in sorted(raw[cid]):
            if t and t[-1][0] == role: t[-1] = (role, t[-1][1] + "\n" + txt)
            else: t.append((role, txt))
        if len(t) < 2 or t[0][0] != "user": continue
        if B(t[0][1]) > 1600: continue
        if sum(B(x) for _, x in t) < 2048: continue
        cands.append((cid, t))
    def is_cn(t):
        chars = sum(len(x) for _, x in t)
        if kana("".join(x for _, x in t)) > 0.02 * max(chars, 1): return False
        ru = "".join(x for r, x in t if r == "user"); ra = "".join(x for r, x in t if r == "assistant")
        return cn(ru) >= 0.4 * max(len(ru), 1) or cn(ra) >= 0.4 * max(len(ra), 1)
    cn_pool = [c for c in cands if is_cn(c[1])]
    other = [c for c in cands if not is_cn(c[1])]
    random.seed(42)
    pool = cn_pool + random.sample(other, len(cn_pool))
    rng = random.Random(42) # 处理顺序: 独立 RNG 再打乱一次
    idx = list(range(len(pool)))
    rng.shuffle(idx)
    out = [{"gi": g, "cid": pool[i][0], "users": [x for r, x in pool[i][1] if r == "user"]} for g, i in enumerate(idx)]
    json.dump(out, open(POOL_FILE, "w"), ensure_ascii=False)
    print(f"✅ 池子冻结 {len(out)} 条 -> {POOL_FILE}", flush=True)
    return out

if os.path.exists(POOL_FILE):
    pool = json.load(open(POOL_FILE))
    print(f"ℹ️ 使用已冻结池子 {len(pool)} 条", flush=True)
else:
    pool = build_pool()

from transformers import AutoProcessor
import torch
processor = AutoProcessor.from_pretrained(MODEL_DIR)
render_lock = threading.Lock()
def render_len(messages): # 渲染 token 数 (user/assistant 消息列表, 与量化管线同口径)
    with render_lock:
        enc = processor.apply_chat_template(
            [{"role": r, "content": [{"type": "text", "text": x}]} for r, x in messages],
            tokenize=True, return_dict=True, add_generation_prompt=False,
            processor_kwargs={"return_tensors": "pt", "padding": False, "add_special_tokens": False})
        return torch.as_tensor(enc["input_ids"]).numel()

cache = {} # (gi, turn) -> content, 从日志回放
if os.path.exists(LOG_FILE):
    for l in open(LOG_FILE):
        r = json.loads(l)
        if r.get("ok"): cache[(r["gi"], r["turn"])] = r["response"]["choices"][0]["message"]["content"]
    print(f"ℹ️ 日志回放 {len(cache)} 条已完成调用", flush=True)
log_lock = threading.Lock()
G_cost = [0.0]

def api_call(gi, turn, messages): # 带重试, 每次尝试都记录; 成功返回 content, 失败返回 None
    payload = {"model": "qwen/qwen3.8-27b", "provider": {"only": ["Cerebras"], "allow_fallbacks": False},
               "temperature": 0, "max_tokens": 2048, "reasoning": {"enabled": False},
               "messages": [{"role": r, "content": x} for r, x in messages]}
    for attempt in range(60): # 429 限流属瞬态, 长期重试
        t0 = time.time()
        rec = {"gi": gi, "turn": turn, "attempt": attempt, "ts": t0, "request": payload}
        try:
            req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                d = json.load(resp)
            if d.get("provider") != "Cerebras" or "choices" not in d:
                raise RuntimeError(f"响应异常 provider={d.get('provider')}")
            rec.update(ok=True, elapsed=time.time() - t0, response=d)
            with log_lock:
                open(LOG_FILE, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
                G_cost[0] += (d.get("usage") or {}).get("cost") or 0
            return d["choices"][0]["message"]["content"]
        except Exception as e:
            rec.update(ok=False, elapsed=time.time() - t0, error=f"{type(e).__name__}: {e}")
            with log_lock:
                open(LOG_FILE, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
            time.sleep(min(20, 2 * (attempt + 1)) + random.random() * 2) # 加抖动错开线程
    return None

def run_conv(item): # 返回 (gi, 对话消息列表或 None失败)
    gi = item["gi"]; msgs = []
    for turn, u in enumerate(item["users"]):
        if msgs and render_len(msgs) >= CAP_TOKENS: break # 已完成轮填满窗口, 后续轮不再生成
        msgs.append(("user", u))
        reply = cache.get((gi, turn))
        if reply is None:
            reply = api_call(gi, turn, msgs)
        if reply is None:
            return gi, None # 永久失败, 整条不合格
        cache[(gi, turn)] = reply
        msgs.append(("assistant", reply))
    return gi, msgs

from concurrent.futures import ThreadPoolExecutor
qualified = [] # [(gi, msgs)] 按处理顺序
nfail = nshort = 0
for b0 in range(0, len(pool), BATCH):
    batch = pool[b0:b0 + BATCH]
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        results = list(ex.map(run_conv, batch)) # map 保持批内顺序 = 全局打乱顺序
    for gi, msgs in results:
        if msgs is None:
            nfail += 1; continue
        if sum(B(x) for _, x in msgs) < MIN_BYTES:
            nshort += 1; continue
        qualified.append((gi, msgs))
    print(f"✅ 批 {b0 // BATCH} ({len(batch)} 条) 耗时 {time.time()-t0:.0f}s, 累计合格 {len(qualified)}, "
          f"失败 {nfail}, 过短 {nshort}, 累计花费 ${G_cost[0]:.3f}", flush=True)
    if len(qualified) >= TARGET: break
sel = qualified[:TARGET]
rows = [{"conversations": [{"from": "human" if r == "user" else "gpt", "value": x} for r, x in m]} for _, m in sel]
json.dump(rows, open(OUT_CORPUS, "w"), ensure_ascii=False, indent=1)
json.dump({"selected_gi": [g for g, _ in sel], "batches": b0 // BATCH + 1, "qualified": len(qualified),
           "fail": nfail, "short": nshort, "cost_logged": G_cost[0]}, open(OUT_MANIFEST, "w"), ensure_ascii=False, indent=1)
lens_full = sorted(min(render_len(m), 4096) for _, m in sel)
n = len(lens_full)
print(f"✅ 选中 {len(sel)} 条 -> {OUT_CORPUS}, 截断口径 token 总数 {sum(lens_full)}, "
      f"单条 最短 {lens_full[0]} 中位 {lens_full[n//2]} p90 {lens_full[n*9//10]} 最长 {lens_full[-1]}", flush=True)

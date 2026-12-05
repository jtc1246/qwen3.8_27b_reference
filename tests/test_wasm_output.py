# 自定义采样输出通道的端到端测试 (只用标准库 + numpy): 全词表概率 + 调试信息 / 空输出 / 额度累积 / 超额报错 / 流式与非流式
# 用法: python tests/test_wasm_output.py [--base http://127.0.0.1:8003/v1]
import argparse
import base64
import json
import os
import struct
import sys
import urllib.error
import urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOCAB = 248320
ap = argparse.ArgumentParser()
ap.add_argument('--base', default='http://127.0.0.1:8003/v1')
args = ap.parse_args()

def chat(body):
    req = urllib.request.Request(args.base + '/chat/completions', data=json.dumps(body, ensure_ascii=False).encode(), headers={'Content-Type': 'application/json'})
    try:
        return 200, json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)

def chat_stream(body):
    req = urllib.request.Request(args.base + '/chat/completions', data=json.dumps({**body, 'stream': True}, ensure_ascii=False).encode(), headers={'Content-Type': 'application/json'})
    chunks = []
    with urllib.request.urlopen(req) as r:
        for line in r:
            line = line.strip()
            if line.startswith(b'data: ') and line != b'data: [DONE]':
                chunks.append(json.loads(line[6:]))
    return chunks

def check(cond, msg):
    if not cond:
        print(f'❌ {msg}', file=sys.stderr)
        sys.exit(1)
    print(f'✅ {msg}', file=sys.stderr)

DUMP = open(f'{ROOT}/wasm_sampler/examples/dump_probs.cpp').read()
GREEDY_NOOUT = '''
bool G_think = false;
int G_n = 0;
void sampler_init(bool t, bool tc, void* d, uint64_t n, void* out, int& out_len) { G_think = t; }
int sample(void* data, void* out, int& out_len) {
    if (++G_n >= 6) return G_think ? QS_THINK_END : QS_IM_END;
    const float* h = (const float*)data;
    int best = -1; float bv = 0;
    for (int i = 0; i < QS_VOCAB; i++) { if (!qs_allowed(i, G_think)) continue; float v = h[i]; if (best < 0 || v > bv) best = i, bv = v; }
    return best;
}
'''
QUOTA_ACC = ''' // 前 4 步无输出, 第 5 步用累积额度写 1.5MB (单 token 额度不够, 累积够), 第 6 步结束
#include <cstring>
int G_n = 0;
void sampler_init(bool t, bool tc, void* d, uint64_t n, void* out, int& out_len) {}
int sample(void* data, void* out, int& out_len) {
    G_n++;
    if (G_n == 5) { memset(out, 0x5A, 1500000); out_len = 1500000; }
    if (G_n >= 6) return QS_IM_END;
    const float* h = (const float*)data;
    int best = -1; float bv = 0;
    for (int i = 0; i < QS_VOCAB; i++) { if (!qs_allowed(i, false)) continue; float v = h[i]; if (best < 0 || v > bv) best = i, bv = v; }
    return best;
}
'''
INIT_OVER = ''' // init 写 2MB, 超过 1MB 初始额度 -> 加载失败 400
#include <cstring>
void sampler_init(bool t, bool tc, void* d, uint64_t n, void* out, int& out_len) { memset(out, 1, 2 << 20); out_len = 2 << 20; }
int sample(void* data, void* out, int& out_len) { return QS_IM_END; }
'''
LEN_OVER_BUF = ''' // 第 3 步把 out_len 写成 5MB (超过 4MB 缓冲) -> 该 token 报错, 前面的保留
int G_n = 0;
void sampler_init(bool t, bool tc, void* d, uint64_t n, void* out, int& out_len) {}
int sample(void* data, void* out, int& out_len) {
    G_n++;
    if (G_n == 3) { out_len = 5 << 20; return 1; }
    const float* h = (const float*)data;
    int best = -1; float bv = 0;
    for (int i = 0; i < QS_VOCAB; i++) { if (!qs_allowed(i, false)) continue; float v = h[i]; if (best < 0 || v > bv) best = i, bv = v; }
    return best;
}
'''

QUOTA_TRUNC = ''' // 第 3 步写满 4MB (不超缓冲但超当时剩余额度): token 照常返回, 输出截断到额度, 之后报错
#include <cstring>
int G_n = 0;
void sampler_init(bool t, bool tc, void* d, uint64_t n, void* out, int& out_len) {}
int sample(void* data, void* out, int& out_len) {
    G_n++;
    const float* h = (const float*)data;
    int best = -1; float bv = 0;
    for (int i = 0; i < QS_VOCAB; i++) { if (!qs_allowed(i, false)) continue; float v = h[i]; if (best < 0 || v > bv) best = i, bv = v; }
    if (G_n == 3) { memset(out, 0x7B, 4 << 20); out_len = 4 << 20; }
    return best;
}
'''

def parse_probs(b64, idx):
    raw = base64.b64decode(b64)
    check(len(raw) > VOCAB * 2, f'第 {idx} 条输出长度 {len(raw)} > 词表概率区')
    p = np.frombuffer(raw[:VOCAB * 2], dtype=np.float16).astype(np.float32)  # (VOCAB,)
    dbg = raw[VOCAB * 2:].decode()
    s = float(p.sum())
    check(0.95 < s < 1.05, f'第 {idx} 条概率和 {s:.4f} ≈ 1')
    kv = dict(x.split('=') for x in dbg.lstrip('|').split())
    check(int(kv['step']) == idx, f'第 {idx} 条调试串 step={kv["step"]}')
    return int(kv['tok']), float(kv['p']), p

print('== 1. dump_probs 非流式 ==', file=sys.stderr)
body = {'messages': [{'role': 'user', 'content': '用一句话介绍一下北京。'}], 'enable_thinking': False, 'sampler_cpp': DUMP, 'sampler_data': base64.b64encode(struct.pack('<i', 8)).decode()}
code, r = chat(body)
check(code == 200, f'状态码 {code}')
check(r['sampler_init_output'] != '', 'init 输出非空')
init_txt = base64.b64decode(r['sampler_init_output']).decode()
check(init_txt == 'init: thinking=0 data_len=4', f'init 调试串: {init_txt}')
outs = r['sampler_outputs']
n_out = r['usage']['completion_tokens']
check(len(outs) == n_out == 8, f'输出条数 {len(outs)} == completion_tokens {n_out} == 8')
toks = []
for i, o in enumerate(outs):
    tok, prob, p = parse_probs(o, i)
    am = int(p.argmax())
    check(abs(p[tok] - prob) < 2e-3, f'第 {i} 条: 调试 p={prob:.6f} 与概率数组 p[tok]={p[tok]:.6f} 一致 (tok={tok}, 全词表 argmax={am})')
    toks.append(tok)
print(f'ℹ️ 文本: {r["choices"][0]["message"]["content"]!r}', file=sys.stderr)

print('== 2. dump_probs 流式 ==', file=sys.stderr)
chunks = chat_stream(body)
tok_chunks = [c for c in chunks if 'sampler_output' in c]
check(len(tok_chunks) == 8, f'流式带 sampler_output 的 chunk 数 {len(tok_chunks)} == 8')
check('sampler_init_output' in tok_chunks[0] and all('sampler_init_output' not in c for c in tok_chunks[1:]), 'init 输出只在第一个 token chunk')
check(base64.b64decode(tok_chunks[0]['sampler_init_output']).decode() == 'init: thinking=0 data_len=4', '流式 init 调试串一致')
role_chunk = chunks[0]
check('sampler_output' not in role_chunk and 'sampler_init_output' not in role_chunk, '开头的 role 预告 chunk 不带输出字段 (不人造消息)')
for i, c in enumerate(tok_chunks):
    tok, prob, p = parse_probs(c['sampler_output'], i)
    check(tok == toks[i], f'流式第 {i} 条 tok={tok} 与非流式一致')

print('== 3. 无输出 (字段为空串) ==', file=sys.stderr)
code, r = chat({'messages': [{'role': 'user', 'content': '你好'}], 'enable_thinking': False, 'sampler_cpp': GREEDY_NOOUT})
check(code == 200 and r['sampler_init_output'] == '' and all(o == '' for o in r['sampler_outputs']) and len(r['sampler_outputs']) == 6, '全部输出为空串且条数正确')

print('== 4. 无 sampler_cpp 的请求不带输出字段 ==', file=sys.stderr)
code, r = chat({'messages': [{'role': 'user', 'content': '你好'}], 'enable_thinking': False, 'max_tokens_unused': 1})
check(code == 200 and 'sampler_outputs' not in r and 'sampler_init_output' not in r, '普通请求无 sampler 字段')

print('== 5. 额度累积 (第 5 步写 1.5MB) ==', file=sys.stderr)
code, r = chat({'messages': [{'role': 'user', 'content': '你好'}], 'enable_thinking': False, 'sampler_cpp': QUOTA_ACC})
check(code == 200, f'状态码 {code}')
raw = base64.b64decode(r['sampler_outputs'][4])
check(len(raw) == 1500000 and raw[0] == 0x5A and raw[-1] == 0x5A, f'第 5 步输出 {len(raw)} 字节内容正确')
check(all(o == '' for i, o in enumerate(r['sampler_outputs']) if i != 4), '其余步为空')

print('== 6. init 超额度 -> 400 ==', file=sys.stderr)
code, r = chat({'messages': [{'role': 'user', 'content': '你好'}], 'enable_thinking': False, 'sampler_cpp': INIT_OVER})
check(code == 400 and '超过' in r['error']['message'], f'报错: {r["error"]["message"][:80]}')

print('== 7. out_len 超 4MB 缓冲 -> 输出不合法, 该 token 不返回 ==', file=sys.stderr)
code, r = chat({'messages': [{'role': 'user', 'content': '你好'}], 'enable_thinking': False, 'sampler_cpp': LEN_OVER_BUF})
check(code == 400 and '输出不合法' in r['error']['message'] and '已生成 2 个 token' in r['error']['message'], f'报错: {r["error"]["message"][:100]}')

print('== 8. 额度超出 (不超缓冲) -> token 返回 + 输出截断 + 随后报错 ==', file=sys.stderr)
body = {'messages': [{'role': 'user', 'content': '你好'}], 'enable_thinking': False, 'sampler_cpp': QUOTA_TRUNC}
code, r = chat(body)
check(code == 400 and '已截断' in r['error']['message'] and '已生成 3 个 token' in r['error']['message'], f'非流式报错: {r["error"]["message"][:100]}')
chunks = chat_stream(body)
tok_chunks = [c for c in chunks if 'sampler_output' in c]
errs = [c for c in chunks if 'error' in c]
check(len(tok_chunks) == 3, f'流式 token chunk 数 {len(tok_chunks)} == 3 (被截断的 token 照常返回)')
raw = base64.b64decode(tok_chunks[2]['sampler_output'])
avail = (1 << 20) + 3 * 498640  # init 1MB + 3 token 额度, 前两步没消耗
check(len(raw) == avail and raw[0] == 0x7B and raw[-1] == 0x7B, f'第 3 条输出截断到剩余额度 {len(raw)} == {avail}, 内容正确')
check(len(errs) == 1 and '已截断' in errs[0]['error']['message'], f'token 之后紧跟 error 事件: {errs[0]["error"]["message"][:80]}')
check(chunks.index(errs[0]) > chunks.index(tok_chunks[2]), 'error 事件在被截断的 token chunk 之后')

print('全部通过')

#!/usr/bin/env python3
# 续写 (最后一条是 assistant) 的 token 级验证, 不需要推理引擎:
# 有 content (含空串) 从正文继续; 只有 reasoning_content (含空串) 在思考内继续; 两个都没有报 BadRequest
# enable_thinking 被忽略, 是否有 reasoning 指令按结尾 assistant 有无 reasoning_content 推断 (无 rc = 非思考轮格式 <think>\n\n</think>\n\n)
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import qwen_tok
import server

HF = os.environ.get("QWEN_HF", "/root/local_llm/models/qwen38_27b_hf")  # 官方 HF 目录完整路径 (环境变量可覆盖)
qwen_tok.load(f"{HF}/tokenizer.json")
server.G_imgproc = type("X", (), {"merge_size": 2})() # build_tokens 只用 merge_size, 不加载真的图片预处理
C = qwen_tok.CTL
enc = qwen_tok.encode
IM, IME, TH, TE = C["<|im_start|>"], C["<|im_end|>"], C["<think>"], C["</think>"]
AP = [IM] + enc("assistant\n") + [TH] # assistant 轮开头
fails = 0


def chk(tag, ok):
    global fails
    print(f"{'✅' if ok else '❌'} {tag}", flush=True)
    fails += not ok


U = {"role": "user", "content": "你好, 帮我写一段快速排序"}
base_t = server.build_tokens([U], True, None, [])
base_nt = server.build_tokens([U], False, None, [])
HEAD_T = base_t[:len(base_t) - len(AP) - len(enc("\n"))] # 开 thinking (含 xhigh 指令的 system 块) 到 user 结束的前缀
HEAD_NT = base_nt[:len(base_nt) - len(AP) - len(enc("\n\n")) * 2 - 1] # 不开 thinking (无 system 块) 的前缀
assert base_t == HEAD_T + AP + enc("\n") and base_nt == HEAD_NT + AP + enc("\n\n") + [TE] + enc("\n\n"), "生成提示结构与预期不符"

got = server.build_tokens([U, {"role": "assistant", "reasoning_content": "想。\n", "content": "\n\n答案是"}], True, None, [], "content")
chk("正文续写 (rc + content)", got == HEAD_T + AP + enc("\n想。\n") + [TE] + enc("\n\n答案是"))
got = server.build_tokens([U, {"role": "assistant", "reasoning_content": "", "content": "\n\nx"}], True, None, [], "content")
chk("正文续写 (rc 空串, 思考轮格式)", got == HEAD_T + AP + enc("\n") + [TE] + enc("\n\nx"))
got = server.build_tokens([U, {"role": "assistant", "content": "部分正文"}], True, None, [], "content")
chk("正文续写 (无 rc, 非思考轮格式 + 无 reasoning 指令)", got == HEAD_NT + AP + enc("\n\n") + [TE] + enc("\n\n") + enc("部分正文"))
got = server.build_tokens([U, {"role": "assistant", "content": None, "reasoning_content": "想到一半"}], True, None, [], "reasoning")
chk("思考内续写 (续写段在开头单独切开)", got == HEAD_T + AP + enc("\n") + enc("想到一半"))
got = server.build_tokens([U, {"role": "assistant", "content": None, "reasoning_content": ""}], True, None, [], "reasoning")
chk("思考内续写 (rc 空串, 刚开始思考)", got == HEAD_T + AP + enc("\n"))
msgs = [U, {"role": "assistant", "reasoning_content": "r", "content": "x"}]
chk("续写时 enable_thinking 不影响 token", server.build_tokens(msgs, False, None, [], "content") == server.build_tokens(msgs, True, None, [], "content"))

# 续写 prompt 必须是闭合多轮 prompt 的严格前缀 (保证前缀缓存/KV 对齐)
AF = {"role": "assistant", "reasoning_content": "想。\n", "content": "\n\n答案是 42。"}
full = server.build_tokens([U, AF, {"role": "user", "content": "继续"}], True, None, [])
cont = server.build_tokens([U, AF], True, None, [], "content")
chk("闭合多轮的严格前缀", full[:len(cont)] == cont and full[len(cont)] == IME)

# build_prompt 层: cont 检测 / thinking 标志 / enable_thinking 与 none/minimal 忽略 / 报错
p = server.build_prompt({"messages": [U, {"role": "assistant", "reasoning_content": "r", "content": "x"}], "enable_thinking": True})
chk("build_prompt 正文续写: cont=content, thinking=False", p["cont"] == "content" and p["thinking"] is False)
chk("正文续写用非 thinking 采样参数", p["sampling"] == server.SAMPLING[False])
p = server.build_prompt({"messages": [U, {"role": "assistant", "reasoning_content": "r"}], "enable_thinking": False})
chk("build_prompt 思考内续写: cont=reasoning, thinking=True (忽略 enable_thinking)", p["cont"] == "reasoning" and p["thinking"] is True)
p2 = server.build_prompt({"messages": [U, {"role": "assistant", "reasoning_content": "r"}], "reasoning_effort": "none"})
chk("build_prompt 续写时 none 只剩默认 effort (token 与不传一致)", p2["ids"] == p["ids"] and p2["thinking"] is True)
try:
    server.build_prompt({"messages": [U, {"role": "assistant"}]})
    chk("两个 key 都没有报 BadRequest", False)
except server.BadRequest:
    chk("两个 key 都没有报 BadRequest", True)
p = server.build_prompt({"messages": [U, AF, {"role": "user", "content": "继续"}]})
chk("最后一条不是 assistant 不是续写", p["cont"] is None and p["thinking"] is True)

# cont_out: 被续字段的文本和它在 prompt 里的 token (没开缓存时 = 单独分词)
co = {}
server.build_tokens([U, {"role": "assistant", "content": None, "reasoning_content": "想到一半"}], True, None, [], "reasoning", co)
chk("cont_out 思考段", co == {"text": "想到一半", "ids": enc("想到一半")})
co = {}
ids_a = server.build_tokens([U, {"role": "assistant", "content": [{"type": "text", "text": "部分"}, {"type": "text", "text": "正文"}]}], True, None, [], "content", co)
chk("cont_out 正文段 (分段列表拼成一个续写段)", co == {"text": "部分正文", "ids": enc("部分正文")} and ids_a == server.build_tokens([U, {"role": "assistant", "content": "部分正文"}], True, None, [], "content"))

# 输出 token 缓存: 续写段照常查库 (查到用生成时的 token); 结束后 已提交+生成 拼成整体存回
TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokdb_cont_tmp")
os.makedirs(TMP, exist_ok=True)
server.open_tokdb(TMP)
custom = [11, 22, 33] # 故意与分词结果不同, 模拟生成时存下的 token 序列
server.tokdb_put("想到一半", custom)
co = {}
got = server.build_tokens([U, {"role": "assistant", "content": None, "reasoning_content": "想到一半"}], True, None, [], "reasoning", co)
chk("续写段命中输出 token 缓存 (用生成时的 token)", co["ids"] == custom and got == HEAD_T + AP + enc("\n") + custom)
dec = server.Decoder(True)
for t in enc("继续想。\n") + [server.THINK_END] + enc("\n\n好。") + [248046]: # 248046 = im_end
    dec.push(t)
dec.finish()
server.save_output(dec, {"cont": "reasoning", "cont_text": "想到一半", "cont_ids": custom})
chk("思考续写结束后整体存回 (已提交+生成)", server.tokdb_get("想到一半" + dec.reasoning) == custom + dec.ids["reasoning_content"] and server.tokdb_get(dec.content) == dec.ids["content"])
dec = server.Decoder(False)
for t in enc("后半段。") + [248046]:
    dec.push(t)
dec.finish()
server.save_output(dec, {"cont": "content", "cont_text": "前半段,", "cont_ids": [44]})
chk("正文续写结束后整体存回", server.tokdb_get("前半段," + dec.content) == [44] + dec.ids["content"])

print(f"{'✅ 全部通过' if not fails else f'❌ 失败 {fails}'}", flush=True)
sys.exit(1 if fails else 0)

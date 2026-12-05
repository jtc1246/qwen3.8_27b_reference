#!/usr/bin/env python3
# 函数调用的 token 级验证 (不需要推理引擎):
# 1. tools 系统块 / 历史 tool_calls / tool 结果的渲染与官方 chat_template.jinja + HF 整段编码逐 token 一致 (对拍样例取正文原样 = 模板结构的形状)
# 2. tool_call_seq 的三层重建 (raw_token_ids > raw_output (本协议 raw_xml / glm 的 one_name_then_paired...) > name/arguments) 与格式校验
# 3. parse_xml_call / parse_tool_calls 的 best-effort 解析 (类型按 schema, 失败不报错), raw_* 往返; 4. 请求级校验与 Decoder 分流
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from tokenizers import Tokenizer
import qwen
import qwen_tok
import server

MODELS = os.environ.get("QWEN_MODELS", "/root/local_llm/models")
qwen_tok.load(f"{MODELS}/qwen38_27b_hf/tokenizer.json")
server.G_imgproc = type("X", (), {"merge_size": 2})()
full = Tokenizer.from_file(f"{MODELS}/qwen38_27b_hf/tokenizer.json")


class Gen(Extension): # 模板的 {% generation %} 标签 (transformers 扩展): 原样渲染内容
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_noop"), [], [], body).set_lineno(lineno)

    def _noop(self, caller):
        return caller()


env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", Gen])
env.filters["tojson"] = lambda x, ensure_ascii=False, **kw: json.dumps(x, ensure_ascii=ensure_ascii, **kw) # transformers 的 tojson
tpl = env.from_string(open(f"{MODELS}/qwen38_27b_hf/chat_template.jinja", encoding="utf-8").read())
C = qwen_tok.CTL
enc = qwen_tok.encode
TC, TCE = C["<tool_call>"], C["</tool_call>"]
fails = 0


def chk(tag, ok):
    global fails
    print(f"{'✅' if ok else '❌'} {tag}", flush=True)
    fails += not ok


def cmp(tag, msgs, tools, thinking=True):
    global fails
    a = server.build_tokens(msgs, thinking, None, [], None, None, tools)
    kw = {} if thinking else {"enable_thinking": False}
    b = full.encode(tpl.render(messages=msgs, tools=tools, add_generation_prompt=True, **kw), add_special_tokens=False).ids
    if a != b:
        fails += 1
        k = next((x for x in range(min(len(a), len(b))) if a[x] != b[x]), min(len(a), len(b)))
        print(f"❌ {tag}: 第 {k} 个不同\n  自己 {a[max(0, k - 3):k + 4]} {[qwen_tok.decode([t]) for t in a[max(0, k - 3):k + 4]]}\n  参照 {b[max(0, k - 3):k + 4]} {[qwen_tok.decode([t]) for t in b[max(0, k - 3):k + 4]]}", flush=True)
    else:
        print(f"✅ {tag}: {len(a)} tokens 一致", flush=True)


WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "查询天气 <城市>", "parameters": {
    "type": "object", "properties": {"city": {"type": "string", "description": "城市名"}, "days": {"type": "integer"}, "detail": {"type": "boolean"}, "tags": {"type": "array"}},
    "required": ["city"]}}}
CALC = {"type": "function", "function": {"name": "calc", "description": "计算器", "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}}}}
U = {"role": "user", "content": "北京天气怎么样"}
S = {"role": "system", "content": "你是一个助手"}

cmp("tools 块 (单工具, thinking 开)", [U], [WEATHER])
cmp("tools 块 (多工具 + 用户 system 合并)", [S, U], [WEATHER, CALC])
cmp("tools 块 (thinking 关, 无 reasoning 指令)", [U], [WEATHER], thinking=False)
# 历史 tool_calls: 对拍样例用模板结构的形状 (rc 以 \n 结尾, content 恰为 "\n\n" = 结构分隔), 与真实生成一致
A1 = {"role": "assistant", "content": "\n\n", "reasoning_content": "要调用天气接口。\n", "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "北京", "days": 3, "detail": True, "tags": ["a", "b"]}}}]}
T1 = {"role": "tool", "tool_call_id": "c1", "content": "晴, 5°C"}
cmp("历史调用 (dict 参数 string 原样/其它 tojson) + 结果 + 新问题", [U, A1, T1, {"role": "user", "content": "那上海呢"}], [WEATHER])
A2 = {"role": "assistant", "content": "\n\n", "reasoning_content": "两个都查。\n", "tool_calls": [
    {"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "北京"}}},
    {"id": "c2", "function": {"name": "get_weather", "arguments": {"city": "上海"}}}]}
cmp("并行两个调用 (间隔一个换行) + 两条结果", [U, A2, {"role": "tool", "tool_call_id": "c1", "content": "晴"}, {"role": "tool", "tool_call_id": "c2", "content": "雨"}, U], [WEATHER])
A0 = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "calc", "arguments": {}}}]} # 非思考轮 + 无参数调用 (非思考格式的结构 \n\n 属于生成提示, content 不含)
cmp("非思考轮 + 无参数调用", [U, A0, {"role": "tool", "content": "ok"}, U], [CALC], thinking=False)

# tool_call_seq 三层重建
inner = "\n<function=get_weather>\n<parameter=city>\n北京\n</parameter>\n</function>\n"
span = [TC] + enc(inner) + [TCE]
raw = {"function": {"name": "别的", "arguments": "{}"}, "raw_output": [inner, False], "template_level_protocol": server.TPL_VER,
       "raw_token_ids": server.ids_b64(span), "tokenizer_match_version": server.TOK_VER}
chk("raw_token_ids 整段原 token (含外壳)", server.tool_call_seq(raw, True) == [("t", span)])
fake = {**raw, "raw_token_ids": server.ids_b64([999001, 999002])}
chk("raw_token_ids 原样拼接 (不重新分词)", server.tool_call_seq(fake, True) == [("t", [999001, 999002])])
raw2 = {**raw, "tokenizer_match_version": "other.v9"} # tokenizer 版本不同 -> raw_output (raw_xml)
chk("raw_output (raw_xml): 原文 + 无尾随换行", server.tool_call_seq(raw2, True) == [TC, inner, TCE])
chk("raw_output (raw_xml): 尾随换行", server.tool_call_seq({**raw2, "raw_output": [inner, True]}, True) == [TC, inner, TCE, "\n"])
glm_raw = {"template_level_protocol": server.TPL_GLM, "raw_output": ["get_weather", "city", "北京"]}
chk("raw_output (glm 协议): 还原成本模板 XML", server.tool_call_seq(glm_raw, True) == [TC, inner, TCE])
chk("glm 协议非最后一个调用补换行", server.tool_call_seq(glm_raw, False) == [TC, inner, TCE, "\n"])
na = {"function": {"name": "get_weather", "arguments": {"city": "北京"}}}
chk("name/arguments 重建", server.tool_call_seq(na, True) == [TC, inner, TCE])
chk("name/arguments 重建 (arguments 为 JSON 字符串)", server.tool_call_seq({"function": {"name": "get_weather", "arguments": '{"city": "北京"}'}}, True) == [TC, inner, TCE])
for bad, tag in [({**raw2, "raw_output": [inner]}, "raw_xml 长度不是 2 报错"),
                 ({**raw2, "raw_output": ["x", "y"]}, "raw_xml 第二项非 bool 报错"),
                 ({"template_level_protocol": server.TPL_GLM, "raw_output": ["f", "k"]}, "glm 协议偶数段报错"),
                 ({**raw, "raw_token_ids": "@@@"}, "raw_token_ids 非法 base64 报错"),
                 ({"function": {"arguments": {}}}, "缺 name 报错"),
                 ({"function": {"name": "f", "arguments": "{bad"}}, "arguments 非法 JSON 报错")]:
    try:
        server.tool_call_seq(bad, True)
        chk(tag, False)
    except server.BadRequest:
        chk(tag, True)

# 解析: best effort, 永不报错
props = server.tool_props([WEATHER])
chk("tool_props", props == {"get_weather": {"city": "string", "days": "integer", "detail": "boolean", "tags": "array"}})
name, args, err = server.parse_xml_call("\n<function=get_weather>\n<parameter=city>\n123\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=detail>\ntrue\n</parameter>\n<parameter=tags>\n[\"x\", 1]\n</parameter>\n</function>\n", props)
chk("类型解析: string 原样 (哪怕像数字), 其它按 JSON", (name, args, err) == ("get_weather", {"city": "123", "days": 3, "detail": True, "tags": ["x", 1]}, None))
name, args, err = server.parse_xml_call("\n<function=get_weather>\n<parameter=days>\n不是数字\n</parameter>\n<parameter=未知>\n42\n</parameter>\n</function>\n", props)
chk("解析失败 / 未声明参数保持字符串", args == {"days": "不是数字", "未知": "42"} and err is None)
name, args, err = server.parse_xml_call("\n<function=f>\n<parameter=a>\n第一行\n第二行\n</parameter>\n</function>\n", props)
chk("多行参数值 (只摘结构换行)", args == {"a": "第一行\n第二行"})
name, args, err = server.parse_xml_call("\n<function=f>\n<parameter=a>\n值里有\n</parameter>\n这几个字\n</parameter>\n<parameter=b>\n1\n</parameter>\n</function>\n", props)
chk("值内 </parameter> 不截断 (带前瞻)", args == {"a": "值里有\n</parameter>\n这几个字", "b": "1"})
name, args, err = server.parse_xml_call("\n<function=f>\n<parameter=k>\nA\n</parameter>\n<parameter=k>\nB\n</parameter>\n</function>\n", props)
chk("重复参数名后者覆盖", args == {"k": "B"})
name, args, err = server.parse_xml_call("这里什么格式都没有", props)
chk("解析不出: 固定函数名 + 错误字段, 不报错", name == "__unparsed__" and args == {} and err is not None)

# parse_tool_calls: token 级 + raw 往返
span1 = [TC] + enc("\n<function=calc>\n<parameter=expr>\n1+1\n</parameter>\n</function>\n") + [TCE]
span2 = [TC] + enc("\n<function=calc>\n<parameter=expr>\n2*3\n</parameter>\n</function>\n") + [TCE]
toks = span1 + [198] + span2 # 调用间一个换行
calls = server.parse_tool_calls(toks, {})
chk("并行调用解析 + 尾随换行归属", len(calls) == 2 and calls[0]["raw_output"][1] is True and calls[1]["raw_output"][1] is False)
chk("raw_token_ids 往返一致", server.b64_ids(calls[0]["raw_token_ids"]) == span1 + [198] and server.b64_ids(calls[1]["raw_token_ids"]) == span2)
chk("raw_output 原文一致", calls[1]["raw_output"][0] == "\n<function=calc>\n<parameter=expr>\n2*3\n</parameter>\n</function>\n")
chk("arguments 解析", json.loads(calls[1]["function"]["arguments"]) == {"expr": "2*3"} and "parse_error" not in calls[1])
chk("协议标识", calls[0]["template_level_protocol"] == server.TPL_VER and calls[0]["tokenizer_match_version"] == server.TOK_VER)
part = span1 + [198, TC] + enc("\n<function=calc>") # 第二个没结束 (长度截断)
chk("未完成的调用丢弃", len(server.parse_tool_calls(part, {})) == 1)
bad_span = [TC] + enc("乱七八糟") + [TCE]
calls = server.parse_tool_calls(bad_span, {})
chk("块内乱码: __unparsed__ + parse_error + raw 完整", calls[0]["function"]["name"] == "__unparsed__" and calls[0]["parse_error"] and calls[0]["raw_output"] == ["乱七八糟", False])

# 请求级校验
def bp(body):
    try:
        server.build_prompt(body)
        return None
    except server.BadRequest as e:
        return str(e)
AC = {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": {"name": "calc", "arguments": {}}}, {"id": "b", "function": {"name": "calc", "arguments": {}}}]}
TA, TB = {"role": "tool", "tool_call_id": "a", "content": "1"}, {"role": "tool", "tool_call_id": "b", "content": "2"}
chk("tools 空列表 400", bp({"messages": [U], "tools": []}) is not None)
chk("带 tool_calls 的 assistant 不跟结果 400", bp({"messages": [U, AC, U]}) is not None)
chk("结果数量不足 400", bp({"messages": [U, AC, TA, U]}) is not None)
chk("结果顺序不符 400", bp({"messages": [U, AC, TB, TA, U]}) is not None)
chk("结尾是带 tool_calls 的 assistant 400", bp({"messages": [U, AC]}) is not None)
chk("数量顺序正确通过", bp({"messages": [U, AC, TA, TB, U]}) is None)
chk("关闭函数调用时历史里的调用照常渲染", bp({"messages": [U, AC, TA, TB, U]}) is None and server.build_prompt({"messages": [U, AC, TA, TB, U]})["tools"] is False)
p = server.build_prompt({"messages": [U], "tools": [WEATHER], "tool_choice": "none"})
chk("tools 是唯一开关 (tool_choice 忽略)", p["tools"] is True)

# Decoder: 函数调用段分流
dec = server.Decoder(True)
stream = enc("想。") + [qwen.THINK_END] + enc("好的\n\n") + span1 + [198] + span2 + [248046]
outs = [dec.push(t) for t in stream]
chk("Decoder: 正文含分隔 \\n\\n, 不含调用段", dec.reasoning == "想。" and dec.content == "好的\n\n" and dec.ids["content"] == enc("好的\n\n"))
chk("Decoder: tool_toks 完整且不含停止 token", dec.tool_toks == span1 + [198] + span2)
chk("Decoder: 调用段每个 token 返回空串", all(t == "" for _, t in outs[len(enc('想。')) + 1 + len(enc('好的\n\n')):]))

print(f"{'✅ 全部通过' if not fails else f'❌ 失败 {fails}'}", flush=True)
sys.exit(1 if fails else 0)

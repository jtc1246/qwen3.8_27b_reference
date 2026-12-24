# GPTQ 校准语料对比实验材料 (2026-12-23)

结果与结论见 [../lowbit_quant_experiments.md](../lowbit_quant_experiments.md) 第 9 节, 本目录存放
语料文件、生成代码与制作说明。实验设置: 除校准语料外, 量化配方 (2bit affine s128+b32,
seq_quant.py --bits 2 --group 32 --affine)、评测 (eval_mix.py, 注意力替换 q4_K 母版, 12 题日常集,
同一 bf16 参考) 与主文档第 0 节 "专家: 2bit affine s128+b32 (GPTQ), 剩余: q4_K" 行 (74.18%) 逐参数一致。

## 1. 语料一览

所有语料均为 512 条对话, 渲染口径与主文档第 2 节一致: 官方 chat 模板, add_generation_prompt=False,
add_special_tokens=False, 截断 4096 token, batch=1。"中文对话" 判定 (对话级): 先排日语 —
假名字符 (平假名/片假名/扩展/半角) 超过全对话字符 2% 直接判日语; 否则用户侧或助手侧消息拼接后
中文字符 (U+4E00-9FFF) 占比 >=40% 任一满足即算中文。

| 语料 | token 总数 | 单条 token 中位/p90/最长 | 单条字节 中位/p90 | 触发 4096 运行时截断 | 中文对话 |
|---|---|---|---|---|---|
| open-perfectblend (基线) | 289,337 | 431 / 1154 / 3998 | — | 0 | ~0 |
| 个人 ChatGPT 2023-24 | 670,347 | 968 / 2667 / 4096 | 3801 / 10667 | 23 | 256 (50.0%) |
| ShareChat 随机 | 1,163,899 | 1927 / 4096 / 4096 | 8380 / 40959 | 136 | 13 (2.5%) |
| ShareChat 中文约半 | 1,286,983 | 2425 / 4096 / 4096 | 10077 / 40959 | 174 | 257 (50.2%) |
| on-policy (cn50 问题+自生成) | 1,510,658 | 3655 / 4096 / 4096 | 14541 / 23245 | 240 | 248 (48.4%) |

### 1.1 基线: open-perfectblend

即主文档第 2 节的校准数据 (HuggingFace `mlabonne/open-perfectblend`, train 前 512 条 shuffle(seed=42)),
74.18% 的 baseline 行就是用它量化的, 本实验未重跑。

### 1.2 个人 ChatGPT 2023-24 (数据私人, 不随仓库分发)

来源为本人 ChatGPT 账号的两次数据导出 (2023-10 与 2026-05, 无重合), **原始对话与导出的 json 均为
私人信息, 不公开**; 选取规则、统计与生成代码 ([calib_gpt_select.py](calib_gpt_select.py)) 公开如下:

1. 真实时间 (最早消息时间戳, 对话级时间戳有被导出改写为导出日的) 在 2024-12-01 之前 —
   该账号的注入式 custom instructions 从 2024-12 开始出现;
2. 剔除 GPTs (conversation_template_id / gizmo_id 非空);
3. 设定/系统信息分两类: 新格式 user_editable_context (内容以 OpenAI 注入包装为主) 与空标记的剔除;
   老格式 metadata.user_context_message_data (2023 年, 全是用户自己写的原文) 保留参选,
   长度过滤时设定字节并入第一条用户消息, 存储时作为单独的 system 条目放在对话最前;
4. 消息树沿 parent 指针取最长链 (消息数最多, 并列取总字节大), 只保留 user/assistant 的
   text/multimodal_text 字符串部分, 跳过隐藏消息, 连续同角色合并;
5. 链不足 2 轮或首条非 user 的不要; 首问 >1600 字节的不要; 整链 <2048 字节的不要;
6. 候选 2028 条, random.seed(42) 随机 512 条 (2023 导出 100 + 2024 年 412, 含 system 条目 1 条);
7. 存储规则 (与 ShareChat 语料相同): 超过 40960 字节只存前 40960 字节 (3 条) —— 1 token 无论如何
   抵不了 10 字节, 40960 字节在任何模型下都必然 >=4096 token, 截掉的尾部任何模型都用不到;
   截短存储不允许低于这个界, 避免"存的是截过的不完整对话、某些模型下却填不满 4096 窗口"。

首问字节: 中位 58 / p90 773 / 最长 1576。

### 1.3 ShareChat 两套 (json 随本目录分发)

来源: HuggingFace 数据集 [sharechat-corpus/ShareChat](https://huggingface.co/datasets/sharechat-corpus/ShareChat)
(v2, 2026-12; CC BY-NC 4.0, auto 门控需同意协议) 的 ChatGPT 子集 `data/chatgpt.csv` —— 111,240 条
用户主动分享到公开链接的真实 ChatGPT 对话 (2022-12 ~ 2026-09, PII 已由数据集作者替换为占位符)。
选这个来源的理由: 对话主人就是真实 chatgpt.com 用户群体 (分享按钮是产品内置功能), 相比
WildChat (免费代理人群) / lmsys-chat-1m (Arena 测评人群) 最接近"随机 ChatGPT 用户"; 偏差是只含
被主动分享的对话 (内容偏可展示, 对话偏长)。语言分布: English 62%, Japanese 22% (爬取来源超采),
按上文中文标准仅 1.8% 为中文。

生成代码 [sharechat_select.py](sharechat_select.py), 过滤与 1.2 一致 (该数据无消息树/设定概念):
只用 plain_text 列 (thinking/工具调用/附件不管), 连续同角色合并后链 >=2 条且首条 user,
首问 <=1600 字节, 整链 >=2048 字节, 存储超 40960 字节只存前 40960 字节; 候选 85,563 条。

- **[sharechat_all_512.json](sharechat_all_512.json)** (ShareChat 随机): 候选池 random.seed(42) 随机 512,
  语言为自然分布。
- **[sharechat_cn50_512.json](sharechat_cn50_512.json)** (ShareChat 中文约半): 候选池按中文标准分为
  中文 1654 / 非中文 83,909 两类, 中文全部 + 等量随机非中文组成 3308 条新池, 再随机 512
  (seed 42, 两次抽取同一 RNG 流); 最终中文 257 条。

### 1.4 on-policy: cn50 池问题 + qwen3.8-27b 自生成回复 (json 随本目录分发)

**[sharechat_cn50_onpolicy_qwen3.8_27b_512.json](sharechat_cn50_onpolicy_qwen3.8_27b_512.json)**,
生成代码 [gen_onpolicy.py](gen_onpolicy.py)。用户问题来自 1.3 的 cn50 候选池 (3308 条,
处理顺序 random.Random(42) 打乱后冻结), 助手回复全部由 qwen3.8-27b 自己生成:
OpenRouter 的 Cerebras 端点 (fp16), temperature 0, 思考关闭 (reasoning: {enabled: false}),
max_tokens 2048。该端点经验证串行与并发下输出逐字节确定 (Crusoe bf16 端点长输出不确定,
带 seed 也不行, 因此弃用); 整条流水线在"API 确定"前提下完全可复现。
多轮 = 下一条用户问题接在已生成回复后; 已完成轮渲染 >=4608 token (4096 + 512 余量) 后停止
生成后续轮, 保证截停对话在使用时的 4096 截断下必然填满窗口 (512 条中 240 条截停填满,
其余为完整对话, 其中落在 4096~4607 的 33 条已逐一核实均为用户轮次耗尽)。
按冻结顺序逐批 64 条并发, 每批后统计合格 (全部调用成功且整链 >=2048 字节), 累计 >=512 停止、
末批按批内顺序取前 X; 实际 9 批 576 条, 过短剔 21、0 失败, 选中前 512。
运行脚本需在同目录放 OpenRouter key 文件 or_key.txt (不随仓库分发), 并发超过 ~16 会被 429
限流 (重试需按瞬态错误长期退避); 全部请求/响应逐条记录 (api_log.jsonl, 仓库外), 重跑回放
已成功调用、不重复计费。生成花费约 $6 (含被限流浪费的首轮)。

## 2. json 格式

UTF-8 json, 顶层数组, 每项一条对话:

```json
[{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}]
```

`from`: `human` (用户) / `gpt` (助手) / `system` (仅个人语料的少量对话, 位于最前)。
除可选的开头 system 外以 human 开头、human/gpt 交替。渲染时 human→user, gpt→assistant,
system→system, 其余口径见第 1 节开头。

## 3. 量化与评测复现

实验脚本在仓库外的实验目录 (与主文档同一套: seq_quant.py / export_qdq.py / eval_mix.py),
seq_quant.py 为本实验新增 `--calib` 参数: 传 json 时直接使用文件中全部条目 (json 已是最终 512 条,
不再做 train[:512]/shuffle 抽样), 为空时维持原 parquet 路径。每套语料三步:

```bash
CT_ENFORCE_EAGER=1 python -u seq_quant.py --bits 2 --group 32 --affine \
    --work ckpt_int2_aff_<名> --calib <语料json>
python -u export_qdq.py --work ckpt_int2_aff_<名> --out ckpt_int2_aff_<名>/export_qdq
python -u eval_mix.py --model ckpt_int2_aff_<名>/export_qdq --plain --ref daily_ref.pt
```

本目录两个生成脚本的默认输入路径为本机路径 (个人导出目录 / 本机下载的 chatgpt.csv),
其它环境用 `--data-dir` / `--csv` / `--model` 覆盖; 个人语料的原始数据不公开, 该脚本仅供
查阅规则与在同类导出上复用。

资源开销参考: 显存占用形态与语料无关 (逐层驱动, 单样本 <=4096 token); 语料变长主要增加
CPU 侧边界激活 (token数 × hidden 5120 × bf16, 1.29M token 约 13GB) 与每层断点落盘体积,
量化耗时近似随 token 总数线性 (289k→1.5h, 670k→1.9h, 1.16M→2.3h, 1.29M→2.4h, RTX 6000D 单卡)。

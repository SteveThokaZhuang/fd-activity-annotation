# 全双工行为标注 Pipeline V1（无 EOT）

## 目标

输入为 FA 压缩 JSON。默认 `speaker_1` 是 user（speaker A），`speaker_2` 是 agent（speaker B）。先把两个说话人的 speech turn 恢复到同一条时间轴，再用秒级规则筛选明确样本，把歧义样本送给 LLM。

本版本不使用 EOT。LLM 只处理规则无法从时间关系确定的事件。

## 行为定义

| 行为 | 含义 |
|---|---|
| `backchannel` | 附和、短暂插入，不夺取话轮 |
| `interruption` | 打断并夺取当前话轮 |
| `weak_interruption` | 有抢话意图但未成功，原说话人保持话轮 |
| `yield` | 前一方正常说完后把话轮交给另一方 |
| `think` | user 的话轮出现状态变化，话轮内部改变，开始思考新话题但暂不接话 |
| `hold` | user 的正常短暂静默 |

输出中的关系名采用用户视角：`be_backchannelled` 表示 agent 被 user 附和，`to_backchannel` 表示 user 被 agent 附和；`be_interrupted` 表示 agent 被 user 打断，`to_interrupt` 表示 user 被 agent 打断。

## 规则

### Overlap

对 user/agent 的所有有交集的 speech span 计算：

```text
overlap = min(a.end, b.end) - max(a.start, b.start)
```

- 如果一方在另一方已经开始后进入，并且延伸到对方结束之后，判为明确 interruption。
- 短 overlap（`<1s`）且没有明确夺取话轮时，生成 LLM 候选，由 LLM 在 backchannel、interruption、weak_interruption 和 yield 之间判断。若 overlap 前正在说话的一方已经表达完整、构成完整语义 turn，另一方只是正常接话，则判为 `yield`，即使时间戳存在短暂重叠也不判 interruption 或 backchannel。若尝试打断的 turn 结束后，原说话人只继续话轮 `<1.2s`，规则直接判定为成功 interruption，不再作为 weak_interruption 候选。
- 长度不明确但没有规则确认夺权的 overlap 也使用上述候选标签。
- 同时开始或较长但无法判断方向的 overlap 也进入 LLM 候选。

### Yield

只看时间轴上相邻的 `user → agent` 非 overlap turn：

- 间隔 `>2.2s`：`yield`；
- 间隔 `1.0–2.2s`：交给 LLM，任务为 `yield_vs_interruption`，上下文为边界前后各 5 秒；
- 小于 `1.0s`：不产生 yield 行为事件。

### Think / Hold

只看合并时间轴上直接相邻的两个 user speech turn。两个 user turn
之间必须是完整静音：gap 内不能有 agent 或其他 speaker 的任何 speech
覆盖。即使两个 user turn 按开始时间相邻，只要 gap 内有重叠的 agent
turn，也不生成 think/hold 事件。例如 `user(28.01–29.44) →
agent(29.24–40.37) → user(33.27–34.32) → user(40.39–45.63)` 中，
最后两个 user turn 的 gap 被 agent 覆盖，因此不生成 `think`：

- 间隔 `>2.0s`：`think`；
- 间隔 `1.2–2.0s`：交给 LLM，判断前后是否发生话题转换；
- 间隔 `<1.2s`：`hold`。

## 输入规范化

压缩 FA 文件中的 `turns` 可能按 speaker 分块保存，不能直接用数组相邻项计算间隔。处理顺序必须是：

```text
读取 turns
→ 丢弃没有 text/token/word 的条目
→ 校验 start/end
→ 加入 speaker、role、source_index
→ 合并两个 speaker 流
→ 按 start、end 排序
→ 生成 overlap / gap 事件
```

没有 speech token 的条目不出现在输出中。`timestamps` 与 `words` 只有在能明确映射到 speaker 时才参与事件构造；否则以带 speaker 的 `turns` 为准。

## 输出

输出保持 `dataset / speech_count / speeches` 外层结构。每条 speech 保存：

- 按时间排序且已过滤的 `turns`；
- 行为 `events`；
- `stats`；
- `audio_path` 和会话 ID。

LLM 候选使用 `decision: "llm"`、`label: null`，并附带 `candidate_labels`、`llm_task`、事件两侧 turn ID 和前后 5 秒的 `context`。确定规则的事件使用 `decision: "rule"`。

## 运行

```bash
python scripts/build_duplex_labels.py \
  /fdd_data/ap3/machines/obed_4gpu_2/fa_mfa_all_20261118_sample_json/basis-conversations-1500-zh.json \
  /fdd_data/ap3/machines/obed_4gpu_2/fa_mfa_all_20261118_sample_json/basis-conversations-1500-zh.labels.json
```

如说话人命名不同，使用 `--user-speaker` 和 `--agent-speaker` 覆盖默认映射。

## 代码树

```text
annotator-sz/
├── docs/
│   └── design_V1.md                 # 规则、输出格式和 LLM 协议
└── scripts/
    ├── build_duplex_labels.py       # 时间轴规范化、规则标注、LLM 候选生成
    ├── resolve_llm_labels.py        # 调用本地 Qwen，解析并回填 LLM 候选
    ├── resolve_llm_labels_transformers.py # 四卡 Transformers 后端（无服务进程）
    └── serve_qwen3_6_35b.sh         # 启动 Qwen OpenAI 兼容服务
```

运行顺序：

```bash
# 终端 1：在安装了 vLLM 的 GPU 环境启动本地模型
scripts/serve_qwen3_6_35b.sh

# 终端 2：先生成规则结果和 LLM 候选
python scripts/build_duplex_labels.py input.json rule_labels.json

# 只把 decision=llm 的事件交给 Qwen；rule 事件不会重复调用
python scripts/resolve_llm_labels.py rule_labels.json final_labels.json

# vLLM 受节点 CUDA 驱动限制时，直接用 Transformers 在四卡加载权重
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  /mnt/data/L202500293/envs/qwen3_8b_vllm_cu126/bin/python \
  scripts/resolve_llm_labels_transformers.py rule_labels.json final_labels.json \
  --batch-size 4 --max-new-tokens 128 --metric event_rate
```

默认模型路径为：

```text
/hbt_share02/202610/ob/ob_ppl_env_data/audio_pipeline_optimized/Pipeline_github_v3_Merge/models/qwen3.6-35b-a3b
```

服务默认使用四张 GPU、`127.0.0.1:18770` 和模型名 `qwen3.6-35b-a3b`，vLLM 可执行文件默认为 `/opt/conda/envs/vllm_35vl/bin/vllm`。可以通过 `VLLM_BIN`、`MODEL_PATH`、`PORT`、`TENSOR_PARALLEL_SIZE` 等环境变量覆盖启动参数。

## LLM Prompt

`resolve_llm_labels.py` 发送的 system prompt 是：

```text
你是全双工对话行为标注器。输入是按真实时间排序的 user(A) 和 agent(B) speech turn，以及一个待判断事件。

严格遵守：
1. 只根据给出的时间、说话人、文本和事件类型判断，不补造语音事实。
2. user 是 speaker A，agent 是 speaker B。
3. 先根据 event 中的 a_turn/b_turn（或 a_turn_before/a_turn_after）定位目标交互；其他 context turn 只能作为背景，不能替代目标 turn。
4. 只从 candidate_labels 中选择一个标签。
5. 只返回 JSON，不要 Markdown、解释过程或 thinking。

行为定义：
- backchannel：附和、短暂插入，不尝试夺取当前话轮。
- interruption：打断并改变当前话轮控制权，后续由插入方继续说。
- weak_interruption：尝试夺取话轮但失败；插入语气较强或有接管意图，但当前说话人在尝试 turn 结束后继续保持话轮至少 `1.2s`。如果对方只继续 `<1.2s`，归为成功 interruption，并使用 `be_interrupted` 或 `to_interrupt`。
- yield：前一方已经说完后，另一方正常接话；即使 overlap 小于 1 秒，只要 overlap 前的 turn 已经表达完整、构成完整语义 turn，也使用 yield。
- think：user 的话轮内出现状态或话题变化，但暂不接话。
- hold：正常静默或短暂停顿。

方向标签：be_backchannelled=agent 被 user 附和，to_backchannel=user 被 agent 附和；be_interrupted=agent 被 user 打断，to_interrupt=user 被 agent 打断；weak_interruption 不区分方向，表示任意一方抢话失败。

示例：如果 agent 的“而且”插入 user 的长话轮，语气有接管意图但 user 没有让出话轮，应选择 weak_interruption，而不是 to_backchannel；如果只是“嗯/哦”等附和且没有抢话意图，选择 to_backchannel。
```

user message 是结构化 JSON，包含：

```json
{
  "task": "yield_vs_interruption | backchannel_vs_interruption_vs_weak_interruption | think_vs_hold_topic_change",
  "candidate_labels": ["..."],
  "event": {"event_type": "...", "gap": 1.5},
  "context": [
    {"role": "user", "start": 10.2, "end": 11.4, "text": "..."}
  ],
  "output_schema": {
    "label": "one candidate label",
    "confidence": "number from 0 to 1",
    "reason": "one short Chinese sentence grounded in the context"
  }
}
```

请求参数固定为 `temperature=0`、`max_tokens=256`，并发送 `chat_template_kwargs: {"enable_thinking": false}`。服务端使用 JSON Schema 约束输出，脚本会校验标签必须属于该事件的 `candidate_labels`；调用失败会保留 `llm.status=failed`，不会覆盖规则结果。

两个 LLM 后端都会写入 `llm_runtime`：`wall_seconds` 是生成阶段耗时，`load_seconds` 是权重加载耗时，`total_wall_seconds` 是两者之和，并记录 `gpu_count=4`。有音频时使用 `audio_seconds` 和 RTF；纯文本输入使用 `--metric event_rate`，记录 `event_count`、`events_per_second` 和 `seconds_per_event`，不计算 RTF。Transformers 后端显式使用 tokenizer 左填充，避免批处理把 padding 当作上下文。规则阶段不占用 GPU，其耗时另行由命令行 `time` 记录。

多 worker Transformers 试跑使用 `scripts/resolve_llm_labels_transformers_workers.py`：每个 worker 独立加载一份通过 `device_map=auto` 跨四卡分片的模型，主进程切分待判断事件并行调度，再按 speech/event 位置合并结果。文本输入使用 `event_rate`，结果中的 `llm_runtime` 记录 `worker_count`、并行推理墙钟时间、总耗时和每个 worker 的明细。

英文数据使用 `SYSTEM_PROMPT_EN`，通过 `--prompt-language en` 选择。它保留相同的标签、时间规则和完整静音 gap 约束，只将行为定义、判断要求和 reason 输出语言改为英文；中文数据继续使用默认的中文 prompt。

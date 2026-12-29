# FD Activity Annotation · 全双工行为标注器

本项目接在团队的 `fa-annotation-final` 预处理流程之后。它将双人对话的两路发言合并到同一条时间轴，标出附和、打断、正常接话和用户停顿等事件。每个事件都可以通过话轮 ID 回查原文和时间。

标注分两步。先在 CPU 上用时间规则确定一部分标签，再让大语言模型（LLM）根据事件附近的文本和时间判断剩余候选。两个阶段都不读取音频。只想检查时间轴或抽查候选时，运行第一步即可。

## 快速试跑

在本仓库根目录执行以下命令。规则阶段只用 Python 标准库。

```bash
mkdir -p work
cat > work/demo.json <<'JSON'
{
  "speech_id": "demo",
  "chunks": [
    {"speaker": "speaker_1", "start": 0.0, "end": 1.0, "text": "我想问一下"},
    {"speaker": "speaker_1", "start": 1.5, "end": 3.0, "text": "明天几点开门？"},
    {"speaker": "speaker_2", "start": 4.5, "end": 6.0, "text": "早上九点。"}
  ]
}
JSON
python3 scripts/build_duplex_labels.py work/demo.json work/demo.labels.json
python3 - <<'PY'
import json
with open("work/demo.labels.json", encoding="utf-8") as f:
    speech = json.load(f)["speeches"][0]
for e in speech["events"]:
    print(e["boundary"], e["event_type"], e["decision"], e["label"])
PY
```

预期输出如下。

```text
1.0 user_silence rule hold
3.0 yield_candidate llm None
```

用户的两段发言之间静音 0.5 秒，规则直接标为 `hold`。随后对方在 1.5 秒后接话，模型需要结合语义判断是正常接话还是打断。此时 JSON 中的 `label` 为 `null`。

## 接入 fa-annotation-final

上游完成 ROVER 转写聚合、MFA / Qwen 强制对齐（FA）、失败回收和异常筛选后，从本次运行的 `<output-root>` 取数。上游运行参数见同级仓库的 `fa-annotation-final/README.md`。

| 上游产物 | 用法 |
| --- | --- |
| `fa_data/<speech-id>.json` | 推荐输入。每个文件是一条通过筛选的对话。 |
| `fa_data/clean_summary.json` | 用 `clean_speeches` 核对条数，打包时跳过。 |
| `fa_anomalies/` | 单独复核异常原因，避免混入正常批次。 |
| `speech_fa_reconciled/speech_archive.json` | 回收后的全量保留记录，尚未剔除筛选异常。顶层是数组，不能直接传给标注脚本。 |

### 输入约定

- 脚本接受单条对话对象，或形如 `{"dataset": "demo", "speeches": [...]}` 的批量对象。优先读取 `turns` 数组，缺少时读取 `chunks`。
- 每个话轮建议提供 `speaker`、`start`、`end`、`text`。两路时间戳都用相对于同一录音起点的秒数。事件边界取自话轮起止时间，脚本不会根据 FA 的 `words` 重新切分话轮。
- 默认 `speaker_1` 是 user（A），`speaker_2` 是 agent（B）。上游的声道编号本身不能保证角色方向。若整批角色相反，给规则脚本加 `--user-speaker speaker_2 --agent-speaker speaker_1`。若方向随对话变化，先统一角色或分批运行。
- 无说话人、缺少有效时间或文本、结束早于开始的话轮会被跳过。未匹配到角色的说话人标为 `unknown`，仍会影响相邻关系和静音判断。

### 批量转换与规则标注

上游 `process_speeches.py` 在外层写入说话人和修正后的文本。若记录同时含有嵌套的 `chunk` 对象，标注器会优先读取内层，可能丢失外层字段。下面显式从外层提取 `turns`，同时检查条数、角色和空文本。将 `FA_ROOT` 换成本次上游运行目录，`DATASET` 换成数据集名。

```bash
export FA_ROOT=/path/to/output-root
export DATASET=my_dataset
mkdir -p work
python3 - <<'PY'
import json, os
from pathlib import Path

root = Path(os.environ["FA_ROOT"]) / "fa_data"
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

summary = root / "clean_summary.json"
expected = read(summary)["clean_speeches"]
speeches = []
for path in sorted(root.glob("*.json")):
    if path == summary:
        continue
    row = read(path)
    turns = [{k: c[k] for k in ("speaker", "start", "end", "text")}
             for c in row["chunks"]]
    if {t["speaker"] for t in turns} != {"speaker_1", "speaker_2"}:
        raise ValueError(f"{path} 需要检查说话人")
    if any(not (t["text"] or "").strip() for t in turns):
        raise ValueError(f"{path} 存在空文本")
    speeches.append({"speech_id": row["speech_id"], "turns": turns})
if not speeches or len(speeches) != expected:
    raise ValueError(f"读取 {len(speeches)} 条，预期 {expected} 条")
doc = {"dataset": os.environ["DATASET"], "speeches": speeches}
Path("work/input.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
PY
python3 scripts/build_duplex_labels.py work/input.json work/data.labels.json
```

转换只保留标注所需字段。请保留原始 FA 文件，以便用输出的 `conversation_id` 对应上游 `speech_id`，再用 `turns[].source_index` 回查原始 `chunks` 下标。大数据集可按对话拆批，保持每条对话完整。

## 事件和判定规则

方向标签以 **agent** 为参照。比如 user 说“嗯”来附和 agent，对应 `be_backchannelled`。

| 行为 | user 发起 | agent 发起 |
| --- | --- | --- |
| 附和，无意抢话 | `be_backchannelled` | `to_backchannel` |
| 成功打断对方 | `be_interrupted` | `to_interrupt` |
| 尝试抢话但未成功 | `weak_interruption` | `weak_interruption` |

其余标签包括正常交接话轮的 `yield`、用户正常停顿的 `hold`，以及用户停顿期间出现状态或话题变化的 `think`。

规则脚本按起始时间合并两路话轮。下表中的时间单位均为秒，阈值以 [build_duplex_labels.py](scripts/build_duplex_labels.py) 为准。

| 场景 | 处理方式 |
| --- | --- |
| 双方重叠小于 1 秒 | 若插入话轮完全包含在对方话轮内，且插入结束后对方继续说话不足 1.2 秒，按方向判为成功打断。其余交给 LLM 判断附和、打断、抢话失败或正常接话。 |
| 双方重叠至少 1 秒 | 一方在另一方发言期间开始并晚于对方结束，判为该方成功打断。其余交给 LLM。 |
| agent 两段发言间有不足 1 秒的正间隔，user 短发言完全落在其中 | 生成 `short_pause_insertion`，由 LLM 判断附和、打断或抢话失败。 |
| 相邻 user → agent，无重叠 | 间隔大于 2.2 秒判为 `yield`，1 至 2.2 秒（含两端）交给 LLM 判断 `yield` 或 `to_interrupt`。不足 1 秒不生成此类事件。 |
| 相邻 user → user，间隔内无任何发言覆盖 | 小于 1.2 秒判为 `hold`，达到 2 秒判为 `think`，其余交给 LLM。 |

每个事件的 `context` 收录与事件边界前后各 5 秒相交的完整话轮。模型从该事件的 `candidate_labels` 中选择一个标签。

## 补全 LLM 候选

以下两种方式任选一种。示例使用 Qwen3.6-35B-A3B。可先追加 `--limit 10` 试跑，默认处理全部待判事件。

### 本地 Transformers

准备与 GPU 驱动匹配的 PyTorch、支持该模型的 Transformers 和 Accelerate。脚本用 BF16 和 `device_map="auto"` 加载权重。以下为四卡示例。

```bash
export MODEL_PATH=/path/to/qwen3.6-35b-a3b
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 scripts/resolve_llm_labels_transformers.py \
  work/data.labels.json work/data.final.json \
  --model-path "$MODEL_PATH" --batch-size 4 --prompt-language zh
```

英文提示词用 `--prompt-language en`。多进程入口为 [resolve_llm_labels_transformers_workers.py](scripts/resolve_llm_labels_transformers_workers.py)，每个 worker 加载一份模型，设置 `--workers` 时需预留显存。

### vLLM 服务

在已安装 vLLM 的环境中启动服务。若已有兼容服务，可直接执行客户端命令，并按需指定 `--endpoint` 和 `--model`。

```bash
MODEL_PATH=/path/to/qwen3.6-35b-a3b VLLM_BIN="$(command -v vllm)" \
  CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/serve_qwen3_6_35b.sh
```

待服务就绪，在另一个终端执行以下命令。

```bash
python3 scripts/resolve_llm_labels.py work/data.labels.json work/data.final.json \
  --endpoint http://127.0.0.1:18770/v1/chat/completions \
  --model qwen3.6-35b-a3b --model-path /path/to/qwen3.6-35b-a3b
```

## 验收与重跑

输出格式为 `duplex_labels.v1`。每条 `speeches[]` 包含排序后的 `turns`、按边界排序的 `events` 和规则阶段的 `stats`。事件 ID 在每条对话内重新编号，跨对话定位时同时使用 `conversation_id` 和 `event_id`。

**读取最终标签用 `events[].label`。** `decision` 记录判定来源，模型成功后仍为 `llm`。`stats.llm_candidate_count` 记录最初的候选数。可用以下命令统计标签分布并检查漏标。

```bash
python3 - <<'PY'
import json
from collections import Counter
with open("work/data.final.json", encoding="utf-8") as f:
    speeches = json.load(f)["speeches"]
events = [e for s in speeches for e in s["events"]]
print("对话数", len(speeches), "事件数", len(events))
print("标签分布", Counter(e["label"] for e in events))
print("未标注", sum(not e["label"] for e in events))
print("模型失败", sum(e.get("llm", {}).get("status") == "failed" for e in events))
print("话轮被过滤的对话数", sum(s["stats"]["input_turn_count"] !=
      s["stats"]["speech_turn_count"] for s in speeches))
PY
```

- 若有失败，查看事件的 `llm.error`。将已有的 `work/data.final.json` 作为同一补标脚本的输入，改用新输出文件并去掉 `--limit`，脚本会跳过已有 `llm.label` 的事件。
- 若有效话轮数异常或事件过少，检查输入层级、时间单位和 `role_mapping`。修正后从规则阶段重跑。
- `rule_runtime` 和 `llm_runtime` 分别记录两个阶段的耗时。规则阶段的 `audio_seconds` 按各对话从最早开始到最晚结束的跨度求和，包含中间静音。

更多资料见[设计说明](docs/design_V1.md)、[四卡试跑记录](docs/trial_20261120.md)和[多机队列说明](run_scripts/README_dynamic_queue.md)。多机调度器使用团队环境中的机器和路径配置，部署前需核对。

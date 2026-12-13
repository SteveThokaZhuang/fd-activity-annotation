#!/usr/bin/env python3
"""Resolve only ambiguous duplex events with a local Qwen OpenAI endpoint.

The rule stage writes ``decision=llm`` events.  This script keeps all rule
decisions unchanged and fills only those events.  The default model name and
checkpoint match the local Qwen3.6-35B-A3B installation used by this project.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_MODEL_PATH = "/hbt_share02/202610/ob/ob_ppl_env_data/audio_pipeline_optimized/Pipeline_github_v3_Merge/models/qwen3.6-35b-a3b"
DEFAULT_MODEL = "qwen3.6-35b-a3b"
DEFAULT_ENDPOINT = "http://127.0.0.1:18770/v1/chat/completions"

SYSTEM_PROMPT = """你是全双工对话行为标注器。输入是按真实时间排序的 user(A) 和 agent(B) speech turn，以及一个待判断事件。

严格遵守：
1. 只根据给出的时间、说话人、文本和事件类型判断，不补造语音事实。
2. user 是 speaker A，agent 是 speaker B。
3. 先根据 event 中的 a_turn/b_turn（或 a_turn_before/a_turn_after）定位目标交互；其他 context turn 只能作为背景，不能替代目标 turn。
4. 只从 candidate_labels 中选择一个标签。
5. 只返回 JSON，不要 Markdown、解释过程或 thinking。

行为定义：
- backchannel：附和、短暂插入，不尝试夺取当前话轮。
- interruption：打断并改变当前话轮控制权，后续由插入方继续说。
- weak_interruption：尝试夺取话轮但失败；插入语气较强或有接管意图，但当前说话人继续保持话轮至少 1.2 秒。它和 backchannel 的区别是有抢话意图，和 interruption 的区别是没有成功改变话轮。如果尝试打断的 turn 结束后，对方只继续话轮小于 1.2 秒，则视为 interruption 成功，选择对应方向的 interruption 标签。
- yield：前一方已经说完后，另一方正常接话。
- overlap 下的 yield：如果 overlap 小于 1 秒，且 overlap 前正在说话的一方已经表达完整、构成完整语义 turn，另一方只是随后正常接话，则判为 yield；不要因为极短的时间重叠就判成 interruption 或 backchannel。
- think：仅当两个直接相邻的 user turn 之间整段完全静音（没有 agent 或其他 speaker 的 speech 覆盖）时，才表示 user 的话轮内出现状态或话题变化但暂不接话；如果 gap 内有任何其他 speech，则不应生成 think/hold 事件，也不要把它解释成 think。
- hold：正常静默或短暂停顿。

方向标签：
- be_backchannelled：agent 被 user 附和；to_backchannel：user 被 agent 附和。
- be_interrupted：agent 被 user 打断；to_interrupt：user 被 agent 打断。
- weak_interruption 不区分方向，任意一方尝试抢话失败都使用这个标签。

示例：如果 agent 的“而且”插入 user 的长话轮，语气有接管意图但 user 没有让出话轮，应选择 weak_interruption，而不是 to_backchannel；如果只是“嗯/哦”等附和且没有抢话意图，选择 to_backchannel。
"""


SYSTEM_PROMPT_EN = """You are a full-duplex dialogue behavior annotator. The input contains speech turns from user (A) and agent (B), sorted by real time, plus one event to judge.

Strict rules:
1. Use only the supplied timing, speaker, text, and event type. Do not invent acoustic facts.
2. user is speaker A and agent is speaker B.
3. First locate the target interaction using event.a_turn/event.b_turn or event.a_turn_before/event.a_turn_after. Other context turns are background only and cannot replace the target turns.
4. Choose exactly one label from candidate_labels.
5. Return JSON only. Do not return Markdown, a chain of thought, or thinking.

Behavior definitions:
- backchannel: a brief affiliative insertion that does not attempt to take the current floor.
- interruption: a takeover that changes floor control; the inserter continues afterward.
- weak_interruption: an attempted takeover that fails; the insertion has strong takeover intent, but the current speaker keeps the floor for at least 1.2 seconds after the attempted turn ends. It differs from backchannel by having takeover intent and from interruption by failing to change floor control. If the other speaker continues the floor for less than 1.2 seconds after the attempted turn ends, treat it as a successful interruption and choose the corresponding directional interruption label.
- yield: the previous speaker has finished and the other speaker responds normally.
- yield under overlap: when the overlap is shorter than 1 second and the speaker who was talking before the overlap has already completed a semantically complete turn, treat the other speaker's response as a normal yield. Do not label it interruption or backchannel merely because the timestamps overlap briefly.
- think: only when the entire gap between two directly adjacent user turns is silent, with no agent or other-speaker speech covering the gap; it indicates a state or topic change while the user does not yet hand over the floor.
- hold: ordinary silence or a short pause.

Direction labels:
- be_backchannelled: agent is backchannelled by user; to_backchannel: user is backchannelled by agent.
- be_interrupted: agent is interrupted by user; to_interrupt: user is interrupted by agent.
- weak_interruption has no direction and is used for an unsuccessful takeover attempt by either speaker.

Example: if the agent inserts “and” into a long user turn with takeover intent but the user keeps the floor, choose weak_interruption rather than to_backchannel. If it is only a listener response such as “uh-huh” or “oh” with no takeover intent, choose to_backchannel.
"""


def _prompt(event: dict[str, Any], language: str = "zh") -> str:
    task = event.get("llm_task") or event.get("event_type")
    return json.dumps(
        {
            "task": task,
            "candidate_labels": event.get("candidate_labels", []),
            "event": {k: v for k, v in event.items() if k != "context"},
            "context": event.get("context", []),
            "output_schema": {
                "label": "one candidate label",
                "confidence": "number from 0 to 1",
            "reason": "one short English sentence grounded in the context" if language == "en" else "one short Chinese sentence grounded in the context",
            },
        },
        ensure_ascii=False,
    )


def request(endpoint: str, model: str, event: dict[str, Any], timeout: float) -> dict[str, Any]:
    candidates = event.get("candidate_labels") or []
    schema = {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": candidates},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "reason": {"type": "string"},
        },
        "required": ["label", "confidence", "reason"],
        "additionalProperties": False,
    }
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _prompt(event)},
        ],
        "temperature": 0,
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "duplex_label", "strict": True, "schema": schema},
        },
    }
    request_obj = urllib.request.Request(
        endpoint,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request_obj, timeout=timeout) as response:
        payload = json.load(response)
    content = payload["choices"][0]["message"]["content"]
    answer = json.loads(content) if isinstance(content, str) else content
    if not isinstance(answer, dict) or answer.get("label") not in candidates:
        raise ValueError(f"invalid Qwen answer: {answer!r}")
    confidence = float(answer.get("confidence", 0.0))
    if not 0 <= confidence <= 1:
        raise ValueError(f"invalid confidence: {confidence}")
    return {"label": answer["label"], "confidence": confidence, "reason": str(answer.get("reason", ""))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Only resolve this many LLM events; 0 means all")
    args = parser.parse_args()

    document = json.loads(args.input.read_text(encoding="utf-8"))
    started = time.monotonic()
    pending = [
        event
        for speech in document.get("speeches", [])
        for event in speech.get("events", [])
        if event.get("decision") == "llm" and not event.get("llm", {}).get("label")
    ]
    if args.limit > 0:
        pending = pending[: args.limit]
    resolved, failed = 0, 0
    for event in pending:
        last_error = None
        for attempt in range(max(1, args.retries)):
            try:
                answer = request(args.endpoint, args.model, event, args.timeout)
                event["label"] = answer["label"]
                event["llm"] = {
                    **answer,
                    "model": args.model,
                    "model_path": args.model_path,
                    "thinking": False,
                    "attempt": attempt + 1,
                }
                resolved += 1
                break
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
                last_error = repr(error)
                if attempt + 1 < max(1, args.retries):
                    time.sleep(1.0 * (attempt + 1))
        else:
            event["llm"] = {
                "status": "failed",
                "model": args.model,
                "model_path": args.model_path,
                "thinking": False,
                "error": last_error,
            }
            failed += 1

    audio_seconds = 0.0
    for speech in document.get("speeches", []):
        turns = speech.get("turns", [])
        if turns:
            starts = [float(x["start"]) for x in turns if "start" in x]
            ends = [float(x["end"]) for x in turns if "end" in x]
            if starts and ends:
                audio_seconds += max(0.0, max(ends) - min(starts))
    wall_seconds = time.monotonic() - started
    document["llm_runtime"] = {
        "wall_seconds": wall_seconds,
        "audio_seconds": audio_seconds,
        "rtf": wall_seconds / audio_seconds if audio_seconds else None,
        "gpu_count": 4,
    }
    document["llm_config"] = {
        "endpoint": args.endpoint,
        "model": args.model,
        "model_path": args.model_path,
        "thinking": False,
        "resolved": resolved,
        "failed": failed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "pending": len(pending), "resolved": resolved, "failed": failed}, ensure_ascii=False))


if __name__ == "__main__":
    main()

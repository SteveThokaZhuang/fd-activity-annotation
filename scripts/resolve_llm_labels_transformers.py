#!/usr/bin/env python3
"""Resolve ambiguous events with Qwen3.6 through local Transformers on 4 GPUs.

This is the no-server fallback for nodes where the installed vLLM/CUDA
combination cannot initialize.  It keeps the same prompt and output contract
as ``resolve_llm_labels.py`` and loads the checkpoint once with
``device_map=auto`` across the visible GPUs.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from resolve_llm_labels import DEFAULT_MODEL, DEFAULT_MODEL_PATH, SYSTEM_PROMPT, SYSTEM_PROMPT_EN, _prompt


def _json_answer(text: str, candidates: list[str]) -> dict[str, Any]:
    """Extract the JSON object even if a backend adds a short wrapper."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"model did not return JSON: {text[:300]!r}")
    answer = json.loads(text[start : end + 1])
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
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=0, help="Only resolve this many events; 0 means all")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--metric", choices=("rtf", "event_rate"), default="rtf", help="Runtime metric; use event_rate for text-only input")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--prompt-language", choices=("zh", "en"), default="zh")
    args = parser.parse_args()

    # Imports are delayed so rule-only use does not require the large CUDA env.
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    document = json.loads(args.input.read_text(encoding="utf-8"))
    pending = [
        event
        for speech in document.get("speeches", [])
        for event in speech.get("events", [])
        if event.get("decision") == "llm" and not event.get("llm", {}).get("label")
    ]
    if args.limit > 0:
        pending = pending[: args.limit]

    load_started = time.monotonic()
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=False)
    # Decoder-only generation must left-pad batched prompts; right-padding can
    # make the model continue from padding tokens and return an empty answer.
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    load_seconds = time.monotonic() - load_started
    infer_started = time.monotonic()
    resolved, failed = 0, 0
    batch_size = max(1, args.batch_size)
    for batch_start in range(0, len(pending), batch_size):
        batch = pending[batch_start : batch_start + batch_size]
        try:
            texts = []
            for event in batch:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT_EN if args.prompt_language == "en" else SYSTEM_PROMPT},
                    {"role": "user", "content": _prompt(event, args.prompt_language)},
                ]
                texts.append(
                    processor.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            inputs = processor(text=texts, return_tensors="pt", padding=True)
            target_device = model.device
            inputs = {k: v.to(target_device) if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
            prompt_width = inputs["input_ids"].shape[1]
            decoded = processor.batch_decode(generated[:, prompt_width:], skip_special_tokens=True)
            for event, answer_text in zip(batch, decoded):
                answer = _json_answer(answer_text, event.get("candidate_labels") or [])
                event["label"] = answer["label"]
                event["llm"] = {
                    **answer,
                    "model": args.model,
                    "model_path": args.model_path,
                    "backend": "transformers",
                    "thinking": False,
                    "attempt": 1,
                }
                resolved += 1
        except (OSError, ValueError, KeyError, json.JSONDecodeError, RuntimeError) as error:
            # Retry failed batches one event at a time so one malformed response
            # cannot discard otherwise valid decisions.
            for event in batch:
                if event.get("llm", {}).get("label"):
                    continue
                last_error = repr(error)
                for attempt in range(max(1, args.retries)):
                    try:
                        messages = [
                            {"role": "system", "content": SYSTEM_PROMPT_EN if args.prompt_language == "en" else SYSTEM_PROMPT},
                            {"role": "user", "content": _prompt(event, args.prompt_language)},
                        ]
                        text = processor.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=False,
                        )
                        inputs = processor(text=[text], return_tensors="pt")
                        target_device = model.device
                        inputs = {k: v.to(target_device) if hasattr(v, "to") else v for k, v in inputs.items()}
                        with torch.inference_mode():
                            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
                        prompt_len = inputs["input_ids"].shape[1]
                        answer = _json_answer(processor.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)[0], event.get("candidate_labels") or [])
                        event["label"] = answer["label"]
                        event["llm"] = {**answer, "model": args.model, "model_path": args.model_path, "backend": "transformers", "thinking": False, "attempt": attempt + 1}
                        resolved += 1
                        break
                    except (OSError, ValueError, KeyError, json.JSONDecodeError, RuntimeError) as retry_error:
                        last_error = repr(retry_error)
                        if attempt + 1 < max(1, args.retries):
                            time.sleep(1.0 * (attempt + 1))
                else:
                    event["llm"] = {"status": "failed", "model": args.model, "model_path": args.model_path, "backend": "transformers", "thinking": False, "error": last_error}
                    failed += 1
        if (resolved + failed) % 10 == 0:
            print(json.dumps({"processed": resolved + failed, "resolved": resolved, "failed": failed}, ensure_ascii=False), flush=True)

    # Count unique labeled events; a partially successful batch may enter the
    # per-event fallback, so the loop counter is not itself authoritative.
    resolved_actual = sum(1 for event in pending if event.get("llm", {}).get("label"))
    failed_actual = sum(1 for event in pending if event.get("llm", {}).get("status") == "failed")
    audio_seconds = 0.0
    for speech in document.get("speeches", []):
        turns = speech.get("turns", [])
        if turns:
            starts = [float(x["start"]) for x in turns if "start" in x]
            ends = [float(x["end"]) for x in turns if "end" in x]
            if starts and ends:
                audio_seconds += max(0.0, max(ends) - min(starts))
    infer_seconds = time.monotonic() - infer_started
    total_seconds = time.monotonic() - load_started
    runtime = {
        "load_seconds": load_seconds,
        "wall_seconds": infer_seconds,
        "total_wall_seconds": total_seconds,
        "gpu_count": torch.cuda.device_count(),
        "metric": args.metric,
    }
    if args.metric == "event_rate":
        runtime.update(
            {
                "event_count": len(pending),
                "events_per_second": len(pending) / infer_seconds if infer_seconds else None,
                "seconds_per_event": infer_seconds / len(pending) if pending else None,
            }
        )
    else:
        runtime.update(
            {
                "audio_seconds": audio_seconds,
                "rtf": infer_seconds / audio_seconds if audio_seconds else None,
                "total_rtf": total_seconds / audio_seconds if audio_seconds else None,
            }
        )
    document["llm_runtime"] = runtime
    document["llm_config"] = {
        "backend": "transformers",
        "model": args.model,
        "model_path": args.model_path,
        "thinking": False,
        "prompt_language": args.prompt_language,
        "metric": args.metric,
        "resolved": resolved_actual,
        "failed": failed_actual,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "pending": len(pending), "resolved": resolved_actual, "failed": failed_actual, "runtime": document["llm_runtime"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

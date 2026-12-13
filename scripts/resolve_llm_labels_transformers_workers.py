#!/usr/bin/env python3
"""Run several full-model Transformers workers in parallel.

Each worker loads one Qwen model replica with ``device_map=auto`` over the
same visible GPUs and resolves a disjoint subset of pending events.  The
parent merges results by speech/turn position, preserving the input order.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
SINGLE_SCRIPT = SCRIPT_DIR / "resolve_llm_labels_transformers.py"


def _pending_positions(document: dict[str, Any], limit: int) -> list[tuple[int, int]]:
    positions: list[tuple[int, int]] = []
    for speech_index, speech in enumerate(document.get("speeches", [])):
        for event_index, event in enumerate(speech.get("events", [])):
            if event.get("decision") == "llm" and not event.get("llm", {}).get("label"):
                positions.append((speech_index, event_index))
    return positions[:limit] if limit > 0 else positions


def _make_worker_document(
    document: dict[str, Any], assigned: set[tuple[int, int]]
) -> dict[str, Any]:
    worker = copy.deepcopy(document)
    for speech_index, speech in enumerate(worker.get("speeches", [])):
        for event_index, event in enumerate(speech.get("events", [])):
            position = (speech_index, event_index)
            if event.get("decision") == "llm" and not event.get("llm", {}).get("label") and position not in assigned:
                # The single-worker resolver only selects decision=llm events.
                event["decision"] = "worker_skip"
    return worker


def _run_worker(
    worker_index: int,
    worker_document: Path,
    worker_output: Path,
    args: argparse.Namespace,
) -> tuple[int, int, str]:
    command = [
        sys.executable,
        str(SINGLE_SCRIPT),
        str(worker_document),
        str(worker_output),
        "--model-path",
        args.model_path,
        "--model",
        args.model,
        "--batch-size",
        str(args.batch_size),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--retries",
        str(args.retries),
        "--metric",
        "event_rate",
        "--prompt-language",
        args.prompt_language,
    ]
    log_path = worker_output.with_suffix(".log")
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=SCRIPT_DIR.parent,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return worker_index, completed.returncode, str(log_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model", default="qwen3.6-35b-a3b")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--prompt-language", choices=("zh", "en"), default="zh")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    document = json.loads(args.input.read_text(encoding="utf-8"))
    positions = _pending_positions(document, args.limit)
    started = time.monotonic()
    if not positions:
        document["llm_runtime"] = {
            "worker_count": args.workers,
            "event_count": 0,
            "events_per_second": None,
            "seconds_per_event": None,
            "metric": "event_rate",
        }
        document["llm_config"] = {"backend": "transformers", "workers": args.workers, "resolved": 0, "failed": 0}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return

    with tempfile.TemporaryDirectory(prefix="duplex_workers_") as temp_dir:
        temp = Path(temp_dir)
        worker_paths: list[tuple[Path, Path]] = []
        for worker_index in range(args.workers):
            assigned = {position for i, position in enumerate(positions) if i % args.workers == worker_index}
            worker_input = temp / f"worker_{worker_index}.input.json"
            worker_output = temp / f"worker_{worker_index}.output.json"
            worker_input.write_text(
                json.dumps(_make_worker_document(document, assigned), ensure_ascii=False), encoding="utf-8"
            )
            worker_paths.append((worker_input, worker_output))

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(_run_worker, index, worker_input, worker_output, args)
                for index, (worker_input, worker_output) in enumerate(worker_paths)
            ]
            results = [future.result() for future in futures]

        failures = [result for result in results if result[1] != 0]
        if failures:
            details = "; ".join(f"worker {i}: exit={code}, log={log}" for i, code, log in failures)
            raise RuntimeError(f"parallel worker failed: {details}")

        worker_runtimes: list[dict[str, Any]] = []
        resolved = 0
        failed = 0
        for worker_index, (_, worker_output) in enumerate(worker_paths):
            part = json.loads(worker_output.read_text(encoding="utf-8"))
            worker_runtimes.append(part.get("llm_runtime", {}))
            for speech_index, (target_speech, part_speech) in enumerate(
                zip(document.get("speeches", []), part.get("speeches", []))
            ):
                for event_index, (target_event, part_event) in enumerate(
                    zip(target_speech.get("events", []), part_speech.get("events", []))
                ):
                    if (speech_index, event_index) not in set(
                        position for i, position in enumerate(positions) if i % args.workers == worker_index
                    ):
                        continue
                    if part_event.get("llm", {}).get("label"):
                        target_event["label"] = part_event.get("label")
                        target_event["llm"] = part_event["llm"]
                        resolved += 1
                    elif part_event.get("llm", {}).get("status") == "failed":
                        target_event["llm"] = part_event["llm"]
                        failed += 1

    total_seconds = time.monotonic() - started
    load_seconds = max((float(x.get("load_seconds", 0.0)) for x in worker_runtimes), default=0.0)
    inference_wall_seconds = max((float(x.get("wall_seconds", 0.0)) for x in worker_runtimes), default=0.0)
    document["llm_runtime"] = {
        "worker_count": args.workers,
        "event_count": len(positions),
        "resolved": resolved,
        "failed": failed,
        "load_seconds": load_seconds,
        "wall_seconds": inference_wall_seconds,
        "inference_wall_seconds": inference_wall_seconds,
        "total_wall_seconds": total_seconds,
        "metric": "event_rate",
        "events_per_second": len(positions) / inference_wall_seconds if inference_wall_seconds else None,
        "seconds_per_event": inference_wall_seconds / len(positions) if positions else None,
        "workers": worker_runtimes,
    }
    document["llm_config"] = {
        "backend": "transformers",
        "model": args.model,
        "model_path": args.model_path,
        "thinking": False,
        "prompt_language": args.prompt_language,
        "metric": "event_rate",
        "workers": args.workers,
        "batch_size_per_worker": args.batch_size,
        "resolved": resolved,
        "failed": failed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "pending": len(positions), "resolved": resolved, "failed": failed, "runtime": document["llm_runtime"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

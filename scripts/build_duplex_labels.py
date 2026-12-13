#!/usr/bin/env python3
"""Build timeline-based duplex interaction candidates from FA JSON.

The input is the compact FA format produced by ``convert_fa.py``.  The
important normalization step is to merge both speaker streams and sort them
by time; ``turns`` in the compact files are commonly grouped by speaker.

This script deliberately does not call an LLM.  It emits deterministic labels
and ``llm`` candidates with a five-second context so an external annotator can
resolve the semantic cases.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable


def _number(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return " ".join(str(x) for x in value if str(x).strip()).strip()
    return "" if value is None else str(value).strip()


def _has_speech_token(item: dict[str, Any]) -> bool:
    """A span without text/tokens/words is metadata, not a speech span."""
    for key in ("text", "token", "tokens", "word", "words"):
        value = item.get(key)
        if isinstance(value, (list, tuple)) and any(_text(x) for x in value):
            return True
        if not isinstance(value, (list, tuple)) and _text(value):
            return True
    return False


def _iter_turns(speech: dict[str, Any]) -> Iterable[dict[str, Any]]:
    turns = speech.get("turns")
    if isinstance(turns, list):
        yield from (x for x in turns if isinstance(x, dict))
        return
    # A small compatibility path for uncompressed records.
    chunks = speech.get("chunks")
    if isinstance(chunks, list):
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            nested = chunk.get("chunk")
            yield nested if isinstance(nested, dict) else chunk


def _normalize_turns(
    speech: dict[str, Any], user_speaker: str, agent_speaker: str
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for source_index, raw in enumerate(_iter_turns(speech)):
        speaker = _text(raw.get("speaker") or raw.get("channel"))
        start = _number(raw.get("start"))
        end = _number(raw.get("end"))
        text = _text(raw.get("text") or raw.get("tokens") or raw.get("words"))
        if not speaker or start is None or end is None or not _has_speech_token(raw) or not text:
            # This is the requested behavior: do not emit entries without a
            # speech token.  Keep no placeholder in the output timeline.
            continue
        if end < start:
            continue
        role = "user" if speaker == user_speaker else "agent" if speaker == agent_speaker else "unknown"
        result.append(
            {
                "id": "",
                "source_index": source_index,
                "speaker": speaker,
                "role": role,
                "start": start,
                "end": end,
                "duration": max(0.0, end - start),
                "text": text,
            }
        )
    result.sort(key=lambda x: (x["start"], x["end"], x["speaker"], x["source_index"]))
    for index, item in enumerate(result):
        item["id"] = f"turn_{index:06d}"
    return result


def _context(boundary: float, spans: list[dict[str, Any]], radius: float = 5.0) -> list[dict[str, Any]]:
    return [
        {"id": x["id"], "role": x["role"], "speaker": x["speaker"], "start": x["start"], "end": x["end"], "text": x["text"]}
        for x in spans
        if x["end"] >= boundary - radius and x["start"] <= boundary + radius
    ]


def _gap_is_silent(
    gap_start: float,
    gap_end: float,
    spans: list[dict[str, Any]],
    previous: dict[str, Any],
    current: dict[str, Any],
) -> bool:
    """Return true only when no speech span covers any part of the gap.

    The previous and current user turns define the gap boundaries.  Any other
    turn (including an overlapping agent turn) makes the interval a duplex
    interaction rather than a user-only think/hold silence.
    """
    excluded = {previous["id"], current["id"]}
    return not any(
        span["id"] not in excluded
        and span["start"] < gap_end
        and span["end"] > gap_start
        for span in spans
    )


def _event(
    event_type: str,
    label: str | None,
    decision: str,
    boundary: float,
    spans: list[dict[str, Any]],
    **fields: Any,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "event_id": f"event_{fields.pop('event_index'):06d}",
        "event_type": event_type,
        "label": label,
        "decision": decision,
        "boundary": round(boundary, 6),
        "context": _context(boundary, spans),
    }
    out.update(fields)
    return out


def build_speech(
    speech: dict[str, Any], user_speaker: str, agent_speaker: str
) -> dict[str, Any]:
    spans = _normalize_turns(speech, user_speaker, agent_speaker)
    user = [x for x in spans if x["role"] == "user"]
    agent = [x for x in spans if x["role"] == "agent"]
    events: list[dict[str, Any]] = []

    # Cross-speaker overlap.  A takeover is deterministic interruption; a
    # short contained overlap is sent to the LLM as backchannel/interruption.
    for a in user:
        for b in agent:
            overlap_start = max(a["start"], b["start"])
            overlap_end = min(a["end"], b["end"])
            overlap = overlap_end - overlap_start
            if overlap <= 0:
                continue
            # A starts during B and continues after B: A takes the floor.
            a_takes = b["start"] < a["start"] < b["end"] and a["end"] > b["end"]
            b_takes = a["start"] < b["start"] < a["end"] and b["end"] > a["end"]
            # A short contained insertion can still successfully take the
            # floor when the interrupted speaker only continues for <1.2s
            # after the insertion ends.  In that case do not send it to the
            # weak-interruption judge: it is a successful interruption.
            a_attempt = b["start"] <= a["start"] < a["end"] <= b["end"]
            b_attempt = a["start"] <= b["start"] < b["end"] <= a["end"]
            a_target_continuation = b["end"] - a["end"] if a_attempt else None
            b_target_continuation = a["end"] - b["end"] if b_attempt else None
            # Any sub-second overlap is semantically ambiguous: even when a
            # timestamp extends past the other turn, the earlier turn may be
            # complete and the response may be a yield.  Leave that decision
            # to the LLM, except for the already-defined successful takeover
            # case where the attempted turn is contained and the target
            # resumes for less than 1.2 seconds.
            if overlap < 1.0 and a_attempt and a_target_continuation < 1.2:
                label, decision, event_type = "be_interrupted", "rule", "interruption"
                initiator, target = "user", "agent"
            elif overlap < 1.0 and b_attempt and b_target_continuation < 1.2:
                label, decision, event_type = "to_interrupt", "rule", "interruption"
                initiator, target = "agent", "user"
            elif overlap < 1.0:
                label, decision, event_type = None, "llm", "short_overlap"
                initiator, target = None, None
            elif a_takes:
                label, decision, event_type = "be_interrupted", "rule", "interruption"
                initiator, target = "user", "agent"
            elif b_takes:
                label, decision, event_type = "to_interrupt", "rule", "interruption"
                initiator, target = "agent", "user"
            else:
                # Simultaneous/unclear long overlap has no safe rule label.
                label, decision, event_type = None, "llm", "overlap"
                initiator, target = None, None
            events.append(
                {
                    "_boundary": overlap_start,
                    "_kind": "overlap",
                    "_payload": {
                        "label": label,
                        "decision": decision,
                        "event_type": event_type,
                        "a_turn": a["id"],
                        "b_turn": b["id"],
                        "initiator": initiator,
                        "target": target,
                        "overlap_start": overlap_start,
                        "overlap_end": overlap_end,
                        "overlap": overlap,
                        "attempt_contained": a_attempt or b_attempt,
                        "target_continuation_after_attempt": (
                            a_target_continuation if a_attempt else b_target_continuation
                        ),
                        "short_overlap_candidate": overlap < 1.0,
                        "candidate_labels": (
                            ["be_backchannelled", "be_interrupted", "weak_interruption", "yield"]
                            if b["start"] <= a["start"]
                            else ["to_backchannel", "to_interrupt", "weak_interruption", "yield"]
                        ) if decision == "llm" else None,
                    },
                }
            )

    # A short user utterance can sit inside a short pause between two agent
    # turns without having timestamp overlap with either turn.  This is the
    # other backchannel pattern in the annotation definition.
    for b_before, b_after in zip(agent, agent[1:]):
        pause = b_after["start"] - b_before["end"]
        if not (0.0 < pause < 1.0):
            continue
        for a in user:
            if a["start"] < b_before["end"] or a["end"] > b_after["start"]:
                continue
            if a["duration"] >= 1.0:
                continue
            events.append(
                {
                    "_boundary": a["start"],
                    "_kind": "short_pause_insertion",
                    "_payload": {
                        "label": None,
                        "decision": "llm",
                        "event_type": "short_pause_insertion",
                        "a_turn": a["id"],
                        "b_before_turn": b_before["id"],
                        "b_after_turn": b_after["id"],
                        "pause_start": b_before["end"],
                        "pause_end": b_after["start"],
                        "pause": pause,
                        "llm_task": "backchannel_vs_interruption_vs_weak_interruption",
                        "candidate_labels": ["be_backchannelled", "be_interrupted", "weak_interruption"],
                    },
                }
            )

    # Adjacent timeline spans provide normal A -> B exchanges.
    for previous, current in zip(spans, spans[1:]):
        if previous["role"] != "user" or current["role"] != "agent":
            continue
        if current["start"] < previous["end"]:
            continue
        gap = current["start"] - previous["end"]
        if gap > 2.2:
            label, decision = "yield", "rule"
        elif 1.0 <= gap <= 2.2:
            label, decision = None, "llm"
        else:
            continue
        events.append(
            {
                "_boundary": previous["end"],
                "_kind": "yield",
                "_payload": {
                    "label": label,
                    "decision": decision,
                    "event_type": "yield_candidate",
                    "a_turn": previous["id"],
                    "b_turn": current["id"],
                    "gap": gap,
                    "llm_task": "yield_vs_interruption" if decision == "llm" else None,
                    "candidate_labels": ["yield", "to_interrupt"] if decision == "llm" else None,
                },
            }
        )

    # A-only silence: >2s is Think, 1.2-2s needs semantic topic judgement,
    # and <1.2s is Hold.  Think/Hold is only meaningful between two
    # consecutive user turns on the merged timeline.  Iterating over the
    # user-only list would incorrectly bridge an intervening agent turn, e.g.
    # user -> agent -> user.
    for previous, current in zip(spans, spans[1:]):
        if previous["role"] != "user" or current["role"] != "user":
            continue
        if current["start"] < previous["end"]:
            continue
        gap_start, gap_end = previous["end"], current["start"]
        if not _gap_is_silent(gap_start, gap_end, spans, previous, current):
            # An agent/other-speaker span inside the interval means this is
            # not a user-only silence, even when the two user turns are
            # adjacent by start-time order.
            continue
        gap = gap_end - gap_start
        if gap >= 2.0:
            label, decision, task = "think", "rule", None
        elif 1.2 <= gap <= 2.0:
            label, decision, task = None, "llm", "think_vs_hold_topic_change"
        else:
            label, decision, task = "hold", "rule", None
        events.append(
            {
                "_boundary": gap_start,
                "_kind": "user_silence",
                "_payload": {
                    "label": label,
                    "decision": decision,
                    "event_type": "user_silence",
                    "a_turn_before": previous["id"],
                    "a_turn_after": current["id"],
                    "gap": gap,
                    "llm_task": task,
                    "candidate_labels": ["think", "hold"] if decision == "llm" else None,
                },
            }
        )

    events.sort(key=lambda x: (x["_boundary"], x["_kind"]))
    finalized: list[dict[str, Any]] = []
    for index, raw in enumerate(events):
        payload = dict(raw["_payload"])
        finalized.append(
            _event(
                payload.pop("event_type"),
                payload.pop("label"),
                payload.pop("decision"),
                raw["_boundary"],
                spans,
                event_index=index,
                **payload,
            )
        )

    return {
        "conversation_id": speech.get("conversation_id") or speech.get("speech_id") or speech.get("recording_id"),
        "audio_path": speech.get("audio_path") or speech.get("path"),
        "turns": spans,
        "events": finalized,
        "stats": {
            "input_turn_count": len(list(_iter_turns(speech))),
            "speech_turn_count": len(spans),
            "event_count": len(finalized),
            "llm_candidate_count": sum(x["decision"] == "llm" for x in finalized),
        },
    }


def build_document(data: dict[str, Any], user_speaker: str, agent_speaker: str) -> dict[str, Any]:
    started = time.monotonic()
    speeches = data.get("speeches")
    if not isinstance(speeches, list):
        speeches = [data]
    output_speeches = [build_speech(x, user_speaker, agent_speaker) for x in speeches if isinstance(x, dict)]
    audio_seconds = 0.0
    for speech in output_speeches:
        turns = speech["turns"]
        if turns:
            audio_seconds += max(x["end"] for x in turns) - min(x["start"] for x in turns)
    wall_seconds = time.monotonic() - started
    return {
        "schema_version": "duplex_labels.v1",
        "dataset": data.get("dataset"),
        "role_mapping": {user_speaker: "user", agent_speaker: "agent"},
        "speech_count": len(output_speeches),
        "speeches": output_speeches,
        "rule_runtime": {
            "wall_seconds": wall_seconds,
            "audio_seconds": audio_seconds,
            "rtf": wall_seconds / audio_seconds if audio_seconds else None,
            "gpu_count": 0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--user-speaker", default="speaker_1")
    parser.add_argument("--agent-speaker", default="speaker_2")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    result = build_document(data, args.user_speaker, args.agent_speaker)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "speech_count": result["speech_count"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

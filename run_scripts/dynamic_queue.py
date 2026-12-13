#!/usr/bin/env python3
"""Dynamic four-GPU queue for duplex LLM annotation.

The queue owns the eight password-authenticated worker machines and polls the
older SSH jobs as external slots.  Every slot runs two model workers over four
GPUs.  Completed JSON files are downloaded to a temporary file, validated, and
atomically merged into the single activity_results directory.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import paramiko


MODEL = "/hbt_share02/202610/ob/ob_ppl_env_data/audio_pipeline_optimized/Pipeline_github_v3_Merge/models/qwen3.6-35b-a3b"
REMOTE_ROOT = "/data/annotator_sz_run"
REMOTE_SCRIPT_ROOT = REMOTE_ROOT + "/annotator_sz_scripts"
REMOTE_PYTHON = "/hbt_share/hbt/ryt_workspace/envs/oneday/bin/python"
HOSTS = [
    "10.120.5.5", "10.120.5.24", "10.120.5.17", "10.120.5.29",
    "10.120.5.13", "10.120.5.27", "10.120.5.11", "10.120.5.20",
]
QUEUED = ["magicdata_chinese", "open_yap_sample", "oto_141", "oto_task_20", "oto_task_v2"]
LANGUAGE = {"magicdata_chinese": "zh"}
EXTERNAL = [
    ("118.145.32.160", 19293, "/tmp/duplex_run/gA/fisher_english.final.json"),
    ("118.145.32.160", 19293, "/tmp/duplex_run/gB/open_yap_1k.final.json"),
    ("118.145.32.160", 14293, "/hbt_share02/202610/ob/annotator_sz_run/gA/oto_280.final.json"),
    ("118.145.32.160", 14293, "/hbt_share02/202610/ob/annotator_sz_run/gA/oto_turn_104.final.json"),
    ("118.145.32.160", 14293, "/hbt_share02/202610/ob/annotator_sz_run/gB/seamless_fd.final.json"),
]


@dataclass
class Slot:
    host: str
    dataset: str | None = None
    launched: bool = False


def ssh_client(host: str, port: int = 22, password: str = "benchmark", key: str | None = None) -> paramiko.SSHClient:
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kwargs: dict[str, Any] = {"hostname": host, "port": port, "username": "root", "timeout": 15, "banner_timeout": 30, "auth_timeout": 30}
    if key:
        kwargs["key_filename"] = key
        kwargs["look_for_keys"] = False
        kwargs["allow_agent"] = False
    else:
        kwargs["password"] = password
        kwargs["look_for_keys"] = False
        kwargs["allow_agent"] = False
    client.connect(**kwargs)
    return client


def run(client: paramiko.SSHClient, command: str, timeout: int = 30) -> tuple[int, str, str]:
    stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
    return stdout.channel.recv_exit_status(), stdout.read().decode(errors="replace"), stderr.read().decode(errors="replace")


def valid_json(path: Path) -> bool:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(obj, dict) and isinstance(obj.get("speeches"), list)
    except Exception:
        return False


class Queue:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out = Path(args.activity_results)
        self.labels = Path(args.labels_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.slots = {host: Slot(host) for host in HOSTS}
        self.known = set(QUEUED)
        self.last_log = 0.0

    def discover_slots(self) -> None:
        """Recover assignments when the scheduler itself is restarted."""
        for slot in self.slots.values():
            try:
                client = ssh_client(slot.host)
                _, out, _ = run(client, "pgrep -af 'resolve_llm_labels_transformers_workers.py' | grep -v pgrep | grep -v 'fish -c' || true")
                client.close()
                for dataset in QUEUED:
                    if f"/{dataset}.labels.json" in out:
                        slot.dataset, slot.launched = dataset, True
                        self.log(f"recovered {dataset} on {slot.host}")
                        break
            except Exception as exc:
                self.log(f"slot discovery failed {slot.host}: {exc}")

    def log(self, text: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{stamp}] {text}", flush=True)

    def merge_local(self, dataset: str, src: Path) -> bool:
        dst = self.out / f"{dataset}.final.json"
        if dst.exists() and valid_json(dst):
            return True
        if not src.exists() or not valid_json(src):
            return False
        tmp = dst.with_suffix(dst.suffix + ".part")
        tmp.write_bytes(src.read_bytes())
        if not valid_json(tmp):
            tmp.unlink(missing_ok=True)
            return False
        os.replace(tmp, dst)
        self.log(f"merged {dataset} -> {dst}")
        return True

    def merge_remote(self, client: paramiko.SSHClient, dataset: str, remote: str) -> bool:
        dst = self.out / f"{dataset}.final.json"
        if dst.exists() and valid_json(dst):
            return True
        try:
            sftp = client.open_sftp()
            tmp = dst.with_suffix(dst.suffix + ".part")
            sftp.get(remote, str(tmp))
            sftp.close()
            if not valid_json(tmp):
                tmp.unlink(missing_ok=True)
                return False
            os.replace(tmp, dst)
            self.log(f"merged remote {dataset} -> {dst}")
            return True
        except Exception as exc:
            if 'tmp' in locals():
                tmp.unlink(missing_ok=True)
            self.log(f"remote merge pending {dataset}: {exc}")
            return False

    def poll_external(self) -> None:
        for host, port, remote in EXTERNAL:
            dataset = Path(remote).name.removesuffix(".final.json")
            if (self.out / f"{dataset}.final.json").exists():
                continue
            try:
                client = ssh_client(host, port=port, key=self.args.key)
                self.merge_remote(client, dataset, remote)
                client.close()
            except Exception as exc:
                self.log(f"external poll failed {dataset}: {exc}")

    def prepare_host(self, client: paramiko.SSHClient) -> None:
        run(client, f"mkdir -p {shlex.quote(REMOTE_SCRIPT_ROOT)} {shlex.quote(REMOTE_ROOT)}")
        sftp = client.open_sftp()
        for local in (self.args.worker_script, self.args.single_script, self.args.prompt_script):
            sftp.put(str(local), REMOTE_SCRIPT_ROOT + "/" + Path(local).name)
        sftp.close()

    def host_busy(self, client: paramiko.SSHClient) -> bool:
        # test_load.py is an intentional resident baseline and is ignored.
        code, out, _ = run(client, "pgrep -af 'resolve_llm_labels_transformers' | grep -v pgrep | grep -v 'fish -c' || true")
        return bool(out.strip())

    def launch(self, slot: Slot, dataset: str) -> bool:
        local_label = self.labels / f"{dataset}.labels.json"
        if not local_label.exists():
            self.log(f"missing label file {local_label}")
            return False
        try:
            client = ssh_client(slot.host)
            if self.host_busy(client):
                client.close()
                return False
            self.prepare_host(client)
            remote_label = f"{REMOTE_ROOT}/{dataset}.labels.json"
            remote_out = f"{REMOTE_ROOT}/{dataset}.final.json"
            sftp = client.open_sftp()
            sftp.put(str(local_label), remote_label)
            sftp.close()
            log = f"{REMOTE_ROOT}/{dataset}.launch.log"
            cmd = (
                f"cd {shlex.quote(REMOTE_ROOT)} && "
                f"CUDA_VISIBLE_DEVICES=0,1,2,3 nohup {shlex.quote(REMOTE_PYTHON)} "
                f"{shlex.quote(REMOTE_SCRIPT_ROOT + '/resolve_llm_labels_transformers_workers.py')} "
                f"{shlex.quote(remote_label)} {shlex.quote(remote_out)} "
                f"--model-path {shlex.quote(MODEL)} --workers 2 --batch-size 4 "
                f"--max-new-tokens 256 --retries 2 --prompt-language {LANGUAGE.get(dataset, 'en')} "
                f">{shlex.quote(log)} 2>&1 </dev/null &"
            )
            # The remote login shell can be fish; explicitly invoke bash.
            wrapped = "bash -lc " + shlex.quote(cmd)
            # Do not read the launch channel: some remote bash versions keep
            # the inherited descriptors attached to the detached child.
            channel = client.get_transport().open_session()
            channel.exec_command(wrapped)
            channel.settimeout(20)
            channel.recv_exit_status()
            channel.close()
            client.close()
            slot.dataset, slot.launched = dataset, True
            self.log(f"launched {dataset} on {slot.host} (2 workers / 4 GPUs)")
            return True
        except Exception as exc:
            self.log(f"launch failed {dataset} on {slot.host}: {exc}")
            return False

    def poll_slots(self) -> None:
        for slot in self.slots.values():
            if not slot.dataset:
                continue
            dataset = slot.dataset
            try:
                client = ssh_client(slot.host)
                remote = f"{REMOTE_ROOT}/{dataset}.final.json"
                if self.merge_remote(client, dataset, remote):
                    slot.dataset = None
                    slot.launched = False
                    self.log(f"slot {slot.host} freed after {dataset}")
                else:
                    code, out, _ = run(client, "pgrep -af 'resolve_llm_labels_transformers' | grep -v pgrep | grep -v 'fish -c' || true")
                    if not out.strip():
                        self.log(f"{dataset} on {slot.host} has no worker process; freeing slot for retry")
                        slot.dataset = None
                        slot.launched = False
                client.close()
            except Exception as exc:
                self.log(f"slot poll failed {slot.host}/{dataset}: {exc}")

    def run(self) -> None:
        self.log(f"dynamic queue started; output={self.out}")
        self.discover_slots()
        while True:
            self.poll_external()
            self.poll_slots()
            # Existing local files are accepted too (e.g. a run finished before startup).
            for dataset in self.known:
                self.merge_local(dataset, self.out / f"{dataset}.final.json")
            pending = [d for d in QUEUED if not (self.out / f"{d}.final.json").exists() and not any(s.dataset == d for s in self.slots.values())]
            for dataset in pending:
                for slot in self.slots.values():
                    if slot.dataset is None and self.launch(slot, dataset):
                        break
            expected = {"basis-conversations-1500-zh", "basis-conversations-1500-en", "magicdata_chinese", "magicdata_english", "fisher_english", "open_yap_1k", "open_yap_sample", "oto_141", "oto_280", "oto_task_20", "oto_task_v2", "oto_turn_104", "seamless_fd"}
            done = {p.name.removesuffix(".final.json") for p in self.out.glob("*.final.json") if valid_json(p)}
            if expected <= done:
                self.log(f"all {len(expected)} target results merged; exiting")
                return
            if self.args.once:
                return
            time.sleep(self.args.interval)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activity-results", default="/fdd_data/ap3/machines/obed_4gpu_2/final_annotation_results/activity_results")
    parser.add_argument("--labels-dir", default="/fdd_data/ap3/machines/obed_4gpu_2/final_annotation_results/activity_results")
    parser.add_argument("--worker-script", type=Path, default=Path(__file__).parents[1] / "scripts/resolve_llm_labels_transformers_workers.py")
    parser.add_argument("--single-script", type=Path, default=Path(__file__).parents[1] / "scripts/resolve_llm_labels_transformers.py")
    parser.add_argument("--prompt-script", type=Path, default=Path(__file__).parents[1] / "scripts/resolve_llm_labels.py")
    parser.add_argument("--key", default=None, help="SSH key for existing external jobs")
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    lock_path = Path("/tmp/duplex_dynamic_queue.lock")
    with lock_path.open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another dynamic queue instance is already running", file=sys.stderr)
            return
        Queue(args).run()


if __name__ == "__main__":
    main()

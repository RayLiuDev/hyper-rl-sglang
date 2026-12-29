# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Run a real 16-NPU two-step SGLang job and verify sleep/wake scheduling."""

import argparse
import ast
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import time


REPO = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = Path("/workspace/model/Qwen3-30B-A3B")
DEFAULT_DATA = Path("/workspace/data/gsm8k")
DEFAULT_SGLANG_PYTHON = Path("/runtime/bin/python-sglang")
DEFAULT_RESULT_ROOT = REPO.parents[1] / "results"
EXPECTED_REPLICAS = 8
EXPECTED_STEPS = 2


def _timestamp(line: str) -> datetime:
    match = re.match(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})[,.](\d+)", line)
    if match is None:
        return datetime.strptime(line, "%Y-%m-%d %H:%M:%S")
    return datetime.strptime(f"{match[1]}.{match[2][:6]:0<6}", "%Y-%m-%d %H:%M:%S.%f")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _run_and_monitor(launcher: Path, env: dict, runs_dir: Path, runner_log: Path, logger: logging.Logger,
                     overrides: list[str]) -> int:
    runs_dir.mkdir(parents=True)
    started = {}
    stopped = set()
    alive_checks = 0
    missing = []
    train_log = None
    offset = 0
    with runner_log.open("wb") as output:
        proc = subprocess.Popen(["bash", str(launcher), str(EXPECTED_STEPS), *overrides], cwd=str(REPO),
                                env=env, stdout=output, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if train_log is None:
                for candidate in sorted(runs_dir.glob("sglang-2step-*")):
                    path = candidate / "train.log"
                    if path.is_file():
                        train_log = path
                        logger.info("Monitoring train log %s", train_log)
                        break
            if train_log is not None:
                with train_log.open("r", encoding="utf-8", errors="replace") as stream:
                    stream.seek(offset)
                    chunk = stream.read()
                    offset = stream.tell()
                for line in chunk.splitlines():
                    start = re.search(r"SGLANG_START replica=(\d+) version=\d+ .* pid=(\d+)", line)
                    if start is not None:
                        started[int(start[1])] = int(start[2])
                    stop = re.search(r"SGLANG_STOP replica=(\d+) pid=(\d+)", line)
                    if stop is not None:
                        stopped.add(int(stop[1]))
                for replica, pid in started.items():
                    if replica in stopped:
                        continue
                    if Path(f"/proc/{pid}").exists():
                        alive_checks += 1
                    else:
                        missing.append({"replica": replica, "pid": pid, "time": time.time()})
            time.sleep(0.5)
        return_code = proc.wait()
    monitor = {
        "alive_process_checks": alive_checks,
        "missing_process_events": missing,
        "started_replicas": len(started),
        "stopped_replicas": len(stopped),
    }
    _require(return_code == 0, f"Two-step launcher failed with exit code {return_code}: {runner_log}")
    _require(not missing, f"SGLang process died and restarted unexpectedly: {missing}")
    _require(alive_checks > 0, "Monitor did not observe any live SGLang server process")
    return monitor


def _parse_train_log(train_log: Path) -> dict:
    events = {
        "start": [],
        "stop": [],
        "ready": [],
        "sample": [],
        "commit": [],
        "probe": [],
    }
    with train_log.open("r", encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream):
            match = re.search(r"SGLANG_START replica=(\d+) version=(\d+) .* pid=(\d+) log=(\S+)", line)
            if match is not None:
                events["start"].append({
                    "line": number, "replica": int(match[1]), "version": int(match[2]),
                    "pid": int(match[3]), "log": match[4],
                })
                continue
            match = re.search(r"SGLANG_STOP replica=(\d+) pid=(\d+) exit=(\d+)", line)
            if match is not None:
                events["stop"].append({
                    "line": number, "replica": int(match[1]), "pid": int(match[2]), "exit": int(match[3]),
                })
                continue
            match = re.search(r"SGLANG_READY version=(\d+) verified=(\d+)", line)
            if match is not None:
                events["ready"].append({
                    "line": number, "version": int(match[1]), "verified": int(match[2]),
                    "timestamp": _timestamp(line),
                })
                continue
            match = re.search(r"SGLANG_SAMPLE version=(\d+) rows=(\d+) logprobs=(\d+)", line)
            if match is not None:
                events["sample"].append({
                    "line": number, "version": int(match[1]), "rows": int(match[2]),
                    "logprobs": int(match[3]), "timestamp": _timestamp(line),
                })
                continue
            match = re.search(
                r"SGLANG_COMMIT version=(\d+) replicas=(\d+) sha256=([0-9a-f]+) changed_bf16=(\S+)", line
            )
            if match is not None:
                events["commit"].append({
                    "line": number, "version": int(match[1]), "replicas": int(match[2]),
                    "sha256": match[3], "changed_bf16": match[4], "timestamp": _timestamp(line),
                })
                continue
            match = re.search(
                r"SGLANG_PROBE replica=(\d+) version=(\d+) tokens=(\[[^\]]*\]) logprobs=(\[[^\]]*\])", line
            )
            if match is not None:
                events["probe"].append({
                    "line": number, "replica": int(match[1]), "version": int(match[2]),
                    "tokens": ast.literal_eval(match[3]), "logprobs": ast.literal_eval(match[4]),
                    "timestamp": _timestamp(line),
                })
    return events


def _parse_replica_log(log_path: Path) -> dict:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    endpoint_pattern = re.compile(
        r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\][^\n]*"
        r'POST /(release_memory_occupation|resume_memory_occupation|update_weights_from_disk) '
        r'HTTP/1\.1" (\d+)'
    )
    endpoints = [
        {
            "timestamp": datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S"),
            "route": match[2],
            "status": int(match[3]),
        }
        for match in endpoint_pattern.finditer(text)
    ]
    started = re.search(r"Started server process \[(\d+)\]", text)
    return {
        "text": text,
        "endpoints": endpoints,
        "started_pid": int(started[1]) if started is not None else None,
    }


def _validate_result(result_dir: Path, monitor: dict) -> dict:
    train_log = result_dir / "train.log"
    _require(train_log.is_file(), f"Missing train log: {train_log}")
    _require((result_dir / "two-step-evidence.json").is_file(),
             f"Missing two-step evidence: {result_dir / 'two-step-evidence.json'}")
    events = _parse_train_log(train_log)

    starts = events["start"]
    stops = events["stop"]
    _require(len(starts) == EXPECTED_REPLICAS,
             f"Expected {EXPECTED_REPLICAS} initial SGLANG_START events, got {len(starts)}")
    _require({item["replica"] for item in starts} == set(range(EXPECTED_REPLICAS)),
             f"Unexpected started replicas: {starts}")
    _require(all(item["version"] == 0 for item in starts),
             f"Server restarted with a new version instead of waking: {starts}")
    start_pids = {item["replica"]: item["pid"] for item in starts}
    _require(len(stops) == EXPECTED_REPLICAS,
             f"Expected {EXPECTED_REPLICAS} shutdown events only, got {len(stops)}")
    _require({item["replica"] for item in stops} == set(range(EXPECTED_REPLICAS)),
             f"Unexpected stopped replicas: {stops}")
    _require(all(item["pid"] == start_pids[item["replica"]] for item in stops),
             f"Shutdown PID differs from startup PID: starts={start_pids}, stops={stops}")
    _require(all(item["exit"] == 0 for item in stops), f"Non-zero server exits: {stops}")

    ready = sorted(events["ready"], key=lambda item: item["line"])
    _require([item["version"] for item in ready] == [0, 1, 2],
             f"Expected READY versions [0, 1, 2], got {ready}")
    _require(all(item["verified"] == EXPECTED_REPLICAS for item in ready),
             f"Not all replicas verified at READY: {ready}")
    samples = sorted(events["sample"], key=lambda item: item["line"])
    _require([item["version"] for item in samples] == [0, 1],
             f"Expected rollout SAMPLE versions [0, 1], got {samples}")
    _require(all(item["rows"] == 4 and item["logprobs"] == 1 for item in samples),
             f"Unexpected sample metadata: {samples}")
    commits = sorted(events["commit"], key=lambda item: item["line"])
    _require([item["version"] for item in commits] == [1, 2],
             f"Expected COMMIT versions [1, 2], got {commits}")
    _require(all(item["replicas"] == EXPECTED_REPLICAS for item in commits),
             f"Not all replicas confirmed commits: {commits}")
    _require(all(item["changed_bf16"] != "none" for item in commits),
             f"Weights did not change after training step: {commits}")
    _require(commits[0]["sha256"] != commits[1]["sha256"],
             f"Staged snapshots are identical across steps: {commits}")

    probes_by_version = {}
    for item in events["probe"]:
        probes_by_version.setdefault(item["version"], []).append(item)
    _require(set(probes_by_version) == {0, 1, 2},
             f"Expected probe versions {{0, 1, 2}}, got {sorted(probes_by_version)}")
    probe_summary = {}
    for version, probes in sorted(probes_by_version.items()):
        _require(len(probes) == EXPECTED_REPLICAS,
                 f"Expected {EXPECTED_REPLICAS} probes for version {version}, got {len(probes)}")
        _require({item["replica"] for item in probes} == set(range(EXPECTED_REPLICAS)),
                 f"Duplicate/missing probe replicas for version {version}: {probes}")
        signatures = {(tuple(item["tokens"]), tuple(item["logprobs"])) for item in probes}
        _require(len(signatures) == 1, f"Replicas disagree on probe output for version {version}: {probes}")
        tokens, logprobs = next(iter(signatures))
        probe_summary[version] = {"tokens": list(tokens), "logprobs": list(logprobs)}
    _require(probe_summary[0]["logprobs"] != probe_summary[1]["logprobs"],
             f"Version 1 probe did not reflect loaded new weights: {probe_summary}")
    _require(probe_summary[1]["logprobs"] != probe_summary[2]["logprobs"],
             f"Version 2 probe did not reflect loaded new weights: {probe_summary}")

    expected_routes = [
        "release_memory_occupation", "resume_memory_occupation", "update_weights_from_disk",
        "release_memory_occupation", "resume_memory_occupation", "update_weights_from_disk",
    ]
    replica_evidence = {}
    replica_endpoints = {}
    cross_replica_events = {
        "release": [[], []],
        "resume": [[], []],
        "update": [[], []],
    }
    for start in sorted(starts, key=lambda item: item["replica"]):
        replica = start["replica"]
        log_path = Path(start["log"])
        _require(log_path.is_file(), f"Missing replica log: {log_path}")
        parsed = _parse_replica_log(log_path)
        _require(parsed["started_pid"] == start["pid"],
                 f"Replica {replica} server PID mismatch: start={start['pid']}, log={parsed['started_pid']}")
        _require("'enable_memory_saver': True" in parsed["text"],
                 f"Replica {replica} did not start with enable_memory_saver=True")
        routes = [item["route"] for item in parsed["endpoints"]]
        _require(routes == expected_routes,
                 f"Replica {replica} sleep/wake route order mismatch: {routes}")
        _require(all(item["status"] == 200 for item in parsed["endpoints"]),
                 f"Replica {replica} has non-200 sleep/wake responses: {parsed['endpoints']}")
        timestamps = [item["timestamp"] for item in parsed["endpoints"]]
        _require(all(previous <= current for previous, current in zip(timestamps, timestamps[1:])),
                 f"Replica {replica} sleep/wake timestamps are not ordered: {timestamps}")
        for index, item in enumerate(parsed["endpoints"]):
            key = {"release_memory_occupation": "release",
                   "resume_memory_occupation": "resume",
                   "update_weights_from_disk": "update"}[item["route"]]
            cross_replica_events[key][index // 3].append(item["timestamp"])
        replica_endpoints[replica] = parsed["endpoints"]
        replica_evidence[str(replica)] = {
            "pid": start["pid"],
            "routes": routes,
            "timestamps": [item["timestamp"].isoformat() for item in parsed["endpoints"]],
        }

    by_version = {item["version"]: item for item in ready}
    sample_by_version = {item["version"]: item for item in samples}
    commit_by_version = {item["version"]: item for item in commits}
    probe_start = {version: min(item["timestamp"] for item in items)
                   for version, items in probes_by_version.items()}
    probe_end = {version: max(item["timestamp"] for item in items)
                 for version, items in probes_by_version.items()}
    probe_by_version_replica = {
        version: {item["replica"]: item for item in items}
        for version, items in probes_by_version.items()
    }
    release_start = [min(items) for items in cross_replica_events["release"]]
    resume_end = [max(items) for items in cross_replica_events["resume"]]
    update_end = [max(items) for items in cross_replica_events["update"]]
    _require(sample_by_version[0]["timestamp"].replace(microsecond=0) <= release_start[0],
             f"Release happened before rollout version 0 completed: "
             f"sample={sample_by_version[0]['timestamp']}, release={release_start[0]}")
    _require(release_start[0] <= resume_end[0] <= update_end[0],
             f"Cycle 1 sleep/wake ordering invalid: {release_start[0]}, {resume_end[0]}, {update_end[0]}")
    for replica, endpoints in replica_endpoints.items():
        _require(endpoints[2]["timestamp"] <= probe_by_version_replica[1][replica]["timestamp"],
                 f"Replica {replica} probed version 1 before its reload completed: "
                 f"update={endpoints[2]['timestamp']}, probe={probe_by_version_replica[1][replica]['timestamp']}")
    _require(probe_end[1] <= by_version[1]["timestamp"],
             f"READY version 1 happened before all probes finished: "
             f"probe_end={probe_end[1]}, ready={by_version[1]['timestamp']}")
    _require(by_version[1]["timestamp"] <= commit_by_version[1]["timestamp"]
             <= sample_by_version[1]["timestamp"],
             f"Cycle 1 commit/rollout ordering invalid: ready={by_version[1]['timestamp']}, "
             f"commit={commit_by_version[1]['timestamp']}, sample={sample_by_version[1]['timestamp']}")
    _require(sample_by_version[1]["timestamp"].replace(microsecond=0) <= release_start[1],
             f"Release happened before rollout version 1 completed: "
             f"sample={sample_by_version[1]['timestamp']}, release={release_start[1]}")
    _require(release_start[1] <= resume_end[1] <= update_end[1],
             f"Cycle 2 sleep/wake ordering invalid: {release_start[1]}, {resume_end[1]}, {update_end[1]}")
    for replica, endpoints in replica_endpoints.items():
        _require(endpoints[5]["timestamp"] <= probe_by_version_replica[2][replica]["timestamp"],
                 f"Replica {replica} probed version 2 before its reload completed: "
                 f"update={endpoints[5]['timestamp']}, probe={probe_by_version_replica[2][replica]['timestamp']}")
    _require(probe_end[2] <= by_version[2]["timestamp"] <= commit_by_version[2]["timestamp"],
             f"Cycle 2 reload/ready/commit ordering invalid: "
             f"probe_end={probe_end[2]}, ready={by_version[2]['timestamp']}, "
             f"commit={commit_by_version[2]['timestamp']}")

    return {
        "train_log": str(train_log),
        "result_dir": str(result_dir),
        "monitor": monitor,
        "ready": [{"version": item["version"], "verified": item["verified"]} for item in ready],
        "samples": [{"version": item["version"], "rows": item["rows"]} for item in samples],
        "commits": [{"version": item["version"], "sha256": item["sha256"],
                     "changed_bf16": item["changed_bf16"]} for item in commits],
        "probe_summary": probe_summary,
        "replicas": replica_evidence,
        "validated": [
            "single live server process per replica",
            "release -> resume -> reload for every training step",
            "new weights acknowledged and probed before next rollout",
            "probe outputs differ between published versions",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--sglang-python", type=Path, default=DEFAULT_SGLANG_PYTHON)
    parser.add_argument("--prompt-column", default="question")
    parser.add_argument("--answer-column", default="answer")
    args = parser.parse_args()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = args.result_root / f"sglang-sleep-schedule-{timestamp}"
    output_dir.mkdir(parents=True)

    logger = logging.getLogger("sglang-sleep-schedule-check")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(output_dir / "check.log")
    stream_handler = logging.StreamHandler()
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.info("Result directory: %s", output_dir)

    launcher = REPO / "examples/gsm8k/scripts/run_qwen3_moe_16npu-check-sglang.sh"
    _require(launcher.is_file(), f"Missing launcher: {launcher}")
    _require(args.model.is_dir(), f"Missing model: {args.model}")
    _require(args.data.is_dir(), f"Missing data: {args.data}")
    _require(args.sglang_python.is_file(), f"Missing SGLang interpreter: {args.sglang_python}")
    env = os.environ.copy()
    env["GSM8K_MODEL"] = str(args.model)
    env["GSM8K_DATA"] = str(args.data)
    env["GSM8K_RESULTS"] = str(output_dir / "train_runs")
    env["HYPER_RL_SGLANG_PYTHON"] = str(args.sglang_python)
    env.setdefault("ASCEND_RT_VISIBLE_DEVICES", ",".join(map(str, range(16))))

    overrides = [
        f"--data.prompt_column={args.prompt_column}",
        f"--data.answer_column={args.answer_column}",
    ]
    try:
        monitor = _run_and_monitor(launcher, env, output_dir / "train_runs",
                                   output_dir / "launcher_runner.log", logger, overrides)
        result_dirs = sorted((output_dir / "train_runs").glob("sglang-2step-*"))
        _require(len(result_dirs) == 1, f"Expected one training result dir, got {result_dirs}")
        report = _validate_result(result_dirs[0], monitor)
        report["status"] = "passed"
        (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Sleep/wake schedule validation passed: %s", output_dir / "report.json")
    except Exception as error:
        report = {"status": "failed", "error": str(error)}
        (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.exception("Sleep/wake schedule validation failed")
        raise


if __name__ == "__main__":
    main()

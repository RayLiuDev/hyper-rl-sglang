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
"""Native SGLang acceptance. See the launcher README for cluster inputs and dependencies."""

from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import sys
import time
from uuid import uuid4

import pytest

from hyper_rl.config.loader import load_config
from hyper_rl.launcher.sglang_guard import launch_owned, stop_owned
from tests.common.mark_utils import arg_mark
from tests.support.repo_paths import repo_root


CONFIGS = repo_root(__file__) / "examples/gsm8k/configs"
RECIPE = CONFIGS / "qwen3_30b_a3b_gsm8k_sglang_16npu.yaml"
ENTRY = [sys.executable, "-m", "hyper_rl.launcher.sglang_native"]
NPU = arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards",
               essential_mark="essential")


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def _port():
    with socket.socket() as probe:
        probe.bind(("", 0))
        return probe.getsockname()[1]


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("failure", ["", "reload", "timeout", "launcher", "controller", "terminate"])
def test_two_launchers(tmp_path, failure):
    """Linux, executable temporary volume, project CPU dependencies and recipe ports on one host."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "shard"}}))
    (model / "shard").write_bytes(b"x")
    deployment = tmp_path / "nodes.json"
    deployment.write_text("[[0], [0]]")
    wrapper = tmp_path / "server"
    wrapper.write_text(f"#!{sys.executable}\n" + Path(__file__).with_name("_sglang_server.py").read_text())
    wrapper.chmod(0o700)
    staging = tmp_path / "staging"
    staging.mkdir()
    env = dict(os.environ, MASTER_ADDR=socket.gethostname(), MASTER_PORT=str(_port()),
               HYPER_RL_SGLANG_CONTROL_JOB=uuid4().hex, HYPER_RL_SGLANG_CONTROL_TOKEN=secrets.token_hex(32),
               HYPER_RL_SGLANG_CONTROL_PORT=str(_port()), ASCEND_RT_VISIBLE_DEVICES="0",
               HYPER_RL_SGLANG_PYTHON=str(wrapper), SG_TEST_FAIL_NODE="1" if failure == "reload" else "")
    env.pop("HYPER_RL_SGLANG_LOG_DIR", None)
    env.pop("SG_TEST_STALL", None)
    if failure in ("timeout", "launcher", "controller", "terminate"):
        env["SG_TEST_STALL"] = "300"
    overrides = [f"--model.weights_path={model}", f"--rollout.sglang.weight_sync.staging_dir={staging}",
                 "--rollout.sglang.data_parallel_size=2", "--rollout.sglang.tensor_parallel_size=1",
                 "--rollout.sglang.startup_timeout=60", "--rollout.sglang.request_timeout=15"]
    command = ENTRY + [str(RECIPE), "--probe", "--layout", str(deployment), *overrides]
    logs = [tmp_path / f"node-{node}.log" for node in range(2)]
    with ExitStack() as stack:
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(240)"], start_new_session=True)
        stack.callback(_stop, unrelated)
        processes = []
        for node, log in enumerate(logs):
            output = stack.enter_context(log.open("w"))
            child = dict(env, NODE_RANK=str(node), SG_TEST_NODE=str(node))
            process = subprocess.Popen(command, env=child, stdout=output, stderr=subprocess.STDOUT)
            stack.callback(_stop, process)
            processes.append(process)
        if failure in ("launcher", "controller", "terminate"):
            deadline = time.monotonic() + 100
            while not all("SG_TEST_RELEASE_BLOCKED" in log.read_text() for log in logs):
                assert time.monotonic() < deadline and all(p.poll() is None for p in processes)
                time.sleep(0.1)
            if failure == "controller":
                # Target the actual controller child, leaving its subreaper alive.
                guard = re.search(r"SGLANG_CONTROLLER_GROUP pid=(\d+)", logs[0].read_text()).group(1)
                child = Path(f"/proc/{guard}/task/{guard}/children").read_text().split()
                assert len(child) == 1
                os.kill(int(child[0]), signal.SIGKILL)
            elif failure == "launcher":
                processes[1].kill()
            else:
                processes[1].terminate()
        codes = [process.wait(timeout=180) for process in processes]
        assert unrelated.poll() is None
    evidence = "\n".join(log.read_text() for log in logs)
    assert sorted(re.findall(r"SGLANG_REGISTER node=(\d+)", evidence)) == ["0", "1"]
    assert "SGLANG_PROBE_READY" in evidence, evidence
    assert all((code != 0) == bool(failure) for code in codes), evidence
    assert evidence.count("SGLANG_PROBE_READY") == (1 if failure else 2)
    if failure == "timeout":
        assert "training timeout" in evidence or "after deadline" in evidence
    assert not list(staging.iterdir())
    _assert_reclaimed(evidence)


def _assert_reclaimed(log):
    starts = re.findall(r"SGLANG_START replica=\d+ version=\d+ devices=\S+ port=(\d+) pid=(\d+)", log)
    assert starts, log
    detached = re.findall(r"SG_TEST_RELEASE_BLOCKED child=(\d+)", log)
    for pid in [group for _, group in starts] + detached:
        deadline = time.monotonic() + 25
        while True:
            try:
                os.killpg(int(pid), 0)
            except ProcessLookupError:
                break
            assert time.monotonic() < deadline, f"Leaked SGLang group {pid}"
            time.sleep(0.2)
    for port, _ in starts:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", int(port)))


def _native(case, overrides, probe=False, reference=None):
    if os.environ.get("RL_ST_SGLANG") != "1":
        pytest.skip("Requires explicit reservation of 16 Ascend NPUs and SGLang environment")
    recipe = os.environ.get("RL_ST_SGLANG_CONFIG", str(RECIPE))
    deployment = os.environ["RL_ST_SGLANG_LAYOUT"]
    node = int(os.environ["NODE_RANK"])
    root = Path(os.environ["RL_ST_SGLANG_OUTPUT"]) / case
    root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HYPER_RL_SGLANG_LOG_DIR"] = str(root / f"services-{node}")
    if "HYPER_RL_SGLANG_CONTROL_JOB" in env:
        env["HYPER_RL_SGLANG_CONTROL_JOB"] += "-" + case
    updates = json.loads(os.environ.get("RL_ST_SGLANG_OVERRIDES", "[]")) + overrides
    updates.append(f"--train.checkpoint.output_dir={root / 'checkpoints'}")
    server = load_config(recipe, updates)["rollout"]["sglang"]
    assert server["data_parallel_size"] == 8 and server["tensor_parallel_size"] == 2
    entry = ENTRY if reference is None else [sys.executable, "-m", "tests.st._sglang_audit"]
    command = entry + [recipe, "--layout", deployment, *updates]
    if probe:
        command.append("--probe")
    log = root / f"node-{node}.log"
    with log.open("w") as output:
        process = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            assert process.wait(timeout=int(os.environ["RL_ST_TIMEOUT"])) == 0, log
        finally:
            _stop(process)
    evidence = log.read_text()
    _assert_reclaimed(evidence)
    devices = json.loads(Path(deployment).read_text())[node]
    local_count = len(devices) // 2
    actual = set(re.findall(r"SGLANG_START replica=(\d+) version=\d+ devices=(\S+)", evidence))
    assert actual == {(str(node * local_count + i), ",".join(map(str, devices[2 * i:2 * i + 2])))
                      for i in range(local_count)}
    if not probe:
        owners = re.findall(r"SGLANG_OWNER rank=(\d+) replica=(\d+)", evidence)
        assert len(owners) == local_count and len(set(owners)) == local_count
        assert {int(replica) for _, replica in owners} == set(range(node * local_count, (node + 1) * local_count))
    if case.startswith("sync-"):
        _handoffs(evidence, node, local_count, server["enable_memory_saver"])
    if node == 0:
        expected_nodes = len(json.loads(Path(deployment).read_text()))
        assert sorted(map(int, re.findall(r"SGLANG_REGISTER node=(\d+)", evidence))) == list(range(expected_nodes))
    assert len(set(re.findall(r"SGLANG_PROBE replica=(\d+)", evidence))) == local_count
    if reference is not None:
        pattern = r"SGLANG_PROBE replica=(\d+) version=(\d+) tokens=(\[.*?\]) logprobs=(\[.*?\])"
        probes = re.findall(pattern, evidence)
        expected_pairs = {(str(replica), str(version)) for version in range(3)
                          for replica in range(node * local_count, (node + 1) * local_count)}
        assert len(probes) == len(expected_pairs)
        assert {(replica, version) for replica, version, _, _ in probes} == expected_pairs
        for _, version, tokens, probs in probes:
            expected = reference["probes"][version]
            assert json.loads(tokens) == expected["tokens"]
            assert json.loads(probs) == pytest.approx(expected["logprobs"], rel=0, abs=reference["atol"]["logprobs"])
    return evidence if node == 0 else None


@NPU
def test_standalone():
    """P0-T01/T02. Requires idle devices, SGLang NPU interpreter, shared volume and Qwen3 weights."""
    evidence = _native("standalone", [], probe=True)
    if evidence:
        assert evidence.count("SGLANG_PROBE_READY") == 2
        assert "kind=close phase=closed" in evidence


@NPU
@pytest.mark.parametrize("saver", [True, False])
def test_sync_checkpoint(saver):
    """P0-T04/T05. Also requires the pinned training runtime and GSM8K train/test parquet."""
    evidence = _native(f"sync-{saver}", [
        f"--rollout.sglang.enable_memory_saver={str(saver).lower()}", "--train.max_steps=2",
        "--train.checkpoint.save_steps=1", "--train.checkpoint.save_final=false", "--evaluation.enabled=false",
    ])
    if evidence:
        assert re.findall(r"SGLANG_COMMIT version=(\d+)", evidence) == ["1", "2"]
        assert re.findall(r"SGLANG_SAMPLE version=(\d+)", evidence) == ["0", "1"]
        assert re.findall(r"SGLANG_READY version=(\d+) verified=8", evidence) == ["0", "1", "1", "2"]
        assert evidence.index("kind=release phase=training version=0") < evidence.index("SGLANG_STAGE version=1")
        assert evidence.index("SGLANG_COMMIT version=1") < evidence.index("kind=open phase=rollout version=1")


@NPU
def test_fixed_evaluation():
    """P0-T09. Compare two fixed runs to an independently approved reference and absolute tolerances."""
    if not os.environ.get("RL_ST_SGLANG_REFERENCE"):
        pytest.skip("Needs approved per-version fingerprints, probe results and metric tolerances")
    reference = json.loads(Path(os.environ["RL_ST_SGLANG_REFERENCE"]).read_text())
    for repeat in range(2):
        evidence = _native(f"evaluation-{repeat}", [
            "--train.max_steps=2", "--train.checkpoint.save_steps=0", "--train.checkpoint.save_final=false",
            "--evaluation.enabled=true", "--evaluation.before_train=true", "--evaluation.every_n_steps=1",
            "--evaluation.do_sample=false", f"--rollout.seed={reference['seed']}",
        ], reference=reference)
        if not evidence:
            continue
        assert re.findall(r"SGLANG_AUDIT version=(\d+) tensors=[1-9]\d*", evidence) == ["1", "2"]
        digests = re.findall(r"SGLANG_COMMIT version=\d+ replicas=8 sha256=(\w+)", evidence)
        assert len(digests) == 2 and digests == reference["sha256"]
        assert len(set(digests)) == 2 and "changed_bf16=none" not in evidence
        for metric in ("train/gradient_norm", "train/total_loss", "validation/accuracy"):
            observed = [float(value) for value in re.findall(re.escape(metric) + r"=([^,\s]+)", evidence)]
            expected = reference["metrics"][metric]
            assert len(observed) == len(expected) > 0 and all(math.isfinite(value) for value in observed)
            assert observed == pytest.approx(expected, rel=0, abs=reference["atol"][metric])


def _handoffs(evidence, node, count, saver):
    """P0-T04/T05 compare only events logged on the same node, without synchronized host clocks."""
    releases = list(re.finditer(r"SGLANG_RELEASE replica=(\d+) version=(\d+) state=(\w+)", evidence))
    expected = "released" if saver else "stopped"
    assert releases and all(row[3] == expected for row in releases)
    for replica in range(node * count, (node + 1) * count):
        local = [row for row in releases if int(row[1]) == replica]
        assert [row[2] for row in local] == ["0", "1", "1"]
        probes = list(re.finditer(rf"SGLANG_PROBE replica={replica} version=(\d+)", evidence))
        assert [row[1] for row in probes] == ["0", "1", "1", "2"]
        paths = re.findall(rf"SGLANG_LOADED replica={replica} version=1 path=(.+)", evidence)
        assert len(paths) == 2 and paths[0] == paths[1] and "policy-1-" in paths[0]
        for rank in range(node * count * 2, (node + 1) * count * 2):
            copies = list(re.finditer(rf"rank={rank} training_state_(offload|restore) ", evidence))
            assert copies and copies[0][1] == "offload" and copies[0].start() < probes[0].start()
            for step, released in enumerate(local):
                events = [item[1] for item in copies if probes[step].start() < item.start() < probes[step + 1].start()]
                assert events == ["restore", "offload"]
                assert not any(probes[step].start() < item.start() < released.start() for item in copies)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_four_rank_failures(tmp_path):
    """Requires CPU PyTorch with Gloo, four local processes and an ephemeral rendezvous port."""
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4",
               "--module", "tests.st._sglang_gloo"]
    log = tmp_path / "gloo.log"
    with log.open("w") as output:
        process = launch_owned(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            assert process.wait(timeout=180) == 0, log.read_text()
        finally:
            if process.poll() is None:
                stop_owned(process)
            else:
                process.stdin.close()
    assert log.read_text().count("SGLANG_GLOO case=") == 8

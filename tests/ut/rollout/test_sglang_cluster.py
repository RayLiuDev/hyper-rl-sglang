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
"""CPU-only checks for topology, fencing, timeouts and lost responses."""

from concurrent.futures import Future
from contextlib import ExitStack
import json
import os
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import pytest

from hyper_rl.config.loader import load_config
from hyper_rl.launcher import sglang_native
from hyper_rl.launcher.sglang_native import NativeLauncher, _reserved_ports, check_ports
from hyper_rl.rollout.sglang_cluster import (
    ControlClient, PREFIX, ServingCluster, authorized, credential, layout, mesh_routes,
)
from hyper_rl.weight_sync.sglang_snapshot import check_snapshot
from tests.support.repo_paths import repo_root


CONFIGS = repo_root(__file__) / "examples/gsm8k/configs"


@pytest.fixture
def config(tmp_path):
    """Use the deployed port plan without opening any network listeners."""
    recipe = CONFIGS / "qwen3_30b_a3b_gsm8k_sglang_16npu.yaml"
    server = load_config(str(recipe), [])["rollout"]["sglang"]
    server["weight_sync"]["staging_dir"] = str(tmp_path)
    return server


@pytest.mark.parametrize("name", ["1x16", "2x8"])
def test_physical_mesh(config, name):
    """DP rank order need not be instance order and devices are local to a node."""
    nodes = json.loads((CONFIGS / f"sglang_{name}.json").read_text())
    replicas = layout(config, nodes)
    reports = []
    for index, item in enumerate(replicas):
        members = [2 * index, 2 * index + 1]
        for rank, device in enumerate(item["devices"]):
            reports.append(dict(node=item["node"], device=device, tp_rank=rank, group=7 - index, members=members))
    assert len(replicas) == 8
    assert mesh_routes(replicas, reports) == replicas[::-1]
    reports[1]["node"] += 1
    with pytest.raises(ValueError, match="Cross-node"):
        mesh_routes(replicas, reports)
    reports[1]["tp_rank"] = 0
    with pytest.raises(ValueError, match="request group"):
        mesh_routes(replicas, reports)


def test_reject_overlap_and_missing_snapshot(config, tmp_path):
    """No listeners or hardware required to reject a conflicting reservation."""
    with pytest.raises(ValueError, match="devices"):
        layout(config, [[0, 0]])
    with pytest.raises(ValueError, match="inside"):
        layout(config, [[0], [1]])
    with pytest.raises(ValueError, match="Conflicting"):
        check_ports([SimpleNamespace(port=config["port"], hccl=config["server_hccl_if_base_port"])],
                    {config["port"]})
    with pytest.raises(FileNotFoundError):
        check_snapshot(str(tmp_path / "absent"), 1)


@pytest.fixture
def cluster(config):
    """Register two distinct generations against their assigned inventory."""
    cluster = ServingCluster(config, "model", [list(range(8))] * 2, "marker", "recipe")
    for node, instances in cluster.expected.items():
        cluster.handle("register", node=node, generation=str(node), config=config, model="model",
                       marker="marker", instances=instances, recipe_id="recipe", model_id="digest")
    return cluster


def test_registration_and_lease(cluster):
    """A stale process cannot replace or renew a current launcher."""
    with pytest.raises(ValueError, match="Duplicate"):
        cluster.handle("register", node=0, generation="new")
    with pytest.raises(ValueError, match="generation"):
        cluster.handle("poll", node=1, generation="old")
    cluster.seen[1] = time.monotonic() - 60
    assert cluster.handle("status")["phase"] == "failed"
    with pytest.raises(RuntimeError, match="Lost"):
        cluster.handle("poll", node=0, generation="0")


def _reports(cluster, node):
    return [dict(replica=item["replica"], phase="loaded", version=2, resident=2, pending=False,
                 generation=f"service-{item['replica']}", target=2, op="load", path="snapshot", error=None)
            for item in cluster.expected[node]]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "late", "version", "repeat", "deadline",
                                   "generation", "partial", "pending", "resident"])
def test_invalid_ack_fences_cluster(cluster, fault):
    """No partial, duplicate or stale report may complete an operation."""
    cluster.command = dict(op="load", version=2, target="loaded", path="snapshot")
    cluster.deadline = time.monotonic() + 30
    reports = _reports(cluster, 0)
    if fault == "deadline":
        cluster.handle("ack", node=1, generation="1", op="load", reports=_reports(cluster, 1))
        cluster.deadline = time.monotonic() - 1
    if fault == "generation":
        cluster.services[0] = dict(reports[0], generation="previous")
    if fault == "partial":
        reports[-1]["error"] = "probe failed"
    if fault == "pending":
        reports[-1]["pending"] = True
    if fault == "resident":
        reports[-1]["resident"] = 1
    if fault == "missing":
        reports.pop()
    if fault == "duplicate":
        reports[-1] = reports[0]
    if fault == "version":
        reports[0]["version"] = 1
    if fault == "repeat":
        cluster.handle("ack", node=0, generation="0", op="load", reports=reports)
    with pytest.raises(ValueError):
        cluster.handle("ack", node=0, generation="0", op="old" if fault == "late" else "load", reports=reports)
    assert cluster.handle("status")["phase"] == "failed"


def test_release_deadline(cluster):
    """Missing nodes never grant the trainer permission to resume."""
    cluster.phase = "rollout"
    cluster.config["request_timeout"] = 0
    with pytest.raises(RuntimeError, match="timeout"):
        cluster.handle("control", model="model", epoch=0, phase="rollout", op="0-release",
                       kind="release", version=0, path="model")
    assert cluster.phase == "failed"


def test_lost_open_reply_and_stale_epoch(cluster, monkeypatch):
    """A lost reply replays exactly the same operation after querying the loaded version."""
    for key in ("TOKEN", "JOB", "URL"):
        monkeypatch.setenv(PREFIX + key, uuid4().hex)
    committed = Mock(return_value=("snapshot", 1))
    client = ControlClient(cluster.config, committed)
    client.phase = cluster.phase = "verified"
    cluster.services = {item["replica"]: {"generation": "service"} for item in cluster.replicas}
    cluster._dispatch = Mock(side_effect=lambda _, phase: setattr(cluster, "phase", phase))
    cluster.version = 1
    cluster.path = "snapshot"
    messages = []

    def deliver(action, **fields):
        messages.append((action, fields))
        response = cluster.handle(action, **fields)
        if len(messages) == 1:
            raise ConnectionResetError()
        return response

    client.call = Mock(side_effect=deliver)
    result = client.transition("open", "model", "snapshot", 1)
    assert result["phase"] == "rollout" and cluster.epoch == 1
    committed.assert_called_once_with()
    cluster._dispatch.assert_called_once()
    assert messages[0] == messages[2] and messages[1][0] == "status"
    with pytest.raises(ValueError, match="Stale"):
        cluster.handle("control", **dict(messages[0][1], op="0-different"))


@pytest.mark.parametrize("field", ["model_id", "recipe_id"])
def test_job_identity_mismatch(config, field):
    """Equal absolute paths are insufficient if model contents or recipes disagree."""
    cluster = ServingCluster(config, "model", [list(range(8))] * 2, "marker", "recipe")
    fields = dict(model="model", config=config, marker="marker", recipe_id="recipe", model_id="digest")
    cluster.handle("register", node=0, generation="0", instances=cluster.expected[0], **fields)
    fields[field] = "different"
    with pytest.raises(ValueError, match="incompatible"):
        cluster.handle("register", node=1, generation="1", instances=cluster.expected[1], **fields)
    assert not cluster.handle("status")["ready"]


def test_node_and_driver_authority():
    """Bearer scope includes job, driver role and the specific launcher identity."""
    secret, job = uuid4().hex, uuid4().hex
    launcher = "Bearer " + credential(secret, job, "launcher:0")
    driver = "Bearer " + credential(secret, job, "coordinator")
    assert authorized(launcher, secret, job, "coordinator", dict(action="ack", node=0))
    assert not authorized(launcher, secret, job, "coordinator", dict(action="ack", node=1))
    assert not authorized(launcher, secret, job, "coordinator", dict(action="control"))
    assert not authorized(driver, secret, job, "coordinator", dict(action="register", node=0))
    assert not authorized(driver, secret, job, "probe", dict(action="control"))
    assert not authorized(driver, secret, uuid4().hex, "coordinator", dict(action="control"))
    assert authorized(driver, secret, job, "coordinator", dict(action="control"))


def test_port_contract(config, monkeypatch):
    """Training cannot launch with an absent, invalid or overlapping range."""
    port = config["port"]
    monkeypatch.setenv(PREFIX + "PORT", str(port + 1))
    monkeypatch.setenv("MASTER_PORT", str(port + 2))
    monkeypatch.delenv("HCCL_IF_BASE_PORT", raising=False)
    monkeypatch.delenv("HCCL_NPU_SOCKET_PORT_RANGE", raising=False)
    with pytest.raises(ValueError, match="requires"):
        _reserved_ports(False)
    monkeypatch.setenv("HCCL_NPU_SOCKET_PORT_RANGE", f"{port}-{port + 3}")
    monkeypatch.setenv("HCCL_IF_BASE_PORT", str(port))
    with pytest.raises(ValueError, match="conflicting"):
        _reserved_ports(False)
    monkeypatch.setenv("MASTER_PORT", "0")
    with pytest.raises(ValueError, match="Invalid"):
        _reserved_ports(False)


def test_dead_fast_replica_preserves_partial_evidence():
    """The first successful future cannot hide a death while a sibling is loading."""
    launcher = object.__new__(NativeLauncher)
    launcher.command = dict(op="load", version=2, target="loaded")
    launcher.identity = dict(node=0)
    launcher.engines = [Mock(replica=i, phase="loaded", last_verified=2, verified_version=2) for i in range(2)]
    launcher.jobs = {i: Future() for i in range(2)}
    launcher.jobs[0].set_result(None)
    assert launcher._reports() is None
    launcher.engines[0].check_alive.side_effect = RuntimeError("exited")
    rows = launcher._reports()
    assert "exited" in rows[0]["error"] and rows[0]["version"] == 2
    assert rows[1]["pending"]


def test_lost_open_with_changed_commit(cluster, monkeypatch):
    """Never replay admission if the publisher has already moved."""
    for key in ("TOKEN", "JOB", "URL"):
        monkeypatch.setenv(PREFIX + key, uuid4().hex)
    client = ControlClient(cluster.config, lambda: ("other", 3))
    client.call = Mock(side_effect=ConnectionResetError())
    with pytest.raises(RuntimeError, match="no longer owns"):
        client.transition("open", "model", "snapshot", 1)
    client.call.assert_called_once()


@pytest.mark.parametrize("same_op", [True, False])
def test_open_in_progress_reuses_only_same_operation(config, monkeypatch, same_op):
    """A lost response during live re-verification must never start a different operation."""
    for key in ("TOKEN", "JOB", "URL"):
        monkeypatch.setenv(PREFIX + key, uuid4().hex)
    client = ControlClient(config, lambda: ("snapshot", 1))
    client.phase = "verified"
    sent = []

    def deliver(action, **fields):
        if action == "status":
            return dict(phase="switching", epoch=0, path="snapshot", version=1, failure=None,
                        active_op=sent[0]["op"] if same_op else "other")
        sent.append(fields)
        if len(sent) == 1:
            raise ConnectionResetError()
        return dict(op=fields["op"], epoch=1, phase="rollout", failure=None)

    client.call = Mock(side_effect=deliver)
    if same_op:
        client.transition("open", "model", "snapshot", 1)
        assert len(sent) == 2 and sent[0] == sent[1]
    else:
        with pytest.raises(RuntimeError, match="uncertain"):
            client.transition("open", "model", "snapshot", 1)
        assert len(sent) == 1


@pytest.mark.parametrize("node", [0, 1])
def test_training_worker_never_inherits_root_secret(node, monkeypatch):
    """CR-16 hands torchrun a Unix endpoint only on the coordinator node."""
    for key in ("MASTER_PORT", "MASTER_ADDR", PREFIX + "TOKEN"):
        monkeypatch.setenv(key, uuid4().hex)
    launcher = Mock()
    launch = Mock()
    endpoint = MagicMock()
    monkeypatch.setattr(sglang_native, "launch_owned", launch)
    monkeypatch.setattr(sglang_native, "stop_owned", Mock())
    monkeypatch.setattr(sglang_native.socket, "socket", Mock(return_value=endpoint))
    args = SimpleNamespace(node_rank=node, probe=False, config="recipe")
    with ExitStack() as stack:
        sglang_native._worker(args, [[0], [0]], [], stack, launcher)
    env = launch.call_args.kwargs["env"]
    assert PREFIX + "TOKEN" not in env
    assert (PREFIX + "SOCKET" in env) == (node == 0)
    assert os.environ[PREFIX + "TOKEN"] not in launch.call_args.args[0]


def test_missing_shared_marker_fails_before_registration(config, monkeypatch, tmp_path):
    """A node with a different mount may not join or open training."""
    for key in ("TOKEN", "URL", "JOB"):
        monkeypatch.setenv(PREFIX + key, uuid4().hex)
    monkeypatch.delenv("HYPER_RL_SGLANG_PYTHON", raising=False)
    launcher = NativeLauncher(config, "model", [list(range(8))] * 2, 1, "recipe")
    launcher.client.call = Mock()
    with pytest.raises(FileNotFoundError):
        launcher.register(str(tmp_path / "missing-marker"), set())
    launcher.client.call.assert_not_called()


def test_initial_model_same_size_different_content(tmp_path):
    """A substituted checkpoint cannot pass the original model fingerprint."""
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "part"}}))
    shard = tmp_path / "part"
    shard.write_bytes(b"abc")
    size, expected = check_snapshot(str(tmp_path), 0)
    shard.write_bytes(b"def")
    assert shard.stat().st_size == size
    with pytest.raises(ValueError, match="manifest"):
        check_snapshot(str(tmp_path), 0, expected)

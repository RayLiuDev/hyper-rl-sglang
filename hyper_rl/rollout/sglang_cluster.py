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
"""Job-scoped, CPU-only SGLang control plane. Data never crosses this endpoint."""

import hmac
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import socket
import threading
import time
from typing import Callable
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4


logger = logging.getLogger(__name__)
PREFIX = "HYPER_RL_SGLANG_CONTROL_"


def credential(secret: str, job: str, role: str) -> str:
    """Bind the bearer to a job and one launcher or the designated driver."""
    return hmac.digest(secret.encode(), json.dumps([job, role]).encode(), "sha256").hex()


def authorized(header: str, secret: str, job: str, driver: str, data: dict) -> bool:
    """Never let a node token acknowledge another node or drive a transition."""
    action = data.get("action")
    roles = []
    if action in ("control", "status"):
        roles.append(driver)
    if action in ("register", "poll", "failed", "ack", "finish", "status") and type(data.get("node")) is int:
        roles.append(f"launcher:{data['node']}")
    return any(hmac.compare_digest(header, "Bearer " + credential(secret, job, role)) for role in roles)


def layout(config: dict, nodes: list) -> list:
    """Build the sole expected instance inventory from explicit physical device lists."""
    tp = config["tensor_parallel_size"]
    replicas = []
    if not nodes or tp < 1 or len(nodes[0]) % tp:
        raise ValueError("SGLang TP must fit inside each node")
    for node, devices in enumerate(nodes):
        if (not devices or len(devices) != len(nodes[0]) or len(set(devices)) != len(devices)
                or any(type(device) is not int or device < 0 for device in devices)):
            raise ValueError(f"Invalid SGLang devices on node {node}")
        for start in range(0, len(devices), tp):
            index = len(replicas)
            port = config["port"] + 100 * index
            base = config["server_hccl_if_base_port"] + 100 * index
            replicas.append(dict(replica=index, node=node, devices=devices[start:start + tp],
                                 address=f"http://127.0.0.1:{port}", hccl=base))
    if len(replicas) != config["data_parallel_size"]:
        raise ValueError("SGLang layout does not cover the configured DP groups")
    if not (1024 <= config["port"] and config["port"] + 100 * len(replicas) < config["server_hccl_if_base_port"]
            and config["server_hccl_if_base_port"] + 100 * len(replicas) <= 65535):
        raise ValueError("Invalid SGLang HTTP/HCCL port ranges")
    return replicas


def mesh_routes(replicas: list, reports: list) -> list:
    """Match actual TP membership and sender ordering, independent of global rank order."""
    tp = len(replicas[0]["devices"])
    if len(reports) != len(replicas) * tp:
        raise ValueError("Incomplete SGLang trainer mesh")
    routes = []
    for group in range(len(replicas)):
        members = [rank for rank, row in enumerate(reports) if row["group"] == group]
        members.sort(key=lambda rank: reports[rank]["tp_rank"])
        rows = [reports[rank] for rank in members]
        if ([row["tp_rank"] for row in rows] != list(range(tp))
                or any(row["members"] != members for row in rows)):
            raise ValueError(f"Invalid SGLang TP request group {group}")
        devices = [row["device"] for row in rows]
        matches = [item for item in replicas if item["devices"] == devices
                   and all(row["node"] == item["node"] for row in rows)]
        if len(matches) != 1 or matches[0] in routes:
            raise ValueError(f"Cross-node, duplicate or unmapped SGLang group {group}")
        routes.append(matches[0])
    return routes


class ControlClient:
    """Use a private job address and credentials supplied by the native entry point."""

    def __init__(self, config: dict, committed_policy: Callable[[], tuple[str, int]] | None = None,
                 node: int | None = None):
        self.committed_policy = committed_policy
        self.address = os.environ[PREFIX + "URL"]
        self.job = os.environ[PREFIX + "JOB"]
        self.node = node
        if node is not None:
            self.token = credential(os.environ[PREFIX + "TOKEN"], self.job, f"launcher:{node}")
        elif PREFIX + "SOCKET" in os.environ:
            with socket.socket(socket.AF_UNIX) as connection:
                connection.settimeout(10)
                connection.connect("\0" + os.environ[PREFIX + "SOCKET"])
                self.token = connection.recv(64, socket.MSG_WAITALL).decode()
                if len(self.token) != 64:
                    raise PermissionError("SGLang coordinator credential unavailable")
        else:
            self.token = os.environ[PREFIX + "TOKEN"]
        self.timeout = max(config["startup_timeout"], config["request_timeout"])
        self.epoch = 0
        self.phase = "initial"
        self.http = build_opener(ProxyHandler({}))

    def transition(self, kind: str, model: str, path: str, version: int, **extra) -> dict:
        """Retry lost admission replies only for the exact policy already committed locally."""
        fields = dict(kind=kind, model=model, path=path, version=version, epoch=self.epoch,
                      phase=self.phase, op=f"{self.epoch}-{uuid4().hex}", **extra)
        try:
            result = self.call("control", **fields)
        except (OSError, EOFError, HTTPException, json.JSONDecodeError):
            if kind != "open":
                raise
            if self.committed_policy is not None and self.committed_policy() != (path, version):
                raise RuntimeError("SGLang publisher no longer owns the requested policy")
            status = self.call("status")
            state = status["phase"], status["epoch"]
            retryable = state in (("verified", self.epoch), ("rollout", self.epoch + 1))
            if state == ("switching", self.epoch):
                retryable = status.get("active_op") == fields["op"]
            if not retryable or status["failure"] or (status["path"], status["version"]) != (path, version):
                raise RuntimeError("SGLang admission state uncertain")
            result = self.call("control", **fields)
        if result["op"] != fields["op"] or result["epoch"] != self.epoch + 1 or result["failure"]:
            raise RuntimeError(f"Unexpected SGLang acknowledgement for {kind}")
        self.epoch = result["epoch"]
        self.phase = result["phase"]
        return result

    def call(self, action: str, **fields) -> dict:
        """Never implicitly retry mutations with a different operation ID."""
        if self.node is not None and action == "status":
            fields["node"] = self.node
        request = Request(self.address, data=json.dumps(dict(job=self.job, action=action, **fields)).encode(),
                          headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        with self.http.open(request, timeout=self.timeout + 15 if action == "control" else 10) as response:
            result = json.load(response)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result


class ServingCluster:
    """Serialize transitions while allowing node heartbeats and acknowledgements."""

    def __init__(self, config: dict, model: str, nodes: list, marker: str, recipe_id: str):
        self.config = config
        self.model = model
        self.marker = marker
        self.recipe_id = recipe_id
        self.model_id = None
        self.manifest = None
        self.services = {}
        self.deadline = 0.0
        self.evidence = {}
        self.replicas = layout(config, nodes)
        self.expected = {node: [item for item in self.replicas if item["node"] == node]
                         for node in range(len(nodes))}
        self.generations = {}
        self.seen = {}
        self.condition = threading.Condition()
        self.phase = "initial"
        self.version = 0
        self.path = model
        self.epoch = 0
        self.failure = None
        self.command = None
        self.acks = {}
        self.last = None
        self.routes = None
        self.finished = set()

    def _status(self) -> dict:
        return dict(phase=self.phase, version=self.version, path=self.path, epoch=self.epoch,
                    active_op=self.command["op"] if self.command else None,
                    admitted_version=self.version if self.phase == "rollout" else None,
                    ready=self.generations.keys() == self.expected.keys(), failure=self.failure,
                    finished=len(self.finished) == len(self.expected), marker=self.marker)

    def _fail(self, reason: str) -> None:
        self.failure = self.failure or reason
        self.phase = "failed"
        self.condition.notify_all()

    def handle(self, action: str, **data) -> dict:
        """Handle one authenticated message, rejecting stale launcher generations."""
        with self.condition:
            now = time.monotonic()
            for node, seen in self.seen.items():
                if node not in self.finished and now - seen > 30 and self.phase != "closed":
                    self._fail(f"Lost SGLang launcher {node}")
            if action == "status":
                return self._status()
            if self.failure:
                raise RuntimeError(self.failure)
            if action == "control":
                return self._control(data)
            node = data["node"]
            generation = data["generation"]
            if action == "register":
                if (node in self.generations or node not in self.expected or not generation
                        or data["instances"] != self.expected[node] or data["model"] != self.model
                        or data["config"] != self.config or data["marker"] != self.marker
                        or data["recipe_id"] != self.recipe_id or not data["model_id"]
                        or self.model_id not in (None, data["model_id"])):
                    raise ValueError(f"Duplicate or incompatible SGLang launcher {node}")
                self.model_id = data["model_id"]
                self.generations[node] = generation
                logger.info("SGLANG_REGISTER node=%d generation=%s instances=%s", node, generation, data["instances"])
            elif not generation or self.generations.get(node) != generation:
                raise ValueError(f"Unknown SGLang generation on node {node}")
            self.seen[node] = now
            if action == "ack":
                try:
                    self._ack(node, data)
                except Exception as error:
                    self._fail(str(error))
                    raise
            elif action == "failed":
                self._fail(f"Launcher {node} failed: {data['reason']}")
            elif action == "finish" and self.phase == "closed":
                self.finished.add(node)
            elif action not in ("register", "poll"):
                raise ValueError(f"Unexpected SGLang action {action}")
            return dict(self._status(), command=self.command if node not in self.acks else None)

    def _ack(self, node: int, data: dict) -> None:
        cmd = self.command
        if not cmd or data["op"] != cmd["op"] or node in self.acks:
            raise ValueError(f"Late or duplicate SGLang acknowledgement from {node}")
        reports = data["reports"]
        self.evidence[node] = reports
        logger.info("SGLANG_REPORT node=%d op=%s reports=%s", node, cmd["op"], reports)
        if time.monotonic() >= self.deadline:
            raise ValueError(f"SGLang acknowledgement after deadline on node {node}")
        if [row["replica"] for row in reports] != [item["replica"] for item in self.expected[node]]:
            raise ValueError(f"Missing or duplicate SGLang reports on {node}")
        for row in reports:
            self._validate_report(cmd, row)
        self.acks[node] = data["reports"]
        logger.info("SGLANG_ACK node=%d generation=%s op=%s reports=%s",
                    node, data["generation"], cmd["op"], data["reports"])
        self.condition.notify_all()

    def _validate_report(self, cmd: dict, row: dict) -> None:
        replica = row["replica"]
        prior = self.services.get(replica)
        generation = row["generation"]
        target = cmd["target"]
        if row["pending"] or row["error"] or row["op"] != cmd["op"] or row["target"] != cmd["version"]:
            raise ValueError(f"Failed or stale SGLang report: {row}")
        if target == "closed" and prior is None:
            if row["phase"] != "stopped" or generation is not None or row["version"] is not None:
                raise ValueError(f"Unexpected unstarted SGLang report: {row}")
            return
        restarting = target == "loaded" and (prior is None or prior["phase"] == "stopped")
        if (not generation or (not restarting and (prior is None or prior["generation"] != generation))
                or (restarting and prior and generation == prior["generation"])):
            raise ValueError(f"Invalid SGLang service generation: {row}")
        expected = "loaded"
        if target == "training":
            expected = "released" if self.config["enable_memory_saver"] else "stopped"
        elif target == "closed":
            expected = "stopped"
        if (row["phase"] != expected or type(row["version"]) is not int or row["version"] != cmd["version"]
                or row["resident"] != (None if expected == "stopped" else cmd["version"])
                or (expected == "loaded" and row["path"] != cmd["path"])):
            raise ValueError(f"Unconfirmed SGLang state: {row}")

    def _control(self, data: dict) -> dict:
        if self.command and data == {key: value for key, value in self.command.items() if key != "target"}:
            # A retry may arrive while the first request is waiting for node acknowledgements.
            self.condition.wait_for(lambda: self.command is None or self.failure,
                                    timeout=max(self.config["startup_timeout"], self.config["request_timeout"]))
            if self.failure:
                raise RuntimeError(self.failure)
        if not self.command and self.last and data == self.last[0]:
            return self.last[1]
        if (self.command or data["epoch"] != self.epoch or data["phase"] != self.phase
                or data["model"] != self.model or not data["op"].startswith(f"{self.epoch}-")
                or not self._status()["ready"]):
            raise ValueError("Stale, concurrent or incomplete SGLang control request")
        action, version, path = data["kind"], data["version"], data["path"]
        if type(version) is not int or (action in ("configure", "park", "release")
                                       and (version, path) != (self.version, self.path)):
            raise ValueError("Unexpected SGLang policy identity")
        if action == "configure" and self.phase == "initial" and self.routes is None:
            self.routes = mesh_routes(self.replicas, data["mesh"])
        elif action == "park" and self.phase == "initial" and self.routes is not None:
            # Checkpoint resume publishes the restored Actor before the first activation.
            self.phase = "training"
        elif action == "prepare" and self.phase in ("initial", "training"):
            if version == self.version:
                if path != self.path or data.get("manifest") != self.manifest:
                    raise ValueError("SGLang same-version path changed")
            elif (version <= self.version or self.phase != "training"
                  or Path(path).resolve().parent != Path(self.config["weight_sync"]["staging_dir"]).resolve()
                  or not Path(path).name.startswith(f"policy-{version}-")):
                raise ValueError("Invalid SGLang snapshot or version")
            if version and not data.get("manifest"):
                raise ValueError("Missing SGLang snapshot fingerprint")
            self._dispatch(data, "loaded")
            self.version, self.path = version, path
            self.manifest = data.get("manifest")
        elif action == "verify" and self.phase == "loaded" and (version, path) == (self.version, self.path):
            self._dispatch(data, "verified")
        elif action == "open" and self.phase == "verified" and (version, path) == (self.version, self.path):
            self._dispatch(data, "rollout")
        elif action == "release" and self.phase == "rollout" and version == self.version:
            self._dispatch(data, "training")
        elif action == "close" and self.phase != "closed":
            self._dispatch(dict(data, version=self.version), "closed")
        else:
            raise ValueError(f"Invalid SGLang transition {self.phase} -> {action}")
        self.epoch += 1
        result = self._status()
        if action == "configure":
            result["routes"] = self.routes
        if self.phase == "rollout":
            result["routes"] = [dict(item, generation=self.services[item["replica"]]["generation"])
                                for item in (self.routes or self.replicas)]
        result["op"] = data["op"]
        self.last = (data, result)
        logger.info("SGLANG_CONTROL op=%s kind=%s phase=%s version=%d", data["op"], action, self.phase, self.version)
        return result

    def _dispatch(self, data: dict, target: str) -> None:
        self.command = dict(data, target=target)
        self.acks.clear()
        self.evidence.clear()
        self.phase = "switching"
        timeout = self.config["startup_timeout" if target == "loaded" else "request_timeout"]
        self.deadline = time.monotonic() + timeout
        try:
            while self.acks.keys() != self.expected.keys() and not self.failure:
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    self._fail(f"SGLang {target} timeout, missing nodes {self.expected.keys() - self.acks.keys()}")
                    break
                self.condition.wait(min(remaining, 5))
                for node, seen in self.seen.items():
                    if time.monotonic() - seen > 30:
                        self._fail(f"Lost SGLang launcher {node}")
            if time.monotonic() >= self.deadline:
                self._fail(f"SGLang {target} timeout")
            if self.failure:
                logger.error("SGLANG_PARTIAL op=%s reports=%s", data["op"], self.evidence)
                raise RuntimeError(self.failure)
            self.services = {row["replica"]: row for reports in self.acks.values() for row in reports}
            self.phase = target
        finally:
            self.command = None
            self.condition.notify_all()


def serve(cluster: ServingCluster, host: str, port: int, job: str, token: str, driver: str) -> None:
    """Run on an isolated job network. Only authenticated JSON messages are accepted."""
    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def do_POST(self) -> None:
            """Dispatch a bounded request without logging credentials or bodies."""
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 1024 * 1024:
                    raise ValueError("Invalid SGLang control message size")
                data = json.loads(self.rfile.read(length))
                if not authorized(self.headers.get("Authorization", ""), token, job, driver, data):
                    self.send_error(403)
                    return
                if data.pop("job") != job:
                    raise ValueError("Wrong SGLang job")
                result = cluster.handle(**data)
            except Exception as error:
                result = {"error": str(error)}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

        def log_message(self, format: str, *args) -> None:
            """Control operations already have structured event logs."""

    logger.info("SGLANG_CONTROLLER job=%s host=%s port=%d", job, host, port)
    with ThreadingHTTPServer((host, port), Handler) as server:
        server.serve_forever()

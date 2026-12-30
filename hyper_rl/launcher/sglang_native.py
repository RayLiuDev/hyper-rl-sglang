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
"""Launch one CPU controller per job and one native SGLang supervisor per node."""

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
from threading import Thread
import time
from typing import Callable, Protocol
from uuid import uuid4

from hyper_rl.config.loader import load_config
from hyper_rl.launcher.sglang_guard import launch_owned, stop_owned
from hyper_rl.rollout.sglang_cluster import ControlClient, PREFIX, ServingCluster, credential, layout, serve
from hyper_rl.rollout.sglang_engine import SGLangEngine
from hyper_rl.weight_sync.sglang_snapshot import check_snapshot


logger = logging.getLogger(__name__)


class Worker(Protocol):
    """Local torchrun, standalone probe or remote probe handle."""

    def poll(self) -> int | None:
        """Report a completed worker's exit code."""


def _background(callback: Callable, *args) -> Future:
    result = Future()

    def run() -> None:
        try:
            result.set_result(callback(*args))
        except Exception as error:
            result.set_exception(error)

    Thread(target=run, daemon=True).start()
    return result


def check_ports(engines: list, reserved: set) -> None:
    """Check every local service port against training, control and active listeners."""
    for engine in engines:
        for port in (engine.port, *range(engine.hccl, engine.hccl + 100)):
            if port in reserved:
                raise ValueError(f"Conflicting SGLang port {port}")
            reserved.add(port)
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("", port))


class NativeLauncher:
    """Own the local engine table and execute each command once."""

    def __init__(self, config: dict, model: str, nodes: list, node: int, recipe_id: str):
        self.client = ControlClient(config, node=node)
        self.recipe_id = recipe_id
        self.jobs = {}
        self.last_reports = []
        self.command = None
        self.worker = None
        self.coordinator = None
        self.model_id = None
        self.model = model
        self.config = config
        self.identity = dict(node=node, generation=uuid4().hex)
        self.instances = [item for item in layout(config, nodes) if item["node"] == node]
        self.engines = [SGLangEngine(config, model, item["replica"], ",".join(map(str, item["devices"])))
                        for item in self.instances]

    def register(self, marker: str, reserved: set) -> None:
        """Check the inference environment and prove the shared mount is visible."""
        executable = Path(os.environ.get("HYPER_RL_SGLANG_PYTHON", sys.executable))
        if not executable.is_absolute() or not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError("Expected an executable absolute SGLang interpreter path")
        root = Path(self.config["weight_sync"]["staging_dir"])
        if not root.is_absolute() or Path(marker).parent != root or Path(marker).read_text() != self.client.job:
            raise ValueError("Missing shared SGLang staging directory")
        size, self.model_id = check_snapshot(self.model, 0)
        if self.identity["node"] == 0 and (not os.access(root, os.W_OK) or shutil.disk_usage(root).free < 2 * size):
            raise OSError("SGLang staging needs write access and space for two snapshots")
        check_ports(self.engines, reserved)
        self.client.call("register", **self.identity, config=self.config, model=self.model,
                         instances=self.instances, marker=marker, recipe_id=self.recipe_id, model_id=self.model_id)

    def _apply(self, engine: SGLangEngine, command: dict, snapshot: Future | None) -> None:
        target, version = command["target"], command["version"]
        if snapshot is not None:
            snapshot.result()
        if target == "loaded":
            engine.prepare(command["path"], version)
        elif target in ("verified", "rollout"):
            engine.confirm(command["path"], version)
        elif target == "training":
            engine.release()
        elif target == "closed":
            engine.close()
        else:
            raise ValueError(f"Unexpected SGLang target {target}")

    def _begin(self, command: dict) -> None:
        self.command = command
        snapshot = None
        if command["target"] == "loaded":
            expected = command["manifest"] if command["version"] else self.model_id
            snapshot = _background(check_snapshot, command["path"], command["version"], expected)
        self.jobs = {engine.replica: _background(self._apply, engine, command, snapshot)
                     for engine in self.engines}

    def _reports(self) -> list | None:
        reports = []
        failed = False
        pending = False
        for engine in self.engines:
            job = self.jobs[engine.replica]
            done = job.done()
            error = job.exception() if done else None
            pending |= not done
            if error is None and (done or self.command["target"] in ("verified", "rollout")) and (
                    engine.phase in ("loaded", "released")):
                try:
                    engine.check_alive()
                    engine.check_listener()
                except (RuntimeError, OSError) as problem:
                    error = problem
            failed |= error is not None
            reports.append(dict(replica=engine.replica, generation=engine.generation, op=self.command["op"],
                                phase=engine.phase, version=engine.last_verified, path=engine.model_path,
                                target=self.command["version"], error=repr(error) if error else None,
                                pending=not done, resident=engine.verified_version, observed=engine.observed))
        self.last_reports = reports
        if pending and not failed:
            return None
        logger.info("SGLANG_LOCAL_REPORT node=%s reports=%s", self.identity["node"], reports)
        return reports

    def cancel(self) -> None:
        """Do not wait for slow HTTP, startup or shared filesystem work on abort."""
        for engine in self.engines:
            engine.cancel()

    def close(self) -> None:
        """Attempt cleanup on every local group even if a sibling fails."""
        self.cancel()
        with ThreadPoolExecutor(max_workers=len(self.engines)) as pool:
            list(pool.map(lambda engine: engine.close(), self.engines))

    def _grant_coordinator(self, worker: Worker) -> None:
        """Give only the local rank-zero child of this torchrun the driver capability."""
        try:
            connection, _ = self.coordinator.accept()
        except BlockingIOError:
            return
        with connection:
            pid, uid, _ = struct.unpack("3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            if uid != os.getuid() or not isinstance(worker, subprocess.Popen):
                raise PermissionError("Unexpected SGLang coordinator process")
            environ = (Path("/proc") / str(pid) / "environ").read_bytes().split(b"\0")
            if b"RANK=0" not in environ or b"LOCAL_RANK=0" not in environ:
                raise PermissionError("Only training rank zero may drive SGLang")
            while pid > 1 and pid != worker.pid:
                stat = (Path("/proc") / str(pid) / "stat").read_text()
                pid = int(stat.rsplit(")", 1)[1].split()[1])
            if pid != worker.pid:
                raise PermissionError("SGLang coordinator is outside this torchrun")
            token = credential(os.environ[PREFIX + "TOKEN"], self.client.job, "coordinator")
            connection.sendall(token.encode())
        self.coordinator.close()
        self.coordinator = None

    def supervise(self, start: Callable[[], Worker], timeout: int) -> None:
        """Keep heartbeats and process monitoring independent of command duration."""
        worker = None
        deadline = time.monotonic() + timeout
        while True:
            state = self.client.call("poll", **self.identity)
            if state["ready"] and worker is None:
                worker = self.worker = start()
            if worker is not None and self.coordinator is not None:
                self._grant_coordinator(worker)
            if worker is None and time.monotonic() > deadline:
                raise TimeoutError("Missing SGLang launchers")
            if self.command is None and state["command"]:
                self._begin(state["command"])
            if self.command is not None:
                reports = self._reports()
                if reports is not None:
                    self.client.call("ack", **self.identity, op=self.command["op"], reports=reports)
                    self.command = None
                    self.jobs.clear()
                    continue
            else:
                for engine in self.engines:
                    if engine.process is not None:
                        engine.check_alive()
                        engine.check_listener()
            if worker is not None:
                code = worker.poll()
                if code is not None:
                    state = self.client.call("status")
                    if code or state["phase"] != "closed":
                        raise RuntimeError(f"SGLang driver exited {code} in {state['phase']}")
                    self.client.call("finish", **self.identity)
                    return
            time.sleep(0.5)


def _wait(client: ControlClient, predicate: Callable[[dict], bool], seconds: int,
          controller: subprocess.Popen | None = None) -> dict:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if controller is not None and controller.poll() is not None:
            raise RuntimeError(f"SGLang controller exited {controller.returncode}")
        try:
            state = client.call("status")
        except RuntimeError as error:
            if str(error) != "Wrong SGLang job":
                raise
            # A previous job on this address may still be completing shutdown.
            time.sleep(1)
            continue
        except OSError:
            time.sleep(1)
            continue
        if state["failure"]:
            raise RuntimeError(state["failure"])
        if predicate(state):
            return state
        time.sleep(0.5)
    raise TimeoutError("SGLang controller or peer deadline exceeded")


def _driver(config: dict, model: str) -> None:
    """Standalone verification on explicitly idle devices without a training group."""
    client = ControlClient(config)
    for action in ("prepare", "verify", "open", "release", "prepare", "verify", "open", "close"):
        state = client.transition(action, model, model, 0)
        if action == "open":
            logger.info("SGLANG_PROBE_READY routes=%s", state["routes"])


def _free_port(host: str) -> str:
    with socket.socket() as probe:
        probe.bind((host, 0))
        return str(probe.getsockname()[1])


def _reserved_ports(probe: bool) -> set[int]:
    control, master = int(os.environ[PREFIX + "PORT"]), int(os.environ["MASTER_PORT"])
    if not (1024 <= control <= 65535 and 1024 <= master <= 65535 and control != master):
        raise ValueError("Invalid or overlapping SGLang control and torchrun ports")
    reserved = {control, master}
    base = os.environ.get("HCCL_IF_BASE_PORT")
    ports = os.environ.get("HCCL_NPU_SOCKET_PORT_RANGE")
    if probe and not base and not ports:
        return reserved
    if not base or not ports:
        raise ValueError("Training requires HCCL_IF_BASE_PORT and HCCL_NPU_SOCKET_PORT_RANGE")
    low, high = map(int, ports.split("-"))
    if not 1024 <= low <= int(base) <= high <= 65535 or any(low <= port <= high for port in reserved):
        raise ValueError("Invalid or conflicting training HCCL base/range")
    reserved.update(range(low, high + 1))
    return reserved


def _environment(node: int, nodes: list) -> None:
    visible = [int(device) for device in os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")]
    if not 0 <= node < len(nodes) or nodes[node] != visible:
        raise ValueError("Visible NPUs do not match the SGLang deployment")
    host = os.environ.get("MASTER_ADDR", "127.0.0.1")
    if len(nodes) == 1:
        host = os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ[PREFIX + "TOKEN"] = secrets.token_hex(32)
        os.environ[PREFIX + "JOB"] = uuid4().hex
        for key in (PREFIX + "PORT", "MASTER_PORT"):
            if key not in os.environ:
                os.environ[key] = _free_port(host)
    elif host in ("localhost", "127.0.0.1", "0.0.0.0") or not os.environ.get("MASTER_PORT"):
        raise ValueError("Multi-node SGLang requires a reachable MASTER_ADDR and MASTER_PORT")
    if not os.environ.get(PREFIX + "JOB") or len(os.environ.get(PREFIX + "TOKEN", "")) < 32:
        raise ValueError("Provide a fresh SGLang job ID and private token")
    os.environ[PREFIX + "URL"] = f"http://{host}:{os.environ[PREFIX + 'PORT']}"


def _controller(config: dict, nodes: list, stack: ExitStack) -> subprocess.Popen:
    root = Path(config["weight_sync"]["staging_dir"])
    if len(nodes) == 1:
        root.mkdir(parents=True, exist_ok=True)
    marker = stack.enter_context(tempfile.NamedTemporaryFile(mode="w", dir=root, prefix=".sglang-"))
    marker.write(os.environ[PREFIX + "JOB"])
    marker.flush()
    command = [sys.executable, "-m", "hyper_rl.launcher.sglang_native", "--controller", marker.name, *sys.argv[1:]]
    controller = launch_owned(command)
    stack.callback(stop_owned, controller)
    logger.info("SGLANG_CONTROLLER_GROUP pid=%d", controller.pid)
    return controller


def _worker(args: argparse.Namespace, nodes: list, overrides: list[str], stack: ExitStack,
            launcher: NativeLauncher) -> Worker:
    node = args.node_rank
    client = launcher.client
    if args.probe and node:
        return _RemoteProbe(client)
    env = os.environ.copy()
    secret = env.pop(PREFIX + "TOKEN")
    env.pop(PREFIX + "SOCKET", None)
    if args.probe:
        env[PREFIX + "TOKEN"] = credential(secret, client.job, "probe")
    elif node == 0:
        endpoint = "hyper-rl-" + uuid4().hex
        launcher.coordinator = stack.enter_context(socket.socket(socket.AF_UNIX))
        launcher.coordinator.bind("\0" + endpoint)
        launcher.coordinator.listen(1)
        launcher.coordinator.setblocking(False)
        env[PREFIX + "SOCKET"] = endpoint
    if args.probe:
        command = [sys.executable, "-m", "hyper_rl.launcher.sglang_native", "--driver", *sys.argv[1:]]
    else:
        command = [sys.executable, "-m", "torch.distributed.run", f"--nnodes={len(nodes)}",
                   f"--node-rank={node}", f"--nproc-per-node={len(nodes[node])}",
                   f"--master-addr={env['MASTER_ADDR']}", f"--master-port={env['MASTER_PORT']}",
                   "--module", "hyper_rl.cli", args.config, *overrides]
    process = launch_owned(command, env=env)
    stack.callback(stop_owned, process)
    return process


def _run(args: argparse.Namespace, overrides: list[str], config: dict, model: str, nodes: list,
         recipe_id: str, stack: ExitStack) -> None:
    node = args.node_rank
    reserved = _reserved_ports(args.probe)
    controller = _controller(config, nodes, stack) if node == 0 else None
    launcher = NativeLauncher(config, model, nodes, node, recipe_id)
    stack.callback(launcher.close)
    timeout = config["startup_timeout"]
    state = _wait(launcher.client, lambda _: True, timeout, controller)
    launcher.register(state["marker"], reserved)
    try:
        launcher.supervise(lambda: _worker(args, nodes, overrides, stack, launcher), timeout)
        if not node:
            _wait(launcher.client, lambda status: status["finished"], timeout, controller)
    except BaseException as error:
        launcher.cancel()
        logger.exception("SGLANG_ABORT job=%s node=%d reports=%s", launcher.client.job, node, launcher.last_reports)
        try:
            launcher.client.call("failed", **launcher.identity, reason=str(error))
        except (OSError, RuntimeError):
            logger.exception("SGLang controller unavailable during cleanup")
        if isinstance(error, Exception) and isinstance(launcher.worker, subprocess.Popen):
            # Leave the coordinator time to distribute the failure on the next short rendezvous.
            try:
                launcher.worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger.warning("Stopping driver after SGLang failure propagation deadline")
        raise


class _RemoteProbe:
    """Keep non-coordinator probe nodes serving until the driver finishes."""

    def __init__(self, client: ControlClient):
        self.client = client

    def poll(self) -> int | None:
        """Match the local driver process completion contract."""
        return 0 if self.client.call("status")["phase"] == "closed" else None


def main() -> None:
    """Run once per node with identical recipe, overrides and ordered deployment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--layout")
    parser.add_argument("--node-rank", type=int, default=int(os.environ.get("NODE_RANK", "0")))
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--controller")
    parser.add_argument("--driver", action="store_true")
    args, overrides = parser.parse_known_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    recipe = load_config(args.config, overrides)
    config = recipe["rollout"]["sglang"]
    model = recipe["model"]["weights_path"]
    if recipe["rollout"]["engine"] != "sglang" or config["deployment"] != "colocated":
        raise ValueError("Expected a colocated SGLang recipe")
    nodes = (json.loads(Path(args.layout).read_text(encoding="utf-8")) if args.layout else
             [[int(device) for device in os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")]])
    if not args.controller and not args.driver:
        _environment(args.node_rank, nodes)
    driver = "probe" if args.probe else "coordinator"
    recipe_id = hashlib.sha256(json.dumps([driver, nodes, recipe, os.environ.get("MASTER_PORT"),
                                           os.environ.get("HCCL_NPU_SOCKET_PORT_RANGE"),
                                           os.environ.get("HCCL_IF_BASE_PORT")], sort_keys=True).encode()).hexdigest()
    if args.controller:
        cluster = ServingCluster(config, model, nodes, args.controller, recipe_id)
        serve(cluster, os.environ.get("MASTER_ADDR", "127.0.0.1"), int(os.environ[PREFIX + "PORT"]),
              os.environ[PREFIX + "JOB"], os.environ[PREFIX + "TOKEN"], driver)
    elif args.driver:
        _driver(config, model)
    else:
        def terminate(signum, frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, terminate)
        with ExitStack() as stack:
            _run(args, overrides, config, model, nodes, recipe_id, stack)


if __name__ == "__main__":
    main()

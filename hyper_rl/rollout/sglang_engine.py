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
"""Node-owned SGLang process group and live policy verification."""

import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Event, Lock
import time
from typing import Any, Mapping, Optional
from uuid import uuid4

from hyper_rl.launcher.sglang_guard import launch_owned, stop_owned
from hyper_rl.rollout.sglang_client import SGLangClient, listener


logger = logging.getLogger(__name__)

# torchrun marks the elastic agent as the TCPStore owner; inherited by inference,
# this makes every TP rank a client and stalls parallel initialization.
_DISTRIBUTED_ENVIRONMENT_VARIABLES = (
    "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
    "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE", "RANK_TABLE_FILE", "RANK_ID", "RANK_SIZE",
    "DEVICE_ID", "NODE_RANK", "GROUP_WORLD_SIZE", "ROLE_NAME", "TORCH_DIST_INIT_BARRIER",
)


class SGLangEngine:
    """Own one local TP service, including every child in its process group."""

    def __init__(self, config: Mapping[str, Any], model_path: str, replica: int, devices: str):
        self.config = config
        self.replica = replica
        self.port = config["port"] + 100 * replica
        self.model_path = str(model_path)
        self.devices = devices
        self.hccl = config["server_hccl_if_base_port"] + 100 * replica
        self.process = None
        self.cancelled = Event()
        self.lifecycle = Lock()
        self.generation = None
        self.phase = "stopped"
        self.last_verified = None
        self.observed = None
        self.verified_version = None
        self.address = f"http://127.0.0.1:{self.port}"
        self.client = SGLangClient(self.address, config["request_timeout"], replica)

    def check_alive(self) -> None:
        """Detect a service that died after startup or during a pause."""
        if self.cancelled.is_set():
            raise RuntimeError(f"SGLang replica {self.replica} cancelled")
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError(f"SGLang replica {self.replica} exited on devices {self.devices}")

    def check_listener(self) -> None:
        """Detect a dead child while the subreaper is still draining its workers."""
        if not self.generation or listener(self.port) != self.generation.split(":")[-1]:
            raise RuntimeError(f"Lost SGLang listener on replica {self.replica}")

    def confirm(self, path: str, version: int) -> None:
        """Recheck live identity after the slowest peer finishes."""
        self.check_alive()
        if self.phase != "loaded" or self.verified_version != version or self.model_path != path:
            raise RuntimeError(f"Unexpected live state on SGLang replica {self.replica}")
        self._verify_service(path, version)
        self.check_alive()

    def _memory(self, route: str) -> None:
        # The pinned 0.5.21 FastAPI handlers await the operation and return JSON null.
        # Empty bodies and non-200 responses have already failed at the transport boundary.
        if self.client.request(route, {}) is not None:
            raise RuntimeError(f"Unconfirmed SGLang {route} on replica {self.replica}")
        self.check_alive()

    def prepare(self, path: str, version: int) -> None:
        """Restore paused pools and weights or start with a fresh cache."""
        if self.cancelled.is_set():
            raise RuntimeError(f"SGLang replica {self.replica} cancelled")
        self.phase = "loading"
        self.observed = None
        self.verified_version = None
        if self.process is None:
            self.start(path, version)
        else:
            self.check_alive()
            self._memory("resume_memory_occupation")
            self.reload(path, version)
        self.check_alive()
        self.phase = "loaded"
        logger.info("SGLANG_LOADED replica=%d version=%d path=%s", self.replica, version, path)

    def release(self) -> None:
        """Confirm memory release or wait for the entire process group to exit."""
        self.check_alive()
        if self.config["enable_memory_saver"]:
            self._memory("release_memory_occupation")
            self.phase = "released"
        else:
            self.close()
        logger.info("SGLANG_RELEASE replica=%d version=%s state=%s", self.replica, self.last_verified, self.phase)

    def _server_environment(self) -> dict[str, str]:
        """Isolate SGLang rank discovery and the distributed store from the trainer."""
        env = os.environ.copy()
        for key in _DISTRIBUTED_ENVIRONMENT_VARIABLES:
            env.pop(key, None)
        for key in tuple(env):
            if key.startswith(("TORCHELASTIC_", "HYPER_RL_SGLANG_CONTROL_", "PET_")):
                env.pop(key)
        env.update(ASCEND_RT_VISIBLE_DEVICES=self.devices, HCCL_IF_BASE_PORT=str(self.hccl),
                   SGLANG_RETURN_ORIGINAL_LOGPROB="1",
                   HCCL_NPU_SOCKET_PORT_RANGE=f"{self.hccl}-{self.hccl + 99}")
        if "HYPER_RL_SGLANG_PYTHON" in env:
            for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"):
                env.pop(key, None)
        return env

    def start(self, path: Optional[str] = None, version: int = 0) -> None:
        """Launch only after trainer offload and wait for initial model readiness."""
        if self.process is not None:
            raise RuntimeError("SGLang server already started")
        try:
            self._launch(path, version)
        except BaseException:
            self.close()
            raise

    def _launch(self, path: Optional[str], version: int) -> None:
        if path is not None:
            self.model_path = str(path)
        env = self._server_environment()
        executable = env.get("HYPER_RL_SGLANG_PYTHON", sys.executable)
        command = [
            executable, "-m", "sglang.launch_server", "--model-path", self.model_path,
            "--host", "127.0.0.1", "--port", str(self.port), "--device", "npu",
            "--tp-size", str(self.config["tensor_parallel_size"]), "--dtype", self.config["dtype"],
            "--context-length", str(self.config["context_length"]), "--weight-version", str(version),
            "--mem-fraction-static", str(self.config["mem_fraction_static"]),
            "--cuda-graph-backend-decode=disabled", "--cuda-graph-backend-prefill=disabled",
            "--skip-tokenizer-init",
        ]
        if self.config["enable_memory_saver"]:
            command.append("--enable-memory-saver")
        # A stale process on the same port must never receive this run's weights.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", self.port))
        def spawn(**options) -> None:
            with self.lifecycle:
                if self.cancelled.is_set():
                    raise RuntimeError("SGLang startup cancelled")
                self.client.generation = self.generation = None
                self.process = launch_owned(command, env=env, **options)

        folder = os.environ.get("HYPER_RL_SGLANG_LOG_DIR")
        if folder:
            directory = Path(folder)
            directory.mkdir(parents=True, exist_ok=True)
            output = directory / f"replica-{self.replica}-v{version}.log"
            with output.open("ab") as log:
                spawn(stdout=log, stderr=subprocess.STDOUT)
        else:
            output = "inherited"
            spawn()
        logger.info("SGLANG_START replica=%d version=%d devices=%s port=%d pid=%d log=%s",
                    self.replica, version, self.devices, self.port, self.process.pid, output)
        deadline = time.monotonic() + self.config["startup_timeout"]
        while time.monotonic() < deadline:
            try:
                self.check_alive()
                inode = listener(self.port, self.process.pid)
                self.generation = self.client.generation = f"{uuid4().hex}:{inode}"
                self.client.request("health", timeout=3)
                break
            except (TimeoutError, ConnectionError):
                time.sleep(1)
        else:
            raise TimeoutError(f"SGLang replica {self.replica} startup timeout on port {self.port}, log={output}")
        self._verify_service(self.model_path, version)
        self._probe(version)

    def _probe(self, version: int) -> None:
        """Require actual prefill and decode on the serving replica before admitting its policy."""
        # Keep the CPU control process independent of the training framework.
        from hyper_rl.rollout.base import GenerationSettings

        settings = GenerationSettings(
            max_new_tokens=2, temperature=0.0, top_p=1.0, top_k=-1, do_sample=False,
            pad_token_id=0, eos_token_id=0, ignore_eos=True, collect_log_probs=True,
        )
        records = self.client.generate([[10, 11, 12], [12, 11]], settings, None, version)
        if len(records) != 2 or any(len(ids) != 2 or len(values) != 2 for ids, values, _ in records):
            raise RuntimeError("SGLang failed the two-token prefill/decode probe")
        tokens, probs, _ = records[0]
        self.last_verified = self.verified_version = version
        logger.info("SGLANG_PROBE replica=%d version=%d tokens=%s logprobs=%s",
                    self.replica, version, tokens, probs)

    def _verify_service(self, path: str, version: int) -> None:
        """Confirm startup topology and the live policy identity separately.

        SGLang 0.5.21 splits these surfaces: ``/server_info`` reports the resolved
        launch configuration and does not move when weights are swapped, while
        ``/model_info`` reports the manager-owned model path and weight version
        that a weight update actually published. Reading the identity from
        ``/server_info`` would keep validating the startup model after a reload.
        """
        config = self.client.request("server_info")
        expected_config = {"tp_size": self.config["tensor_parallel_size"],
                           "enable_memory_saver": self.config["enable_memory_saver"]}
        observed_config = {key: config.get(key) for key in expected_config}
        identity = self.client.request("model_info")
        self.observed = (identity.get("model_path"), identity.get("weight_version"))
        expected_identity = {"weight_version": str(version), "model_path": path}
        observed_identity = {key: identity.get(key) for key in expected_identity}
        observed_identity["weight_version"] = str(observed_identity["weight_version"])
        if observed_config != expected_config or observed_identity != expected_identity:
            raise RuntimeError(f"SGLang replica {self.replica} did not confirm policy: "
                               f"expected={ {**expected_config, **expected_identity} }, "
                               f"observed={ {**observed_config, **observed_identity} }")

    def reload(self, path: str, version: int) -> None:
        """Require an explicit load acknowledgement and invalidate all stale KV entries."""
        result = self.client.request("update_weights_from_disk", {
            "model_path": path, "load_format": "safetensors", "weight_version": str(version), "flush_cache": True,
        })
        if not isinstance(result, dict) or result.get("success") is not True:
            raise RuntimeError(f"SGLang did not acknowledge policy {version}")
        self._verify_service(path, version)
        self._probe(version)
        self.model_path = path

    def cancel(self) -> None:
        """Prevent a late spawn and interrupt any pending service request."""
        self.cancelled.set()
        self.client.cancel()

    def close(self) -> None:
        """Wait until the service and its adopted descendants have all exited."""
        with self.lifecycle:
            if self.process is None:
                return
            self.phase = "stopping"
            self.verified_version = None
            stop_owned(self.process)
            logger.info("SGLANG_STOP replica=%d pid=%d exit=%s", self.replica, self.process.pid,
                        self.process.returncode)
            self.process = None
            self.phase = "stopped"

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
"""Synchronous colocated Qwen3 MoE rollout using one SGLang service per DP replica."""

from concurrent.futures import Future, wait
import logging
import os
import pickle
from threading import Thread
import time
from typing import Any, Callable, Mapping, Optional

import torch
import torch.distributed as dist

from hyper_rl.rollout.base import GenerationRequest, GenerationResult
from hyper_rl.rollout.sglang_client import SGLangClient
from hyper_rl.rollout.sglang_cluster import ControlClient
from hyper_rl.weight_sync.sglang import DiskPublisher
from hyper_rl.weight_sync.sync import PolicySnapshot, coordinator_call, synchronized_call, synchronize_error
from hyper_rl.workers.engine.model import ModelRegistration


logger = logging.getLogger(__name__)


def _wait_for_io(operation: str, callback: Callable, timeout: float) -> Any:
    """Keep short world rendezvous on the caller thread while owners wait for CPU I/O."""
    if dist.get_world_size() == 1:
        return callback()
    result = Future()

    def run() -> None:
        try:
            result.set_result(callback())
        except Exception as error:
            result.set_exception(error)

    deadline = time.monotonic() + timeout
    synchronized_call(operation, lambda: Thread(target=run, daemon=True).start())
    while True:
        wait([result], timeout=0.2)
        error = None
        done = result.done()
        if done:
            error = result.exception()
        elif time.monotonic() >= deadline:
            error = TimeoutError(operation)
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, (done, str(error) if error is not None else None))
        if any(message is not None for _, message in states):
            raise RuntimeError(f"{operation} failed: {states}") from error
        if all(done for done, _ in states):
            return result.result()


class SGLangGenerationEngine:
    """Coordinate local TP request ownership and global policy admission."""

    name = "sglang"
    synchronize_error = staticmethod(synchronize_error)

    def __init__(self, config: Mapping[str, Any], model: ModelRegistration):
        self.config = config
        self.model = model
        self.publisher = DiskPublisher(config["weight_sync"], model)
        self.policy_version = 0
        self.phase = "initial"
        self.pending = None
        self.active_path = model.weights_path
        self.group = None
        self.tp_size = config["tensor_parallel_size"]
        self.is_request_owner = self.tp_size == 1
        self.replica = None
        self.control = synchronized_call("SGLang coordinator credential", lambda: (
            ControlClient(config, self.publisher.committed_policy) if dist.get_rank() == 0 else None
        ))
        self.client = None
        self.weight_sync_configured_strategy = "full_gather"
        self.weight_sync_last_strategy = None

    def configure_trainer_tensor_parallel(
        self, *, group: Any, tp_rank: int, tp_size: int, request_rank: int, request_size: int,
    ) -> None:
        """Use the request owner and rank ordering of the actual trainer mesh."""
        self._agree("configure")

        def report():
            if ((group is None and tp_size > 1) or tp_size != self.tp_size
                    or request_size != self.config["data_parallel_size"]):
                raise ValueError("SGLang topology does not match trainer groups")
            visible = [int(value) for value in os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")]
            local = int(os.environ["LOCAL_RANK"])
            if (len(visible) != int(os.environ["LOCAL_WORLD_SIZE"]) or len(set(visible)) != len(visible)
                    or not 0 <= local < len(visible) or torch.get_device_module().current_device() != local):
                raise ValueError("Invalid SGLang local device mapping")
            members = dist.get_process_group_ranks(group) if tp_size > 1 else [dist.get_rank()]
            return dict(node=int(os.environ["GROUP_RANK"]), device=visible[local], group=request_rank,
                        tp_rank=tp_rank, members=members)

        local = synchronized_call("SGLang device map", report)
        reports = [None] * dist.get_world_size()
        dist.all_gather_object(reports, local)
        state = self._transition("configure", self.active_path, 0, mesh=reports)
        if tp_rank == 0:
            logger.info("SGLANG_OWNER rank=%d replica=%d", dist.get_rank(), state["routes"][request_rank]["replica"])
        self.group = group
        self.replica = request_rank
        self.is_request_owner = tp_rank == 0

    def _agree(self, operation: str, identity: tuple = ()) -> None:
        if dist.get_world_size() <= 1:
            return
        state = (operation, self.phase, self.policy_version, self.active_path, self.pending, identity)
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, state)
        if any(other != state for other in states):
            self.phase = "failed"
            self.client = None
            raise RuntimeError(f"Divergent SGLang rank state: {states}")

    def _siblings(self, value: Any) -> list:
        def encode() -> bytes:
            if self.tp_size > 1 and self.group is None:
                raise RuntimeError("SGLang TP group not configured")
            return pickle.dumps(value)

        encoded = synchronized_call("SGLang serialize TP payload", encode)
        return synchronized_call("SGLang exchange TP payload", lambda: self._exchange(encoded))

    def _exchange(self, value: bytes) -> list:
        if self.tp_size == 1:
            return [pickle.loads(value)]
        gathered = [None] * self.tp_size
        dist.all_gather_object(gathered, value, group=self.group)
        return [pickle.loads(item) for item in gathered]

    def synchronize_agent_payload(self, payload: Any) -> Any:
        """Share the owner environment transitions and sampled records with TP siblings."""
        values = self._siblings(payload)
        if values[0] is None or any(value is not None for value in values[1:]):
            raise RuntimeError("Expected exactly one SGLang TP request owner at rank zero")
        return values[0]

    def _transition(self, kind: str, path: str, version: int, **fields) -> dict:
        owner = dist.get_rank() == 0

        def send() -> dict | None:
            if not owner:
                return None
            if kind == "prepare" and version:
                fields["manifest"] = self.publisher.manifest(path)
            return self.control.transition(kind, self.model.weights_path, path, version, **fields)

        timeout = max(self.config.get("startup_timeout", 0), self.config["request_timeout"])
        result = _wait_for_io(f"SGLang {kind}", send, 2 * (timeout + 15) + 15)
        return coordinator_call(f"SGLang {kind} result", lambda: result)

    def _activate(self) -> None:
        path, version = self.pending or (self.active_path, self.policy_version)
        self.phase = "restoring"
        # Every training rank must finish offload before the coordinator starts the RPC.
        synchronize_error(None, "SGLang Actor offload")
        loaded = self._transition("prepare", path, version)
        if (loaded["phase"], loaded["path"], loaded["version"]) != ("loaded", path, version):
            raise RuntimeError("SGLang did not confirm the target snapshot")
        verified = self._transition("verify", path, version)
        if (verified["phase"], verified["version"], verified["path"]) != ("verified", version, path):
            raise RuntimeError("SGLang verification failed")
        if self.pending is not None:
            coordinator_call("SGLang commit", self.publisher.commit)
            if dist.get_rank() == 0:
                logger.info("SGLANG_COMMIT version=%d replicas=%d sha256=%s changed_bf16=%s",
                            version, self.config["data_parallel_size"], self.publisher.fingerprint(),
                            self.publisher.changed_tensor or "none")
        opened = self._transition("open", path, version)
        if (opened["phase"], opened["path"], opened["admitted_version"]) != ("rollout", path, version):
            raise RuntimeError("SGLang did not open the committed snapshot")

        def connect():
            route = opened["routes"][self.replica]
            if route["node"] != int(os.environ["GROUP_RANK"]):
                raise RuntimeError("SGLang route points outside the local node")
            if self.is_request_owner:
                return SGLangClient(route["address"], self.config["request_timeout"], route["replica"],
                                    route["generation"])
            return None

        self.client = synchronized_call("SGLang static route", connect)
        if self.pending is not None:
            _wait_for_io("SGLang retirement", lambda: self.publisher.collect() if self.control else None,
                         self.config["request_timeout"])
            self.weight_sync_last_strategy = "full_gather"
        self.active_path, self.policy_version = path, version
        self.pending = None
        self.phase = "rollout"
        if dist.get_rank() == 0:
            logger.info("SGLANG_READY version=%d verified=%d", version, len(opened["routes"]))

    def _contract(self, request: GenerationRequest) -> tuple:
        return (request.input_ids.tolist(), request.attention_mask.tolist(), request.settings,
                request.row_seeds, request.row_ids)

    def _sample(self, contract: tuple) -> Optional[list]:
        rows, masks, settings, seeds, row_ids = contract
        if settings.collect_router_trace:
            raise ValueError("SGLang router replay is unsupported")
        if not self.is_request_owner:
            return None
        if len(rows) != len(masks) or any(len(row) != len(mask) for row, mask in zip(rows, masks)):
            raise ValueError("Mismatched SGLang input and attention mask")
        if not rows:
            if seeds:
                raise ValueError("SGLang seeds without input rows")
            return []
        prompts = [[token for token, keep in zip(row, mask) if keep] for row, mask in zip(rows, masks)]
        if any(not row or len(row) + settings.max_new_tokens > self.config["context_length"] for row in prompts):
            raise ValueError("Invalid SGLang prompt length or generation budget")
        return self.client.generate(prompts, settings, seeds, self.policy_version, row_ids)

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Return the sampled token IDs without decoding and re-tokenizing text."""
        self._agree("generate")
        if self.phase == "initial":
            self._activate()
        if self.phase != "rollout":
            raise RuntimeError(f"SGLang cannot sample in phase {self.phase}")
        started = time.monotonic()
        try:
            contract = synchronized_call("SGLang request conversion", lambda: self._contract(request))
            siblings = self._siblings(contract)

            def validate() -> None:
                if any(other != contract for other in siblings):
                    raise RuntimeError("Mismatched SGLang TP request")

            synchronized_call("SGLang TP inputs", validate)
            _wait_for_io("SGLang admission", self._check_admission, 15)
            local = _wait_for_io("SGLang generation", lambda: self._sample(contract),
                                 self.config["request_timeout"] + 5)
            _wait_for_io("SGLang result admission", self._check_admission, 15)
            records = synchronized_call("SGLang TP results", lambda: self.synchronize_agent_payload(local))
            result = synchronized_call("SGLang output conversion", lambda: self._result(request, records, started))
        except Exception:
            if self.client is not None:
                self.client.cancel()
            self.client = None
            self.phase = "failed"
            raise
        if dist.get_rank() == 0 and records:
            logger.info("SGLANG_SAMPLE version=%d rows=%d logprobs=%d", self.policy_version, len(records),
                        int(result.rollout_log_probs is not None))
        return result

    def _check_admission(self) -> None:
        if self.control is not None:
            state = self.control.call("status")
            if (state["failure"] or state["phase"] != "rollout" or state["epoch"] != self.control.epoch
                    or (state["path"], state["admitted_version"]) != (self.active_path, self.policy_version)):
                raise RuntimeError("SGLang admission lost")

    def _result(self, request: GenerationRequest, records: list, started: float) -> GenerationResult:
        settings = request.settings
        ids = request.input_ids
        response = ids.new_full((len(records), settings.max_new_tokens), settings.pad_token_id)
        mask = torch.zeros_like(response, dtype=torch.bool)
        probs = torch.zeros_like(response, dtype=torch.float32) if settings.collect_log_probs else None
        for row, (tokens, values, _) in enumerate(records):
            response[row, :len(tokens)] = ids.new_tensor(tokens)
            mask[row, :len(tokens)] = True
            if probs is not None:
                probs[row, :len(tokens)] = probs.new_tensor(values)
        return GenerationResult(
            sequences=torch.cat((ids, response), dim=-1), response_mask=mask, rollout_log_probs=probs,
            worker_policy_version=self.policy_version, generation_seconds=time.monotonic() - started,
            finish_reasons=tuple(row[2] for row in records),
        )

    def prepare_for_training(self) -> None:
        """Release every replica before restoring trainer state."""
        self._agree("release")
        if self.phase not in ("initial", "rollout"):
            raise RuntimeError(f"Unexpected SGLang release in {self.phase}")
        kind = "park" if self.phase == "initial" else "release"
        self.phase = "releasing"
        self.client = None
        # Synchronous generation returns only after TP result distribution.
        synchronize_error(None, "SGLang senders drained")
        state = self._transition(kind, self.active_path, self.policy_version)
        if state["phase"] != "training":
            raise RuntimeError("SGLang release unconfirmed")
        self.phase = "training"

    def update_weights(self, snapshot: PolicySnapshot) -> None:
        """Stage while Actor shards are still resident, without waking SGLang."""
        self._agree("stage", (snapshot.model_name, snapshot.version))
        valid = (self.phase == "training" and snapshot.version > self.policy_version
                 and snapshot.model_name == self.model.name)
        error = None if valid else ValueError("Invalid SGLang publication phase, model or policy version")
        synchronize_error(error, "SGLang stage")
        self.phase = "staging"
        self.pending = (self.publisher.stage(snapshot), snapshot.version)
        self.phase = "staged"

    def prepare_for_rollout(self) -> None:
        """Admit the next version only after every replica acknowledges the reload."""
        self._agree("restore")
        if self.phase not in ("training", "staged"):
            raise RuntimeError(f"Unexpected SGLang restore in {self.phase}")
        self._activate()

    def close_for_checkpoint(self) -> None:
        """Keep ranks participating while the normal final checkpoint drains services."""
        self._agree("final checkpoint")
        timeout = max(self.config["startup_timeout"], self.config["request_timeout"])
        _wait_for_io("SGLang final shutdown", self.close, timeout + 20)

    def close(self) -> None:
        """Stop all readers before cleanup, without any failure-path collectives."""
        if self.phase == "closed":
            return
        self.client = None
        failed = self.phase in ("restoring", "staging", "releasing", "staged", "failed", "closing_failed")
        self.phase = "closing_failed" if failed else "closing"
        if self.control is not None:
            state = self.control.transition("close", self.model.weights_path, self.active_path, self.policy_version)
            if state["phase"] != "closed":
                raise RuntimeError("SGLang shutdown unconfirmed, retaining snapshots")
            if failed:
                logger.warning("SGLANG_RETAIN current=%s pending=%s", self.publisher.current, self.publisher.pending)
            else:
                self.publisher.close()
        self.phase = "closed"

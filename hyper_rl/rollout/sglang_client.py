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
"""Token-level SGLang HTTP protocol, independent of process ownership."""

from __future__ import annotations

import hashlib
from http.client import HTTPConnection, HTTPException
import json
import logging
import math
import os
from pathlib import Path
import socket
from threading import Timer
from typing import TYPE_CHECKING, Any, Mapping, Optional
from urllib.parse import urlsplit
from uuid import uuid4

if TYPE_CHECKING:
    from hyper_rl.rollout.base import GenerationSettings


logger = logging.getLogger(__name__)


def completion_record(row: Mapping[str, Any], settings: GenerationSettings, version: int) -> tuple:
    """Validate sampled IDs, their probabilities and the serving policy together."""
    meta = row["meta_info"]
    if str(meta["weight_version"]) != str(version):
        raise RuntimeError("SGLang served a different policy version")
    tokens = row["output_ids"]
    reason = meta["finish_reason"]["type"]
    if reason not in ("stop", "length") or not 0 < len(tokens) <= settings.max_new_tokens:
        raise ValueError(f"Invalid SGLang completion: {reason}, tokens={len(tokens)}")
    if any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError("Invalid SGLang token IDs")
    probs = None
    if settings.collect_log_probs:
        entries = meta.get("output_token_logprobs")
        if (not isinstance(entries, list) or len(entries) != len(tokens)
                or any(not isinstance(entry, (list, tuple)) or len(entry) < 2
                       or type(entry[1]) is not int or entry[1] != token
                       or type(entry[0]) not in (int, float) for entry, token in zip(entries, tokens))):
            raise ValueError("Missing or misaligned SGLang token probabilities")
        probs = [float(entry[0]) for entry in entries]
        if not all(math.isfinite(prob) and prob <= 0 for prob in probs):
            raise ValueError("Invalid SGLang log probability")
    return tokens, probs, reason


def listener(port: int, group: int | None = None) -> str:
    """Pin the unique Linux loopback listener to the service group before sending data."""
    address = f"0100007F:{port:04X}"
    rows = (line.split() for line in Path("/proc/net/tcp").read_text().splitlines()[1:])
    inodes = [row[9] for row in rows if row[1] == address and row[3] == "0A"]
    if not inodes:
        raise ConnectionRefusedError(f"No SGLang listener on {port}")
    if len(inodes) != 1:
        raise RuntimeError(f"Ambiguous SGLang listener on {port}")
    inode = inodes[0]
    if group is None:
        return inode
    for process in Path("/proc").glob("[0-9]*"):
        try:
            if os.getpgid(int(process.name)) != group:
                continue
            for fd in (process / "fd").iterdir():
                try:
                    if os.readlink(fd) == f"socket:[{inode}]":
                        return inode
                except FileNotFoundError:
                    continue
        except (ProcessLookupError, FileNotFoundError):
            continue
    raise RuntimeError(f"SGLang listener {port} does not belong to group {group}")


def _interrupt(sock: socket.socket) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class SGLangClient:
    """Communicate with one statically assigned endpoint."""

    def __init__(self, address: str, timeout: float, replica: int, generation: str | None = None):
        self.address = address
        self.timeout = timeout
        self.replica = replica
        self.generation = generation
        self.active = None

    def cancel(self) -> None:
        """Interrupt an outstanding read, including an HTTP/1.0 response body."""
        sock = self.active
        if sock is not None:
            _interrupt(sock)

    def request(self, route: str, data: Optional[dict] = None, timeout: Optional[float] = None) -> Any:
        """Send a bounded request without inheriting external proxies."""
        endpoint = urlsplit(self.address)
        seconds = timeout or self.timeout
        connection = HTTPConnection(endpoint.hostname, endpoint.port, timeout=seconds)
        timer = None
        try:
            connection.connect()
            self.active = connection.sock
            timer = Timer(seconds, _interrupt, (connection.sock,))
            timer.daemon = True
            timer.start()
            # Check after connect, before sending any prompts, paths or control commands.
            if self.generation and listener(endpoint.port) != self.generation.split(":")[-1]:
                raise RuntimeError("SGLang service generation changed")
            connection.request("GET" if data is None else "POST", "/" + route,
                               body=None if data is None else json.dumps(data).encode(),
                               headers={"Content-Type": "application/json"})
            with connection.getresponse() as response:
                if route == "health" and response.status == 503:
                    raise ConnectionError("SGLang warming up")
                if response.status != 200:
                    raise RuntimeError(f"SGLang replica {self.replica} {route} HTTP {response.status}")
                body = response.read()
        except (OSError, HTTPException) as error:
            if route == "health":
                raise ConnectionError(str(error)) from error
            raise RuntimeError(f"SGLang replica {self.replica} address={self.address} "
                               f"route={route} failed: {error}") from error
        finally:
            self.active = None
            if timer is not None:
                timer.cancel()
            connection.close()
        if route == "health":
            return None
        if not body:
            raise RuntimeError(f"Empty SGLang {route} response")
        result = json.loads(body)
        if isinstance(result, dict) and ("error" in result or result.get("success") is False):
            raise RuntimeError(f"SGLang {route} failed: {result}")
        return result

    def generate(self, prompts: list, settings: GenerationSettings, seeds: Optional[tuple], version: int,
                 row_ids: Optional[tuple] = None) -> list:
        """Preserve request order with one output per explicit prompt row."""
        params = {
            "max_new_tokens": settings.max_new_tokens,
            "temperature": settings.temperature if settings.do_sample else 0.0,
            "top_p": settings.top_p, "top_k": settings.top_k or -1, "ignore_eos": settings.ignore_eos,
            "stop_token_ids": [] if settings.ignore_eos else list(settings.eos_token_ids),
            "no_stop_trim": True,
        }
        if seeds is not None and (len(seeds) != len(prompts) or any(type(seed) is not int for seed in seeds)):
            raise ValueError("Expected one SGLang seed per prompt")
        if not prompts or settings.max_new_tokens <= 0 or any(
            not row or any(type(token) is not int or token < 0 for token in row) for row in prompts
        ):
            raise ValueError("Invalid SGLang prompt or budget")
        ids = [uuid4().hex for _ in prompts]
        if row_ids is not None:
            if len(row_ids) != len(ids):
                raise ValueError("SGLang trace identity count mismatch")
            for rid, (task, candidate, turn) in zip(ids, row_ids):
                logger.info("SGLANG_REQUEST job=%s node=%s replica=%d version=%d task=%s candidate=%d turn=%d rid=%s",
                            os.environ.get("HYPER_RL_SGLANG_CONTROL_JOB"), os.environ.get("GROUP_RANK"),
                            self.replica, version, hashlib.sha256(task.encode()).hexdigest(), candidate, turn, rid)
        rows = self.request("generate", {
            "rid": ids,
            "input_ids": prompts, "return_logprob": settings.collect_log_probs,
            "sampling_params": params if seeds is None else [dict(params, sampling_seed=seed) for seed in seeds],
            "stream": False,
        })
        if isinstance(rows, dict):
            rows = [rows]
        if not isinstance(rows, list) or len(rows) != len(prompts):
            raise ValueError("SGLang completion count mismatch")
        if [row["meta_info"].get("id") for row in rows] != ids:
            raise ValueError("SGLang completion identity or order mismatch")
        return [completion_record(row, settings, version) for row in rows]

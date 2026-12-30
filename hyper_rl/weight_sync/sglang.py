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
"""Stage a Qwen3 MoE policy in an owned shared directory for SGLang."""

import hashlib
import json
import logging
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file

from hyper_rl.weight_sync.packed_weight import (
    build_packed_weight_buckets, materialize_packed_weight_bucket, unpack_packed_weights,
)
from hyper_rl.weight_sync.sglang_snapshot import INDEX, config_digests, file_digest
from hyper_rl.weight_sync.sync import PolicySnapshot, coordinator_call, synchronized_call
from hyper_rl.weight_sync.transfer import WeightSource
from hyper_rl.workers.engine.model import ModelRegistration, resolve_vllm_model


logger = logging.getLogger(__name__)


class DiskPublisher:
    """Keep the last acknowledged directory until every server has replaced it."""

    def __init__(self, config: Mapping[str, Any], model: ModelRegistration):
        self.root = Path(config["staging_dir"])
        self.original = Path(model.weights_path)
        # Native Qwen3 maps grouped experts and fused QKV back to the HF namespace.
        self.source = WeightSource(resolve_vllm_model(model, "native"), config["bucket_size_mb"] * 1024**2)
        self.pending = None
        self.current = None
        self.current_version = 0
        self.pending_version = None
        self.retired = set()
        self.manifests = {}
        self.files = {}
        self.index = {}
        self.shapes = {}
        self.previous_path = self.original
        self.previous_index = {}
        self.changed_tensor = None
        self.digest = hashlib.sha256()

    def _create(self, version: int) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        if self.pending is not None:
            raise RuntimeError("SGLang snapshot already pending")
        # A TemporaryDirectory finalizer could delete weights still being read on remote nodes.
        self.pending = Path(tempfile.mkdtemp(prefix=f"policy-{version}-", dir=self.root))
        self.pending_version = version
        path = self.pending
        logger.info("SGLANG_SNAPSHOT version=%d path=%s", version, path)
        shutil.copyfile(self.original / "config.json", path / "config.json")
        generation_config = self.original / "generation_config.json"
        if generation_config.is_file():
            shutil.copyfile(generation_config, path / generation_config.name)
        self.previous_path = self.original if self.current is None else self.current
        self.previous_index = json.loads(
            (self.previous_path / "model.safetensors.index.json").read_text(encoding="utf-8")
        )["weight_map"]
        self.changed_tensor = None
        self.files = config_digests(path)
        self.index.clear()
        self.shapes.clear()
        self.digest = hashlib.sha256()
        weight_map = json.loads((self.original / "model.safetensors.index.json").read_text(
            encoding="utf-8",
        ))["weight_map"]
        for shard in sorted(set(weight_map.values())):
            with safe_open(str(self.original / shard), framework="pt", device="cpu") as source:
                for name in source.keys():
                    if weight_map.get(name) == shard:
                        self.shapes[name] = tuple(source.get_slice(name).get_shape())
        if self.shapes.keys() != weight_map.keys():
            raise ValueError("Incomplete SGLang source checkpoint")
        return str(path)

    def _check_change(self, name: str, tensor: torch.Tensor) -> None:
        """Find a BF16-visible difference, including on the very first update."""
        if self.changed_tensor is not None:
            return
        path = self.previous_path / self.previous_index[name]
        with safe_open(str(path), framework="pt", device="cpu") as source:
            previous = source.get_tensor(name)
            if previous.shape != tensor.shape:
                raise ValueError(f"Previous SGLang policy shape mismatch for {name}")
            # Bound temporary conversion memory for large vocabulary embeddings.
            left, right = previous.flatten(), tensor.flatten()
            block = 1024 * 1024
            for start in range(0, left.numel(), block):
                old = left[start:start + block].bfloat16()
                new = right[start:start + block].bfloat16()
                if not torch.equal(old, new):
                    self.changed_tensor = name
                    break

    def _write(self, packed: Any, bucket: Any, number: int) -> None:
        metadata = self.source.adapter.packed_metadata(bucket.worker_metadata())
        weights = unpack_packed_weights(packed.cpu(), metadata)
        shard = f"model-{number:05d}.safetensors"
        tensors = {}
        for name, tensor in weights:
            if name in self.index:
                raise ValueError(f"Duplicate SGLang weight {name}")
            if self.shapes.get(name) != tuple(tensor.shape):
                raise ValueError(f"Unexpected SGLang weight or shape: {name} {tuple(tensor.shape)}")
            self.index[name] = shard
            tensors[name] = tensor.contiguous()
            self._check_change(name, tensors[name])
            # Hash canonical tensor contents, excluding filenames, version and alignment padding.
            self.digest.update(name.encode("utf-8"))
            self.digest.update(memoryview(tensors[name].view(torch.uint8).numpy()))
        save_file(tensors, str(self.pending / shard), metadata={"format": "pt"})
        self.files[shard] = file_digest(self.pending / shard)

    def _finish(self, size: int) -> None:
        index_name = "model.safetensors.index.json"
        expected = json.loads((self.original / index_name).read_text(encoding="utf-8"))["weight_map"]
        if self.index.keys() != expected.keys():
            difference = sorted(self.index.keys() ^ expected.keys())
            raise ValueError(f"SGLang weights differ from HF checkpoint: {difference[:10]}")
        sizes = {name: (self.pending / name).stat().st_size for name in set(self.index.values())}
        metadata = {"total_size": size, "version": self.pending_version, "shard_bytes": sizes,
                    "sha256": self.files}
        temporary = self.pending / (index_name + ".partial")
        temporary.write_text(json.dumps({"metadata": metadata, "weight_map": self.index}), encoding="utf-8")
        identity = file_digest(temporary)
        temporary.replace(self.pending / index_name)
        self.manifests[self.pending] = identity

    def manifest(self, path: str) -> str:
        """Return the digest recorded at publication time, including on same-version restores."""
        return self.manifests[Path(path)]

    def fingerprint(self) -> str:
        """Return the coordinator's digest of the staged HF tensors."""
        return self.digest.hexdigest()

    def stage(self, snapshot: PolicySnapshot) -> str:
        """Gather on every rank and serialize one bucket at a time on rank zero."""
        state = synchronized_call("SGLang local state", lambda: self.source.local_state(snapshot.payload))
        buckets = synchronized_call("SGLang bucket plan", lambda: build_packed_weight_buckets(
            state, self.source.bucket_size_bytes,
        ))
        # Divergent bucket sequences would hang subsequent DTensor collectives.
        signature = hashlib.sha256(repr((snapshot.version, buckets)).encode()).hexdigest()
        signatures = [None] * dist.get_world_size()
        dist.all_gather_object(signatures, signature)
        if len(set(signatures)) != 1:
            raise ValueError("SGLang policy version or weight bucket order differs across ranks")
        size = sum(entry.num_bytes for bucket in buckets for entry in bucket.entries)

        def create():
            if shutil.disk_usage(self.root).free < size:
                raise OSError("Insufficient space to stage SGLang policy")
            return self._create(snapshot.version)

        path = coordinator_call("SGLang create staging directory", create)
        device = torch.device("npu", torch.get_device_module().current_device())
        report_progress = not dist.is_initialized() or dist.get_rank() == 0
        for number, bucket in enumerate(buckets, 1):
            part = f"{number}/{len(buckets)} first={bucket.entries[0].name}"
            if report_progress and (number == 1 or number % 25 == 0 or number == len(buckets)):
                logger.info("SGLANG_STAGE version=%d bucket=%s bytes=%d", snapshot.version, part, bucket.total_bytes)
            packed = synchronized_call(
                f"SGLang gather {part}",
                lambda selected=bucket: materialize_packed_weight_bucket(state, selected, device=device),
            )
            coordinator_call(
                f"SGLang write shard {part}",
                lambda buf=packed, selected=bucket, i=number: self._write(buf, selected, i),
            )
            del packed
        coordinator_call("SGLang finish HF index", lambda: self._finish(size))
        return path

    def committed_policy(self) -> tuple[str, int]:
        """Read the coordinator's committed identity even before admission is acknowledged."""
        return str(self.current or self.original), self.current_version

    def commit(self) -> None:
        """Called on the coordinator only after all replicas acknowledge."""
        if (self.pending not in self.manifests or not (self.pending / INDEX).is_file()
                or file_digest(self.pending / INDEX) != self.manifests[self.pending]):
            raise RuntimeError("No complete SGLang publication to commit")
        previous = self.current
        self.current, self.pending = self.pending, None
        self.current_version, self.pending_version = self.pending_version, None
        if previous is not None:
            self.retired.add(previous)

    def collect(self) -> None:
        """Retry retired directories without rolling back an acknowledged publication."""
        for directory in tuple(self.retired):
            try:
                shutil.rmtree(directory)
            except FileNotFoundError:
                if directory.exists():
                    logger.warning("SGLANG_RETAIN incomplete cleanup path=%s", directory)
                    continue
            except OSError:
                logger.exception("SGLANG_RETAIN cleanup failed path=%s", directory)
                continue
            self.retired.remove(directory)
            self.manifests.pop(directory, None)

    def close(self) -> None:
        """Remove only owned snapshots after every reader has stopped."""
        self.retired.update(path for path in (self.pending, self.current) if path is not None)
        self.pending = self.current = None
        self.collect()

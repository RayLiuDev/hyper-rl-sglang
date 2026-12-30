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
"""P0-T02/T06/T07. Four real CPU ranks, two TP groups and synthetic local failures."""

from datetime import timedelta
import time
from types import SimpleNamespace
from unittest.mock import Mock

import torch
import torch.distributed as dist

from hyper_rl.rollout.base import GenerationRequest, GenerationSettings
from hyper_rl.rollout.sglang import SGLangGenerationEngine


def _case(group: object, rank: int, fault: str) -> None:
    engine = object.__new__(SGLangGenerationEngine)
    engine.phase = "rollout"
    engine.active_path = "model"
    engine.model = SimpleNamespace(name="qwen3_moe", weights_path="model")
    engine.policy_version = 0
    engine.pending = None
    engine.tp_size = 2
    engine.group = group
    engine.replica = rank // 2
    engine.is_request_owner = rank % 2 == 0
    engine.config = {"context_length": 8, "request_timeout": 10}
    engine.publisher = Mock()
    engine.control = Mock(epoch=1) if rank == 0 else None
    if rank == 0:
        engine.control.call.return_value = dict(phase="rollout", epoch=1, admitted_version=0,
                                                path="model", failure=None)

    def sample(*args):
        if fault == "owner" and rank == 2:
            raise ValueError("owner failure")
        return [([rank + 1], None, "stop")]

    client = engine.client = Mock()
    client.generate.side_effect = sample
    ids = torch.tensor([[rank // 2 + 1]])
    if fault == "mismatch" and rank == 1:
        ids = torch.tensor([[7]])
    if fault == "conversion" and rank == 1:
        ids = Mock()
        ids.tolist.side_effect = ValueError("conversion failure")
    if fault == "phase" and rank == 3:
        engine.phase = "initial"
    if fault == "serialization" and rank == 3:
        ids = Mock()
        ids.tolist.return_value = lambda: None
    request = GenerationRequest(ids, torch.tensor([[1]]), GenerationSettings(2, 1.0, 1.0, -1, True, 0, 8))
    error = None
    try:
        if fault in ("partial", "release"):
            if rank == 0:
                def fail(*args, **kwargs):
                    time.sleep(4)  # Longer than the group's timeout, with short rendezvous throughout.
                    raise RuntimeError(f"{fault} failure on replica 1")

                engine.control.transition.side_effect = fail
            if fault == "partial":
                engine.phase = "staged"
                engine.pending = ("policy-1", 1)
                engine.prepare_for_rollout()
            else:
                engine.prepare_for_training()
        else:
            result = engine.generate(request)
            assert result.sequences.tolist() == [[rank // 2 + 1, (rank // 2) * 2 + 1, 0]]
    except RuntimeError as problem:
        error = str(problem)
    reports = [None] * 4
    dist.all_gather_object(reports, (error, client.generate.call_count, engine.publisher.commit.call_count,
                                    engine.policy_version))
    assert all(commit == 0 and version == 0 for _, _, commit, version in reports)
    if fault == "success":
        assert all(message is None for message, *_ in reports)
        assert [calls for _, calls, *_ in reports] == [1, 0, 1, 0]
    else:
        messages = {message for message, *_ in reports}
        expected = {"phase": "Divergent", "serialization": "serialize TP", "mismatch": "Mismatched"}.get(fault, fault + " failure")
        assert len(messages) == 1 and error and expected in error, reports
        if fault != "owner":
            assert not any(calls for _, calls, *_ in reports)
    if rank == 0:
        print(f"SGLANG_GLOO case={fault} ranks=4", flush=True)


def main() -> None:
    """Exercise real torchrun groups without initializing any accelerator backend."""
    dist.init_process_group("gloo", timeout=timedelta(seconds=3))
    try:
        groups = [dist.new_group(ranks, backend="gloo", timeout=timedelta(seconds=3))
                  for ranks in ([0, 1], [2, 3])]
        rank = dist.get_rank()
        for fault in ("success", "conversion", "serialization", "mismatch", "phase", "owner", "partial", "release"):
            _case(groups[rank // 2], rank, fault)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

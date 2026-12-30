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
"""CPU checks for colocated service transitions and the request owner."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from hyper_rl.rollout import sglang
from hyper_rl.rollout.base import GenerationRequest, GenerationSettings
from hyper_rl.trainer.sync import SyncTrainer
from hyper_rl.weight_sync.sync import PolicySnapshot


@pytest.fixture
def engine(monkeypatch, tmp_path):
    """Avoid a real process group and real weight files."""
    monkeypatch.setenv("GROUP_RANK", "0")
    monkeypatch.setattr(sglang.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(sglang.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(sglang, "DiskPublisher", Mock())
    monkeypatch.setattr(sglang, "ControlClient", Mock())
    monkeypatch.setattr(sglang, "SGLangClient", Mock())
    config = {"enable_memory_saver": True, "request_timeout": 10, "weight_sync": {}, "tensor_parallel_size": 1,
              "data_parallel_size": 1, "context_length": 8}
    result = sglang.SGLangGenerationEngine(config, SimpleNamespace(name="qwen3_moe", weights_path=str(tmp_path)))
    result.phase = "rollout"
    result.replica = 0
    result.client = Mock()
    result.control.epoch = 1
    result.control.call.side_effect = lambda _: dict(phase="rollout", epoch=1, failure=None,
                                                      path=result.active_path, admitted_version=result.policy_version)
    result.publisher.manifest.return_value = "hash"
    result.publisher.stage.side_effect = lambda snapshot: str(tmp_path / f"policy-{snapshot.version}")

    def transition(kind, model, path, version, **fields):
        phases = {"park": "training", "release": "training", "prepare": "loaded", "verify": "verified",
                  "open": "rollout",
                  "close": "closed", "configure": "initial"}
        return dict(phase=phases[kind], version=version, path=path, admitted_version=version,
                    routes=[dict(address="http://localhost", replica=0, node=0, generation="service")])

    result.control.transition.side_effect = transition
    return result


def test_rollout_padding(engine):
    """Keep the actual response mask even when pad and EOS coincide."""
    settings = GenerationSettings(3, 1.0, 1.0, -1, True, 2, 2, collect_log_probs=True)
    request = GenerationRequest(torch.tensor([[2, 8]]), torch.tensor([[0, 1]]), settings)
    engine.client.generate.return_value = [([1, 2], [-0.5, -1.0], "stop")]
    result = engine.generate(request)
    engine.client.generate.assert_called_once_with([[8]], settings, None, 0, None)
    assert result.sequences.tolist() == [[2, 8, 1, 2, 2]]
    assert result.response_mask.tolist() == [[True, True, False]]
    assert result.rollout_log_probs.tolist() == [[-0.5, -1.0, 0.0]]


def test_tp_sibling_does_not_sample(engine):
    """Only TP rank zero may issue an HTTP request."""
    engine.tp_size = 2
    engine.is_request_owner = False
    settings = GenerationSettings(3, 1.0, 1.0, -1, True, 0, 2)
    request = GenerationRequest(torch.tensor([[8]]), torch.tensor([[1]]), settings)
    engine.group = object()
    contract = engine._contract(request)
    assert engine._sample(contract) is None
    engine.client.generate.assert_not_called()


def test_publication_and_checkpoint(engine):
    """Only a new version commits. A checkpoint pause reopens the current snapshot."""
    events = Mock()
    events.attach_mock(engine.control.transition, "control")
    events.attach_mock(engine.publisher.commit, "commit")
    initial = engine.active_path
    engine.prepare_for_training()
    engine.update_weights(PolicySnapshot(1, "qwen3_moe", {}))
    path, version = engine.pending
    assert engine.policy_version == 0 and engine.client is None
    engine.prepare_for_rollout()
    engine.prepare_for_training()
    engine.prepare_for_rollout()
    assert events.mock_calls == [
        call.control("release", initial, initial, 0),
        call.control("prepare", initial, path, version, manifest="hash"),
        call.control("verify", initial, path, version),
        call.commit(),
        call.control("open", initial, path, version),
        call.control("release", initial, path, version),
        call.control("prepare", initial, path, version, manifest="hash"),
        call.control("verify", initial, path, version),
        call.control("open", initial, path, version),
    ]
    assert engine.active_path == path and engine.policy_version == 1
    engine.prepare_for_training()
    with pytest.raises(ValueError):
        engine.update_weights(PolicySnapshot(1, "qwen3_moe", {}))


@pytest.mark.parametrize("kind", ["prepare", "stale", "verify", "open"])
def test_publication_failure(engine, kind):
    """Partial loads and uncertain admission must leave the sender closed."""
    engine.prepare_for_training()
    engine.update_weights(PolicySnapshot(1, "qwen3_moe", {}))
    original = engine.control.transition.side_effect

    def fail(action, *args, **kwargs):
        if action == kind:
            raise TimeoutError(action)
        state = original(action, *args, **kwargs)
        if kind == "stale" and action == "prepare":
            state["version"] = 0
        return state

    engine.control.transition.side_effect = fail
    with pytest.raises((TimeoutError, RuntimeError)):
        engine.prepare_for_rollout()
    assert engine.publisher.commit.call_count == int(kind == "open")
    assert engine.policy_version == 0 and engine.pending is not None
    with pytest.raises(RuntimeError, match="cannot sample"):
        engine.generate(None)
    engine.close()
    engine.publisher.close.assert_not_called()


def test_release_failure(engine):
    """A missing release acknowledgement prevents staging or Actor recovery."""
    engine.control.transition.side_effect = TimeoutError("release")
    with pytest.raises(TimeoutError):
        engine.prepare_for_training()
    assert engine.phase == "releasing" and engine.client is None
    with pytest.raises(ValueError):
        engine.update_weights(PolicySnapshot(1, "qwen3_moe", {}))


def test_resume_before_first_sample(engine):
    """No initial model activation when publishing a restored Actor."""
    engine.phase = "initial"
    engine.prepare_for_training()
    assert engine.control.transition.call_args.args[0] == "park"
    engine.update_weights(PolicySnapshot(8, "qwen3_moe", {}))
    engine.prepare_for_rollout()
    assert engine.policy_version == 8


def test_shutdown_order(engine):
    """Stop readers once before deleting any snapshots."""
    events = Mock()
    events.attach_mock(engine.control.transition, "control")
    events.attach_mock(engine.publisher.close, "cleanup")
    engine.close()
    engine.close()
    assert events.mock_calls == [call.control("close", engine.active_path, engine.active_path, 0), call.cleanup()]


def test_non_coordinator_close_needs_no_collective(engine, monkeypatch):
    """An exception on a non-owner must not initiate remote cleanup."""
    engine.control = None
    monkeypatch.setattr(sglang, "coordinator_call", Mock(side_effect=AssertionError))
    engine.close()
    engine.publisher.close.assert_not_called()


def test_configure_uses_visible_devices_and_real_group(engine, monkeypatch):
    """The noncontiguous NPU list is indexed by local rank, never global rank."""
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "7,3")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(torch, "get_device_module", lambda: SimpleNamespace(current_device=lambda: 1))
    monkeypatch.setattr(sglang.dist, "get_process_group_ranks", lambda group: [0, 1])
    engine.tp_size = 2
    monkeypatch.setattr(sglang.dist, "get_world_size", lambda: 2)

    def gather(dst, value):
        dst[:] = [dict(value, device=7, tp_rank=0), value] if isinstance(value, dict) else [value, value]

    monkeypatch.setattr(sglang.dist, "all_gather_object", gather)
    monkeypatch.setattr(sglang.dist, "broadcast_object_list", Mock())
    engine.configure_trainer_tensor_parallel(group=object(), tp_rank=1, tp_size=2, request_rank=0, request_size=1)
    report = engine.control.transition.call_args.kwargs["mesh"][1]
    assert report == dict(node=0, group=0, device=3, tp_rank=1, members=[0, 1])
    assert not engine.is_request_owner


@pytest.mark.parametrize("rank", [0, 1])
def test_global_load_error(engine, monkeypatch, rank):
    """Both the coordinator and a peer must see one failed prepare before committing."""
    engine.prepare_for_training()
    engine.update_weights(PolicySnapshot(1, "qwen3_moe", {}))
    monkeypatch.setattr(sglang.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(sglang.dist, "get_rank", lambda: rank)
    state = ("restore", "staged", 0, engine.active_path, engine.pending, ())
    reports = iter([[state, state], [None, None], [None, None], [(True, "replica load failed"), (True, None)]])
    monkeypatch.setattr(sglang.dist, "all_gather_object", lambda dst, value: dst.__setitem__(slice(None), next(reports)))
    engine.control.transition.side_effect = RuntimeError("replica load failed")
    with pytest.raises(RuntimeError, match="replica load failed"):
        engine.prepare_for_rollout()
    engine.publisher.commit.assert_not_called()
    assert engine.policy_version == 0


def test_final_checkpoint_waits_for_all_ranks(engine):
    """A remote shutdown failure must prevent local residency restoration."""
    trainer = object.__new__(SyncTrainer)
    trainer.rollout_engine = engine
    trainer.lifecycle = SimpleNamespace(_rollout_closed_for_final_checkpoint=False)
    trainer.residency = Mock()
    trainer._run_rank_synchronized = Mock(side_effect=RuntimeError("remote shutdown failed"))
    with pytest.raises(RuntimeError, match="remote shutdown"):
        trainer._close_rollout_for_final_checkpoint()
    trainer.residency.move.assert_not_called()
    assert not trainer.lifecycle._rollout_closed_for_final_checkpoint


def test_bad_completion_closes_admission(engine):
    """A serving failure must not become a low-reward trajectory or permit another sample."""
    settings = GenerationSettings(3, 1.0, 1.0, -1, True, 0, 2)
    request = GenerationRequest(torch.tensor([[8]]), torch.tensor([[1]]), settings)
    engine.client.generate.side_effect = ValueError("misaligned probabilities")
    with pytest.raises(ValueError, match="misaligned"):
        engine.generate(request)
    with pytest.raises(RuntimeError, match="cannot sample"):
        engine.generate(request)
    assert engine.client is None


@pytest.mark.parametrize("fault", ["failure", "epoch", "admitted_version", "path"])
def test_lost_admission_blocks_direct_sender(engine, fault):
    """A stale cached route must not issue any HTTP after a controller fence."""
    state = engine.control.call("status")
    state[fault] = "lost"
    engine.control.call.side_effect = None
    engine.control.call.return_value = state
    client = engine.client
    settings = GenerationSettings(3, 1.0, 1.0, -1, True, 0, 2)
    with pytest.raises(RuntimeError, match="admission lost"):
        engine.generate(GenerationRequest(torch.tensor([[8]]), torch.tensor([[1]]), settings))
    client.generate.assert_not_called()
    assert engine.phase == "failed" and engine.client is None


def test_masked_variable_prompts(engine):
    """P0-T03 keeps per-row budgets, masks, EOS and probabilities aligned."""
    settings = GenerationSettings(3, 1.0, 1.0, -1, True, 2, 2, collect_log_probs=True)
    request = GenerationRequest(torch.tensor([[2, 8], [4, 9]]), torch.tensor([[0, 1], [1, 1]]), settings, (4, 5))
    engine.client.generate.return_value = [([2], [-0.5], "stop"), ([1, 4, 5], [-1, -2, -3], "length")]
    result = engine.generate(request)
    engine.client.generate.assert_called_once_with([[8], [4, 9]], settings, (4, 5), 0, None)
    assert result.response_mask.tolist() == [[True, False, False], [True, True, True]]
    assert result.rollout_log_probs.tolist() == [[-0.5, 0, 0], [-1, -2, -3]]
    assert result.finish_reasons == ("stop", "length")

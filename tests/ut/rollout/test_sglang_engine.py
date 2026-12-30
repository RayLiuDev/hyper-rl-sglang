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
"""Lifecycle and live model checks without running SGLang."""

import sys
from unittest.mock import Mock, call

import pytest

from hyper_rl.rollout.sglang_engine import SGLangEngine


def _engine():
    config = {"port": 0, "server_hccl_if_base_port": 0, "tensor_parallel_size": 2,
              "request_timeout": 5, "enable_memory_saver": False}
    engine = SGLangEngine(config, "model", 0, "0,1")
    engine.client = Mock()
    engine.client.generate.return_value = [([7, 2], [-0.1, -0.2], "stop")] * 2
    engine.client.request.return_value = None
    return engine


def test_reload_requires_positive_acknowledgement():
    """A successful HTTP status alone cannot commit a version."""
    client = _engine()
    client.client.request.return_value = {"success": False}
    with pytest.raises(RuntimeError):
        client.reload("policy", 3)
    assert client.client.request.call_args.args[1]["flush_cache"] is True


def test_stale_model_info_rejects_reload():
    """0.5.21 reports the live policy from /model_info, not /server_info."""
    client = _engine()
    client.client.request.side_effect = [
        {"success": True},
        {"tp_size": 2, "enable_memory_saver": False},
        {"model_path": "policy", "weight_version": "2"},
    ]
    with pytest.raises(RuntimeError, match="did not confirm"):
        client.reload("policy", 3)


def test_model_info_confirms_reload_after_server_info_moves():
    """The startup config stays on /server_info while the identity moves to /model_info."""
    client = _engine()
    client.client.request.side_effect = [
        {"success": True},
        {"tp_size": 2, "enable_memory_saver": False,
         "model_path": "model", "weight_version": "0"},
        {"model_path": "policy", "weight_version": "3"},
    ]
    client.reload("policy", 3)
    assert client.verified_version == 3
    assert [call.args[0] for call in client.client.request.call_args_list] == [
        "update_weights_from_disk", "server_info", "model_info"]


def test_decode_probe_rejects_short_response():
    """An HTTP health check cannot substitute for a decode."""
    client = _engine()
    client._probe(3)
    client.client.generate = Mock(return_value=[([1], [-0.1], "stop")])
    with pytest.raises(RuntimeError, match="prefill/decode"):
        client._probe(3)


def test_server_environment_isolated_from_torchrun(monkeypatch):
    """Inherited torchrun store ownership must not leave SGLang TP ranks waiting as clients."""
    monkeypatch.setenv("TORCHELASTIC_USE_AGENT_STORE", "True")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "train-run")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    monkeypatch.setenv("HYPER_RL_SGLANG_CONTROL_TOKEN", "unused")
    monkeypatch.setenv("HYPER_RL_SGLANG_PYTHON", sys.executable)
    monkeypatch.setenv("PYTHONPATH", "trainer")
    environment = _engine()._server_environment()
    assert not any(key.startswith("TORCHELASTIC_") for key in environment)
    assert "MASTER_ADDR" not in environment and "RANK" not in environment
    assert "PYTHONPATH" not in environment
    assert "HYPER_RL_SGLANG_CONTROL_TOKEN" not in environment
    assert environment["TASK_QUEUE_ENABLE"] == "1"
    assert environment["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
    assert environment["HCCL_IF_BASE_PORT"] == "0"
    assert environment["HCCL_NPU_SOCKET_PORT_RANGE"] == "0-99"


@pytest.mark.parametrize("saver", [True, False])
def test_checkpoint_pause(saver):
    """Both paths restore the current path even without a new publication."""
    engine = _engine()
    engine.config["enable_memory_saver"] = saver
    engine.process = Mock()
    engine.process.poll.return_value = None
    engine.close = Mock(side_effect=lambda: setattr(engine, "process", None))
    engine.start = Mock(side_effect=lambda *_: setattr(engine, "process", Mock(poll=lambda: None)))
    engine.reload = Mock()
    engine.release()
    engine.prepare("snapshot", 7)
    if saver:
        assert engine.client.request.call_args_list == [
            call("release_memory_occupation", {}), call("resume_memory_occupation", {})]
        engine.reload.assert_called_once_with("snapshot", 7)
        engine.close.assert_not_called()
    else:
        engine.close.assert_called_once()
        engine.start.assert_called_once_with("snapshot", 7)
        engine.reload.assert_not_called()


def test_start_failure_closes_group():
    """A failed probe must unwind even before registration is complete."""
    engine = _engine()
    engine._launch = Mock(side_effect=TimeoutError())
    engine.close = Mock()
    with pytest.raises(TimeoutError):
        engine.start()
    engine.close.assert_called_once()


@pytest.mark.parametrize("value", [False, True, {}, {"success": True}, {"status": "pending"}])
@pytest.mark.parametrize("resume", [True, False])
def test_memory_ack_contract(value, resume):
    """Only a completed native 0.5.21 JSON null permits handoff."""
    engine = _engine()
    engine.config["enable_memory_saver"] = True
    engine.process = Mock(poll=Mock(return_value=None))
    engine.client.request.return_value = value
    engine.reload = Mock()
    with pytest.raises(RuntimeError, match="Unconfirmed"):
        if resume:
            engine.prepare("snapshot", 1)
        else:
            engine.release()
    engine.reload.assert_not_called()
    assert engine.phase != "released"


def test_cancel_during_startup():
    """Late daemon work must never spawn a replacement after cancellation."""
    engine = _engine()
    engine.cancel()
    with pytest.raises(RuntimeError, match="cancelled"):
        engine.prepare("snapshot", 1)
    engine.client.cancel.assert_called_once()
    assert engine.process is None

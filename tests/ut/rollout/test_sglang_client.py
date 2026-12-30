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
"""SGLang token and control protocol tests without a server."""

from unittest.mock import MagicMock, Mock

import pytest

from hyper_rl.rollout import sglang_client
from hyper_rl.rollout.base import GenerationSettings
from hyper_rl.rollout.sglang_client import SGLangClient, completion_record


def _settings():
    return GenerationSettings(3, 1.0, 1.0, -1, True, 0, 2, collect_log_probs=True)


def _row():
    return {"output_ids": [7, 2], "meta_info": {
        "weight_version": "3", "finish_reason": {"type": "stop"},
        "output_token_logprobs": [[-0.1, 7, None], [-0.2, 2, None]],
    }}


def _client():
    client = SGLangClient("http://localhost", 5, 0)
    client.request = Mock(side_effect=lambda _, data: [
        dict(_row(), meta_info=dict(_row()["meta_info"], id=rid)) for rid in data["rid"]
    ])
    return client


def test_token_generation():
    """Use ID inputs and retain the sampled EOS and its probability."""
    client = _client()
    assert client.generate([[8, 5]], _settings(), (11,), 3) == [([7, 2], [-0.1, -0.2], "stop")]
    route, body = client.request.call_args.args
    assert route == "generate"
    assert body["input_ids"] == [[8, 5]]
    assert body["sampling_params"][0]["sampling_seed"] == 11
    assert body["sampling_params"][0]["no_stop_trim"]


@pytest.mark.parametrize("field,value", [
    ("weight_version", "2"), ("finish_reason", {"type": "abort"}),
    ("output_token_logprobs", [[False, 7], [-1, 2]]),
    ("output_token_logprobs", [[], [-1, 2]]),
    ("output_token_logprobs", [[None, 7], [-1, 2]]),
    ("output_token_logprobs", None), ("output_token_logprobs", [[-0.1, 7]]),
    ("output_token_logprobs", [[-0.1, 2], [-0.2, 7]]),
    ("output_token_logprobs", [[float("nan"), 7], [-0.2, 2]]),
])
def test_reject_invalid_completions(field, value):
    """Never admit stale, aborted or misaligned results."""
    row = _row()
    row["meta_info"][field] = value
    with pytest.raises((RuntimeError, ValueError)):
        completion_record(row, _settings(), 3)


def test_request_timeout_identifies_replica(monkeypatch):
    """Keep the transport error and point to the failing server."""
    client = SGLangClient("http://localhost", 5, 1)
    connection = Mock()
    connection.connect.side_effect = TimeoutError("timeout")
    monkeypatch.setattr(sglang_client, "HTTPConnection", Mock(return_value=connection))
    with pytest.raises(RuntimeError, match="replica 1 address=http://localhost route=generate") as error:
        client.request("generate")
    assert isinstance(error.value.__cause__, TimeoutError)


def test_variable_rows_and_identity():
    """Seeds and completion IDs must follow the input order."""
    client = _client()
    prompts = [[8], [9, 10]]
    assert len(client.generate(prompts, _settings(), (4, 5), 3)) == 2
    data = client.request.call_args.args[1]
    assert [row["sampling_seed"] for row in data["sampling_params"]] == [4, 5]
    assert len(set(data["rid"])) == 2
    original = client.request.side_effect
    client.request.side_effect = lambda route, body: original(route, body)[::-1]
    with pytest.raises(ValueError, match="order"):
        client.generate(prompts, _settings(), (4, 5), 3)
    with pytest.raises(ValueError, match="seed"):
        client.generate(prompts, _settings(), (4,), 3)
    with pytest.raises(ValueError, match="prompt"):
        client.generate([[]], _settings(), None, 3)


def test_mixed_finish_reasons_and_truncated_batch():
    """Preserve different completion lengths and reject missing rows."""
    client = _client()
    original = client.request.side_effect

    def complete(route, body):
        rows = original(route, body)
        rows[1]["output_ids"] = [6, 7, 8]
        rows[1]["meta_info"].update(finish_reason={"type": "length"},
                                    output_token_logprobs=[[-1, 6], [-2, 7], [-3, 8]])
        return rows

    client.request.side_effect = complete
    records = client.generate([[1], [2, 3]], _settings(), (7, 9), 3)
    assert records == [([7, 2], [-0.1, -0.2], "stop"), ([6, 7, 8], [-1, -2, -3], "length")]
    client.request.side_effect = lambda route, body: original(route, body)[:1]
    with pytest.raises(ValueError, match="count"):
        client.generate([[1], [2, 3]], _settings(), (7, 9), 3)


def test_listener_replacement_fails_before_send(monkeypatch):
    """An unrelated server that wins the bind race must receive no request body."""
    connection = Mock()
    monkeypatch.setattr(sglang_client, "HTTPConnection", Mock(return_value=connection))
    monkeypatch.setattr(sglang_client, "listener", lambda _: "replacement")
    client = SGLangClient("http://localhost", 5, 1, "old:owned")
    with pytest.raises(RuntimeError, match="generation"):
        client.request("update_weights_from_disk", {"model_path": "private"})
    connection.request.assert_not_called()


@pytest.mark.parametrize("body,status", [(b"", 200), (b"null", 202), (b"null", 204)])
def test_memory_transport_rejects_empty_and_pending(monkeypatch, body, status):
    """An empty or asynchronous HTTP success is not the synchronous JSON null ACK."""
    connection = MagicMock()
    response = connection.getresponse.return_value.__enter__.return_value
    response.status = status
    response.read.return_value = body
    monkeypatch.setattr(sglang_client, "HTTPConnection", Mock(return_value=connection))
    with pytest.raises(RuntimeError):
        SGLangClient("http://localhost", 5, 1).request("release_memory_occupation", {})


def test_trace_identity_is_redacted(caplog):
    """Log stable task/candidate/call correlation without raw prompt identifiers."""
    client = _client()
    with caplog.at_level("INFO"):
        client.generate([[8]], _settings(), (1,), 3, (("private prompt", 2, 4),))
    assert "private prompt" not in caplog.text
    assert "candidate=2 turn=4" in caplog.text and client.request.call_args.args[1]["rid"][0] in caplog.text

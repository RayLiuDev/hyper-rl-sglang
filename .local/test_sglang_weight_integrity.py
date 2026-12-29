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
"""Verify staged disk weights and SGLang loaded weights stay numerically intact."""

import argparse
from datetime import datetime
import hashlib
import json
import logging
import math
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
import yaml

from hyper_rl.rollout.base import GenerationSettings
from hyper_rl.rollout.sglang_client import SGLangClient


REPO = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = Path("/workspace/model/Qwen3-30B-A3B")
DEFAULT_SGLANG_PYTHON = Path("/runtime/bin/python-sglang")
DEFAULT_RESULT_ROOT = REPO.parents[1] / "results"
MODIFIED_SHARD = "model-00016-of-00016.safetensors"
MODIFIED_LAYER_PREFIX = "model.layers.47.mlp.experts."


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(32 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _prepare_snapshot(source: Path, target: Path, mutate, verify) -> dict:
    target.mkdir(parents=True)
    for entry in source.iterdir():
        if entry.name == MODIFIED_SHARD:
            continue
        (target / entry.name).symlink_to(entry)
    tensors = {}
    with safe_open(str(source / MODIFIED_SHARD), framework="pt", device="cpu") as source_shard:
        for name in source_shard.keys():
            tensors[name] = source_shard.get_tensor(name)
    mutate(tensors)
    save_file(tensors, str(target / MODIFIED_SHARD), metadata={"format": "pt"})
    del tensors
    with safe_open(str(target / MODIFIED_SHARD), framework="pt", device="cpu") as staged_shard:
        verification = verify(staged_shard)
    return {
        "path": str(target),
        "shard": str(target / MODIFIED_SHARD),
        "shard_sha256": _sha256(target / MODIFIED_SHARD),
        "verification": verification,
    }


def _zero_final_norm(tensors: dict) -> None:
    tensors["model.norm.weight"] = torch.zeros_like(tensors["model.norm.weight"])


def _verify_zero_final_norm(shard) -> dict:
    norm = shard.get_tensor("model.norm.weight")
    _require(bool(torch.equal(norm, torch.zeros_like(norm))), "Staged model.norm.weight is not zero")
    return {"model.norm.weight": {"shape": list(norm.shape), "all_zero": True}}


def _pattern_for(tensor: torch.Tensor, key_index: int) -> torch.Tensor:
    values = torch.arange(tensor.numel(), dtype=torch.int64).reshape(tensor.shape)
    pattern = ((values + key_index * 37) % 97 - 48).to(torch.bfloat16) * (1.0 / 512.0)
    return pattern


def _replace_layer47_experts(tensors: dict) -> None:
    names = sorted(name for name in tensors if name.startswith(MODIFIED_LAYER_PREFIX))
    _require(bool(names), "No layer 47 expert tensors found in modified shard")
    for index, name in enumerate(names):
        tensors[name] = _pattern_for(tensors[name], index)


def _verify_layer47_experts(shard) -> dict:
    names = sorted(name for name in shard.keys() if name.startswith(MODIFIED_LAYER_PREFIX))
    _require(bool(names), "No staged layer 47 expert tensors to verify")
    for index, name in enumerate(names):
        actual = shard.get_tensor(name)
        expected = _pattern_for(actual, index)
        _require(bool(torch.equal(actual, expected)),
                 f"Staged tensor {name} does not match deterministic pattern")
    return {"modified_expert_tensors": len(names), "sample_names": names[:5]}


def _checker_request(client: SGLangClient, action: str, extra: dict | None = None) -> dict:
    payload = {"action": action}
    if extra:
        payload.update(extra)
    result = client._request("weights_checker", payload)
    _require(isinstance(result, dict) and result.get("success") is True,
             f"weights_checker action={action} failed: {result}")
    return result


def _settings() -> GenerationSettings:
    return GenerationSettings(
        max_new_tokens=8, temperature=0.0, top_p=1.0, top_k=-1, do_sample=False,
        pad_token_id=0, eos_token_id=0, ignore_eos=True, collect_log_probs=True,
    )


def _generate(client: SGLangClient, prompts: list, version: int) -> list:
    rows = client.generate(prompts, _settings(), None, version)
    return [[list(tokens), [float(value) for value in probs], reason] for tokens, probs, reason in rows]


def _rows_equal(left: list, right: list, tolerance: float = 1e-6) -> bool:
    if len(left) != len(right):
        return False
    for (ltokens, lprobs, lreason), (rtokens, rprobs, rreason) in zip(left, right):
        if ltokens != rtokens or lreason != rreason or len(lprobs) != len(rprobs):
            return False
        if any(abs(a - b) > tolerance for a, b in zip(lprobs, rprobs)):
            return False
    return True


def _assert_uniform_rows(rows: list, vocab_size: int) -> None:
    expected = -math.log(vocab_size)
    for tokens, probs, reason in rows:
        _require(len(tokens) == len(probs) and len(tokens) > 0, f"Invalid completion: {rows}")
        _require(all(abs(prob - expected) <= 5e-3 for prob in probs),
                 f"Expected uniform logprobs {expected} after zeroing final norm, got {rows}")
        _require(reason == "length", f"Unexpected finish reason after zeroing final norm: {rows}")


def _restart_sleep_cycle(client: SGLangClient, path: str, version: int) -> None:
    client.release()
    client.resume()
    client.reload(path, version)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--port", type=int, default=31100)
    parser.add_argument("--devices", default="0,1")
    args = parser.parse_args()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = args.result_root / f"sglang-weight-integrity-{timestamp}"
    output_dir.mkdir(parents=True)
    logger = logging.getLogger("sglang-weight-integrity-check")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(output_dir / "check.log")
    stream_handler = logging.StreamHandler()
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.info("Result directory: %s", output_dir)

    _require(os.environ.get("SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT") == "1",
             "Run this script through /runtime/bin/python-sglang so SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1")
    _require(args.model.is_dir(), f"Missing model: {args.model}")
    os.environ.setdefault("HYPER_RL_SGLANG_PYTHON", str(DEFAULT_SGLANG_PYTHON))
    os.environ["HYPER_RL_SGLANG_LOG_DIR"] = str(output_dir / "sglang")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = args.devices

    identity = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    _require((identity["model_type"], identity["num_hidden_layers"], identity["num_experts"])
             == ("qwen3_moe", 48, 128), f"Expected Qwen3-30B-A3B, got {identity}")
    recipe = REPO / "examples/gsm8k/configs/qwen3_30b_a3b_gsm8k_sglang_16npu.yaml"
    config = yaml.safe_load(recipe.read_text(encoding="utf-8"))["rollout"]["sglang"]
    config.update(port=args.port, startup_timeout=2400, request_timeout=1800, enable_memory_saver=True)

    try:
        staged_norm = _prepare_snapshot(
            args.model, output_dir / "staged_norm_zero", _zero_final_norm, _verify_zero_final_norm
        )
        staged_moe = _prepare_snapshot(
            args.model, output_dir / "staged_moe_pattern", _replace_layer47_experts, _verify_layer47_experts
        )
        prompts = [[10, 11, 12], [9707, 11, 12, 13]]
        evidence = {"source_model": str(args.model), "staged_snapshots": {}}

        client = SGLangClient(config, str(args.model), 0, args.devices)
        try:
            client.start(str(args.model), 0)
            child_env = Path(f"/proc/{client.process.pid}/environ").read_bytes().decode("utf-8", errors="replace")
            _require("SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1" in child_env.split("\0"),
                     "SGLang child process did not inherit SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1")
            evidence["original_pid"] = client.process.pid
            evidence["child_env_disable_acl_format"] = "1"

            _checker_request(client, "snapshot")
            baseline = _generate(client, prompts, 0)
            evidence["baseline_v0"] = baseline
            logger.info("Initial snapshot and baseline generation captured")

            _restart_sleep_cycle(client, str(args.model), 1)
            _checker_request(client, "compare", {"allow_quant_error": False})
            after_original_reload = _generate(client, prompts, 1)
            _require(_rows_equal(baseline, after_original_reload),
                     f"Same-weight sleep/reload changed inference: {baseline} != {after_original_reload}")
            evidence["original_sleep_reload_compare"] = "bitwise_equal"
            evidence["original_sleep_reload_output_equal"] = True
            logger.info("Original checkpoint sleep/reload preserved all weights and outputs")

            evidence["staged_snapshots"]["norm_zero"] = staged_norm
            _restart_sleep_cycle(client, staged_norm["path"], 2)
            _checker_request(client, "snapshot")
            norm_output = _generate(client, prompts, 2)
            _assert_uniform_rows(norm_output, identity["vocab_size"])
            _require(not _rows_equal(baseline, norm_output),
                     "Zeroed final norm did not change inference output")
            evidence["norm_zero_output"] = norm_output
            logger.info("Staged zero-final-norm checkpoint changed output to expected uniform logprobs")

            _restart_sleep_cycle(client, staged_norm["path"], 3)
            _checker_request(client, "compare", {"allow_quant_error": False})
            norm_output_repeat = _generate(client, prompts, 3)
            _require(_rows_equal(norm_output, norm_output_repeat),
                     f"Repeated reload of zero-final-norm changed inference: {norm_output} != {norm_output_repeat}")
            evidence["norm_zero_reload_compare"] = "bitwise_equal"
            evidence["norm_zero_reload_output_equal"] = True
            logger.info("Repeated reload of zero-final-norm checkpoint preserved weights and outputs")

            evidence["staged_snapshots"]["moe_pattern"] = staged_moe
            _restart_sleep_cycle(client, staged_moe["path"], 4)
            _checker_request(client, "snapshot")
            moe_hot = _generate(client, prompts, 4)
            _require(not _rows_equal(baseline, moe_hot),
                     "Modified layer-47 expert weights did not change inference output")
            evidence["moe_pattern_hot_output"] = moe_hot

            _restart_sleep_cycle(client, staged_moe["path"], 5)
            _checker_request(client, "compare", {"allow_quant_error": False})
            moe_hot_repeat = _generate(client, prompts, 5)
            _require(_rows_equal(moe_hot, moe_hot_repeat),
                     f"Repeated reload of modified MoE snapshot changed inference: {moe_hot} != {moe_hot_repeat}")
            evidence["moe_pattern_reload_compare"] = "bitwise_equal"
            evidence["moe_pattern_reload_output_equal"] = True
            logger.info("Hot reloaded modified MoE snapshot preserved all weights and outputs")
        finally:
            client.close()

        fresh = SGLangClient(config, staged_moe["path"], 0, args.devices)
        try:
            fresh.start(staged_moe["path"], 0)
            moe_fresh = _generate(fresh, prompts, 0)
            _require(_rows_equal(moe_hot, moe_fresh),
                     f"Hot-reloaded MoE weights differ from fresh disk load: {moe_hot} != {moe_fresh}")
            evidence["moe_pattern_fresh_output"] = moe_fresh
            evidence["moe_pattern_fresh_matches_hot"] = True
            logger.info("Fresh SGLang start from staged disk snapshot matches hot-reloaded output")
        finally:
            fresh.close()

        report = {
            "status": "passed",
            "staged_snapshots": evidence["staged_snapshots"],
            "original_pid": evidence["original_pid"],
            "child_env_disable_acl_format": evidence["child_env_disable_acl_format"],
            "original_sleep_reload_compare": evidence["original_sleep_reload_compare"],
            "original_sleep_reload_output_equal": evidence["original_sleep_reload_output_equal"],
            "norm_zero_output": evidence["norm_zero_output"],
            "norm_zero_reload_compare": evidence["norm_zero_reload_compare"],
            "norm_zero_reload_output_equal": evidence["norm_zero_reload_output_equal"],
            "moe_pattern_hot_output": evidence["moe_pattern_hot_output"],
            "moe_pattern_reload_compare": evidence["moe_pattern_reload_compare"],
            "moe_pattern_reload_output_equal": evidence["moe_pattern_reload_output_equal"],
            "moe_pattern_fresh_output": evidence["moe_pattern_fresh_output"],
            "moe_pattern_fresh_matches_hot": evidence["moe_pattern_fresh_matches_hot"],
            "validated": [
                "disk staged shards match intended canonical tensors",
                "SGLang child inherited SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1",
                "same-weight sleep/reload is bitwise weight-identical and output-identical",
                "modified final norm loads from disk with exact expected uniform logits",
                "modified MoE snapshot reloads repeatedly without weight corruption",
                "hot-reloaded MoE snapshot matches fresh process loading same disk snapshot",
            ],
        }
        (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Weight integrity validation passed: %s", output_dir / "report.json")
    except Exception as error:
        report = {"status": "failed", "error": str(error)}
        (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.exception("Weight integrity validation failed")
        raise


if __name__ == "__main__":
    main()

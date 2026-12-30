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
"""P0-T09 test-only trainer entry. Re-read live Actor tensors before offload."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

from hyper_rl.launcher import sglang_native


def _logical(name, value, config):
    """Decode Qwen3-MoE physical axes independently of the publication adapter."""
    if name.endswith(".experts.gate_up_proj"):
        prefix = name.removesuffix(".gate_up_proj")
        for expert, weights in enumerate(value.unbind(0)):
            gate, up = weights.chunk(2, dim=0)
            yield f"{prefix}.{expert}.gate_proj.weight", gate
            yield f"{prefix}.{expert}.up_proj.weight", up
    elif name.endswith(".experts.down_proj"):
        prefix = name.removesuffix(".down_proj")
        for expert, weights in enumerate(value.unbind(0)):
            yield f"{prefix}.{expert}.down_proj.weight", weights
    elif ".self_attn.linear_qkv." in name:
        groups = config["num_key_value_heads"]
        queries = config["num_attention_heads"] // groups
        head = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
        grouped = value.reshape(groups, queries + 2, head, *value.shape[1:])
        for projection, block in zip(("q", "k", "v"), grouped.split([queries, 1, 1], dim=1)):
            yield name.replace("linear_qkv", projection + "_proj"), block.flatten(0, 2)
    else:
        yield name, value


def _train() -> None:
    # Keep framework imports out of the native launcher's process.
    from safetensors import safe_open
    import torch
    import torch.distributed as dist

    from hyper_rl.cli import main
    from hyper_rl.weight_sync.sglang import DiskPublisher
    from hyper_rl.weight_sync.sync import coordinator_call, synchronized_call

    stage = DiskPublisher.stage

    def audited(publisher, snapshot):
        root = Path(stage(publisher, snapshot))
        state = synchronized_call("audit Actor state", snapshot.payload.state_dict)
        names = sorted(name for name, tensor in state.items() if tensor.is_floating_point())
        reference = coordinator_call("audit names", lambda: names)
        synchronized_call("audit ordering", lambda: _same_names(names, reference))
        index = coordinator_call("audit index", lambda: json.loads(
            (root / "model.safetensors.index.json").read_text())["weight_map"])
        config = coordinator_call("audit model", lambda: json.loads((root / "config.json").read_text()))
        checked = set()

        def compare(key, raw):
            logical = dict(_logical(key, raw.detach().cpu(), config))
            shards = {index[name] for name in logical}
            if len(shards) != 1:
                raise AssertionError(f"Unexpected split Actor parameter {key}")
            with safe_open(str(root / shards.pop()), framework="pt", device="cpu") as handle:
                for name, expected in logical.items():
                    actual = handle.get_tensor(name)
                    if name in checked or actual.dtype != expected.dtype or not torch.equal(actual, expected):
                        raise AssertionError(f"Actor/snapshot mismatch at version {snapshot.version}: {name}")
                    checked.add(name)

        for name in names:
            local = state[name]
            full = synchronized_call("audit gather", lambda tensor=local: (
                tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor))
            coordinator_call("audit weights", lambda key=name, raw=full: compare(key, raw))
            del full
        coordinator_call("audit coverage", lambda: _same_names(sorted(checked), sorted(index)))
        if dist.get_rank() == 0:
            print(f"SGLANG_AUDIT version={snapshot.version} tensors={len(checked)}", flush=True)
        return str(root)

    with patch.object(DiskPublisher, "stage", audited):
        main()


def _same_names(actual: list, expected: list) -> None:
    if not actual or actual != expected:
        raise AssertionError("Incomplete or divergent Qwen3-MoE Actor parameters")


def main() -> None:
    """Route only torchrun workers through the audit, leaving production entry points unchanged."""
    if sys.argv[1] == "--audit-rank":
        sys.argv.pop(1)
        _train()
        return
    launch = sglang_native.launch_owned

    def instrument(command, **kwargs):
        if "torch.distributed.run" in command:
            index = command.index("hyper_rl.cli")
            command[index:index + 1] = ["tests.st._sglang_audit", "--audit-rank"]
        return launch(command, **kwargs)

    with patch.object(sglang_native, "launch_owned", instrument):
        sglang_native.main()


if __name__ == "__main__":
    main()

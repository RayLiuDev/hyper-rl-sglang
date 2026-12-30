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
"""CPU-only file identity checks shared by the native launcher and publisher."""

import hashlib
import json
from pathlib import Path


INDEX = "model.safetensors.index.json"


def file_digest(path: Path) -> str:
    """Stream the entire file without retaining a shard in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def config_digests(root: Path) -> dict[str, str]:
    """Include optional generation defaults in the model identity."""
    result = {"config.json": file_digest(root / "config.json")}
    if (root / "generation_config.json").exists():
        result["generation_config.json"] = file_digest(root / "generation_config.json")
    return result


def check_snapshot(path: str, version: int, expected: str | None = None) -> tuple[int, str]:
    """Check every local file against a publisher-pinned manifest or initial model digest."""
    root = Path(path)
    json.loads((root / "config.json").read_text(encoding="utf-8"))
    raw = (root / INDEX).read_bytes()
    index = json.loads(raw)
    if not index["weight_map"] or (version and index["metadata"]["version"] != version):
        raise ValueError(f"Wrong or incomplete SGLang index at {root}")
    files = config_digests(root)
    size = 0
    for name in sorted(set(index["weight_map"].values())):
        if Path(name).name != name or name in files:
            raise ValueError(f"Invalid SGLang shard {name}")
        length = (root / name).stat().st_size
        if not length or (version and length != index["metadata"]["shard_bytes"][name]):
            raise ValueError(f"Incomplete SGLang shard {name}")
        size += length
        files[name] = file_digest(root / name)
    digest = hashlib.sha256(raw)
    if version:
        if index["metadata"]["sha256"] != files:
            raise ValueError(f"SGLang file digest mismatch at {root}")
    else:
        digest.update(json.dumps(files, sort_keys=True).encode())
    if expected is not None and digest.hexdigest() != expected:
        raise ValueError(f"SGLang manifest mismatch at {root}")
    return size, digest.hexdigest()

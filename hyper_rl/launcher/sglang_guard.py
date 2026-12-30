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
"""Linux subreaper for one native SGLang job child, including detached workers."""

import ctypes
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time


def launch_owned(command: list[str], **kwargs) -> subprocess.Popen:
    """Keep the only writer of the liveness pipe in the node launcher."""
    return subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), *command],
                            start_new_session=True, stdin=subprocess.PIPE, **kwargs)


def stop_owned(process: subprocess.Popen) -> None:
    """Ask the subreaper to drain its own children, even after their leader exited."""
    process.stdin.close()
    process.wait(timeout=22)
    if process.returncode != 0:
        raise RuntimeError(f"SGLang guard {process.pid} exited with code {process.returncode}")


def _drain() -> bool:
    # Orphaned grandchildren (including torchrun's new sessions) become direct children.
    children = Path(f"/proc/self/task/{os.getpid()}/children")
    started = time.monotonic()
    notified = set()
    while time.monotonic() - started < 18:
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            return True
        force = time.monotonic() - started >= 8
        for child in children.read_text().split():
            if child not in notified or force:
                try:
                    os.kill(int(child), signal.SIGKILL if force else signal.SIGTERM)
                except ProcessLookupError:
                    continue
                notified.add(child)
        time.sleep(0.1)
    return False


def main() -> int:
    """On launcher EOF or child death, reap the complete owned subtree."""
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError("SGLang native launcher requires Linux child subreaping")
    # Refuse to create a subtree on kernels that cannot enumerate adopted children.
    Path(f"/proc/self/task/{os.getpid()}/children").read_text()
    stopping = False

    def terminate(signum: int, frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, terminate)
    child = subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL)
    while not stopping and child.poll() is None:
        if select.select([sys.stdin], [], [], 0.2)[0]:
            break
    code = child.poll()
    if not _drain():
        return 125
    if code is None:
        return 0
    return code if code >= 0 else 1


if __name__ == "__main__":
    sys.exit(main())

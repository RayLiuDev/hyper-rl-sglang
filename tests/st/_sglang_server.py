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
"""CPU HTTP stand-in for native launcher process and failure tests."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import subprocess
import sys
import time


class Handler(BaseHTTPRequestHandler):
    """Emulate only the routes used by the standalone probe."""

    def do_GET(self) -> None:
        """Expose the live policy separately from the server topology."""
        self._send({
            "/health": {},
            "/server_info": {"tp_size": args.tp_size, "enable_memory_saver": args.enable_memory_saver},
            "/model_info": {"model_path": args.model_path, "weight_version": args.weight_version},
        }[self.path])

    def do_POST(self) -> None:
        """Fail the requested node on reload to exercise cross-node failure handling."""
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/generate":
            assert len(body["rid"]) == len(body["input_ids"]) == 2
            self._send([{"output_ids": [7, 8], "meta_info": {
                "id": rid, "weight_version": args.weight_version,
                "finish_reason": {"type": "length"}, "output_token_logprobs": [[-1, 7], [-2, 8]],
            }} for rid in body["rid"]])
        elif self.path == "/update_weights_from_disk":
            if os.environ.get("SG_TEST_FAIL_NODE") == os.environ["SG_TEST_NODE"]:
                raise SystemExit(1)
            args.weight_version = body["weight_version"]
            args.model_path = body["model_path"]
            self._send({"success": body["flush_cache"]})
        else:
            assert self.path in ("/release_memory_occupation", "/resume_memory_occupation")
            if self.path == "/release_memory_occupation" and os.environ.get("SG_TEST_STALL"):
                detached = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"],
                                            start_new_session=True)
                print(f"SG_TEST_RELEASE_BLOCKED child={detached.pid}", flush=True)
                time.sleep(int(os.environ["SG_TEST_STALL"]))
            self._send(None)

    def _send(self, data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--model-path")
    parser.add_argument("--weight-version")
    parser.add_argument("--tp-size", type=int)
    parser.add_argument("--enable-memory-saver", action="store_true")
    args, _ = parser.parse_known_args()
    with HTTPServer((args.host, args.port), Handler) as server:
        server.serve_forever()

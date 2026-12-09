"""Run the real mcp_server.py process the way launchd does, on a free loopback port."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager

import clync


@contextmanager
def running_server(env: dict[str, str], stderr=subprocess.PIPE):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen(
        [sys.executable, str(clync.REPO_DIR / "mcp_server.py")], cwd=clync.REPO_DIR, stderr=stderr,
        env={**os.environ, **env, "CLYNC_MCP_PORT": str(port)})
    try:
        deadline = time.monotonic() + 60
        while True:
            assert proc.poll() is None, "server exited before listening"
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                assert time.monotonic() < deadline, "server never listened"
                time.sleep(0.1)
        yield port
    finally:
        proc.terminate()
        proc.wait(10)

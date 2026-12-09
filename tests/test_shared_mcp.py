"""One MCP server per host, shared by every client: serving, registration, supervision."""
from __future__ import annotations

import asyncio
import json
import os
import plistlib
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

import clync
from tests.mcp_process import running_server

HARNESSES = ("claude", "codex", "opencode", "pi")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "cc"
    (root / "project").mkdir(parents=True)
    for sid, text in (("alpha", "Choose apricot orchards"), ("beta", "Replace trellis cable")):
        event = {"type": "user", "uuid": f"{sid}-0", "sessionId": sid, "cwd": "/code/demo",
                 "entrypoint": "cli", "origin": {"kind": "human"}, "message": {"content": text}}
        (root / "project" / f"{sid}.jsonl").write_text(json.dumps(event) + "\n")
    with running_server({"CLYNC_CC_ROOT": str(root), "CLYNC_DATA_HOME": str(tmp_path / "data")}) as port:
        yield port


async def _search(port: int, query: str) -> list[str]:
    async with streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
        async with ClientSession(read, write) as client:
            await client.initialize()
            result = await client.call_tool(
                "search_sessions", {"query": query, "source": "claude_code"})
            return [hit["session_id"] for hit in json.loads(result.content[0].text)["hits"]]


def test_concurrent_clients_get_their_own_answers_from_one_process(server):
    async def both():
        return await asyncio.gather(*[
            _search(server, query) for query in ("apricot", "trellis") * 4])

    answers = asyncio.run(both())
    assert answers == [["alpha"], ["beta"]] * 4


def test_foreign_host_header_is_refused(server):
    """A browser page that rebinds a hostname to 127.0.0.1 must not reach the history."""
    request = urllib.request.Request(
        f"http://127.0.0.1:{server}/mcp", data=b"{}", method="POST",
        headers={"Host": "attacker.example", "Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request)
    assert refused.value.code == 421


@pytest.fixture
def fake_harnesses(tmp_path, monkeypatch):
    """Harness CLIs that only record how they were called."""
    bin_dir, log = tmp_path / "bin", tmp_path / "calls.jsonl"
    bin_dir.mkdir()
    for name in HARNESSES:
        stub = bin_dir / name
        stub.write_text(f"#!{sys.executable}\nimport json, sys\n"
                        f"open({str(log)!r}, 'a').write(json.dumps([{name!r}, *sys.argv[1:]]) + '\\n')\n")
        stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    return lambda: [json.loads(line) for line in log.read_text().splitlines()]


def test_every_installed_harness_is_registered_once_over_http(fake_harnesses):
    clync.register_mcp_clients()
    url = f"http://127.0.0.1:{clync.MCP_PORT}/mcp"
    adds = [call for call in fake_harnesses() if "add" in call]
    by_harness = {name: [call for call in adds if call[0] == name] for name in HARNESSES}
    assert {name: len(calls) for name, calls in by_harness.items()} == {
        "claude": 2, "codex": 1, "opencode": 1, "pi": 1}  # claude also gets clync-share
    for name, calls in by_harness.items():
        assert any(url in call for call in calls), name
        assert not any("mcp_server.py" in " ".join(call) for call in calls), name


def test_services_restart_after_exit_and_listen_on_the_configured_port():
    for service in clync.mcp_services():
        document = plistlib.loads(clync.mcp_service_plist(service))
        assert document["KeepAlive"] is True
        assert document["RunAtLoad"] is True
        assert document["EnvironmentVariables"][service.port_env] == str(service.port)

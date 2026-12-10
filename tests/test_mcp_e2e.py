from __future__ import annotations

import asyncio
import json

import pytest


def test_mcp_protocol_lists_and_invokes_tools_with_plugins(tmp_path, monkeypatch) -> None:
    pytest.importorskip("mcp.server.mcpserver")
    pytest.importorskip("torch")
    from mcp.client.session import ClientSession
    from mcp.shared.memory import create_client_server_memory_streams

    from dlpreflight.mcp_server import build_mcp_server

    dataset = tmp_path / "dataset"
    (dataset / "train" / "cat").mkdir(parents=True)
    plugin = tmp_path / "custom_rules.py"
    plugin.write_text(
        "from dlpreflight.core import Finding, RuleSpec, Severity\n"
        "def check(ctx):\n"
        "    return [Finding('CUSTOM001', Severity.INFO, 'Custom', 'plugin ran')]\n"
        "RULE = RuleSpec('CUSTOM001', 'custom', 'audit', 'custom rule', check)\n",
        encoding="utf-8",
    )
    (tmp_path / "dlpreflight.toml").write_text(
        'plugins = ["custom_rules.py:RULE"]\n', encoding="utf-8"
    )
    factory = tmp_path / "target.py"
    factory.write_text(
        "import torch\n"
        "from torch.utils.data import DataLoader, TensorDataset\n"
        "def make_bundle():\n"
        "    model = torch.nn.Linear(2, 2)\n"
        "    x = torch.ones(4, 2)\n"
        "    y = torch.tensor([0, 1, 0, 1])\n"
        "    return model, DataLoader(TensorDataset(x, y), batch_size=2), "
        "torch.nn.CrossEntropyLoss()\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    server = build_mcp_server()

    async def invoke_protocol():
        async with create_client_server_memory_streams() as (client, server_streams):
            server_task = asyncio.create_task(
                server._lowlevel_server.run(
                    *server_streams,
                    server._lowlevel_server.create_initialization_options(),
                )
            )
            try:
                async with ClientSession(*client) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    by_name = {tool.name: tool for tool in tools.tools}
                    assert {"tool_list_rules", "tool_audit_dataset", "tool_doctor"} <= set(by_name)
                    assert "scope" in by_name["tool_list_rules"].input_schema["properties"]

                    listed = await session.call_tool("tool_list_rules", {"scope": "audit"})
                    listed_payload = [json.loads(item.text) for item in listed.content]
                    assert any(rule["code"] == "CUSTOM001" for rule in listed_payload)

                    audited = await session.call_tool("tool_audit_dataset", {"path": str(dataset)})
                    audit_payload = json.loads(audited.content[0].text)
                    assert any(
                        finding["code"] == "CUSTOM001" for finding in audit_payload["findings"]
                    )

                    diagnosed = await session.call_tool(
                        "tool_doctor",
                        {
                            "target": f"{factory}:make_bundle",
                            "num_steps": 5,
                            "device": "cpu",
                        },
                    )
                    doctor_payload = json.loads(diagnosed.content[0].text)
                    assert doctor_payload["scope"] == "doctor"
            finally:
                server_task.cancel()
                try:
                    await server_task
                except asyncio.CancelledError:
                    pass

    asyncio.run(invoke_protocol())

"""Scene/MCP/GGUF boundary checks; no model, renderer, server or GPU is started."""

import asyncio
import builtins
import os
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

from times_colab_helpers.clients import FunctionClient
from times_colab_helpers.gguf import GGUFModel
from times_colab_helpers.mcp import MCPServer
from times_colab_helpers.scenes import SceneAgent

HTML = "<!DOCTYPE html><html><head><title>Fixture</title></head><body>scene</body></html>"


def configured_agent(text=HTML, verify=None):
    return SceneAgent(FunctionClient(lambda messages: text, revision="synthetic-scene-v1"), verify=verify)


def test_scene_success_contains_only_final_html_and_no_render_claim():
    text = "<think>Example <html>draft</html></think>\n```html\n" + HTML + "\n```"
    result = configured_agent(text).generate("Make a synthetic page")
    assert result.html == HTML
    assert result.checks["complete_document"] is True
    assert result.checks["render_verified"] is False


@pytest.mark.parametrize("response", ["<html>incomplete", HTML + HTML, "<think>unfinished" + HTML, ""])
def test_scene_rejects_incomplete_or_multiple_documents(response):
    with pytest.raises((ValueError, RuntimeError)):
        configured_agent(response).generate("page")


@pytest.mark.parametrize("verdict", [{"passed": False}, {"passed": 1}, {"render_verified": True}, True])
def test_scene_requires_explicit_boolean_verifier_success(verdict):
    with pytest.raises(ValueError, match="verifier"):
        configured_agent(verify=lambda _: verdict).generate("page")


def test_scene_render_claim_requires_explicit_render_evidence():
    result = configured_agent(verify=lambda _: {"passed": True, "render_verified": False}).generate("page")
    assert result.checks["render_verified"] is False
    result = configured_agent(verify=lambda _: {"passed": True, "render_verified": True}).generate("page")
    assert result.checks["render_verified"] is True


def test_mcp_dependency_is_lazy_and_failure_is_actionable(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.startswith("mcp.server"):
            raise ImportError("synthetic missing optional dependency")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    server = MCPServer(configured_agent())
    with pytest.raises(ImportError, match=r"times-colab-helpers\[mcp\]"):
        server.build()


def install_mock_mcp(monkeypatch):
    class FixtureToolError(Exception):
        pass

    class FixtureSDKServer:
        def __init__(self, name):
            self.name = name
            self.tools = {}
            self.run = mock.Mock()

        def tool(self, *, name, structured_output):
            assert structured_output is False

            def register(function):
                self.tools[name] = function
                return function

            return register

    modules = {
        name: types.ModuleType(name)
        for name in ("mcp", "mcp.server", "mcp.server.mcpserver", "mcp.server.mcpserver.exceptions")
    }
    modules["mcp.server"].MCPServer = FixtureSDKServer
    modules["mcp.server.mcpserver.exceptions"].ToolError = FixtureToolError
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return FixtureToolError


def test_mcp_mock_protocol_is_one_html_result_and_stdio_is_explicit(monkeypatch):
    install_mock_mcp(monkeypatch)
    wrapper = MCPServer(configured_agent())
    server = wrapper.build()
    assert list(server.tools) == ["generate_scene_html"]
    assert asyncio.run(server.tools["generate_scene_html"]("page")) == HTML
    server.run.assert_not_called()
    with mock.patch.object(wrapper, "build", return_value=server):
        wrapper.serve()
    server.run.assert_called_once_with(transport="stdio")


def test_mcp_error_never_echoes_callback_details(monkeypatch):
    error_type = install_mock_mcp(monkeypatch)
    sensitive = "synthetic-callback-private-content"

    def failed_verifier(_):
        raise ValueError(sensitive)

    server = MCPServer(configured_agent(verify=failed_verifier)).build()
    with pytest.raises(error_type) as error:
        asyncio.run(server.tools["generate_scene_html"]("page"))
    assert sensitive not in str(error.value)
    assert "ValueError" in str(error.value)


def test_actual_mcp_sdk_stdio_returns_one_html_block(tmp_path):
    pytest.importorskip("mcp", reason="Optional SDK transport check; install the mcp extra")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    import times_colab_helpers

    child = tmp_path / "fixture_server.py"
    child.write_text(
        "from times_colab_helpers import FunctionClient, SceneAgent, MCPServer\n"
        "def complete(messages):\n"
        "    if messages[-1]['content'] == 'fail':\n"
        "        raise RuntimeError('synthetic-private-callback-detail')\n"
        "    return " + repr(HTML) + "\n"
        "MCPServer(SceneAgent(FunctionClient(complete, revision='synthetic-v1'))).serve()\n"
    )

    async def round_trip():
        parameters = StdioServerParameters(
            command=sys.executable,
            args=[str(child)],
            env={
                **os.environ,
                "PYTHONPATH": str(Path(times_colab_helpers.__file__).resolve().parents[1]),
            },
        )
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                available = await session.list_tools()
                assert [tool.name for tool in available.tools] == ["generate_scene_html"]
                tool = available.tools[0]
                assert tool.input_schema["required"] == ["description"]
                result = await session.call_tool("generate_scene_html", {"description": "page"})
                assert not result.is_error
                assert len(result.content) == 1
                assert result.content[0].type == "text"
                assert result.content[0].text == HTML
                failed = await session.call_tool("generate_scene_html", {"description": "fail"})
                assert failed.is_error
                assert "synthetic-private-callback-detail" not in str(failed)

    asyncio.run(asyncio.wait_for(round_trip(), timeout=20))


def fake_tools(tmp_path):
    tools = tmp_path / "tools"
    binaries = tools / "build/bin"
    binaries.mkdir(parents=True)
    suffix = ".exe" if os.name == "nt" else ""
    for name in ("llama-server", "llama-quantize"):
        (binaries / (name + suffix)).write_text("synthetic binary placeholder; never executed")
    (tools / "convert_hf_to_gguf.py").write_text("# synthetic converter; never executed\n")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"synthetic artifact only")
    return model, tools


def test_gguf_construction_and_server_plan_have_no_execution_or_downloads(tmp_path):
    absent = tmp_path / "absent"
    GGUFModel(absent / "model.gguf", llama_cpp_dir=absent / "tools")
    assert not absent.exists()
    model, tools = fake_tools(tmp_path)
    wrapper = GGUFModel(model, llama_cpp_dir=tools)
    with mock.patch("times_colab_helpers.gguf.run_command") as run:
        command = wrapper.server_command()
        assert "--ctx-size" not in command and "--parallel" not in command
        explicit = wrapper.server_command(context_size=131072, parallel=4, port=8077)
        assert explicit[explicit.index("--ctx-size") + 1] == "131072"
        assert explicit[explicit.index("--parallel") + 1] == "4"
        assert explicit[explicit.index("--host") + 1] == "127.0.0.1"
        run.assert_not_called()


@pytest.mark.parametrize(
    "options", [{"port": True}, {"port": 65536}, {"context_size": 0}, {"parallel": -1}, {"host": "--help"}]
)
def test_gguf_invalid_flags_are_rejected(tmp_path, options):
    model, tools = fake_tools(tmp_path)
    with pytest.raises(ValueError):
        GGUFModel(model, llama_cpp_dir=tools).server_command(**options)


def test_gguf_conversion_uses_explicit_paths_and_checks_artifact(tmp_path):
    _, tools = fake_tools(tmp_path)
    source = tmp_path / "source-model"
    source.mkdir()
    output = tmp_path / "new.gguf"
    wrapper = GGUFModel(output, llama_cpp_dir=tools)

    def fake_convert(argv, **kwargs):
        assert argv[2] == str(source)
        assert argv[argv.index("--outtype") + 1] == "bf16"
        Path(argv[argv.index("--outfile") + 1]).write_bytes(b"synthetic converted artifact")
        return "fixture result"

    with mock.patch("times_colab_helpers.gguf.run_command", side_effect=fake_convert) as run:
        assert wrapper.convert_hf(source, outtype="bf16") == "fixture result"
        assert run.call_count == 1
        with pytest.raises(FileExistsError):
            wrapper.convert_hf(source)
        assert run.call_count == 1


def test_gguf_successful_process_without_output_is_not_success(tmp_path):
    model, tools = fake_tools(tmp_path)
    with mock.patch("times_colab_helpers.gguf.run_command", return_value="fixture success"):
        with pytest.raises(RuntimeError, match="without a model artifact"):
            GGUFModel(model, llama_cpp_dir=tools).quantize(tmp_path / "missing.gguf")

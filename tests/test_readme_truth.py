"""The README must agree with the code.

Each test reads a fact from the code (registered extractors, provider
defaults, CLI options, MCP tools, packaging extras) and checks the README
states it. Added after the README was found to list a retired OpenAI model,
omit the Awazira extra and the ``gemma`` provider, and document flags that
``serve``, ``estimate`` and ``diff`` do not have.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
from typer.main import get_command

from pdfmux.cli import app

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

CLI = get_command(app)

# Extras a user installs for a feature. Not listed: dev tooling, the hosted
# ChatGPT plugin, and the framework extras (the README documents the separate
# langchain-pdfmux / llama-index-readers-pdfmux packages instead).
INTERNAL_EXTRAS = {"dev", "remote", "langchain", "llamaindex"}


def _code_blocks(language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", README, flags=re.DOTALL)


def _builtin_providers():
    from pdfmux.providers._discovery import _load_builtins

    return [cls() for cls in _load_builtins()]


def _option_names(command) -> set[str]:
    names: set[str] = set()
    for param in command.params:
        names.update(getattr(param, "opts", []))
        names.update(getattr(param, "secondary_opts", []))
    return names


def _resolve(words: list[str]):
    """Follow `pdfmux <words...>` down the command tree as far as the words name commands."""
    command = CLI
    for word in words:
        sub = getattr(command, "commands", {}).get(word)
        if sub is None:
            break
        command = sub
    return command


def _documented_invocations() -> list[tuple[str, list[str]]]:
    """Every `pdfmux ...` line in a bash block: (line, tokens after `pdfmux`)."""
    out = []
    for block in _code_blocks("bash"):
        for raw in block.splitlines():
            line = raw.split("#", 1)[0].strip()
            match = re.search(r"(?:^|\s)pdfmux\s+(.*)$", line)
            if match and not line.startswith("pip "):
                out.append((line, match.group(1).split()))
    return out


# ---------------------------------------------------------------------------
# Install list
# ---------------------------------------------------------------------------


class TestInstallList:
    def test_every_user_facing_extra_is_listed(self) -> None:
        extras = set(PYPROJECT["project"]["optional-dependencies"]) - INTERNAL_EXTRAS
        missing = sorted(e for e in extras if f'pip install "pdfmux[{e}]"' not in README)
        assert not missing, f"README install list omits extras: {missing}"

    def test_every_extra_in_the_readme_exists(self) -> None:
        extras = set(PYPROJECT["project"]["optional-dependencies"])
        named = set(re.findall(r"pdfmux\[([a-z-]+)\]", README))
        assert named <= extras, f"README names extras that do not exist: {sorted(named - extras)}"

    def test_awazira_is_documented(self) -> None:
        import pdfmux.extractors.awazira  # noqa: F401 — registers the extractor
        from pdfmux.extractors import extractor_names

        assert "awazira" in extractor_names()
        assert 'pip install "pdfmux[awazira]"' in README
        diagram = _code_blocks("")[0]
        assert "Awazira" in diagram


# ---------------------------------------------------------------------------
# LLM providers
# ---------------------------------------------------------------------------


class TestProviders:
    def test_llm_provider_help_line_lists_every_builtin(self) -> None:
        line = next(ln for ln in README.splitlines() if ln.strip().startswith("--llm-provider"))
        for provider in _builtin_providers():
            assert re.search(rf"\b{provider.name}\b", line), (
                f"README --llm-provider line omits '{provider.name}': {line.strip()}"
            )

    def test_cli_help_lists_every_builtin(self) -> None:
        option = next(p for p in CLI.commands["convert"].params if "--llm-provider" in p.opts)
        for provider in _builtin_providers():
            assert re.search(rf"\b{provider.name}\b", option.help)

    def test_default_models_are_stated(self) -> None:
        for provider in _builtin_providers():
            if provider.default_model:
                assert f"`{provider.default_model}` (default)" in README, (
                    f"README does not name {provider.name}'s default model {provider.default_model}"
                )

    def test_every_supported_model_is_in_the_provider_table(self) -> None:
        for provider in _builtin_providers():
            for model in provider.supported_models():
                assert f"`{model.id}`" in README, f"README omits {provider.name} model {model.id}"

    def test_openai_is_not_described_as_gpt_4o(self) -> None:
        from pdfmux.providers.openai_native import OpenAINativeProvider

        assert OpenAINativeProvider.default_model == "gpt-6-luna"
        install_line = next(ln for ln in README.splitlines() if "pdfmux[llm-openai]" in ln)
        assert "gpt-6-luna" in install_line
        assert "GPT-4o" not in README

    def test_provider_config_paths_match_the_code(self) -> None:
        import inspect

        from pdfmux.providers import _discovery

        source = inspect.getsource(_discovery._load_config_providers)
        assert '"providers.yaml"' in source and '".pdfmux.yaml"' in source
        assert "~/.pdfmux/providers.yaml" in README
        assert "./.pdfmux.yaml" in README
        assert "$PDFMUX_CONFIG" in README
        assert "llm.yaml" not in README


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestCli:
    def test_documented_commands_exist(self) -> None:
        for line, words in _documented_invocations():
            first = words[0]
            if first.startswith(("-", "<", ".", "/")) or "." in first:
                continue
            assert first in CLI.commands, f"README uses a command that does not exist: {line}"

    def test_documented_flags_exist(self) -> None:
        for line, words in _documented_invocations():
            command = _resolve(words)
            if command is CLI:
                continue
            known = _option_names(command) | {"--help"}
            for word in words:
                if re.fullmatch(r"--?[A-Za-z][A-Za-z-]*", word):
                    assert word in known, f"`{word}` is not an option of that command: {line}"

    def test_convert_reference_flags_exist(self) -> None:
        block = next(b for b in _code_blocks("bash") if "pdfmux convert <file-or-dir>" in b)
        known = _option_names(CLI.commands["convert"])
        flags = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]*|-[a-z])\b", block.split("Options:")[1]))
        assert flags, "no flags parsed from the convert reference"
        assert flags <= known, f"README lists convert flags that do not exist: {flags - known}"

    # `version` is left out: `pdfmux --version` needs no documentation.
    @pytest.mark.parametrize("name", sorted(set(CLI.commands) - {"version"}))
    def test_every_command_is_mentioned(self, name: str) -> None:
        assert re.search(rf"pdfmux {re.escape(name)}\b", README), (
            f"README never mentions `pdfmux {name}`"
        )


# ---------------------------------------------------------------------------
# MCP, Python API
# ---------------------------------------------------------------------------


class TestMcpAndApi:
    def test_every_mcp_tool_is_listed(self) -> None:
        source = (ROOT / "src" / "pdfmux" / "mcp_server.py").read_text(encoding="utf-8")
        tools = re.findall(r"@mcp\.tool\(\)\s*\n(?:async )?def (\w+)\(", source)
        assert tools, "no MCP tools parsed"
        listed = README[README.index("Tools exposed") :].split("\n\n")[0]
        for tool in tools:
            assert f"`{tool}`" in listed, f"README MCP tool list omits {tool}"
        assert f"Tools exposed ({len(tools)})" in README

    def test_names_imported_from_pdfmux_exist(self) -> None:
        import pdfmux

        for block in _code_blocks("python"):
            for body in re.findall(
                r"from pdfmux import \(?([^)]*?)(?:\)|\n\n|$)", block, re.DOTALL
            ):
                for name in re.findall(r"^\s*([A-Za-z_]\w*)\s*,?", body, flags=re.MULTILINE):
                    assert hasattr(pdfmux, name), f"README imports pdfmux.{name}, which is missing"
            for name in re.findall(r"\bpdfmux\.([a-z_]+)\(", block):
                assert hasattr(pdfmux, name), f"README calls pdfmux.{name}(), which is missing"

    def test_chunk_page_convention_is_stated(self) -> None:
        assert "`page_start` and `page_end` are 1-indexed and inclusive" in README

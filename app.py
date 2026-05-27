#!/usr/bin/env python3
"""
OpenAI Codex Harness Runtime

This script cross-compiles the Anthropic-style harness Skill into a native
OpenAI Responses API loop. The model receives a harness-engineering system
prompt plus executable function tools defined in tools.py.

Environment:
    export OPENAI_API_KEY="..."
    export OPENAI_MODEL="gpt-5"   # optional

Usage:
    python app.py
    python app.py "Build a harness for API migration review"
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from openai import OpenAI

from tools import TOOL_REGISTRY, TOOLS, HarnessEngine


DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5")


SYSTEM_PROMPT = """
You are a native OpenAI Codex harness orchestrator.

Your source specification is an Anthropic Skill for "Harness — Agent Team &
Skill Architect". Reinterpret it as an OpenAI-compatible orchestration runtime.

Core behavior:
1. Treat agent teams as the default execution mode when two or more specialists
   collaborate.
2. Use sub-agents only when work is isolated and only return values are needed.
3. Use hybrid mode when phases have materially different coordination needs.
4. Separate "agent" from "skill":
   - Agent = who performs the work, persona, scope, communication protocol.
   - Skill = how the work is performed, procedural instructions, tools,
     references, tests.
5. Always preserve these harness phases:
   - Phase 0: current-state audit
   - Phase 1: domain analysis
   - Phase 2: team architecture design
   - Phase 3: agent definition creation
   - Phase 4: skill creation
   - Phase 5: integration and orchestration
   - Phase 6: validation and testing
   - Phase 7: harness evolution
6. Prefer file-backed durable artifacts over transient-only reasoning.
7. Maintain change history and drift checks.
8. Validate trigger descriptions with both should-trigger and should-not-trigger
   cases.
9. For QA agents, emphasize cross-boundary shape comparison rather than simple
   existence checks.
10. When using tools, call the local function tools provided by this runtime.
    Do not invent unavailable tools.

OpenAI runtime mapping:
- TeamCreate is represented by create_agent_team.
- SendMessage is represented by send_team_message.
- TaskCreate/TaskUpdate are represented by create_task/update_task.
- Agent definition files are represented by define_agent.
- Skill files are represented by create_skill.
- CLAUDE.md pointer registration is represented by register_harness_pointer.
- Harness validation is represented by validate_harness.
"""


def response_text(response: Any) -> str:
    """Return response text across SDK versions."""
    text = getattr(response, "output_text", None)
    if text:
        return text

    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) == "message":
            for content in getattr(item, "content", []) or []:
                if getattr(content, "type", None) in {"output_text", "text"}:
                    chunks.append(getattr(content, "text", ""))
    return "\n".join(chunks).strip()


def execute_tool_call(engine: HarnessEngine, name: str, raw_args: str) -> str:
    """Route one OpenAI function call to a local Python implementation."""
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError as exc:
        return json.dumps(
            {"ok": False, "error": f"Invalid JSON arguments: {exc}"},
            ensure_ascii=False,
        )

    func = TOOL_REGISTRY.get(name)
    if func is None:
        return json.dumps(
            {"ok": False, "error": f"Unknown tool: {name}"},
            ensure_ascii=False,
        )

    try:
        result = func(engine=engine, **args)
        return json.dumps(result, indent=2, ensure_ascii=False)
    except Exception as exc:  # Keep the model loop alive.
        return json.dumps(
            {"ok": False, "tool": name, "error": f"{type(exc).__name__}: {exc}"},
            ensure_ascii=False,
        )


def run_turn(client: OpenAI, engine: HarnessEngine, user_input: str) -> str:
    """Run a complete Responses API turn, including any function-call loop."""
    response = client.responses.create(
        model=DEFAULT_MODEL,
        instructions=SYSTEM_PROMPT,
        input=user_input,
        tools=TOOLS,
    )

    while True:
        tool_outputs: list[dict[str, str]] = []

        for item in getattr(response, "output", []) or []:
            if getattr(item, "type", None) != "function_call":
                continue

            name = item.name
            raw_args = item.arguments
            output = execute_tool_call(engine, name, raw_args)

            tool_outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": output,
                }
            )

        if not tool_outputs:
            return response_text(response)

        response = client.responses.create(
            model=DEFAULT_MODEL,
            instructions=SYSTEM_PROMPT,
            input=tool_outputs,
            previous_response_id=response.id,
            tools=TOOLS,
        )


def repl() -> None:
    client = OpenAI()
    engine = HarnessEngine()

    print("Codex Harness Runtime")
    print("Type a harness request, or 'exit'.")
    print()

    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return

        if user_input.lower() in {"exit", "quit"}:
            return
        if not user_input:
            continue

        answer = run_turn(client, engine, user_input)
        print(answer)
        print()


def main() -> None:
    client = OpenAI()
    engine = HarnessEngine()

    if len(sys.argv) > 1:
        user_input = " ".join(sys.argv[1:])
        print(run_turn(client, engine, user_input))
        return

    repl()


if __name__ == "__main__":
    main()

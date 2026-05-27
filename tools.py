"""
Function tools for the OpenAI Codex Harness Runtime.

These tools are the OpenAI-compatible function-calling translation of the
Anthropic harness Skill.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal


ExecutionMode = Literal["agent_team", "sub_agents", "hybrid"]
TaskStatus = Literal["pending", "in_progress", "blocked", "done"]


@dataclass
class AgentDefinition:
    name: str
    role: str
    agent_type: str = "custom"
    model: str = "opus"
    responsibilities: list[str] = field(default_factory=list)
    communication_protocol: dict[str, Any] = field(default_factory=dict)
    skills: list[str] = field(default_factory=list)


@dataclass
class SkillDefinition:
    name: str
    description: str
    owner_agents: list[str]
    body: str
    should_trigger: list[str] = field(default_factory=list)
    should_not_trigger: list[str] = field(default_factory=list)


@dataclass
class TeamDefinition:
    name: str
    mode: ExecutionMode
    members: list[str]
    architecture_pattern: str
    rationale: str


@dataclass
class TaskDefinition:
    id: str
    title: str
    owner: str | None
    status: TaskStatus = "pending"
    dependencies: list[str] = field(default_factory=list)
    notes: str = ""


class HarnessEngine:
    """In-memory execution engine with optional file-backed export."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root or ".").resolve()
        self.agents: dict[str, AgentDefinition] = {}
        self.skills: dict[str, SkillDefinition] = {}
        self.teams: dict[str, TeamDefinition] = {}
        self.tasks: dict[str, TaskDefinition] = {}
        self.messages: list[dict[str, Any]] = []
        self.change_history: list[dict[str, str]] = []
        self.audit_log: list[dict[str, Any]] = []
        self.orchestrator: dict[str, Any] = {}

    def snapshot(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "agents": {k: asdict(v) for k, v in self.agents.items()},
            "skills": {k: asdict(v) for k, v in self.skills.items()},
            "teams": {k: asdict(v) for k, v in self.teams.items()},
            "tasks": {k: asdict(v) for k, v in self.tasks.items()},
            "messages": self.messages,
            "change_history": self.change_history,
            "orchestrator": self.orchestrator,
        }


def ok(tool: str, **payload: Any) -> dict[str, Any]:
    return {"ok": True, "tool": tool, **payload}


def audit_harness(
    engine: HarnessEngine,
    project_root: str = ".",
    include_filesystem: bool = True,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    agents_dir = root / ".claude" / "agents"
    skills_dir = root / ".claude" / "skills"
    claude_md = root / "CLAUDE.md"

    filesystem = {}
    if include_filesystem:
        filesystem = {
            "agents_dir_exists": agents_dir.exists(),
            "skills_dir_exists": skills_dir.exists(),
            "claude_md_exists": claude_md.exists(),
            "agent_files": sorted(p.name for p in agents_dir.glob("*.md")) if agents_dir.exists() else [],
            "skill_dirs": sorted(p.name for p in skills_dir.iterdir() if p.is_dir()) if skills_dir.exists() else [],
        }

    if not filesystem.get("agents_dir_exists") and not engine.agents:
        mode = "new_build"
    elif engine.agents or filesystem.get("agent_files"):
        mode = "existing_extension_or_maintenance"
    else:
        mode = "new_build"

    result = {
        "project_root": str(root),
        "detected_mode": mode,
        "filesystem": filesystem,
        "registered_agents": sorted(engine.agents),
        "registered_skills": sorted(engine.skills),
        "drift": {
            "agents_without_skills": [
                name for name, agent in engine.agents.items() if not agent.skills
            ],
            "skills_without_owner": [
                name for name, skill in engine.skills.items() if not skill.owner_agents
            ],
        },
    }
    engine.audit_log.append(result)
    return ok("audit_harness", audit=result)


def analyze_domain(
    engine: HarnessEngine,
    request: str,
    project_context: str = "",
    user_proficiency: Literal["beginner", "intermediate", "advanced", "unknown"] = "unknown",
) -> dict[str, Any]:
    task_types = []
    lowered = request.lower()
    for keyword, task_type in {
        "generate": "generation",
        "create": "generation",
        "validate": "validation",
        "test": "validation",
        "review": "analysis",
        "audit": "analysis",
        "modify": "editing",
        "update": "editing",
        "migrate": "migration",
    }.items():
        if keyword in lowered and task_type not in task_types:
            task_types.append(task_type)

    if not task_types:
        task_types = ["analysis", "orchestration"]

    analysis = {
        "request": request,
        "project_context": project_context,
        "task_types": task_types,
        "user_proficiency": user_proficiency,
        "communication_guidance": (
            "Explain technical terms before using them."
            if user_proficiency == "beginner"
            else "Use concise engineering terminology."
        ),
    }
    return ok("analyze_domain", analysis=analysis)


def select_execution_mode(
    engine: HarnessEngine,
    agent_count: int,
    needs_inter_agent_communication: bool,
    phase_variation: bool = False,
    rationale: str = "",
) -> dict[str, Any]:
    if phase_variation:
        mode: ExecutionMode = "hybrid"
    elif agent_count >= 2 and needs_inter_agent_communication:
        mode = "agent_team"
    elif agent_count >= 2:
        mode = "sub_agents"
    else:
        mode = "sub_agents"

    return ok(
        "select_execution_mode",
        mode=mode,
        rationale=rationale or "Agent teams preferred for collaboration; sub-agents for isolated tasks.",
    )


def create_agent_team(
    engine: HarnessEngine,
    name: str,
    members: list[str],
    architecture_pattern: Literal[
        "pipeline", "fan_out_fan_in", "expert_pool", "producer_reviewer", "supervisor", "hierarchical_delegation", "composite"
    ],
    mode: ExecutionMode = "agent_team",
    rationale: str = "",
) -> dict[str, Any]:
    team = TeamDefinition(
        name=name,
        mode=mode,
        members=members,
        architecture_pattern=architecture_pattern,
        rationale=rationale,
    )
    engine.teams[name] = team
    return ok("create_agent_team", team=asdict(team))


def define_agent(
    engine: HarnessEngine,
    name: str,
    role: str,
    responsibilities: list[str],
    agent_type: str = "custom",
    model: str = "opus",
    skills: list[str] | None = None,
    communication_protocol: dict[str, Any] | None = None,
) -> dict[str, Any]:
    agent = AgentDefinition(
        name=name,
        role=role,
        agent_type=agent_type,
        model=model,
        responsibilities=responsibilities,
        skills=skills or [],
        communication_protocol=communication_protocol or {
            "receives": [],
            "sends": [],
            "task_requests": [],
        },
    )
    engine.agents[name] = agent
    return ok("define_agent", agent=asdict(agent))


def create_skill(
    engine: HarnessEngine,
    name: str,
    description: str,
    owner_agents: list[str],
    body: str,
    should_trigger: list[str] | None = None,
    should_not_trigger: list[str] | None = None,
) -> dict[str, Any]:
    skill = SkillDefinition(
        name=name,
        description=description,
        owner_agents=owner_agents,
        body=body,
        should_trigger=should_trigger or [],
        should_not_trigger=should_not_trigger or [],
    )
    engine.skills[name] = skill

    for agent_name in owner_agents:
        agent = engine.agents.get(agent_name)
        if agent and name not in agent.skills:
            agent.skills.append(name)

    return ok("create_skill", skill=asdict(skill))


def create_task(
    engine: HarnessEngine,
    title: str,
    owner: str | None = None,
    dependencies: list[str] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    task_id = f"task-{len(engine.tasks) + 1:03d}"
    task = TaskDefinition(
        id=task_id,
        title=title,
        owner=owner,
        dependencies=dependencies or [],
        notes=notes,
    )
    engine.tasks[task_id] = task
    return ok("create_task", task=asdict(task))


def update_task(
    engine: HarnessEngine,
    task_id: str,
    status: TaskStatus,
    notes: str = "",
) -> dict[str, Any]:
    if task_id not in engine.tasks:
        return {"ok": False, "tool": "update_task", "error": f"Unknown task_id: {task_id}"}

    engine.tasks[task_id].status = status
    if notes:
        engine.tasks[task_id].notes = notes
    return ok("update_task", task=asdict(engine.tasks[task_id]))


def send_team_message(
    engine: HarnessEngine,
    sender: str,
    recipient: str,
    message: str,
    topic: str = "coordination",
) -> dict[str, Any]:
    item = {
        "sender": sender,
        "recipient": recipient,
        "topic": topic,
        "message": message,
    }
    engine.messages.append(item)
    return ok("send_team_message", message=item)


def build_orchestrator(
    engine: HarnessEngine,
    name: str,
    goal: str,
    phases: list[dict[str, Any]],
    data_transfer_strategy: list[
        Literal["message_based", "task_based", "file_based", "return_value_based"]
    ],
    error_policy: str = "Retry once; if retry fails, proceed without that result and report omission.",
) -> dict[str, Any]:
    engine.orchestrator = {
        "name": name,
        "goal": goal,
        "phases": phases,
        "data_transfer_strategy": data_transfer_strategy,
        "error_policy": error_policy,
        "follow_up_support": {
            "keywords": ["rerun", "run again", "update", "modify", "supplement", "based on previous results", "improve the results"],
            "context_check": [
                "_workspace exists + partial modification => partial rerun",
                "_workspace exists + new input => new run with _workspace_prev",
                "no _workspace => initial run",
            ],
        },
    }
    return ok("build_orchestrator", orchestrator=engine.orchestrator)


def register_harness_pointer(
    engine: HarnessEngine,
    domain: str,
    goal: str,
    orchestrator_skill_name: str,
    change: str = "Initial configuration",
    target: str = "All",
    reason: str = "-",
) -> dict[str, Any]:
    entry = {
        "date": date.today().isoformat(),
        "change": change,
        "target": target,
        "reason": reason,
    }
    engine.change_history.append(entry)

    pointer = {
        "domain": domain,
        "goal": goal,
        "trigger": f"For requests related to {domain}, use the `{orchestrator_skill_name}` skill.",
        "change_history": engine.change_history,
    }
    return ok("register_harness_pointer", pointer=pointer)


def validate_harness(
    engine: HarnessEngine,
    include_trigger_validation: bool = True,
    include_dry_run: bool = True,
) -> dict[str, Any]:
    findings: list[str] = []

    if not engine.agents:
        findings.append("No agents defined.")
    if not engine.skills:
        findings.append("No skills defined.")
    if not engine.orchestrator:
        findings.append("No orchestrator built.")

    for agent in engine.agents.values():
        if agent.model != "opus":
            findings.append(f"Agent {agent.name} does not use model='opus'.")
        if not agent.communication_protocol:
            findings.append(f"Agent {agent.name} lacks a communication protocol.")

    for skill in engine.skills.values():
        if include_trigger_validation:
            if not skill.should_trigger:
                findings.append(f"Skill {skill.name} lacks should-trigger examples.")
            if not skill.should_not_trigger:
                findings.append(f"Skill {skill.name} lacks should-NOT-trigger examples.")
        if len(skill.body.splitlines()) > 500:
            findings.append(f"Skill {skill.name} exceeds 500 lines; split into references/.")

    if include_dry_run and engine.orchestrator:
        phases = engine.orchestrator.get("phases", [])
        if not phases:
            findings.append("Orchestrator has no phases.")

    return ok(
        "validate_harness",
        valid=not findings,
        findings=findings,
        snapshot=engine.snapshot(),
    )


def export_harness_files(
    engine: HarnessEngine,
    output_root: str,
    write_files: bool = False,
) -> dict[str, Any]:
    root = Path(output_root).resolve()
    planned_files: dict[str, str] = {}

    for agent in engine.agents.values():
        content = [
            "---",
            f"name: {agent.name}",
            f'description: "{agent.role}"',
            "---",
            "",
            f"# {agent.name}",
            "",
            f"Role: {agent.role}",
            "",
            "## Responsibilities",
            *[f"- {item}" for item in agent.responsibilities],
            "",
            "## Team Communication Protocol",
            "```json",
            json.dumps(agent.communication_protocol, indent=2, ensure_ascii=False),
            "```",
        ]
        planned_files[str(root / ".claude" / "agents" / f"{agent.name}.md")] = "\n".join(content)

    for skill in engine.skills.values():
        content = [
            "---",
            f"name: {skill.name}",
            f'description: "{skill.description}"',
            "---",
            "",
            skill.body,
        ]
        planned_files[str(root / ".claude" / "skills" / skill.name / "SKILL.md")] = "\n".join(content)

    if engine.orchestrator:
        planned_files[str(root / ".claude" / "skills" / engine.orchestrator["name"] / "SKILL.md")] = (
            "# Orchestrator\n\n"
            "```json\n"
            f"{json.dumps(engine.orchestrator, indent=2, ensure_ascii=False)}\n"
            "```"
        )

    if write_files:
        for filename, content in planned_files.items():
            path = Path(filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

    return ok("export_harness_files", write_files=write_files, files=planned_files)


TOOL_REGISTRY = {
    "audit_harness": audit_harness,
    "analyze_domain": analyze_domain,
    "select_execution_mode": select_execution_mode,
    "create_agent_team": create_agent_team,
    "define_agent": define_agent,
    "create_skill": create_skill,
    "create_task": create_task,
    "update_task": update_task,
    "send_team_message": send_team_message,
    "build_orchestrator": build_orchestrator,
    "register_harness_pointer": register_harness_pointer,
    "validate_harness": validate_harness,
    "export_harness_files": export_harness_files,
}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "audit_harness",
            "description": "Audit an existing harness state, including .claude/agents, .claude/skills, and drift.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_root": {"type": "string"},
                    "include_filesystem": {"type": "boolean"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_domain",
            "description": "Analyze the user's request into domain, task types, and communication guidance.",
            "parameters": {
                "type": "object",
                "properties": {
                    "request": {"type": "string"},
                    "project_context": {"type": "string"},
                    "user_proficiency": {
                        "type": "string",
                        "enum": ["beginner", "intermediate", "advanced", "unknown"],
                    },
                },
                "required": ["request"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "select_execution_mode",
            "description": "Choose agent_team, sub_agents, or hybrid based on requirements.",
            "parameters": {
                "type": "object",
                "properties": {
                    "agent_count": {"type": "integer", "minimum": 1},
                    "needs_inter_agent_communication": {"type": "boolean"},
                    "phase_variation": {"type": "boolean"},
                    "rationale": {"type": "string"},
                },
                "required": ["agent_count", "needs_inter_agent_communication"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_agent_team",
            "description": "Create an agent team definition mapping orchestration architecture layouts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "members": {"type": "array", "items": {"type": "string"}},
                    "architecture_pattern": {
                        "type": "string",
                        "enum": [
                            "pipeline",
                            "fan_out_fan_in",
                            "expert_pool",
                            "producer_reviewer",
                            "supervisor",
                            "hierarchical_delegation",
                            "composite",
                        ],
                    },
                    "mode": {"type": "string", "enum": ["agent_team", "sub_agents", "hybrid"]},
                    "rationale": {"type": "string"},
                },
                "required": ["name", "members", "architecture_pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "define_agent",
            "description": "Create a distinct sub-agent definition profile wrapper schema.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string"},
                    "responsibilities": {"type": "array", "items": {"type": "string"}},
                    "agent_type": {"type": "string"},
                    "model": {"type": "string"},
                    "skills": {"type": "array", "items": {"type": "string"}},
                    "communication_protocol": {"type": "object"},
                },
                "required": ["name", "role", "responsibilities"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_skill",
            "description": "Create a behavioral skill action block configuration mapping.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "owner_agents": {"type": "array", "items": {"type": "string"}},
                    "body": {"type": "string"},
                    "should_trigger": {"type": "array", "items": {"type": "string"}},
                    "should_not_trigger": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "description", "owner_agents", "body"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_task",
            "description": "Create a shared execution tracking task wrapper layout block.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "owner": {"type": ["string", "null"]},
                    "dependencies": {"type": "array", "items": {"type": "string"}},
                    "notes": {"type": "string"},
                },
                "required": ["title"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_task",
            "description": "Update a specific task state lifecycle modifier configuration.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "status": {"type": "string", "enum": ["pending", "in_progress", "blocked", "done"]},
                    "notes": {"type": "string"},
                },
                "required": ["task_id", "status"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_team_message",
            "description": "Send or log an inter-agent synchronization message sequence payload.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sender": {"type": "string"},
                    "recipient": {"type": "string"},
                    "message": {"type": "string"},
                    "topic": {"type": "string"},
                },
                "required": ["sender", "recipient", "message"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_orchestrator",
            "description": "Build the core system master orchestrator routing map sequence layout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "goal": {"type": "string"},
                    "phases": {"type": "array", "items": {"type": "object"}},
                    "data_transfer_strategy": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["message_based", "task_based", "file_based", "return_value_based"],
                        },
                    },
                    "error_policy": {"type": "string"},
                },
                "required": ["name", "goal", "phases", "data_transfer_strategy"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "register_harness_pointer",
            "description": "Register configuration pointer index entries mappings parameters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "domain": {"type": "string"},
                    "goal": {"type": "string"},
                    "orchestrator_skill_name": {"type": "string"},
                    "change": {"type": "string"},
                    "target": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["domain", "goal", "orchestrator_skill_name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_harness",
            "description": "Validate harness system structure mapping compliance layers configurations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "include_trigger_validation": {"type": "boolean"},
                    "include_dry_run": {"type": "boolean"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "export_harness_files",
            "description": "Commit compilation files structural architectures to physical workspace disk slots.",
            "parameters": {
                "type": "object",
                "properties": {
                    "output_root": {"type": "string"},
                    "write_files": {"type": "boolean"},
                },
                "required": ["output_root"],
                "additionalProperties": False,
            },
        },
    },
]

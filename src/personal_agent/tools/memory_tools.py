from personal_agent.memory.knowledge import KnowledgeIndex, knowledge_tool
from personal_agent.memory.store import MemoryStore
from personal_agent.tools.filesystem import Workspace
from personal_agent.tools.registry import ToolRegistry


def register(
    registry: ToolRegistry, memory: MemoryStore, knowledge: KnowledgeIndex, workspace: Workspace
) -> None:
    memory.register(registry)
    registry.tool(knowledge_tool(knowledge, memory.account, workspace), parallel=True)

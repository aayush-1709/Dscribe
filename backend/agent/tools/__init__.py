"""
backend.agent.tools – agent-callable tool system.

Public surface:
  BaseTool, ToolCallResult  – base class and result type
  ToolRegistry              – central registry used by AgentLoop
  TOOL_DESCRIPTIONS         – dict sent to Gemini in tool-decision prompts
"""

from backend.agent.tools.base import BaseTool, ToolCallResult
from backend.agent.tools.registry import ToolRegistry, TOOL_DESCRIPTIONS

__all__ = [
    "BaseTool",
    "ToolCallResult",
    "ToolRegistry",
    "TOOL_DESCRIPTIONS",
]

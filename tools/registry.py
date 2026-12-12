from tools.base import Tool, ToolInvocation, ToolResult
from tools.builtin import ReadFileTool, get_all_builtin_tools
from typing import Any
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}
        
    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            logger.warning(f"Overwriting the tool: {tool.name}")
            
        self._tools[tool.name] = tool
        logger.debug(f"Registered the tool: {tool.name}")
        
    def unregister(self, name: str) -> bool:
        if name in self._tools:
            del self._tools[name]
            return True
        return False
    
    def get(self, name:str) -> Tool | None :
        if name in self._tools:
            return self._tools[name]
        return None
    
    def get_tools(self) -> list[Tool]:
        return list(self._tools.values())
    
    def get_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self.get_tools()]
    
    async def invoke(
        self,
        name: str,
        params: dict[str, Any],
        cwd: Path | None 
    ) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult.error_result(
                f"Unknown tool: {name}",
                metadata={"tool_name": name}
            )
        validation_errors = tool.validate_params(params)
        if validation_errors:
            return ToolResult.error_result(
                f"Invalid parameters: {'; '.join(validation_errors)}",
                metadata ={
                    'tool_name': name,
                    'validation_errors': validation_errors 
                }
            )
        invocation = ToolInvocation(
            params=params,
            cwd=cwd
        )
        try:
            result = await tool.execute(invocation)
            return result
        except Exception as e:
            logger.exception(f"Tool {name} raised unexpected error")
            return ToolResult.error_result(
                f"Internal error: {str(e)}",
                metadata = {
                    'tool_name': name
                }
            )

def create_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    
    for tool_class in get_all_builtin_tools():
        registry.register(tool_class())
        
    return registry
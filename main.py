from pathlib import Path

from agent.agent import Agent
from agent.agentSchema import AgentEventType
from ui.tui import get_console, TUI
import click
import asyncio
import sys


console = get_console()
class CLI:
    def __init__(self):
        self.agent: Agent | None = None
        self.tui = TUI(console)

    async def run_single(self, message: str) -> str | None:
        async with Agent() as agent:
            self.agent = agent
            return await self._process_message(message)
        
    async def run_interactive(self) -> str | None:
        self.tui.print_welcome(
            "AI Agent",
            lines=[
                f'model: nvidia/nemotron-3-super-120b-a12b:free',
                f"cwd: {Path.cwd()}",
                "Commands: /help /config /approval /model /exit"
            ]
        )
        async with Agent() as agent:
            self.agent = agent
            
            while True:
                try:
                    user_input = console.input("\n[user]>[/user] ").strip()
                    if not user_input:
                        continue
                    
                    await self._process_message(user_input)
                except KeyboardInterrupt:
                    console.print("\n[dim]Use /exit to quit[/dim]'")
                except EOFError:
                    break
            console.print("\n[dim]Goodby!![/dim]") 
    
    def _get_tool_kind(self, tool_name: str) -> str | None:
        tool_kind = None
        tool = self.agent.tool_registry.get(tool_name)
        if not tool:
            tool_kind = None

        tool_kind = tool.kind.value

        return tool_kind
       
    assistant_streaming = False
    async def _process_message(self, message: str) -> str | None:
        
        if not self.agent:
            return None
        
        final_response: str | None = None
        
        async for event in self.agent.run(message):
            
            if event.type == AgentEventType.TEXT_DELTA:
                content = event.data.get("content", "")
                if not self.assistant_streaming:
                    self.tui.begin_assistant()
                    self.assistant_streaming = True
                self.tui.stream_assistant_delta(content)
                
            elif event.type == AgentEventType.TEXT_COMPLETE:
                final_response = event.data.get("content")
                if self.assistant_streaming:
                    self.tui.end_assistant()
                    self.assistant_streaming = False
            
            elif event.type == AgentEventType.TOOL_CALL_START:
                tool_name = event.data.get("name", 'unknown')
                _tool = self.agent.tool_registry.get(tool_name)
                tool_kind = None
                if not _tool:
                    tool_kind = None
                else:
                    tool_kind = _tool.kind.value
                self.tui.tool_call_start(
                    call_id=event.data.get('call_id', ""),
                    name=event.data.get("name", 'unknown'),
                    arguments=event.data.get('arguments',{}),
                    tool_kind=tool_kind
                ) 
                
            elif event.type == AgentEventType.TOOL_CALL_COMPLETE:
                tool_name = event.data.get('name')
                tool_kind = self._get_tool_kind(tool_name)
                self.tui.tool_call_complete(
                    call_id=event.data.get('call_id'),
                    name=tool_name,
                    tool_kind=tool_kind,
                    success=event.data.get('success', False),
                    output=event.data.get('output'),
                    metadata=event.data.get('metadata', {})
                )
                
            elif event.type == AgentEventType.AGENT_ERROR:
                error = event.data.get("error", "Unknown Eror")
                console.print(f"\n[error]Error: {error}[/error]")
        return final_response
 
@click.command()
@click.argument("prompt", required=False)
def main(prompt: str | None = None): 
    cli = CLI()
    if prompt:
        print(prompt)
        result = asyncio.run(cli.run_single(prompt))
        if result is None:
            sys.exit(1)
    else:
        result = asyncio.run(cli.run_interactive())


main()

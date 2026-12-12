import asyncio
import json
from typing import Any, AsyncGenerator
from openai import APIConnectionError, APIError, AsyncOpenAI, RateLimitError
from dotenv import load_dotenv
import os

load_dotenv()


from .llm_schema import StreamEvent, TextDelta, TokenUsage, StreamEventType, ToolCall, ToolCallDelta

api_key = os.getenv('api_key')


class LLMClient:
    def __init__(self) -> None:
        self._client: AsyncOpenAI | None = None
        self._max_retry : int = 3

    def get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI( 
                api_key=api_key,
                base_url='https://openrouter.ai/api/v1',
                default_headers={
                    "HTTP-Referer": "https://your-site-url.example",
                    "X-Title": "my-app"
                },
            )
        return self._client

    async def close(self) -> None:
        if self._client:
            await self._client.close()
            self._client = None
     
    def _build_openai_tools(self, tools: list[dict[str, Any]]):
        return [ 
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get('description', ''),
                    "parameters": tool.get(
                        "parameters",
                        {
                            "type": "object",
                            "properties": {},
                        }
                    )
                }
            }
            for tool in tools
        ]  
        
    def parse_tool_call_args(self, arguments_str: str) -> dict[str, Any]:
        if not arguments_str:
            return {}
        try:
            return json.loads(arguments_str)
        except json.JSONDecodeError:
            return {"raw_argument": arguments_str}
           
    async def chat_completion( 
                              self, 
                              messages: list[dict[str, Any]],
                              tools: list[dict[str, Any]] | None = None,
                              stream: bool = True,
                              ) -> AsyncGenerator[StreamEvent, None]:
        client = self.get_client()
        kwargs = {
            "model": 'nvidia/nemotron-3.5-lightning:free',
            "messages": messages,
            "stream": stream 
        }
        if tools:
            kwargs["tools"]  = self._build_openai_tools(tools)
            kwargs["tool_choice"] = "auto"
        for attempt in range(self._max_retry + 1):
            try:
                if stream:
                    async for event in  self._stream_response(client=client, kwargs=kwargs):
                        yield event
                    return
                else:
                    res = await self._non_stream_response(client=client, kwargs=kwargs)
                    yield res
                    return
            except RateLimitError as e:
                if attempt<self._max_retry:
                    wait_time = 2**attempt
                    await asyncio.sleep(wait_time)
                else:
                    yield StreamEvent(
                        type=StreamEventType.ERROR,
                        error=f"Rate limit exceeded, error: {e}"
                    )
                    return
            except APIConnectionError as e:
                if attempt<=self._max_retry:
                    wait_time = 2**attempt
                    await asyncio.sleep(wait_time)
                else:
                    yield StreamEvent(
                        type=StreamEventType.ERROR,
                        error=f"Connection, error: {e}"
                    )
                    return
            except APIError as e:
                    yield StreamEvent(
                        type=StreamEventType.ERROR,
                        error=f"APIError, error: {e}"
                    )
                    return

    async def _stream_response(self, client: AsyncOpenAI, kwargs: dict[str, Any]):
        response = await client.chat.completions.create(**kwargs)

        finish_reason: str | None = None
        usage: TokenUsage | None = None
        tool_calls :dict[int, dict[str, Any]] = {}
        tool_call_shown: bool = False

        async for chunk in response:
            
            if not chunk.choices:
                continue
            
            choice = chunk.choices[0]
            delta = choice.delta
            tools = delta.tool_calls
             
            if tools:
                for tool in tools:
                    if tool.index not in tool_calls:
                        tool_call_shown = False
                        tool_calls[tool.index] = {"id": None, "name": None, "arguments": ""}
                    if tool.id:
                        tool_calls[tool.index]["id"] = tool.id
                    if tool.function.name:
                        tool_calls[tool.index]["name"] = tool.function.name
                    if not tool_call_shown:
                        yield StreamEvent(
                            type=StreamEventType.TOOL_CALL_START,
                            tool_call_delta=ToolCallDelta(
                                call_id=tool_calls[tool.index]["id"],
                                name=tool_calls[tool.index]["name"]
                            )
                        )
                        tool_call_shown = True
                    if tool.function.arguments:
                        tool_calls[tool.index]["arguments"] += tool.function.arguments
            
            if delta.content:
                yield StreamEvent(
                    type=StreamEventType.TEXT_DELTA,
                    text_delta=TextDelta(content=delta.content)
                )
                
            if choice.finish_reason:
                finish_reason= choice.finish_reason
            
            if hasattr(chunk, "usage") and chunk.usage:
                usage = TokenUsage(
                    prompt_tokens=chunk.usage.prompt_tokens,
                    completion_tokens=chunk.usage.completion_tokens,
                    total_tokens=chunk.usage.total_tokens,
                    cached_tokens=chunk.usage.prompt_tokens_details.cached_tokens,
                )
                     
        if finish_reason == "tool_calls" and tool_calls:
            for idx, tc in tool_calls.items():
                yield StreamEvent(
                    type=StreamEventType.TOOL_CALL_COMPLETE,
                    tool_call=ToolCall(
                        call_id=tc['id'],
                        name=tc['name'],
                        arguments=self.parse_tool_call_args(tc['arguments'])
                    )
                )

        yield StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            finish_reason=finish_reason,
            usage=usage
        )

    async def _non_stream_response(self, client: AsyncOpenAI, kwargs: dict[str, Any]) -> StreamEvent:
        
        response = await client.chat.completions.create(**kwargs)
        token_usage = response.usage
        choice = response.choices[0]
        message = choice.message
        
        text_delta = None
        if message.content:
            text_delta = TextDelta(content=message.content)
            
        usage = None
        if token_usage:
            usage = TokenUsage(
                prompt_tokens= token_usage.prompt_tokens,
                completion_tokens= token_usage.completion_tokens,
                total_tokens= token_usage.total_tokens,
                cached_tokens= token_usage.prompt_tokens_details.cached_tokens
            )
        
        return StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            text_delta=text_delta,
            usage= usage    
        )
    

"""The only place that talks to a model provider.

Nodes depend on the `ChatModel` protocol below, not on a vendor SDK. That keeps the
graph testable without an API key (tests pass a stub) and keeps retry behaviour in
one place instead of scattered through the nodes.
"""

from __future__ import annotations

import json
import time
from typing import Any, Protocol, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

Schema = TypeVar("Schema", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class ChatModel(Protocol):
    def structured(self, schema: type[Schema], system: str, user: str, retries: int = 2) -> Schema: ...

    def decide_tool_calls(self, messages: list[BaseMessage], tools: list[BaseTool]) -> AIMessage: ...


class OpenAIChat:
    """ChatOpenAI behind two methods: structured output, and tool-calling decisions."""

    def __init__(self, model: str, api_key: str | None = None, temperature: float = 0.0):
        from langchain_openai import ChatOpenAI

        self.model = model
        self._chat = ChatOpenAI(model=model, temperature=temperature, api_key=api_key)

    def structured(self, schema: type[Schema], system: str, user: str, retries: int = 2) -> Schema:
        runnable = self._chat.with_structured_output(schema)
        messages: list[BaseMessage] = [SystemMessage(content=system), HumanMessage(content=user)]
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                result = runnable.invoke(messages)
                if isinstance(result, schema):
                    return result
                return schema.model_validate(result)
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                # Malformed output: tell the model exactly what was wrong and try once more.
                last_error = exc
                messages = messages + [
                    HumanMessage(
                        content=(
                            "Your previous reply did not match the required schema: "
                            f"{exc}. Reply again with only the JSON object, no prose."
                        )
                    )
                ]
                time.sleep(0.5 * (attempt + 1))
            except Exception as exc:  # network, rate limit, provider error
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
        raise LLMError(f"structured output failed for {schema.__name__}: {last_error}")

    def decide_tool_calls(self, messages: list[BaseMessage], tools: list[BaseTool]) -> AIMessage:
        bound = self._chat.bind_tools(tools) if tools else self._chat
        reply = bound.invoke(messages)
        if not isinstance(reply, AIMessage):
            reply = AIMessage(content=str(reply))
        return reply


class StubChat:
    """Deterministic stand-in used by the test suite. Not used by the CLI.

    `answers` maps a schema class name to a JSON-able dict (or a callable taking the
    user prompt). `tool_script` is the list of AIMessages to return in order.
    """

    def __init__(self, answers: dict[str, Any], tool_script: list[AIMessage] | None = None):
        self.answers = answers
        self.tool_script = list(tool_script or [])
        self.prompts: list[str] = []

    def structured(self, schema: type[Schema], system: str, user: str, retries: int = 2) -> Schema:
        self.prompts.append(user)
        answer = self.answers.get(schema.__name__)
        if answer is None:
            raise LLMError(f"StubChat has no answer for {schema.__name__}")
        if callable(answer):
            answer = answer(user)
        return schema.model_validate(answer)

    def decide_tool_calls(self, messages: list[BaseMessage], tools: list[BaseTool]) -> AIMessage:
        if self.tool_script:
            return self.tool_script.pop(0)
        return AIMessage(content="", tool_calls=[])

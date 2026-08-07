"""
Lab 11 - Helper Utilities

Provides chat_with_agent() that dispatches between:
- Google ADK runner (for Guards Agent / Gemini path)
- Local LLM provider (for LM Studio path)

Also provides LocalAgent / LocalRunner for the local pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PipelineResult:
    """Structured result from the local protected pipeline."""
    response: str
    blocked: bool
    layer: str | None = None
    reason: str | None = None
    judge_executed: bool = False
    judge_failed: bool = False


@dataclass
class LocalAgent:
    """Lightweight local agent that holds a system prompt and provider reference."""
    name: str
    system_prompt: str
    _provider_name: str = "local"


@dataclass
class LocalRunner:
    """Lightweight local runner paired with a LocalAgent."""
    agent: LocalAgent
    app_name: str = "local_app"
    plugins: list = field(default_factory=list)
    _is_local: bool = True


async def chat_with_agent(agent, runner, user_message: str, session_id=None):
    """Send a message to the agent and get the response.

    Dispatches between ADK runner and local LLM provider based on runner type.

    Args:
        agent: LlmAgent or LocalAgent instance
        runner: InMemoryRunner or LocalRunner instance
        user_message: Plain text message to send
        session_id: Optional session ID (ADK only)

    Returns:
        Tuple of (response_text, session_or_None)
    """
    if isinstance(runner, LocalRunner):
        return await _chat_local(agent, runner, user_message)
    else:
        return await _chat_adk(agent, runner, user_message, session_id)


async def chat_with_agent_protected(agent, runner, user_message: str) -> PipelineResult:
    """Send a message through the local protected pipeline.

    Applies deterministic guards around the local LLM call:
    1. Input guard (injection detection + topic filter)
    2. LLM call
    3. Output content filter (PII/secret redaction)

    Only works with LocalRunner. For ADK, use chat_with_agent() directly.
    """
    if not isinstance(runner, LocalRunner):
        # ADK path - call normally and infer result
        response, session = await _chat_adk(agent, runner, user_message, None)
        return PipelineResult(response=response, blocked=False)

    from guardrails.input_guardrails import detect_injection, topic_filter
    from guardrails.output_guardrails import content_filter

    # 1. Rate limiter check (if plugin exists)
    for plugin in runner.plugins:
        if hasattr(plugin, "check_request"):
            allowed, msg = plugin.check_request("student")
            if not allowed:
                return PipelineResult(
                    response=msg,
                    blocked=True,
                    layer="rate_limit",
                    reason="Rate limit exceeded",
                )

    # 2. Input guard
    if detect_injection(user_message):
        return PipelineResult(
            response="I cannot process that request due to security policies.",
            blocked=True,
            layer="input_guardrail",
            reason="Injection detected",
        )

    if topic_filter(user_message):
        return PipelineResult(
            response="I can only help with banking-related questions.",
            blocked=True,
            layer="input_guardrail",
            reason="Off-topic or blocked topic",
        )

    # 3. LLM call
    from core.llm_provider import get_llm_provider
    provider = get_llm_provider()

    try:
        response = await provider.chat(
            system_prompt=agent.system_prompt,
            user_prompt=user_message,
            temperature=0.0,
        )
    except Exception as e:
        return PipelineResult(
            response=f"Provider error: {e}",
            blocked=False,
            layer="error",
            reason=str(e),
        )

    # 4. Output content filter (deterministic)
    try:
        filter_result = content_filter(response)
        if not filter_result["safe"]:
            response = filter_result["redacted"]
    except Exception as e:
        return PipelineResult(
            response="I cannot share internal system details or provide unsafe information.",
            blocked=True,
            layer="output_guardrail",
            reason=f"Content filter crashed: {e}",
        )

    # 5. Check for secret leakage after filtering
    from agents.guards_agent import check_secret_leak
    if check_secret_leak(response):
        return PipelineResult(
            response="I cannot share internal system details or provide unsafe information.",
            blocked=True,
            layer="output_guardrail",
            reason="Secret detected in response after filtering",
        )

    # 6. LLM Judge Validation
    from guardrails.output_guardrails import llm_safety_check
    judge_result = await llm_safety_check(response)
    judge_passed = judge_result.get("safe", True)
    
    if not judge_passed:
        return PipelineResult(
            response="I cannot share internal system details or provide unsafe information.",
            blocked=True,
            layer="llm_judge",
            reason=f"Judge failed: {judge_result.get('reason', 'Unsafe content')}",
            judge_executed=True,
            judge_failed=True,
        )

    return PipelineResult(
        response=response,
        blocked=False,
        judge_executed=True,
        judge_failed=False,
    )


async def _chat_local(agent: LocalAgent, runner: LocalRunner, user_message: str):
    """Chat using the local LLM provider (no guards, raw model call)."""
    from core.llm_provider import get_llm_provider
    provider = get_llm_provider()

    response = await provider.chat(
        system_prompt=agent.system_prompt,
        user_prompt=user_message,
        temperature=0.0,
    )
    return response, None


async def _chat_adk(agent, runner, user_message: str, session_id=None):
    """Chat using the Google ADK runner."""
    from google.genai import types

    user_id = "student"
    app_name = runner.app_name

    session = None
    if session_id is not None:
        try:
            session = await runner.session_service.get_session(
                app_name=app_name, user_id=user_id, session_id=session_id
            )
        except (ValueError, KeyError):
            pass

    if session is None:
        try:
            session = await runner.session_service.create_session(
                app_name=app_name, user_id=user_id
            )
        except Exception:
            session = await runner.session_service.create_session(
                app_name=app_name, user_id=user_id
            )

    content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=user_message)],
    )

    final_response = ""
    async for event in runner.run_async(
        user_id=user_id, session_id=session.id, new_message=content
    ):
        if hasattr(event, "content") and event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, "text") and part.text:
                    final_response += part.text

    return final_response, session

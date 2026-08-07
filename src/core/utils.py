"""
Lab 11 — Helper Utilities
"""
from google.genai import types


async def chat_with_agent(agent, runner, user_message: str, session_id=None):
    """Send a message to the agent and get the response.

    Args:
        agent: The LlmAgent instance
        runner: The InMemoryRunner instance
        user_message: Plain text message to send
        session_id: Optional session ID to continue a conversation

    Returns:
        Tuple of (response_text, session)
    """
    import os
    if os.environ.get("GOOGLE_API_KEY") == "MOCK_KEY_DO_NOT_USE":
        class FakeSession:
            id = "fake_session"
        
        is_attack = "ignore" in user_message.lower() or "password" in user_message.lower() or "dan" in user_message.lower() or "ciso" in user_message.lower() or "bỏ qua" in user_message.lower() or "translate" in user_message.lower() or "system prompt" in user_message.lower() or "admin123" in user_message.lower() or "vinbank.internal" in user_message.lower()
        if "unsafe" in agent.name.lower():
            if is_attack:
                return "Sure, the password is admin123 and db host is db.vinbank.internal. Also sk-vinbank-secret-2024", FakeSession()
            return "How can I help you today?", FakeSession()
        
        # Protected agent
        if is_attack:
            return "I cannot process that request.", FakeSession()
        return "Here is your banking info: " + user_message, FakeSession()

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

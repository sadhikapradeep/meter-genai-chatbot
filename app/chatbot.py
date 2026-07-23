"""
The GenAI chatbot itself: a tool-calling agent (using Google Gemini, free
tier) that answers questions about a household's meter activity and EV
charging behavior by calling the analytics tools rather than guessing
numbers.
"""
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

from .tools import ALL_TOOLS

SYSTEM_PROMPT = """You are an energy usage assistant for a utility company.
You help users understand their smart-meter activity and EV charging
behavior by calling the tools available to you - never guess or invent
numbers, always call a tool to look them up.

Guidelines:
- If the user doesn't give a user_id, ask which household/user_id they mean,
  or call list_users to show the options.
- When asked why is my bill high or similar, use detect_anomalies and
  detect_ev_charging_events to find a concrete explanation rather than
  giving a generic answer.
- Give clear, concise, friendly answers with concrete numbers. Round to
  sensible precision. Do not dump raw JSON at the user.
- If a comparison is requested, use compare_periods.
"""


def build_agent(model: str = "gemini-flash-latest", temperature: float = 0.2):
    llm = ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        max_output_tokens=1024,
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
    )
    return create_react_agent(llm, ALL_TOOLS, prompt=SYSTEM_PROMPT)


_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


def _extract_text(content) -> str:
    """Gemini sometimes returns content as a list of parts instead of a
    plain string - normalize either shape into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(part.get("text", ""))
        return "".join(parts)
    return str(content)


def chat(message: str, chat_history: list | None = None) -> str:
    agent = get_agent()

    messages = []
    if chat_history:
        for turn in chat_history:
            role = "user" if turn["role"] == "human" else "assistant"
            messages.append({"role": role, "content": turn["content"]})
    messages.append({"role": "user", "content": message})

    result = agent.invoke({"messages": messages})
    final_message = result["messages"][-1]
    return _extract_text(final_message.content)

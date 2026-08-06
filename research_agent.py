import os
import streamlit as st
from anthropic import Anthropic
from dotenv import load_dotenv

# Load environment variables from a .env file in the project root.
# This keeps the API key out of source code.
load_dotenv()

# Read the Anthropic API key from the environment.
api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    raise ValueError("ANTHROPIC_API_KEY is missing. Add it to your .env file.")

# Create the Anthropic client used for all chat requests.
client = Anthropic(api_key=api_key)

# Claude model and response settings.
MODEL = "claude-sonnet-5"
MAX_TOKENS = 1024

# Anthropic's built-in web search tool. Claude decides when to search.
# max_uses caps how many searches can run for a single user message.
WEB_SEARCH_TOOL = {
    "type": "web_search_20250305",
    "name": "web_search",
    "max_uses": 5,
}

# Steers Claude to search the web for current info and answer directly otherwise.
SYSTEM_PROMPT = """You are a helpful research assistant with access to web search.

When the user asks about current events, recent news, live data, prices, statistics,
or anything that may have changed since your training data, search the web first and
give an up-to-date answer with sources.

For general knowledge, coding help, brainstorming, or casual conversation, answer
directly without searching.

When you use web search results, cite your sources clearly."""

st.set_page_config(page_title="AI Research Agent" , page_icon= "🔍")
st.title("🔍 AI Research Agent")
st.caption("Ask me anything :), I'll search the web for latest information")

if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

def extract_assistant_text(response) -> str:
    """Return the assistant's visible reply, skipping thinking blocks."""
    return "".join(block.text for block in response.content if block.type == "text")


def count_web_searches(response) -> int:
    """Count how many web searches ran during this response."""
    server_tool_use = getattr(response.usage, "server_tool_use", None)
    if server_tool_use is None:
        return 0
    return getattr(server_tool_use, "web_search_requests", 0) or 0


def extract_resources(response) -> list[dict]:
    """Collect unique source links from web search citations."""
    seen_urls = set()
    sources = []

    for block in response.content:
        if block.type != "text" or not block.citations:
            continue

        for citation in block.citations:
            url = getattr(citation, "url", None)
            title = getattr(citation, "title", None)
            if not url or url in seen_urls:
                continue

            seen_urls.add(url)
            sources.append({"url": url, "title": title or url})

    return sources


def get_claude_response(messages: list[dict]):
    """
    Send messages to Claude with web search enabled.

    Long searches may pause mid-turn; keep sending the partial assistant
    message back until Claude finishes the reply.
    """
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=messages,
        tools=[WEB_SEARCH_TOOL],
    )

    while response.stop_reason == "pause_turn":
        messages = messages + [{"role": "assistant", "content": response.content}]
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=messages,
            tools=[WEB_SEARCH_TOOL],
        )

    return response

# Display all previous messages in the conversation
for message in st.session_state.conversation_history:
    if message["role"] == "user":
        with st.chat_message("user"):
            st.write(message["content"])
    elif message["role"] == "assistant":
        with st.chat_message("assistant"):
            text = "".join(
                block.text for block in message["content"] if block.type == "text"
            )
            st.write(text)

# Input box at the bottom of the page
user_message = st.chat_input("Ask me anything...")

if user_message:
    st.session_state.conversation_history.append(
        {"role": "user", "content": user_message}
    )

    with st.chat_message("user"):
        st.write(user_message)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = get_claude_response(st.session_state.conversation_history)

        assistant_message = extract_assistant_text(response)
        sources = extract_resources(response)

        st.write(assistant_message)

        if sources:
            st.markdown("**Sources:**")
            for source in sources:
                st.markdown(f"- [{source['title']}]({source['url']})")

    st.session_state.conversation_history.append(
        {"role": "assistant", "content": response.content}
    )

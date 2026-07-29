import os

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

# Store the full conversation so Claude can see earlier turns.
conversation_history: list[dict] = []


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


print("Research Agent chat started.")
print("I can search the web for up-to-date answers. Type 'quit' to exit.\n")

# Main chat loop: read user input, call Claude, print the reply, repeat.
while True:
    user_message = input("You: ").strip()

    # Exit when the user types 'quit' (case-insensitive).
    if user_message.lower() == "quit":
        print("Goodbye!")
        break

    # Skip empty messages instead of sending them to the API.
    if not user_message:
        continue

    # Add the latest user message to the shared conversation history.
    conversation_history.append({"role": "user", "content": user_message})

    print("Thinking...")
    response = get_claude_response(conversation_history)

    search_count = count_web_searches(response)
    resources = extract_resources(response)
    if search_count:
        print(f"Searched the web ({search_count} search{'es' if search_count != 1 else ''}).")

    assistant_message = extract_assistant_text(response)

    # Save the full assistant turn so later messages keep search context.
    conversation_history.append({"role": "assistant", "content": response.content})

    print(f"\nClaude: {assistant_message}\n")
    if resources:
        print("Sources:")
        for resource in resources:
            print(f"- {resource['title']}: {resource['url']}")
        print()

import os
import json
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

response = client.messages.create(
    model="claude-sonnet-5",
    max_tokens=1024,
    messages=[{"role": "user", "content": "What's a major AI news story from this week?"}],
    tools=[{"type": "web_search_20250305", "name": "web_search"}]
)

for i, block in enumerate(response.content):
    print(f"--- Block {i} ---")
    print(f"Type: {block.type}")
    print(block.model_dump_json(indent=2))
    print()
import json
import os
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

ENV_FILE = Path(__file__).with_name(".env")


def get_date() -> str:
    return date.today().isoformat()


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_date",
            "description": "Get the current local date in YYYY-MM-DD format.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]
TOOL_MAP = {"get_date": get_date}


def run_turn(client: OpenAI, messages: list) -> str:
    for _ in range(10):
        response = client.chat.completions.create(
            model="deepseek-flash",
            messages=messages,
            tools=TOOLS,
            stream=False,
            reasoning_effort="high",
            extra_body={"thinking": {"type": "enabled"}},
        )
        message = response.choices[0].message
        # Keep the entire message, including DeepSeek's reasoning_content.
        messages.append(message)
        if not message.tool_calls:
            return message.content or ""

        for call in message.tool_calls:
            try:
                function = TOOL_MAP[call.function.name]
                arguments = json.loads(call.function.arguments)
                result = function(**arguments)
                content = json.dumps({"result": result})
            except (KeyError, TypeError, ValueError) as error:
                content = json.dumps({"error": str(error)})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})

    raise RuntimeError("Too many tool calls.")


def get_api_key() -> str:
    load_dotenv(ENV_FILE, override=False)
    return os.environ.get("DEEPSEEK_API_KEY", "").strip()


def main() -> int:
    try:
        api_key = get_api_key()
    except OSError as error:
        print(f"Could not read .env: {error}", file=sys.stderr)
        return 1
    if not api_key:
        print("Set DEEPSEEK_API_KEY in .env before starting the chat.", file=sys.stderr)
        return 1

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    messages = [{"role": "system", "content": "You are a helpful assistant"}]
    print("DeepSeek chat. Type 'exit' or 'quit' to leave.")

    try:
        while True:
            prompt = input("You: ").strip()
            if prompt.lower() in {"exit", "quit"}:
                break
            if not prompt:
                continue

            messages.append({"role": "user", "content": prompt})
            checkpoint = len(messages) - 1
            try:
                answer = run_turn(client, messages)
            except (OpenAIError, RuntimeError) as error:
                del messages[checkpoint:]
                print(f"Request error: {error}", file=sys.stderr)
                continue

            print(f"Assistant: {answer}")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        client.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

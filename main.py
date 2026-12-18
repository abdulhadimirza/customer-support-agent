import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

ENV_FILE = Path(__file__).with_name(".env")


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
            try:
                response = client.chat.completions.create(
                    model="deepseek-flash",
                    messages=messages,
                    stream=False,
                    reasoning_effort="high",
                    extra_body={"thinking": {"type": "enabled"}},
                )
                answer = response.choices[0].message.content or ""
            except OpenAIError as error:
                messages.pop()
                print(f"API error: {error}", file=sys.stderr)
                continue

            messages.append({"role": "assistant", "content": answer})
            print(f"Assistant: {answer}")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        client.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

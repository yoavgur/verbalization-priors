"""Calls to Gemini, which serves as the judge, the text monitor, and the writer of synthetic data."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

MODEL = "gemini-3.8-flash"


def ask(prompts, parse=lambda text: text, as_json=False, workers=16, attempts=5):
    """The parsed reply to each prompt, or None if no attempt gave a reply that parse accepts."""
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = {"response_mime_type": "application/json"} if as_json else None

    def ask_one(prompt):
        for attempt in range(attempts):
            try:
                reply = client.models.generate_content(model=MODEL, contents=prompt, config=config)
                parsed = parse(reply.text or "")
                if parsed is not None:
                    return parsed
            except genai.errors.APIError as error:
                print(f"Gemini error: {error}")
                time.sleep(2 ** attempt)
        return None

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(ask_one, prompts))


def parse_json(text):
    """The outermost JSON object in a reply, or None."""
    try:
        return json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        return None

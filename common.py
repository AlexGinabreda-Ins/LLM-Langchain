import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage, SystemMessage

MODEL_NAME = "gpt-6-luna"
MAX_MEMORY_TURNS = 4


def create_model():
    """Load the API key from .env and initialize the LangChain chat model."""
    load_dotenv(Path(__file__).with_name(".env"))
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Missing OPENAI_API_KEY in the .env file.")

    return init_chat_model(
        model=MODEL_NAME,
        model_provider="openai",
        use_responses_api=True,
        max_tokens=512,
    )


class TokenTracker:
    """Simple accumulator for input, output, and reasoning tokens."""

    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.calls = 0

    def record(self, response):
        self.calls += 1
        meta = getattr(response, "usage_metadata", None)
        if not meta:
            return

        self.input_tokens += meta.get("input_tokens", 0)
        self.output_tokens += meta.get("output_tokens", 0)

        output_details = meta.get("output_token_details") or {}
        if "reasoning" in output_details and output_details["reasoning"] is not None:
            self.reasoning_tokens += output_details["reasoning"]

    def merge(self, other):
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.calls += other.calls

    @property
    def total_tokens(self):
        # Reasoning tokens are already included in output_tokens by the OpenAI API
        return self.input_tokens + self.output_tokens

    def __str__(self):
        return (
            f"input_tokens={self.input_tokens} | "
            f"output_tokens={self.output_tokens} | "
            f"reasoning_tokens={self.reasoning_tokens} | "
            f"total_tokens={self.total_tokens} | "
            f"calls={self.calls}"
        )


def call_model(model, tracker, system_prompt, user_text, history=None):
    messages = [SystemMessage(content=system_prompt)]
    if history:
        messages.extend(history)
    messages.append(HumanMessage(content=user_text))

    response = model.invoke(messages)
    tracker.record(response)
    return response.text.strip()


def update_memory(history, user_text, assistant_text):
    history.append(HumanMessage(content=user_text))
    history.append(AIMessage(content=assistant_text))

    # Keep only the latest turns so context length does not grow unbounded
    max_messages = MAX_MEMORY_TURNS * 2
    if len(history) > max_messages:
        del history[:-max_messages]

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Iterable, Literal

from dotenv import load_dotenv
from langsmith import traceable
from langsmith.wrappers import wrap_anthropic, wrap_openai

Provider = Literal["local", "openai", "anthropic"]


@dataclass(frozen=True)
class Example:
    question: str
    expected_keywords: tuple[str, ...]


KNOWLEDGE_BASE: dict[str, str] = {
    "langsmith": "LangSmith helps you debug, test, and monitor LLM applications.",
    "tracing": "Tracing captures each step of your app and shows nested runs.",
    "evaluation": "Evaluation helps you measure quality over test examples.",
    "monitoring": "Monitoring tracks production behavior and alerts on regressions.",
}

EVAL_SET: tuple[Example, ...] = (
    Example(
        question="What is LangSmith used for?",
        expected_keywords=("debug", "monitor", "test"),
    ),
    Example(
        question="Why is tracing helpful in LLM apps?",
        expected_keywords=("step", "nested", "run"),
    ),
    Example(
        question="What does evaluation do?",
        expected_keywords=("measure", "quality", "test"),
    ),
)


@traceable(name="retrieve_context")
def retrieve_context(question: str) -> str:
    lower_q = question.lower()
    matches = [
        text for keyword, text in KNOWLEDGE_BASE.items() if keyword in lower_q
    ]
    if matches:
        return " ".join(matches)
    return "LangSmith supports tracing, testing, monitoring, and evaluation workflows."


@traceable(name="compose_answer")
def compose_answer(question: str, context: str) -> str:
    return (
        f"Question: {question}\n"
        "Answer: Based on available context, "
        f"{context}"
    )


def _build_llm_messages(question: str, context: str) -> tuple[str, str]:
    system_prompt = (
        "You are a concise assistant. Use only the provided context when possible."
    )
    user_prompt = (
        f"Question: {question}\n"
        f"Context: {context}\n"
        "Answer in 2-3 sentences."
    )
    return system_prompt, user_prompt


@traceable(name="call_openai_model")
def call_openai_model(question: str, context: str) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "OpenAI package is not installed. Run: pip install -e '.[models]'"
        ) from exc

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    system_prompt, user_prompt = _build_llm_messages(question, context)

    client = wrap_openai(OpenAI(api_key=api_key))
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    usage = getattr(response, "usage", None)
    usage_line = ""
    if usage is not None:
        usage_line = (
            "\n[openai usage] "
            f"prompt={getattr(usage, 'prompt_tokens', 'n/a')} "
            f"completion={getattr(usage, 'completion_tokens', 'n/a')} "
            f"total={getattr(usage, 'total_tokens', 'n/a')}"
        )

    content = response.choices[0].message.content or ""
    return f"{content}{usage_line}".strip()


@traceable(name="call_anthropic_model")
def call_anthropic_model(question: str, context: str) -> str:
    try:
        from anthropic import Anthropic
    except ImportError as exc:
        raise RuntimeError(
            "Anthropic package is not installed. Run: pip install -e '.[models]'"
        ) from exc

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
    system_prompt, user_prompt = _build_llm_messages(question, context)

    client = wrap_anthropic(Anthropic(api_key=api_key))
    response = client.messages.create(
        model=model,
        max_tokens=220,
        temperature=0,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )

    text_chunks = [
        block.text
        for block in response.content
        if getattr(block, "type", "") == "text"
    ]
    usage = getattr(response, "usage", None)
    usage_line = ""
    if usage is not None:
        usage_line = (
            "\n[anthropic usage] "
            f"input={getattr(usage, 'input_tokens', 'n/a')} "
            f"output={getattr(usage, 'output_tokens', 'n/a')}"
        )

    content = "\n".join(text_chunks).strip()
    return f"{content}{usage_line}".strip()


@traceable(name="answer_question")
def answer_question(question: str, provider: Provider = "local") -> str:
    context = retrieve_context(question)
    if provider == "openai":
        return call_openai_model(question, context)
    if provider == "anthropic":
        return call_anthropic_model(question, context)
    return compose_answer(question, context)


@traceable(name="score_answer")
def score_answer(answer: str, expected_keywords: Iterable[str]) -> float:
    answer_lower = answer.lower()
    keys = list(expected_keywords)
    hits = sum(1 for keyword in keys if keyword in answer_lower)
    return round(hits / max(len(keys), 1), 2)


@traceable(name="run_local_evaluation")
def run_local_evaluation(provider: Provider = "local") -> None:
    print("Running local evaluation set...\n")
    total_score = 0.0

    for i, example in enumerate(EVAL_SET, start=1):
        prediction = answer_question(example.question, provider=provider)
        score = score_answer(prediction, example.expected_keywords)
        total_score += score

        print(f"[{i}] {example.question}")
        print(f"Score: {score}")
        print(f"Prediction: {prediction}\n")

    avg = round(total_score / len(EVAL_SET), 2)
    print(f"Average score across {len(EVAL_SET)} examples: {avg}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LangSmith demo CLI app")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", help="Run one traced question")
    ask_parser.add_argument("question", type=str, help="Question to ask the demo app")
    ask_parser.add_argument(
        "--provider",
        choices=["local", "openai", "anthropic"],
        default="local",
        help="Which answer provider to use",
    )

    eval_parser = subparsers.add_parser(
        "eval",
        help="Run a traced local evaluation loop",
    )
    eval_parser.add_argument(
        "--provider",
        choices=["local", "openai", "anthropic"],
        default="local",
        help="Which answer provider to use",
    )

    return parser.parse_args()


def print_env_hint(provider: Provider) -> None:
    if os.getenv("LANGSMITH_TRACING", "").lower() != "true":
        print(
            "LANGSMITH_TRACING is not set to true. "
            "The app still runs, but traces will not be sent to LangSmith."
        )

    if not os.getenv("LANGSMITH_API_KEY"):
        print(
            "LANGSMITH_API_KEY is not set. "
            "Set it to view traces in your LangSmith workspace."
        )

    if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set for provider=openai.")

    if provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set for provider=anthropic.")


def main() -> None:
    load_dotenv()
    args = parse_args()
    provider: Provider = args.provider
    print_env_hint(provider)

    try:
        if args.command == "ask":
            print(answer_question(args.question, provider=provider))
        elif args.command == "eval":
            run_local_evaluation(provider=provider)
    except RuntimeError as err:
        print(f"Error: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()

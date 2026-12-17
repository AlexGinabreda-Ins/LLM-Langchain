import argparse
from concurrent.futures import ThreadPoolExecutor

from langchain.messages import HumanMessage, SystemMessage

from common import TokenTracker, call_model, create_model


def chaining(model, tracker):
    text = (
        "LLMs are AI systems trained on large amounts of text. "
        "They can generate text, translate languages, and answer questions."
    )
    summary = call_model(model, tracker, "Summarize the text in a single sentence.", text)
    translation = call_model(
        model,
        tracker,
        "Translate the following sentence into French. Return only the translation.",
        summary,
    )
    return translation


def routing(model, tracker):
    query = "What is the weather like in Paris?"
    category = call_model(
        model,
        tracker,
        "Classify the query. Return only one word: weather, science, or unknown.",
        query,
    ).lower()

    route_prompts = {
        "weather": "Answer the weather query while clearly stating you do not have real-time data.",
        "science": "Explain the scientific concept clearly and simply.",
        "unknown": "Ask the user to rephrase the question toward weather or science.",
    }
    instruction = route_prompts.get(category, route_prompts["unknown"])
    return call_model(model, tracker, instruction, query)


def parallelization(model, tracker):
    topic = "a friendly robot exploring a jungle"
    styles = ["adventurous", "funny", "mysterious"]

    def generate_idea(style):
        messages = [
            SystemMessage(content=f"Write a {style} story idea in at most 40 words."),
            HumanMessage(content=topic),
        ]
        return model.invoke(messages)

    ideas = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(generate_idea, style) for style in styles]
        for future in futures:
            resp = future.result()
            tracker.record(resp)
            ideas.append(resp.text.strip())

    return call_model(
        model,
        tracker,
        "Combine these three story ideas into a single coherent paragraph.",
        "\n".join(ideas),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LangChain adaptation of the 3 article workflow patterns")
    parser.add_argument(
        "pattern",
        choices=["chaining", "routing", "parallelization"],
        nargs="?",
        default="chaining",
    )
    args = parser.parse_args()

    model = create_model()
    tracker = TokenTracker()

    if args.pattern == "chaining":
        print(chaining(model, tracker))
    elif args.pattern == "routing":
        print(routing(model, tracker))
    else:
        print(parallelization(model, tracker))

    print(f"\n[Tokens] {tracker}")

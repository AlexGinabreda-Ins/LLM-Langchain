from concurrent.futures import ThreadPoolExecutor

from langchain.messages import HumanMessage, SystemMessage

from common import TokenTracker, call_model, create_model


def review_study_plan(model, plan, tracker):
    parallel_prompts = [
        "Review the time allocation and breaks in this study plan. Keep it brief.",
        "Review the study techniques proposed in this study plan. Keep it brief.",
    ]

    def run_review(instruction):
        messages = [
            SystemMessage(content=instruction),
            HumanMessage(content=plan),
        ]
        return model.invoke(messages)

    reviews = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run_review, prompt) for prompt in parallel_prompts]
        for future in futures:
            resp = future.result()
            tracker.record(resp)
            reviews.append(resp.text.strip())

    # Final aggregation combining both parallel reviews
    return call_model(
        model,
        tracker,
        "Combine these two reviews into 3 concrete improvement suggestions.",
        "\n\n".join(reviews),
    )


def main():
    model = create_model()
    tracker = TokenTracker()

    print("Study Plan Reviewer (Parallelization)")
    plan = input("Briefly describe your study plan:\n> ").strip()
    if not plan:
        print("No study plan provided.")
        return

    suggestions = review_study_plan(model, plan, tracker)
    print("\n--- Recommendations ---")
    print(suggestions)
    print(f"\n[Tokens] {tracker}")


if __name__ == "__main__":
    main()

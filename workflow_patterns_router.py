from common import TokenTracker, call_model, create_model

TUTORS = {
    "programming": (
        "You are a programming tutor. Explain the concept clearly "
        "and include a short code example."
    ),
    "math": (
        "You are a math tutor. Give a brief step-by-step explanation "
        "and verify the final result."
    ),
    "general": (
        "You are a general study tutor. Answer clearly and ask for more details "
        "if context is missing."
    ),
}


def classify_query(model, text, tracker, history=None):
    category = call_model(
        model,
        tracker,
        "Classify the student's question. Return only one label: "
        "programming, math, or general. No extra text.",
        text,
        history,
    )
    category = category.strip().lower()
    if category not in TUTORS:
        return "general"
    return category


def answer_question(model, text, tracker):
    category = classify_query(model, text, tracker)
    answer = call_model(model, tracker, TUTORS[category], text)
    return f"Assigned tutor: {category}\n\n{answer}"


def main():
    model = create_model()
    tracker = TokenTracker()

    print("Subject Tutor (Routing)")
    query = input("Enter your question (programming, math, or another subject):\n> ").strip()
    if not query:
        print("No question provided.")
        return

    print("\n" + answer_question(model, query, tracker))
    print(f"\n[Tokens] {tracker}")


if __name__ == "__main__":
    main()

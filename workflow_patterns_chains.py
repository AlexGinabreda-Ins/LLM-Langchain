from common import TokenTracker, call_model, create_model


def generate_review_questions(model, notes, tracker):
    # Step 1: extract the main concepts from the study notes
    concepts = call_model(
        model,
        tracker,
        "Extract the 3 most important key concepts from these study notes.",
        notes,
    )
    # Step 2: use the extracted concepts to create short review questions
    questions = call_model(
        model,
        tracker,
        "Based on these concepts, create 3 short review questions with brief answers.",
        concepts,
    )
    return questions


def main():
    model = create_model()
    tracker = TokenTracker()

    print("Review Question Generator (Prompt Chaining)")
    notes = input("Paste your study notes or topic:\n> ").strip()
    if not notes:
        print("No text provided.")
        return

    result = generate_review_questions(model, notes, tracker)
    print("\n--- Review Questions ---")
    print(result)
    print(f"\n[Tokens] {tracker}")


if __name__ == "__main__":
    main()

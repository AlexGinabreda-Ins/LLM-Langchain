from common import TokenTracker, call_model, create_model, update_memory
from workflow_patterns_router import TUTORS, classify_query


def process_study_turn(model, query, history, turn_tracker):
    # 1. Routing: classify the subject using recent conversation history
    category = classify_query(model, query, turn_tracker, history)

    # 2. Generate explanation using the selected specialist tutor
    explanation = call_model(
        model,
        turn_tracker,
        TUTORS[category] + " Keep the explanation under 90 words.",
        query,
        history,
    )

    # 3. Prompt Chaining: create a short practice exercise based on the explanation
    exercise = call_model(
        model,
        turn_tracker,
        "Based on this explanation, create one short practice exercise with a brief solution.",
        explanation,
    )

    final_reply = f"Tutor ({category}):\n\n{explanation}\n\nPractice Exercise:\n{exercise}"
    update_memory(history, query, final_reply)
    return final_reply


def main():
    model = create_model()
    session_tracker = TokenTracker()
    history = []

    print("Study Assistant (Routing + Prompt Chaining)")
    print("Commands: 'exit' to quit, '/clear' to reset memory.")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue
        if user_input.lower() == "exit":
            break
        if user_input == "/clear":
            history.clear()
            print("Memory cleared.")
            continue

        turn_tracker = TokenTracker()
        try:
            reply = process_study_turn(model, user_input, history, turn_tracker)
            print("\n" + reply)
        except Exception as e:
            print(f"Error processing query: {e}")
        finally:
            session_tracker.merge(turn_tracker)
            print(f"\n[Turn tokens]    {turn_tracker}")
            print(f"[Session tokens] {session_tracker}")


if __name__ == "__main__":
    main()

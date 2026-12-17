from common import TokenTracker, call_model, create_model, update_memory


def main():
    model = create_model()
    tracker = TokenTracker()
    memory = []

    print("Console Chatbot (type 'exit' to quit or '/clear' to reset memory)")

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
            memory.clear()
            print("Memory cleared.")
            continue

        try:
            reply = call_model(
                model,
                tracker,
                "You are a helpful and concise assistant.",
                user_input,
                memory,
            )
            update_memory(memory, user_input, reply)
            print(f"\nBot: {reply}")
            print(f"[Session tokens] {tracker}")
        except Exception as e:
            print(f"Error calling the model: {e}")


if __name__ == "__main__":
    main()

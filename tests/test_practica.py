import unittest

from langchain.messages import AIMessage

from app import process_study_turn
from common import MAX_MEMORY_TURNS, TokenTracker, update_memory
from workflow_patterns_chains import generate_review_questions
from workflow_patterns_parallelization import review_study_plan
from workflow_patterns_router import answer_question


def fake_response(text, input_t=10, output_t=8, reasoning_t=3):
    return AIMessage(
        content=text,
        usage_metadata={
            "input_tokens": input_t,
            "output_tokens": output_t,
            "total_tokens": input_t + output_t,
            "output_token_details": {"reasoning": reasoning_t},
        },
    )


class MockModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return fake_response(self.responses.pop(0))


class PracticeTests(unittest.TestCase):
    def test_token_tracker(self):
        tracker = TokenTracker()
        tracker.record(fake_response("hello", input_t=12, output_t=10, reasoning_t=4))
        tracker.record(fake_response("world", input_t=8, output_t=5, reasoning_t=0))

        self.assertEqual(tracker.input_tokens, 20)
        self.assertEqual(tracker.output_tokens, 15)
        self.assertEqual(tracker.reasoning_tokens, 4)
        self.assertEqual(tracker.total_tokens, 35)
        self.assertEqual(tracker.calls, 2)

    def test_chaining(self):
        model = MockModel(["key concepts", "generated questions"])
        tracker = TokenTracker()
        result = generate_review_questions(model, "sample study notes", tracker)

        self.assertEqual(result, "generated questions")
        self.assertEqual(model.calls[1][-1].content, "key concepts")
        self.assertEqual(tracker.calls, 2)

    def test_router_and_fallback(self):
        model_ok = MockModel(["math", "explanation"])
        res_ok = answer_question(model_ok, "what is a derivative?", TokenTracker())
        self.assertIn("math", res_ok)

        model_fallback = MockModel(["unknown_label", "general reply"])
        res_fb = answer_question(model_fallback, "hello", TokenTracker())
        self.assertIn("general", res_fb)

    def test_parallelization(self):
        model = MockModel(["time review", "techniques review", "3 improvements"])
        tracker = TokenTracker()
        result = review_study_plan(model, "I study 2 hours every day", tracker)

        self.assertEqual(result, "3 improvements")
        self.assertEqual(tracker.calls, 3)

    def test_combined_app_and_memory(self):
        model = MockModel(["programming", "Loops repeat code.", "Short exercise + solution"])
        history = []
        tracker = TokenTracker()

        reply = process_study_turn(model, "Explain for loops", history, tracker)
        self.assertIn("Tutor (programming)", reply)
        self.assertIn("Practice Exercise", reply)
        self.assertEqual(tracker.calls, 3)
        self.assertEqual(len(history), 2)

        # Verify memory window limit
        for i in range(MAX_MEMORY_TURNS + 2):
            update_memory(history, f"q{i}", f"a{i}")
        self.assertEqual(len(history), MAX_MEMORY_TURNS * 2)


if __name__ == "__main__":
    unittest.main()

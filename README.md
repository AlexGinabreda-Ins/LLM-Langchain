# Pt 2.1 — Introduction to LLM Applications with LangChain

Implementation of Practice 2.1 (LangChain chatbot, basic workflow patterns, token usage tracking, and combined Streamlit app) using `gpt-6-luna`.

## Project Structure

- `common.py`: model initialization (`init_chat_model`), `TokenTracker` class, and helper functions for calls and memory.
- `chatbot.py`: **Exercise 3** — console chatbot with list-based conversation memory.
- `main.py`: **Exercise 4** — LangChain adaptation of the 3 workflow patterns from the article (`chaining`, `routing`, `parallelization`).
- `workflow_patterns_chains.py`: **Exercise 5** — Prompt Chaining mini-app (review question generator from study notes).
- `workflow_patterns_router.py`: **Exercise 5** — Routing mini-app (subject tutor).
- `workflow_patterns_parallelization.py`: **Exercise 5** — Parallelization mini-app (study plan reviewer).
- `app.py`: **Exercise 6** — combined console app (Routing + Prompt Chaining + memory + global session token tracking).
- `gui_app.py`: **Exercise 6** — single-file Streamlit interface.
- `REPORT.md`: written report covering Parts I and II, token usage analysis, and references.
- `tests/test_practica.py`: basic unit tests using a mock model.

## Setup

Requirements: Python 3.13+ and `uv` (or a virtual environment with the dependencies in `pyproject.toml`).

```powershell
uv sync
```

Create a `.env` file at the project root with your OpenAI API key:

```env
OPENAI_API_KEY=your_api_key_here
```

## Running the Applications

```powershell
# Exercise 3: console chatbot
uv run python chatbot.py

# Exercise 4: article workflow examples
uv run python main.py chaining
uv run python main.py routing
uv run python main.py parallelization

# Exercise 5: mini applications
uv run python workflow_patterns_chains.py
uv run python workflow_patterns_router.py
uv run python workflow_patterns_parallelization.py

# Exercise 6: combined app (console and Streamlit)
uv run python app.py
uv run streamlit run gui_app.py
```

## Unit Tests

```powershell
uv run python -m unittest discover -s tests -v
```

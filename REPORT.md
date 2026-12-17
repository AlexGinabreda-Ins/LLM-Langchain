# Pt 2.1: Introduction to LLM Applications with LangChain

## 1. Identification of Team Members

- **Student:** Alex Ginabreda
- **Modality:** Individual
- **Date:** December 2026
- **Work distribution:** Since this is an individual submission, I completed the theoretical research, the implementation of all development tasks (Exercises 3 through 6), unit testing, and this report on my own.

---

## 2. Part I: Theoretical Foundations

### 2.1 Non-Reasoning, Reasoning Models, and Decision Models

**Main distinctions**

- **Non-reasoning models:** generate the final answer directly token by token without spending extra internal compute to plan out intermediate steps. They are generally faster and cheaper per request, and work very well when the task is direct and clearly specified.
- **Reasoning models:** allocate additional internal compute (reasoning tokens) before producing the visible answer so they can break down the problem, verify intermediate steps, or handle multi-step logic. This improves accuracy on harder tasks, at the cost of higher latency and higher output token usage. With the model used in this assignment (`gpt-6-luna`), this behavior is visible directly in `usage_metadata` through `output_token_details["reasoning"]`.
- **Decision models:** rather than being a separate model family, this describes a functional role inside an application whose job is to select a route, label, or next action. It can be implemented with simple rules, a traditional classifier, or an LLM prompted to return a restricted label (as in the *Routing* workflow pattern).

**Typical use cases**

- **Non-reasoning:** quick summarization, translation, straightforward extraction, simple classification, and general text generation with clear instructions.
- **Reasoning:** math and algorithmic problem solving, complex code debugging, multi-step planning, or analysis where an early mistake invalidates the final output.
- **Decision models:** query routers (e.g., directing support tickets or subject questions to specialized prompts), content moderation filters, or intent classification.

**Implications for designing LLM-based applications**

Choosing the right model type directly affects cost, latency, and reliability. Using a reasoning model for trivial steps (such as classifying a short sentence into three categories) adds latency and token cost without much benefit. In practice, it is better to decompose complex tasks into smaller predictable steps, keep prompts and output lengths bounded when long answers are not needed, and always validate structured outputs in code (for instance, adding a fallback route if a router returns an unexpected label).

---

### 2.2 Prompting Techniques for Non-Agentic Applications

In non-agentic applications, the control flow is fixed in code rather than decided dynamically by an autonomous agent loop. Because of that, clear prompt design plays a central role:

| Technique | Purpose | Simple Example |
| --- | --- | --- |
| **Instruction prompting** | Clearly state the role, task, tone, and length constraints. | "You are a programming tutor. Explain what a loop is in under 90 words." |
| **Zero-shot** | Ask the model to perform the task without examples to save input tokens. | "Classify the question into: programming, math, or general." |
| **Few-shot** | Include 2–3 input/output examples when categories are ambiguous or a specific style is needed. | "Derivative of x^2 -> math; list comprehension -> programming." |
| **Format-constrained** | Restrict the response to a single label or predictable format that code can parse reliably. | "Return only one label: programming, math, or general. No extra text." |
| **System vs. User separation** | Keep fixed rules in `SystemMessage` and variable user input in `HumanMessage`. | Tutor instructions in `SystemMessage`, student notes or question in `HumanMessage`. |

**General recommendations**

1. Start with clear, direct *zero-shot* instructions and add *few-shot* examples only when you observe consistent classification or formatting mistakes.
2. Specify concrete constraints (language, approximate word limit, expected output format) to avoid overly verbose answers.
3. Never assume the model will strictly follow formatting instructions: always normalize outputs in code (`.strip().lower()`) and provide a safe fallback.
4. Keep prompts concise, since every system prompt and conversation turn is resent as `input_tokens` on subsequent calls.

---

## 3. Part II: Implementation Documentation

To avoid repeating model initialization and token accounting across every script, I placed shared helpers in `common.py`: `create_model()` (loads `.env` and calls `init_chat_model`), `TokenTracker`, `call_model()`, and `update_memory()`.

### Exercise 3: Console-Based Chatbot with Memory (`chatbot.py`)

- **Description:** An interactive terminal chatbot built with LangChain and `gpt-6-luna` supporting multi-turn conversations. It includes `exit` to stop the session and `/clear` to reset the conversation memory.
- **Design decisions:** Conversation history is stored in a plain Python list (`memory = []`) containing LangChain `HumanMessage` and `AIMessage` objects. To keep context size and input token usage under control during longer chats, `update_memory()` retains a sliding window of the last 4 turns (`MAX_MEMORY_TURNS = 4`).
- **Difficulties and resolution:** Pressing Enter with an empty line initially triggered an unnecessary API call; I added an empty-input check and handled `KeyboardInterrupt` / `EOFError` so the loop exits cleanly.
- **Contribution:** Implemented entirely by Alex Ginabreda.

### Exercise 4: Workflow Patterns from the Article (`main.py`)

- **Description:** LangChain reimplementation of the three workflow patterns from Philipp Schmid's article using `init_chat_model`: *Prompt Chaining* (summarize a text, then translate the summary to French), *Routing* (classify a query into `weather`, `science`, or `unknown` and dispatch to a tailored prompt), and *Parallelization* (generate three story ideas in parallel with different styles and combine them into one paragraph). Each pattern can be run via CLI argument (`chaining`, `routing`, or `parallelization`).
- **Design decisions:** Replaced the original Google SDK client from the article with LangChain's `init_chat_model(model="gpt-6-luna", model_provider="openai", use_responses_api=True)`. For parallelization, I used `concurrent.futures.ThreadPoolExecutor` so all three branches run concurrently before the aggregation call.
- **Difficulties and resolution:** Updating the shared `TokenTracker` from inside worker threads could cause race conditions if multiple threads finish simultaneously. I solved this by returning each `AIMessage` from the worker thread and recording token usage on the main thread when collecting `future.result()`.
- **Contribution:** Implemented entirely by Alex Ginabreda.

### Exercise 5: Mini Applications Based on Workflow Patterns

I implemented all three workflow patterns using original study-focused scenarios different from the article:

1. **`workflow_patterns_chains.py` (Prompt Chaining — Review Question Generator):**
   - *Description:* The user enters study notes. Step 1 extracts the 3 key concepts, and Step 2 takes only those concepts to generate 3 short review questions with brief answers.
   - *Design justification:* Chaining fits naturally here because extracting core concepts first produces more focused review questions than prompting directly on raw notes.
2. **`workflow_patterns_router.py` (Routing — Subject Tutor):**
   - *Description:* Step 1 classifies the student's question into `programming`, `math`, or `general`. Step 2 routes the question to the matching specialist system prompt.
   - *Design justification:* Routing lets each subject use a tailored teaching style (short code snippet for programming, step-by-step verification for math) while executing only one specialist call. A fallback to `general` handles any unexpected label.
3. **`workflow_patterns_parallelization.py` (Parallelization — Study Plan Reviewer):**
   - *Description:* The user describes a study plan. Two concurrent calls via `ThreadPoolExecutor` review independent aspects (time/break allocation and study techniques), and a third aggregator call merges both reviews into 3 concrete improvements.
   - *Design justification:* Both critiques are independent, so running them in parallel lowers total waiting time before final synthesis.

- **Difficulties and resolution:** The main detail was making sure all calls inside each mini-app share a single `TokenTracker` instance so the final printout reflects the full pipeline rather than just the last call.
- **Contribution:** Implemented entirely by Alex Ginabreda.

### Exercise 6: Combined Multi-Pattern Application (`app.py` and `gui_app.py`)

- **Description:** A study assistant combining **Routing** and **Prompt Chaining** with conversation memory. On each user turn:
  1. Classifies the question (`programming`, `math`, or `general`) using recent conversation history (*Routing*).
  2. Generates a concise explanation with the selected specialist tutor.
  3. Feeds that explanation into a third call to produce a short practice exercise with its solution (*Prompt Chaining*).
  I first implemented the console version (`app.py`) and then built the single-file Streamlit interface (`gui_app.py`) reusing `process_study_turn()`.
- **Design decisions:**
  - The router and tutor explanation receive the conversation history so follow-up questions (e.g., "give me another example") work naturally, while the exercise generator receives only the current explanation to stay focused on the active topic.
  - In `gui_app.py`, `st.session_state` stores the chat history, the global `session_tracker`, and `last_turn`. Clicking "Clear history" clears the chat messages while preserving the cumulative session token usage.
- **Difficulties and resolution:** Streamlit re-executes the script from top to bottom on every UI interaction, which initially caused history and token counters to reset or display stale sidebar numbers until the next message. Storing state in `st.session_state` and calling `st.rerun()` after a successful turn keeps the sidebar token totals immediately up to date while leaving error messages visible if an exception occurs.
- **Contribution:** Implemented entirely by Alex Ginabreda.

---

## 4. Token Usage Discussion

### Token-tracking mechanism

The `TokenTracker` class in `common.py` inspects `response.usage_metadata` after each `model.invoke()` call and accumulates:

- `input_tokens`: tokens sent in system prompts, conversation history, and user input.
- `output_tokens`: total output tokens generated by the model.
- `reasoning_tokens`: read from `output_token_details["reasoning"]` when provided by the API.
- `total_tokens`: computed as `input_tokens + output_tokens`. Reasoning tokens are **not** added a second time because OpenAI already includes them inside `output_tokens` (for example, in the initial notebook `1.1_foundational_models.ipynb`, a short test prompt recorded 13 `input_tokens`, 86 `output_tokens` — 67 of which were `reasoning_tokens` — and 99 `total_tokens`).

In the combined application (`app.py` and `gui_app.py`), a per-turn tracker (`turn_tracker`) is merged into a global `session_tracker` after each turn so both turn-level and session-level consumption are visible.

### Results and insights

| Application | Pattern | Calls per run / turn |
| --- | --- | :---: |
| `chatbot.py` | Simple conversation | 1 |
| `workflow_patterns_chains.py` | Prompt Chaining | 2 |
| `workflow_patterns_router.py` | Routing | 2 |
| `workflow_patterns_parallelization.py` | Parallelization | 3 |
| `app.py` / `gui_app.py` | Routing + Chaining | 3 |

- **Call multiplier effect:** moving from a single-call chatbot to a combined Routing + Chaining assistant triples the number of LLM calls per turn and re-sends conversation history to the calls that depend on context.
- **Impact of reasoning tokens:** with `gpt-6-luna` (`use_responses_api=True`), reasoning tokens can make up the majority of `output_tokens` even on short questions. Setting concise prompt instructions and `max_tokens=512` helps keep consumption predictable.
- **Parallelization improves latency, not token cost:** running review branches concurrently reduces wall-clock wait time, but still pays for every branch plus the final aggregation call.
- **Bounded memory window:** keeping only the last 4 turns in memory prevents `input_tokens` from growing linearly over long sessions.

---

## 5. References

1. Philipp Schmid, *Zero to One: Learning Agentic Patterns* — https://www.philschmid.de/agentic-pattern
2. LangChain Documentation, *Models (`init_chat_model`)* — https://docs.langchain.com/oss/python/langchain/models
3. LangChain Documentation, *ChatOpenAI Integration* — https://docs.langchain.com/oss/python/integrations/chat/openai
4. OpenAI API Docs, *Reasoning Models & Best Practices* — https://developers.openai.com/api/docs/guides/reasoning-best-practices
5. OpenAI API Docs, *Prompt Engineering* — https://developers.openai.com/api/docs/guides/prompt-engineering
6. Streamlit Documentation, *Session State* — https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state

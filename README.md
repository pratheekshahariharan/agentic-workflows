# Gemini Agent Workflows

Three small Python scripts I put together to try out common LLM workflow patterns using the Gemini API. Each one runs in the terminal, gives you an example to try, or lets you type your own input.

- **prompt_chaining.py**: breaks a task into steps, with a check between each step
- **routing.py**: classifies a request and sends it to the right handler
- **orchestrator_workers.py**: splits a big goal into subtasks, runs them in parallel, then merges the results

All the shared Gemini code (API client, tools, streaming, retries) lives in `gemini_client.py`.

## Setup

You need Python 3.10 or newer.

Install the packages:

```
pip install google-genai python-dotenv httpx
```

Make a `.env` file in the same folder:

```
GEMINI_API_KEY=your_key_here
GEMINI_MAIN_MODEL=gemini-3.5-flash-lite
GEMINI_SMALL_MODEL=gemini-3.1-flash-lite
```

You only need the API key. The two model lines are optional, and the values above are what it uses if you leave them out. You can get a key from Google AI Studio.

## Running

```
py prompt_chaining.py
py routing.py
py orchestrator_workers.py
```

(Use `python` instead of `py` if you're not on Windows.)

Each script shows a numbered example. Type `1` to run it, or type your own prompt. Type `exit` to quit.

## What each script does

### Prompt chaining

Takes a topic and runs it through three steps:

1. Write a 3-bullet outline. Then it checks that there really are at least 3 bullets.
2. Turn the outline into a short paragraph. Then it checks that it's at least 40 words.
3. Apply whatever final instruction you give it (translate, summarize, etc.). This step streams the output live.

If a check fails, it retries once and tells the model what went wrong. If it fails again, the chain stops there.

### Routing

The small model reads your request and picks one of four routes:

| Route | Used for | Tools |
|---|---|---|
| `live_billing_math` | refunds, pricing, discounts, date math | calculate, get_current_time |
| `live_web_or_docs` | URLs, local files, knowledge base questions | fetch_webpage, read_local_file, search_knowledge |
| `urgent_escalation` | outages, security issues, data loss | get_current_time |
| `general_fast_stream` | everything else | none, just streams a quick answer |

The router returns JSON (route + reason), and if it gives back something weird it just falls back to the general route.

### Orchestrator / workers

1. The main model looks at your goal and splits it into 2 to 4 subtasks.
2. Each subtask runs at the same time in its own thread using the small model. Workers can use tools if the plan says they need them.
3. The main model takes all the worker outputs and streams back one combined brief.

The example plans a 2-day Bangalore trip and works out the budget.

## Tools

These are defined in `gemini_client.py` and the model can call them:

- `calculate`: basic math (only digits and operators are allowed, nothing else gets eval'd)
- `get_current_time`: local date and time
- `search_knowledge`: keyword search over `knowledge.json`
- `save_memory` / `recall_memory`: stores key/value facts in `memory.json`
- `fetch_webpage`: grabs a page and strips the HTML down to plain text (first 3000 chars)
- `read_local_file`: reads a file, but only from inside this project folder

`knowledge.json` and `memory.json` aren't included. The memory file gets created the first time something is saved. If you want to use the knowledge search, make a `knowledge.json` like this:

```json
[
  { "topic": "refund policy", "content": "Refunds are prorated by the number of unused days." },
  { "topic": "support hours", "content": "Support is available 9am to 6pm IST, Monday to Friday." }
]
```

## Some notes

- If a model hits a rate limit (429) or a server error, it waits and retries, then moves on to the next model in the fallback list (`gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-flash-lite-latest`).
- The tool loop skips duplicate calls with the same arguments, so the model doesn't get stuck calling the same tool over and over.
- Tool loops stop after a few steps (4 to 6 depending on the script), so a runaway call can't burn through your quota.

## Files

```
gemini_client.py         shared client, tools, helpers
prompt_chaining.py       workflow 1
routing.py               workflow 2
orchestrator_workers.py  workflow 3
.env                     your API key (don't commit this)
```

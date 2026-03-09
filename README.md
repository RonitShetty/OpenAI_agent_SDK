# OpenAI Agents SDK — Learning Repository

> A hands-on collection of Jupyter notebooks, standalone scripts, and a full-stack multi-agent project that teach you how to build, orchestrate, and deploy AI agents using the **OpenAI Agents SDK**.

---

## Table of Contents

1. [Overview](#overview)
2. [Repository Structure](#repository-structure)
3. [Prerequisites](#prerequisites)
4. [Installation](#installation)
5. [Core Concepts Covered](#core-concepts-covered)
   - [Agents](#1-agents)
   - [Structured Outputs](#2-structured-outputs)
   - [Tool Calling](#3-tool-calling)
   - [Handoffs](#4-handoffs)
   - [Context](#5-context)
   - [Guardrails](#6-guardrails)
   - [Streaming](#7-streaming)
   - [Tracing](#8-tracing)
   - [Visualization](#9-visualization)
   - [Multi-turn Conversations](#10-multi-turn-conversations)
6. [Standalone Apps](#standalone-apps)
   - [Simple Chat (Streamlit)](#simple-chat-streamlit)
   - [Streaming Demo (Streamlit)](#streaming-demo-streamlit)
   - [News Agent (CLI)](#news-agent-cli)
7. [Deep Research Project](#deep-research-project)
   - [Architecture](#architecture)
   - [Agent Pipeline](#agent-pipeline)
   - [Setup and Running](#setup-and-running)
8. [Environment Variables](#environment-variables)
9. [Key SDK Primitives Reference](#key-sdk-primitives-reference)

---

## Overview

This repository is a structured learning resource for the [OpenAI Agents SDK](https://github.com/openai/openai-agents-python). It progresses from foundational concepts (creating a basic agent, running it, getting output) through advanced patterns (agent-to-agent handoffs, context injection, input/output guardrails, streaming) and culminates in a real production-grade project: a **Deep Research Tool** that orchestrates multiple specialized agents to produce a comprehensive research report on any topic.

Each concept is demonstrated in its own Jupyter notebook, making it easy to isolate and experiment with one idea at a time without running the entire system.

---

## Repository Structure

```
OpenAI_agent_SDK/
│
├── agents.ipynb              # Core agent concepts: basic agents, structured output, tool calling
├── context.ipynb             # Passing runtime context through the agent lifecycle
├── guardrails.ipynb          # Input and output guardrails for safe agent usage
├── handoffs.ipynb            # Agent-to-agent handoff patterns and escalation
├── multiturn_convo.ipynb     # Building multi-turn conversations with history
├── streaming.ipynb           # Real-time token and event streaming
├── traces.ipynb              # Tracing agent runs for observability
├── visualizing.ipynb         # Visualizing agent graphs with Graphviz
│
├── apps/
│   ├── simple_chat.py        # Streamlit chat app powered by an Agent
│   └── streaming_demo.py     # Streamlit app showcasing streaming with live UI updates
│
├── news_agent.py             # CLI-based news research agent using WebSearchTool
│
├── projects/
│   └── deep_research/        # Full multi-agent deep research system
│       ├── main.py
│       ├── coordinator.py
│       ├── models.py
│       ├── requirements.txt
│       └── research_agents/
│           ├── __init__.py
│           ├── query_agent.py
│           ├── search_agent.py
│           ├── synthesis_agent.py
│           └── follow_up_agent.py
│
└── requirements.txt          # Root-level dependencies
```

---

## Prerequisites

- **Python 3.10+** (async/await and type annotations are used extensively)
- An **OpenAI API key** with access to `gpt-4o` and `gpt-4o-mini`
- `pip` for package management
- (Optional) [Graphviz](https://www.graphviz.org/download/) installed on your system — only needed for `visualizing.ipynb`

---

## Installation

**1. Clone or extract the repository:**

```bash
git clone <your-repo-url>
cd OpenAI_agent_SDK
```

**2. Create and activate a virtual environment (recommended):**

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

**3. Install root dependencies:**

```bash
pip install -r requirements.txt
```

The root `requirements.txt` includes:

```
openai-agents
python-dotenv
streamlit
```

**4. Set up your environment variables:**

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
```

All scripts and notebooks use `python-dotenv` to load this file automatically.

**5. (Optional) Install the visualization extra for `visualizing.ipynb`:**

```bash
pip install "openai-agents[viz]"
```

You also need Graphviz itself: [https://www.graphviz.org/download/](https://www.graphviz.org/download/)

---

## Core Concepts Covered

### 1. Agents

**Notebook:** `agents.ipynb`

An `Agent` is an LLM with a name, a set of instructions (system prompt), an optional model, optional tools, and an optional structured output type. The `Runner` is responsible for executing the agent loop.

```python
from agents import Agent, Runner

agent = Agent(
    name="Basic Agent",
    instructions="You are a helpful assistant. Respond in all caps.",
    model="gpt-4o-mini"
)

result = await Runner.run(agent, "Hello! How are you?")
print(result.final_output)
```

The agent loop runs until the model produces a final response (i.e., stops calling tools or handing off). `result.final_output` gives you the last text response.

---

### 2. Structured Outputs

**Notebook:** `agents.ipynb` (Structured Outputs section)

You can force the agent's output to conform to a Pydantic model by passing `output_type`. This guarantees type-safe, parseable responses — no more regex on LLM output.

```python
from pydantic import BaseModel
from agents import Agent, Runner

class Recipe(BaseModel):
    title: str
    ingredients: list[str]
    cooking_time: int   # in minutes
    servings: int

recipe_agent = Agent(
    name="Recipe Agent",
    instructions="You are an agent for creating recipes. Output a detailed recipe.",
    output_type=Recipe
)

response = await Runner.run(recipe_agent, "Italian Sausage with Spaghetti")
recipe = response.final_output   # This is now a typed Recipe object
print(recipe.title)
print(recipe.ingredients)
```

---

### 3. Tool Calling

**Notebook:** `agents.ipynb` (Tool Calling section)

The `@function_tool` decorator turns any Python function into a tool the agent can invoke. The SDK handles schema generation, argument parsing, and result injection automatically.

**Custom function tools:**

```python
from agents import Agent, function_tool

@function_tool
def get_weather(city: str) -> str:
    # In production, call a real weather API
    return "sunny"

@function_tool
def get_temperature(city: str) -> str:
    return "70 degrees"

agent = Agent(
    name="Weather Agent",
    instructions="You are the local weather agent. Given a city, report its weather and temperature.",
    tools=[get_weather, get_temperature]
)
```

**Built-in WebSearchTool:**

The SDK ships with a `WebSearchTool` that gives the agent real-time web access:

```python
from agents import Agent, WebSearchTool

news_agent = Agent(
    name="News Reporter",
    instructions="Find recent news articles about US politics.",
    tools=[WebSearchTool()]
)
```

---

### 4. Handoffs

**Notebook:** `handoffs.ipynb`

Handoffs allow one agent to delegate a task to a more specialized agent. This is the SDK's primary mechanism for multi-agent orchestration. The parent agent decides at runtime which agent to hand off to based on the user's intent.

**Basic handoff — Triage Agent pattern:**

```python
from agents import Agent, Runner, handoff, RunContextWrapper

history_tutor_agent = Agent(
    name="History Tutor",
    handoff_description="Specialist agent for historical questions",
    instructions="You provide assistance with historical queries.",
)

math_tutor_agent = Agent(
    name="Math Tutor",
    handoff_description="Specialist agent for math questions",
    instructions="You provide assistance with math queries.",
)

def on_math_handoff(ctx: RunContextWrapper[None]):
    print("Handing off to math tutor agent")

triage_agent = Agent(
    name="Triage Agent",
    instructions="Route the user to the correct specialist based on their question.",
    handoffs=[
        handoff(math_tutor_agent, on_handoff=on_math_handoff),
        history_tutor_agent,
    ]
)
```

**Escalation pattern — handoff to manager with structured context:**

```python
class ManagerEscalation(BaseModel):
    issue: str
    why: str   # Why the front-line agent could not handle it

manager_agent = Agent(
    name="Manager",
    handoff_description="Handles escalated issues requiring managerial attention",
    instructions="You handle escalated issues from the customer service agent.",
)

customer_service_agent = Agent(
    name="Customer Service Agent",
    instructions="Help users with their requests. Escalate to manager if you cannot resolve.",
    handoffs=[handoff(manager_agent, input_type=ManagerEscalation)]
)
```

**Sequential handoff — pipeline pattern:**

```python
tutorial_generator = Agent(
    name="Tutorial Generator",
    handoff_description="Generates a tutorial from a given outline.",
    ...
)

outline_builder = Agent(
    name="Outline Builder",
    instructions="Build an outline for the given topic, then hand off to the tutorial generator.",
    handoffs=[tutorial_generator]
)
```

**Recommended Prompt Prefix:**

OpenAI recommends including a standard prefix in handoff agent prompts to improve handoff understanding:

```python
from agents.extensions.handoff_prompt import RECOMMENDED_PROMPT_PREFIX

billing_agent = Agent(
    name="Billing Agent",
    instructions=f"""{RECOMMENDED_PROMPT_PREFIX}
    You handle all billing-related inquiries.""",
)
```

---

### 5. Context

**Notebook:** `context.ipynb`

Context is a typed object you inject at the start of a run that flows through all tools and agents without being passed through the LLM. This is how you pass session-level data (user profiles, auth tokens, database connections) without leaking it into the prompt.

```python
from dataclasses import dataclass
from agents import Agent, RunContextWrapper, Runner, function_tool

@dataclass
class UserProfile:
    id: str
    name: str
    shopping_cart: list[str]

@function_tool
async def get_budget(wrapper: RunContextWrapper[UserProfile]) -> float:
    """Get the account balance for the current user."""
    user_id = wrapper.context.id
    # Fetch from DB using user_id
    return 100.0

agent = Agent(
    name="Shopping Assistant",
    instructions="Help the user shop within their budget.",
    tools=[get_budget]
)

user = UserProfile(id="u123", name="Ronit", shopping_cart=[])
result = await Runner.run(agent, "What can I afford?", context=user)
```

Context is also used for conditional guardrail logic — for example, bypassing a guardrail for admin users (see the admin bypass example in `context.ipynb`).

---

### 6. Guardrails

**Notebook:** `guardrails.ipynb`

Guardrails are validation hooks that run before the agent processes input (input guardrails) or after the agent produces output (output guardrails). If a guardrail trips, it raises an exception that halts the run.

**Input guardrail — homework cheat detection:**

```python
from agents import Agent, GuardrailFunctionOutput, RunContextWrapper, Runner, input_guardrail
from agents import InputGuardrailTripwireTriggered
from pydantic import BaseModel

class HomeworkCheatDetectionOutput(BaseModel):
    attempting_cheat: bool
    explanation: str

homework_cheat_guardrail_agent = Agent(
    name="Homework Cheat Detector",
    instructions="Determine if the query looks like a homework or exam question.",
    output_type=HomeworkCheatDetectionOutput
)

@input_guardrail
async def homework_cheat_guardrail(
    ctx: RunContextWrapper, agent: Agent, input: str
) -> GuardrailFunctionOutput:
    result = await Runner.run(homework_cheat_guardrail_agent, input)
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.attempting_cheat,
    )

study_helper_agent = Agent(
    name="Study Helper",
    instructions="Help students understand concepts.",
    input_guardrails=[homework_cheat_guardrail]
)

try:
    response = await Runner.run(study_helper_agent, "Fill in the blank: The capital of France is ____.")
except InputGuardrailTripwireTriggered:
    print("Cheat attempt detected!")
```

**Output guardrail — forbidden words filter:**

```python
from agents import output_guardrail, OutputGuardrailTripwireTriggered

@output_guardrail
async def forbidden_words_guardrail(
    ctx: RunContextWrapper, agent: Agent, output: str
) -> GuardrailFunctionOutput:
    forbidden = ["fart", "booger", "silly goose"]
    found = [w for w in forbidden if w in output.lower()]
    return GuardrailFunctionOutput(
        output_info=found,
        tripwire_triggered=len(found) > 0,
    )

agent = Agent(
    name="Polite Agent",
    instructions="You are a professional assistant.",
    output_guardrails=[forbidden_words_guardrail]
)

try:
    await Runner.run(agent, "Say the word fart")
except OutputGuardrailTripwireTriggered:
    print("Agent said a forbidden word!")
```

---

### 7. Streaming

**Notebook:** `streaming.ipynb`

Use `Runner.run_streamed()` instead of `Runner.run()` to get a streaming result. Iterate over `result.stream_events()` to receive events in real time.

**Simple token-level streaming:**

```python
from openai.types.responses import ResponseTextDeltaEvent
from agents import Agent, Runner

agent = Agent(name="Joker", instructions="You are a helpful assistant.")

result = Runner.run_streamed(agent, input="Tell me 5 jokes.")
async for event in result.stream_events():
    if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
        print(event.data.delta, end="", flush=True)
```

**Event-level streaming (agent updates, tool calls, messages):**

```python
async for event in result.stream_events():
    if event.type == "raw_response_event":
        continue   # Skip raw token deltas
    elif event.type == "agent_updated_stream_event":
        print(f"Agent updated: {event.new_agent.name}")
    elif event.type == "run_item_stream_event":
        # Covers tool calls, tool outputs, messages
        print(f"Item: {event.item.type}")
```

The live-cursor trick used in the Streamlit streaming demo:

```python
response_parts += event.data.delta
message_placeholder.markdown(response_parts + "▌")  # trailing cursor
```

---

### 8. Tracing

**Notebook:** `traces.ipynb`

Every `Runner.run()` call is automatically traced and visible in the [OpenAI Platform traces dashboard](https://platform.openai.com/traces). For multi-step workflows, wrap multiple runs in a named `trace()` block to group them under a single trace.

**Single run (auto-traced):**

```python
result = await Runner.run(agent, "Hello!")
# Trace appears automatically in the dashboard
```

**Multi-step workflow with a named trace group:**

```python
from agents import trace

with trace("Joke Translation Workflow"):
    joke_result = await Runner.run(joke_agent, "Cheese")
    translated_result = await Runner.run(
        language_agent,
        f"Translate this joke to Spanish: {joke_result.final_output}"
    )
```

This groups both runs as one logical workflow in the traces dashboard, making it far easier to debug multi-agent systems.

---

### 9. Visualization

**Notebook:** `visualizing.ipynb`

The `openai-agents[viz]` extra adds `draw_graph()`, which renders an agent's full graph — including all handoff targets and tools — as a visual diagram using Graphviz.

```python
from agents.extensions.visualization import draw_graph
draw_graph(triage_agent)
```

**Installation requirements:**

```bash
pip install "openai-agents[viz]"
# Also install Graphviz binary: https://www.graphviz.org/download/
```

The output is a `.gv` file rendered as an image inline in Jupyter. This is invaluable when designing complex multi-agent topologies.

---

### 10. Multi-turn Conversations

**Notebook:** `multiturn_convo.ipynb`

The SDK represents conversation history as a list of `TResponseInputItem` dicts. Pass the full history as the `input` argument to `Runner.run()`, and use `result.to_input_list()` to get the updated history to pass into the next turn.

**Static history:**

```python
from agents import Agent, Runner, TResponseInputItem

convo: list[TResponseInputItem] = [
    {"content": "Hey!", "role": "user"},
    {"content": "Hey! How can I help?", "role": "assistant"},
    {"content": "I'm having a bad day", "role": "user"}
]
result = await Runner.run(simple_agent, convo)
```

**Interactive loop:**

```python
convo: list[TResponseInputItem] = []

while True:
    user_input = input("You: ")
    if user_input == "exit":
        break
    convo.append({"content": user_input, "role": "user"})
    result = await Runner.run(simple_agent, convo)
    print(f"Agent: {result.final_output}")
    convo = result.to_input_list()   # Include agent's turn in next input
```

Multi-turn also works seamlessly with handoffs. The triage agent will properly maintain history across handoffs to specialist agents within the same conversation.

---

## Standalone Apps

### Simple Chat (Streamlit)

**File:** `apps/simple_chat.py`
**Run:** `streamlit run apps/simple_chat.py`

A Streamlit-based chat interface backed by an `Agent`. Features:
- Full conversation history maintained in `st.session_state`
- Multi-turn aware (sends full message list to `Runner.run()` each time)
- "New Chat" button to reset session
- Requires `OPENAI_API_KEY` in `.env`

```
streamlit run apps/simple_chat.py
```

### Streaming Demo (Streamlit)

**File:** `apps/streaming_demo.py`
**Run:** `streamlit run apps/streaming_demo.py`

A more feature-rich Streamlit demo that showcases real-time streaming with a live typing cursor effect. Features:
- Configurable agent name, instructions, and model from the sidebar
- Model selector: `gpt-4o`, `gpt-4o-mini`, `o3-mini`
- Quick prompt selector for common demo scenarios
- Live token streaming with `▌` cursor using `Runner.run_streamed()`

```
streamlit run apps/streaming_demo.py
```

### News Agent (CLI)

**File:** `news_agent.py`
**Run:** `python news_agent.py`

A simple interactive CLI agent that searches the web for news on a given topic using the built-in `WebSearchTool`. Results are synthesized into a single plain-text paragraph. Type `quit` to exit.

```
python news_agent.py
```

```
Enter your news query (or 'quit' to exit): AI regulation in Europe

Result:
The EU AI Act officially entered into force in August 2024...
```

---

## Deep Research Project

**Location:** `projects/deep_research/`

This is the flagship project of the repository. It implements a full **agentic deep research pipeline** that takes a user's query and produces a structured, multi-page research report with citations — automatically, using four coordinated AI agents.

### Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────┐
│         ResearchCoordinator             │
│  (orchestrates the full pipeline)       │
└────────┬────────────────────────────────┘
         │
         ▼
  ┌──────────────┐
  │  Query Agent │  ── Generates 3 targeted search queries
  └──────┬───────┘
         │ queries[]
         ▼
  ┌──────────────┐
  │ Search Agent │  ── For each URL: scrapes page, returns 2-3 para summary
  └──────┬───────┘
         │ SearchResult[]
         ▼
  ┌─────────────────────┐
  │ Follow-up Decision  │  ── Decides if more research is needed (up to 3 iterations)
  │       Agent         │  ── If yes: generates 2-3 follow-up queries → back to Search
  └──────┬──────────────┘
         │ (when done)
         ▼
  ┌──────────────────┐
  │ Synthesis Agent  │  ── Combines all findings into a 5-6 page Markdown report
  └──────────────────┘       with ToC, sections, and in-text citations
```

### Agent Pipeline

| Agent | Model | Role |
|---|---|---|
| **Query Generator Agent** | `gpt-4o-mini` | Analyzes the query, generates 3 targeted DuckDuckGo search queries with chain-of-thought reasoning |
| **Search Agent** | `gpt-4o-mini` | Given a URL + title, scrapes the page using `BeautifulSoup` + `requests`, produces a 2-3 paragraph summary |
| **Follow-up Decision Agent** | `gpt-4o-mini` | Reviews all current findings, decides if research gaps exist, generates follow-up queries if needed (max 3 iterations) |
| **Synthesis Agent** | `gpt-4o` | Writes the final structured research report in Markdown, with a Table of Contents, section headings, and source citations |

The entire workflow is wrapped in a `trace("Deep Research Workflow")` block so the full run is visible and debuggable in the OpenAI traces dashboard.

**`models.py`** defines the shared Pydantic model:

```python
class SearchResult(BaseModel):
    title: str
    url: str
    summary: str
```

**`coordinator.py`** is the orchestration layer (`ResearchCoordinator` class). It:
1. Calls `query_agent` to generate search queries
2. Runs DuckDuckGo searches (via `duckduckgo-search`) for each query
3. For each result URL, runs `search_agent` to get a summary
4. Runs `follow_up_decision_agent` to decide if another research iteration is needed
5. Repeats steps 2-4 up to 3 total iterations
6. Runs `synthesis_agent` to generate the final report
7. Prints the final report as rendered Markdown to the terminal via `rich`

### Setup and Running

The deep research project has its own `requirements.txt`:

```
pydantic
duckduckgo-search
bs4
requests
rich
python-dotenv
openai-agents
```

**Install:**

```bash
cd projects/deep_research
pip install -r requirements.txt
```

**Run:**

```bash
python main.py
```

You will be prompted:

```
Deep Research Tool - Console Edition
This tool performs in-depth research on any topic using AI agents.

What would you like to research? > The impact of large language models on software engineering
```

The coordinator will then print live progress to the terminal as it works through each stage, and finally render the full report in your console using `rich`.

> **Note:** The Search Agent scrapes live web pages. Some pages may block scraping or be slow. The agent handles errors gracefully and skips problematic URLs.

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | Yes | Your OpenAI API key. Used by all notebooks, scripts, and the deep research project. |

Create a `.env` file at the project root (and also inside `projects/deep_research/` if running the project independently):

```env
OPENAI_API_KEY=sk-proj-...
```

All entry points use `load_dotenv()` to pick this up automatically. You can also set it as a system environment variable if you prefer not to use a `.env` file.

---

## Key SDK Primitives Reference

| Primitive | Import | Purpose |
|---|---|---|
| `Agent` | `from agents import Agent` | Define an agent with name, instructions, model, tools, handoffs, guardrails |
| `Runner.run()` | `from agents import Runner` | Run an agent asynchronously to completion |
| `Runner.run_sync()` | `from agents import Runner` | Synchronous version of `Runner.run()` |
| `Runner.run_streamed()` | `from agents import Runner` | Run and stream events in real time |
| `function_tool` | `from agents import function_tool` | Decorator to turn a Python function into an agent tool |
| `WebSearchTool` | `from agents import WebSearchTool` | Built-in tool for real-time web search |
| `handoff()` | `from agents import handoff` | Register an agent as a handoff target with optional callback and input type |
| `input_guardrail` | `from agents import input_guardrail` | Decorator for input validation hooks |
| `output_guardrail` | `from agents import output_guardrail` | Decorator for output validation hooks |
| `RunContextWrapper` | `from agents import RunContextWrapper` | Typed wrapper giving tools/guardrails access to injected context |
| `TResponseInputItem` | `from agents import TResponseInputItem` | Type for a single message in a conversation history list |
| `trace()` | `from agents import trace` | Context manager to group multiple runs under one named trace |
| `draw_graph()` | `from agents.extensions.visualization import draw_graph` | Render an agent graph as a Graphviz diagram |
| `RECOMMENDED_PROMPT_PREFIX` | `from agents.extensions.handoff_prompt import RECOMMENDED_PROMPT_PREFIX` | Standard prefix for handoff agent system prompts |
| `InputGuardrailTripwireTriggered` | `from agents import InputGuardrailTripwireTriggered` | Exception raised when an input guardrail trips |
| `OutputGuardrailTripwireTriggered` | `from agents import OutputGuardrailTripwireTriggered` | Exception raised when an output guardrail trips |

---

*Built with the [OpenAI Agents SDK](https://github.com/openai/openai-agents-python).*

# Realated to 1_bwa_basic.ipynb file-------

# AI Blog Generator — LangGraph + Groq

An AI-powered blog-writing workflow built with **LangGraph**, **LangChain**, **Groq**, and **Pydantic**. It takes a topic, creates a structured blog plan, writes the sections in parallel, combines them into a Markdown document, and saves the result as a `.md` file.

## Features

- **Planning:** An orchestrator generates a blog title and 5–7 section tasks.
- **Parallel writing:** LangGraph's `Send` API dispatches each section to a worker.
- **Structured output:** Pydantic models validate the plan and tasks.
- **Aggregation:** A reducer collects worker results and restores their intended order.
- **Markdown export:** The final blog is saved as a Markdown file.

## Workflow

```text
Topic
  |
  v
Orchestrator (creates title + section plan)
  |
  v
Fan-out with Send
  |
  +----> Worker 1: write section 1 ----+
  +----> Worker 2: write section 2 ----+
  +----> Worker 3: write section 3 ----+--> Reducer --> final .md file
  +----> ...                           |
```

## Requirements

- Python 3.10+
- A Groq API key
- Internet access to call the Groq API

## Installation

### VS Code PowerShell terminal

Run from your project directory:

```powershell
python -m pip install -U langgraph langchain-groq pydantic python-dotenv
```

If `python` is not recognized:

```powershell
py -m pip install -U langgraph langchain-groq pydantic python-dotenv
```

### Jupyter notebook cell

Use `%pip` inside a notebook cell, not in PowerShell:

```python
%pip install -U langgraph langchain-groq pydantic python-dotenv
```

Restart the notebook kernel after installation if imports still fail.

## Environment setup

Create a `.env` file in your project directory:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Add `.env` to `.gitignore` so the API key is not committed:

```gitignore
.env
__pycache__/
*.py[cod]
```

## Corrected project code

Save this as `blog_generator.py`, or put the code into notebook cells in the same order.

```python
from __future__ import annotations

import operator
import os
import re
from pathlib import Path
from typing import Annotated, List, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise EnvironmentError(
        "GROQ_API_KEY was not found. Add it to a .env file in the project directory."
    )


# 1. Structured schemas
class Task(BaseModel):
    id: int
    title: str
    brief: str = Field(description="What this section should cover")


class Plan(BaseModel):
    blog_title: str
    tasks: List[Task]


# 2. Graph state
class State(TypedDict, total=False):
    topic: str
    plan: Plan
    # operator.add combines the lists returned by parallel workers.
    sections: Annotated[List[dict], operator.add]
    final: str


# 3. LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
)


# 4. Orchestrator: create the blog plan
def orchestrator(state: State) -> dict:
    plan = llm.with_structured_output(Plan).invoke(
        [
            SystemMessage(
                content=(
                    "Create a blog plan with 5–7 sections for the given topic. "
                    "Give every section a unique integer ID, a clear title, "
                    "and a concise brief. Arrange the sections in a logical order."
                )
            ),
            HumanMessage(content=f"Topic: {state['topic']}"),
        ]
    )
    return {"plan": plan}


# 5. Fan-out: send one task to each worker
def fanout(state: State):
    return [
        Send(
            "worker",
            {
                "task": task,
                "topic": state["topic"],
                "plan": state["plan"],
            },
        )
        for task in state["plan"].tasks
    ]


# 6. Worker: write one section
def worker(payload: dict) -> dict:
    task = payload["task"]
    topic = payload["topic"]
    plan = payload["plan"]

    section_md = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Write one informative, accurate, well-organized Markdown "
                    "section. Do not write the overall blog title or other sections. "
                    "Do not invent citations or sources."
                )
            ),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Overall topic: {topic}\n"
                    f"Section number: {task.id}\n"
                    f"Section title: {task.title}\n"
                    f"Section brief: {task.brief}\n\n"
                    "Return only this section's content in Markdown."
                )
            ),
        ]
    ).content

    return {
        "sections": [
            {
                "id": task.id,
                "title": task.title,
                "content": str(section_md).strip(),
            }
        ]
    }


# 7. Reducer: combine and save the blog
def reducer(state: State) -> dict:
    plan = state["plan"]

    # Parallel workers may finish in a different order.
    ordered_sections = sorted(
        state.get("sections", []),
        key=lambda item: item["id"],
    )

    body = "\n\n".join(
        f"## {section['title']}\n\n{section['content']}"
        for section in ordered_sections
    ).strip()

    final_md = f"# {plan.blog_title}\n\n{body}\n"

    # Create a filesystem-safe filename.
    slug = re.sub(r"[^a-z0-9]+", "_", plan.blog_title.lower()).strip("_")
    filename = f"{slug or 'generated_blog'}.md"

    output_path = Path(filename)
    output_path.write_text(final_md, encoding="utf-8")

    print(f"Blog saved to: {output_path.resolve()}")
    return {"final": final_md}


# 8. Build and compile the graph
builder = StateGraph(State)

builder.add_node("orchestrator", orchestrator)
builder.add_node("worker", worker)
builder.add_node("reducer", reducer)

builder.add_edge(START, "orchestrator")
builder.add_conditional_edges("orchestrator", fanout, ["worker"])
builder.add_edge("worker", "reducer")
builder.add_edge("reducer", END)

app = builder.compile()


# 9. Run the workflow
if __name__ == "__main__":
    result = app.invoke(
        {
            "topic": "Write a blog on Self-Attention",
            "sections": [],
        }
    )

    print("\nBlog generation completed.")
    print(result["final"])
```

## Explanation of the main components

### 1. Pydantic models

- `Task` represents one blog section with an ID, title, and brief.
- `Plan` represents the overall plan with a blog title and a list of tasks.
- `llm.with_structured_output(Plan)` asks the model to return data matching the `Plan` schema.

### 2. LangGraph state

The graph state carries the topic, plan, generated sections, and final Markdown.

```python
sections: Annotated[List[dict], operator.add]
```

`operator.add` is a reducer that concatenates the lists returned by parallel workers.

### 3. Orchestrator

The orchestrator receives the topic and asks Groq to create a structured plan containing 5–7 sections.

### 4. Fan-out with `Send`

The `fanout` function creates one `Send` instruction per task. Each instruction invokes the `worker` node with that task, the topic, and the plan.

### 5. Worker

Each worker writes only its assigned section and returns its task ID, section title, and Markdown content.

### 6. Reducer

The reducer:
1. Sorts worker results by task ID, because parallel tasks may finish in a different order.
2. Combines the sections into one Markdown document.
3. Creates a filesystem-safe filename.
4. Writes the document to disk.
5. Returns the complete Markdown in the graph state.

## Run the project

From the VS Code terminal:

```powershell
python blog_generator.py
```

The Markdown file is saved in the current working directory. The program prints the absolute output path.

For a Jupyter notebook, after defining the graph, run:

```python
result = app.invoke({
    "topic": "Write a blog on Self-Attention",
    "sections": [],
})

print(result["final"])
```

## Corrections made to the original code

1. **Worker result ordering:** Parallel workers may finish in any order. The original code concatenated plain strings, so section order was not guaranteed. The corrected version stores each section's task ID and sorts the results before combining them.
2. **Safer filenames:** The original filename logic only replaced spaces. The corrected version removes characters that can be invalid or awkward in filenames.
3. **API key validation:** The corrected code checks that `GROQ_API_KEY` exists before making model calls.
4. **State typing:** `TypedDict(total=False)` allows intermediate graph states to contain only the keys available at that stage. The invocation still initializes `sections` to an empty list.
5. **Prompt clarity:** The planner is asked for unique IDs and logical section order; workers are told to write only their assigned section.
6. **Unused import:** `TypedDict` is used for the graph state. No extra package is needed for `operator`, `typing`, `pathlib`, `os`, or `re`; they are part of Python's standard library.

## Notes and troubleshooting

- `python -m pip install ...` is a PowerShell terminal command. `%pip install ...` is for a Jupyter notebook cell.
- If a notebook cannot import a package installed from the terminal, check that both use the same Python interpreter. In the notebook, run `import sys; print(sys.executable)`.
- `load_dotenv()` searches for a `.env` file relative to the current working directory and parent directories. Make sure the notebook or script is running from the project directory containing `.env`.
- The configured Groq model must be available to your Groq account. If Groq reports that the model is unavailable, use a model currently supported by your account.
- `from __future__ import annotations` must appear before other executable statements in its Python cell or file.

## Possible future improvements

- Add retry handling for temporary API errors.
- Add a human review/edit step before saving the blog.
- Generate introduction and conclusion sections as dedicated tasks.
- Set a target word count for each section.
- Add web research and source verification before writing.
- Export the final blog to HTML or PDF.
- Build a Streamlit or FastAPI interface.

## Technology stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangGraph | Workflow orchestration and parallel fan-out |
| LangChain | LLM integration and message abstractions |
| Groq | Language model inference |
| Pydantic | Structured output validation |
| python-dotenv | Loading environment variables |

---

**Project:** AI Blog Generator  
**Core workflow:** Plan → Fan-out → Parallel section writing → Reduce → Markdown export

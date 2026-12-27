# TicketPilot: Week 1, First Tool-Calling LLM Call

## What is a tool call?
The model is given a description of some Python functions. Instead of answering from memory,
it can reply with a function name and arguments. The model does not run anything: our code
runs the function, sends the result back, and the model writes the final answer from it.

## Setup
1. Get a free API key from the Groq console.
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and paste your key.

## Run
    python main.py
    python main.py "What's the status of order Z999?"
    python main.py "What is the status of the orders for rahul@example.com?"

The script prints each raw API response, each tool call, and the final answer.


# TicketPilot: Week 2, Multi-Tool Triage Agent

Reads each ticket in `tickets.json`, gathers context with tools, then returns a category and draft reply.

## Tools
| Tool | Purpose |
|---|---|
| `lookup_order` | Order status |
| `classify_ticket_category` | Keyword-based category |
| `check_refund_eligibility` | 30-day refund rule |
| `escalate_to_human` | Hand off unclear tickets |

## Tool-calling loop
The model is called repeatedly; each requested tool runs and its result is sent back, until the model replies without a tool call. A cap of 5 rounds stops runaway loops and logs a warning.

## Run
    pip install groq
    set GROQ_API_KEY=your_key      (PowerShell: $env:GROQ_API_KEY="your_key")
    python agent.py
    python agent.py --test-cap

Order data is fake sample data.

## Fix after manual review
Model: openai/gpt-oss-20b
For unknown order Z999 (T11), the agent did not call escalate_to_human.
After making rule 4 of the system prompt explicit, it escalated correctly.


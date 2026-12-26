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

# Week 3: connect retrieval to your agent

Install: `pip install fastembed`, then run `python rag.py` once, then again.
The first run downloads the model and embeds; the second should say 0 chunks embedded.

## Changes in agent.py

1. Import: `from rag import search_policy_docs, SEARCH_TOOL`
2. Add `SEARCH_TOOL` to your tools list.
3. Add `"search_policy_docs": search_policy_docs` wherever you map tool names to functions.
4. Append to the system prompt:

```
Before drafting any reply that mentions a refund, deadline, shipping or policy rule,
call search_policy_docs. State only rules found in the returned chunks, and cite
their chunk_id as [file.txt#n]. If the chunks do not answer the question, say you
cannot confirm it and escalate. Never invent a rule.
```

5. Make the used chunks traceable. Before the loop for each ticket: `retrieved = []`.
   After running a tool:

```python
if name == "search_policy_docs":
    retrieved += [hit["chunk_id"] for hit in result]
```

   With the final reply, print `Retrieved: {retrieved}`.

## README paragraph
The agent has a policy knowledge base in `policies/`. `rag.py` chunks the files, embeds
them locally with bge-small, and caches vectors by hash. `search_policy_docs` is a tool
in the same loop as the other tools, so the model retrieves policy text before replying.

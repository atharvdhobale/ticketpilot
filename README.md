Add-Content .gitignore "`n.env`nembeddings_cache.json`nweek3_output.txt"
Add-Content requirements.txt "`nfastembed"
Add-Content README.md @"

## Week 3: Policy-grounded replies (RAG)
Policy documents live in policies/. rag.py chunks them, embeds them locally with bge-small and caches the vectors by hash.
search_policy_docs is a tool in the same loop as the Week 2 tools, and the model is told to cite the chunks it uses.
A simple keyword guard escalates invoice, duplicate charge and tracking tickets so the agent does not promise actions it cannot take.
Limitation: the guard only covers those keywords.
"@
Remove-Item WEEK3.md, week3_output.txt
git status
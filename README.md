# Policy Assistant - RAG with two agents

A small program that answers questions from a leave-policy PDF and checks its own answers.

**Document used:** `data/sample_leave_policy.pdf` - a short sample policy (3 pages) written for this demo.
<!-- TODO before submitting: if you swap in a real public policy, write its name and link here as the source -->

## How it works
1. `ingest.py` reads the PDF page by page, splits it into chunks of about 100 words, converts each chunk into an embedding (all-MiniLM-L6-v2) and stores it in ChromaDB with its page number.
2. **Agent 1 (Answerer)** finds the 3 chunks closest to the question and writes an answer with page citations.
3. **Agent 2 (Checker)** checks every statement against the same chunks. If something is unsupported, it sends feedback and the Answerer rewrites (max 2 rounds).
4. The conversation and the final answer with sources are printed. If the answer is not in the document, it says so.

## How to run
```bash
pip install -r requirements.txt
export GROQ_API_KEY="your_key"        # free key from console.groq.com   (Windows: set GROQ_API_KEY=your_key)
python ingest.py data/sample_leave_policy.pdf
python agents.py "How many days of sick leave do I get?" "Can I carry forward unused leave?" "What is the company's work from home policy?"
```
The last question is not in the document, so the assistant should say it cannot answer.

## Stack
Python, ChromaDB, sentence-transformers (all-MiniLM-L6-v2), Groq (llama-3.1-8b-instant), pypdf.

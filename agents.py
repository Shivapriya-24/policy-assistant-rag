"""Steps 2-5 - Two agents: the Answerer writes an answer, the Checker verifies it."""
import os, sys, json
import chromadb
from groq import Groq
from sentence_transformers import SentenceTransformer

MODEL = "llama-3.1-8b-instant"   # free model on Groq
MAX_REVISIONS = 2

llm = Groq(api_key=os.environ["GROQ_API_KEY"])
embedder = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.PersistentClient(path="chroma_db").get_collection("policy")

def ask_llm(system, user):
    r = llm.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return r.choices[0].message.content.strip()

def retrieve(question):
    """Find the 3 chunks whose meaning is closest to the question."""
    q_vec = embedder.encode([question]).tolist()
    res = collection.query(query_embeddings=q_vec, n_results=3)
    return [{"text": t, "page": m["page"]} for t, m in zip(res["documents"][0], res["metadatas"][0])]

def format_chunks(chunks):
    return "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in chunks)

def answerer(question, chunks, feedback=None, previous=None):
    system = ("You answer questions using ONLY the policy excerpts given. "
              "Cite the page after each statement like [Page 2]. "
              "If the excerpts do not contain the answer, reply exactly: NOT_FOUND")
    user = f"Excerpts:\n{format_chunks(chunks)}\n\nQuestion: {question}"
    if feedback:
        user += f"\n\nYour previous answer:\n{previous}\n\nChecker feedback:\n{feedback}\nWrite a corrected answer."
    return ask_llm(system, user)

def checker(answer, chunks):
    system = ("You are a strict fact checker. Check EVERY statement in the answer against the excerpts. "
              'Reply only with JSON: {"verdict": "PASS" or "FAIL", "feedback": "which statements are unsupported"}')
    user = f"Excerpts:\n{format_chunks(chunks)}\n\nAnswer to check:\n{answer}"
    raw = ask_llm(system, user)
    try:
        data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        return data.get("verdict", "FAIL").upper(), data.get("feedback", "")
    except ValueError:
        return "FAIL", "Checker reply was not valid JSON: " + raw

def run(question):
    print(f"\nQuestion: {question}\n" + "-" * 60)
    chunks = retrieve(question)
    answer = answerer(question, chunks)
    print(f"Answerer: {answer}\n")

    if "NOT_FOUND" in answer:
        print("FINAL ANSWER: The document does not contain the answer to this question.")
        return

    for round_no in range(MAX_REVISIONS + 1):
        verdict, feedback = checker(answer, chunks)
        print(f"Checker: {verdict}. {feedback}\n")
        if verdict == "PASS":
            break
        if round_no == MAX_REVISIONS:
            print("(Checker still not satisfied after 2 revisions - treat with caution.)")
            break
        answer = answerer(question, chunks, feedback, answer)
        print(f"Answerer (revision {round_no + 1}): {answer}\n")

    print("FINAL ANSWER:", answer)
    print("SOURCES:", ", ".join(f"Page {p}" for p in sorted({c['page'] for c in chunks})))

if __name__ == "__main__":
    questions = sys.argv[1:]
    if not questions:
        questions = [input("Ask a question about the policy: ")]
    for q in questions:
        run(q)

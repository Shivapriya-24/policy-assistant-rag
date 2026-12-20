"""Step 1 - Ingest: read the PDF, split into chunks, embed them, store in ChromaDB."""
import sys
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

CHUNK_WORDS = 100   # size of each chunk
OVERLAP = 20        # words shared with the previous chunk so sentences are not cut off

def split_into_chunks(text):
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + CHUNK_WORDS]))
        start += CHUNK_WORDS - OVERLAP
    return chunks

def main(pdf_path):
    reader = PdfReader(pdf_path)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path="chroma_db")
    # start fresh every time so old documents do not mix in
    try:
        client.delete_collection("policy")
    except Exception:
        pass
    collection = client.create_collection("policy")

    ids, texts, metas = [], [], []
    for page_no, page in enumerate(reader.pages, start=1):
        for i, chunk in enumerate(split_into_chunks(page.extract_text() or "")):
            ids.append(f"p{page_no}_c{i}")
            texts.append(chunk)
            metas.append({"page": page_no})      # page number stored with each chunk

    embeddings = model.encode(texts).tolist()    # text -> numbers (vectors)
    collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metas)
    print(f"Stored {len(texts)} chunks from {len(reader.pages)} pages in ChromaDB.")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/sample_leave_policy.pdf")

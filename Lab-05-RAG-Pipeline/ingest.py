import os
import hashlib

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DB_DIR = "chroma_db"
DOCS_DIR = "docs"
EMBED_MODEL = "qwen3-embedding:0.6b"

embeddings = OllamaEmbeddings(model=EMBED_MODEL)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
)


def get_vectorstore():
    return Chroma(
        collection_name="university_docs",
        embedding_function=embeddings,
        persist_directory=DB_DIR,
    )


def _file_hash(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()


def ingest_pdf(path, display_name, vectorstore):
    """Ingest one PDF. Returns number of chunks added (0 if already ingested)."""
    fhash = _file_hash(path)

    existing = vectorstore.get(where={"file_hash": fhash}, limit=1)
    if existing["ids"]:
        return 0

    pages = PyMuPDFLoader(path).load()
    chunks = splitter.split_documents(pages)

    for c in chunks:
        c.metadata["source"] = display_name
        c.metadata["file_hash"] = fhash

    if chunks:
        vectorstore.add_documents(chunks)
    return len(chunks)


def ingest_folder(vectorstore, folder=DOCS_DIR):
    os.makedirs(folder, exist_ok=True)
    results = {}
    for name in sorted(os.listdir(folder)):
        if name.lower().endswith(".pdf"):
            results[name] = ingest_pdf(os.path.join(folder, name), name, vectorstore)
    return results


if __name__ == "__main__":
    vs = get_vectorstore()
    for fname, n in ingest_folder(vs).items():
        print(f"{fname}: {'already ingested' if n == 0 else f'{n} chunks added'}")
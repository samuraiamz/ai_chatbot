
from pathlib import Path
import chromadb

from pypdf import PdfReader
from docx import Document as WordDocument
from sentence_transformers import SentenceTransformer

# Configuration
DOCUMENT_FOLDER = Path("documents")
DATABASE_FOLDER = "chroma_db"

# Local embedding model
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# ChromaDB
client = chromadb.PersistentClient(
    path=DATABASE_FOLDER
)

collection = client.get_or_create_collection(
    name="local_documents"
)


def read_document(file_path):

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    elif extension == ".docx":
        document = WordDocument(str(file_path))
        return "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

    elif extension in [".txt", ".md"]:
        return file_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

    return ""


def split_text(text, chunk_size=1000, overlap=150):

    words = text.split()
    chunks = []

    for start in range(0, len(words), chunk_size - overlap):
        chunk = words[start:start + chunk_size]

        if chunk:
            chunks.append(" ".join(chunk))

    return chunks


def ingest_documents():

    files = [
        path for path in DOCUMENT_FOLDER.rglob("*")
        if path.suffix.lower() in
        [".pdf", ".docx", ".txt", ".md"]
    ]

    for file_path in files:

        print(f"Processing: {file_path}")

        text = read_document(file_path)

        if not text.strip():
            print("No extractable text found.")
            continue

        chunks = split_text(text)

        embeddings = embedding_model.encode(
            chunks
        ).tolist()

        ids = [
            f"{file_path.resolve()}_{i}"
            for i in range(len(chunks))
        ]

        metadatas = [
            {
                "source": str(file_path),
                "chunk": i
            }
            for i in range(len(chunks))
        ]

        # Replace previous indexed chunks for this file
        existing = collection.get(
            where={"source": str(file_path)}
        )

        if existing["ids"]:
            collection.delete(ids=existing["ids"])

        collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"Added {len(chunks)} chunks.")

    print("Document ingestion complete!")


if __name__ == "__main__":
    ingest_documents()

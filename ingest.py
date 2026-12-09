
from pathlib import Path
import hashlib

import chromadb

from pypdf import PdfReader
from docx import Document as WordDocument
from sentence_transformers import SentenceTransformer


DOCUMENT_FOLDER = Path("documents")
DATABASE_FOLDER = "chroma_db"

DOCUMENT_FOLDER.mkdir(exist_ok=True)

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path=DATABASE_FOLDER
)

collection = client.get_or_create_collection(
    name="local_documents"
)


def extract_document_pages(file_path):

    extension = file_path.suffix.lower()

    if extension == ".pdf":

        reader = PdfReader(str(file_path))
        pages = []

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            if text.strip():
                pages.append((page_number, text))

        return pages

    elif extension == ".docx":

        document = WordDocument(str(file_path))

        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

        return [(0, text)] if text.strip() else []

    elif extension in [".txt", ".md"]:

        text = file_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        return [(0, text)] if text.strip() else []

    return []


def split_text(text, chunk_size=1000, overlap=150):

    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        chunk = words[start:start + chunk_size]

        if chunk:
            chunks.append(" ".join(chunk))

    return chunks


def ingest_file(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    # Extract the document content
    extracted_pages = extract_document_pages(file_path)

    if not extracted_pages:
        raise ValueError(
            "No extractable text was found in this document."
        )

    documents = []
    metadatas = []
    ids = []

    # Create a stable ID based on the file path
    source = file_path.as_posix()

    for page_number, page_text in extracted_pages:

        chunks = split_text(page_text)

        for chunk_index, chunk in enumerate(chunks):

            document_id = (
                f"{source}_page_{page_number}_"
                f"chunk_{chunk_index}"
            )

            ids.append(document_id)
            documents.append(chunk)

            metadatas.append({
                "source": source,
                "page_number": page_number,
                "chunk": chunk_index
            })

    if not documents:
        raise ValueError("No document chunks were created.")

    # Generate embeddings
    embeddings = embedding_model.encode(
        documents
    ).tolist()

    # Remove existing indexed chunks for this source
    existing = collection.get(
        where={"source": source}
    )

    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    # Add the new document chunks
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(documents)


def ingest_documents():

    files = [
        path
        for path in DOCUMENT_FOLDER.rglob("*")
        if path.suffix.lower() in [
            ".pdf", ".docx", ".txt", ".md"
        ]
    ]

    for file_path in files:

        try:
            count = ingest_file(file_path)

            print(
                f"Indexed {file_path.name}: "
                f"{count} chunks"
            )

        except Exception as error:
            print(
                f"Failed to process {file_path.name}: "
                f"{error}"
            )


if __name__ == "__main__":
    ingest_documents()

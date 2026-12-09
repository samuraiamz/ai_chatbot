
from pathlib import Path
import chromadb

from pypdf import PdfReader
from docx import Document as WordDocument
from sentence_transformers import SentenceTransformer


DOCUMENT_FOLDER = Path("documents")
DATABASE_FOLDER = "chroma_db"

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
    """
    Extract text while preserving PDF page numbers.

    For DOCX, TXT and Markdown files, page numbers
    are not reliably available, so page_number is 0.
    """

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        reader = PdfReader(str(file_path))
        extracted_pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if text.strip():
                extracted_pages.append((page_number, text))

        return extracted_pages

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
    """
    Split text into overlapping chunks.
    """

    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk = words[start:start + chunk_size]

        if chunk:
            chunks.append(" ".join(chunk))

    return chunks


def ingest_documents():

    files = [
        path
        for path in DOCUMENT_FOLDER.rglob("*")
        if path.suffix.lower() in [
            ".pdf", ".docx", ".txt", ".md"
        ]
    ]

    if not files:
        print("No supported documents found.")
        return

    for file_path in files:

        print(f"\nProcessing: {file_path}")

        # Remove previously indexed content for this file
        existing = collection.get(
            where={"source": str(file_path)}
        )

        if existing["ids"]:
            collection.delete(
                ids=existing["ids"]
            )

        extracted_pages = extract_document_pages(file_path)

        if not extracted_pages:
            print("No extractable text found.")
            continue

        ids = []
        documents = []
        metadatas = []

        for page_number, page_text in extracted_pages:

            chunks = split_text(page_text)

            for chunk_index, chunk in enumerate(chunks):

                document_id = (
                    f"{file_path.resolve()}_"
                    f"page_{page_number}_"
                    f"chunk_{chunk_index}"
                )

                ids.append(document_id)
                documents.append(chunk)

                metadatas.append({
                    "source": str(file_path),
                    "page_number": page_number,
                    "chunk": chunk_index
                })

        if documents:

            embeddings = embedding_model.encode(
                documents
            ).tolist()

            collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas
            )

            print(
                f"Added {len(documents)} chunks "
                f"from {len(extracted_pages)} page(s)."
            )

    print("\nDocument ingestion complete!")


if __name__ == "__main__":
    ingest_documents()

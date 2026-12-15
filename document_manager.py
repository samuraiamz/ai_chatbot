
from pathlib import Path

from ingest import collection, ingest_file


DOCUMENT_FOLDER = Path("documents")

DOCUMENT_FOLDER.mkdir(exist_ok=True)


SUPPORTED_EXTENSIONS = [
    ".pdf",
    ".docx",
    ".txt",
    ".md"
]


def save_uploaded_document(uploaded_file):

    filename = Path(uploaded_file.name).name
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported document format.")

    destination = DOCUMENT_FOLDER / filename

    # Save the uploaded file
    destination.write_bytes(uploaded_file.getvalue())

    # Index the saved document
    chunk_count = ingest_file(destination)

    return destination, chunk_count


def get_indexed_documents():

    results = collection.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in results["metadatas"]:

        source = metadata["source"]

        if source not in documents:
            documents[source] = {
                "source": source,
                "chunks": 0
            }

        documents[source]["chunks"] += 1

    return list(documents.values())


def delete_document(source):

    source_path = Path(source)

    # Only allow deletion from the documents folder
    documents_root = DOCUMENT_FOLDER.resolve()
    resolved_source = source_path.resolve()

    if not resolved_source.is_relative_to(documents_root):
        raise ValueError("Invalid document path.")

    if resolved_source == documents_root:
        raise ValueError("Cannot delete the documents folder.")

    # Delete indexed chunks from ChromaDB
    collection.delete(
        where={"source": source_path.as_posix()}
    )

    # Delete the physical file
    if source_path.exists():
        source_path.unlink()

    return True

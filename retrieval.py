
import chromadb

from sentence_transformers import SentenceTransformer


client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = client.get_collection(
    name="local_documents"
)

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


def search_documents(question, number_of_results=5):

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    question_embedding = embedding_model.encode(
        [question]
    ).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=min(number_of_results, total_chunks)
    )

    retrieved_documents = []

    for i, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]

        retrieved_documents.append({
            "content": document,
            "source": metadata["source"],
            "page_number": metadata.get("page_number", 0),
            "chunk": metadata["chunk"],
            "distance": results["distances"][0][i]
        })

    return retrieved_documents


if __name__ == "__main__":

    question = input("Enter your question: ")

    results = search_documents(question)

    print("\nSEARCH RESULTS\n")

    for result in results:

        print("Source:", result["source"])

        if result["page_number"] > 0:
            print("Page:", result["page_number"])

        print("Chunk:", result["chunk"])
        print("Content:", result["content"])
        print("Distance:", result["distance"])
        print("-" * 60)

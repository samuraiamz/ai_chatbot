from pathlib import Path
import streamlit as st
from document_manager import (
    save_uploaded_document,
    get_indexed_documents,
    delete_document
)

from llm import ask_chatbot

# Page configuration
st.set_page_config(
    page_title="Document AI Assistant",
    page_icon="📚",
    layout="wide"
)


st.title("Document AI Assistant")

st.sidebar.header("Document Management")

# Upload documents
uploaded_files = st.sidebar.file_uploader(
    "Upload your documents",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True
)

if st.sidebar.button(
    "Upload and index documents",
    use_container_width=True
):

    if not uploaded_files:
        st.sidebar.warning("Please select a document first.")

    else:

        for uploaded_file in uploaded_files:

            try:

                with st.spinner(
                    f"Indexing {uploaded_file.name}..."
                ):

                    path, chunk_count = save_uploaded_document(
                        uploaded_file
                    )

                st.sidebar.success(
                    f"{uploaded_file.name}: "
                    f"{chunk_count} chunks indexed."
                )

            except Exception as error:

                st.sidebar.error(
                    f"Could not index {uploaded_file.name}: {error}"
                )


st.sidebar.divider()

# Display indexed documents
st.sidebar.subheader("Indexed Documents")

indexed_documents = get_indexed_documents()

if not indexed_documents:

    st.sidebar.info("No documents have been indexed yet.")

else:

    for document in indexed_documents:

        source = document["source"]
        filename = Path(source).name

        st.sidebar.write(f"📄 {filename}")

        st.sidebar.caption(
            f"{document['chunks']} indexed chunks"
        )

        if st.sidebar.button(
            f"Delete {filename}",
            key=f"delete_{source}",
            use_container_width=True
        ):

            try:

                delete_document(source)

                st.sidebar.success(
                    f"{filename} deleted."
                )

                st.rerun()

            except Exception as error:

                st.sidebar.error(str(error))


# Page heading
st.title("📚 Document AI Assistant")

st.write(
    "Ask questions about documents stored "
    "on your computer."
)

st.title("Document AI Assistant")

st.sidebar.header("Document Management")

# Upload documents
uploaded_files = st.sidebar.file_uploader(
    "Upload your documents",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True
)

if st.sidebar.button(
    "Upload and index documents",
    use_container_width=True
):

    if not uploaded_files:
        st.sidebar.warning("Please select a document first.")

    else:

        for uploaded_file in uploaded_files:

            try:

                with st.spinner(
                    f"Indexing {uploaded_file.name}..."
                ):

                    path, chunk_count = save_uploaded_document(
                        uploaded_file
                    )

                st.sidebar.success(
                    f"{uploaded_file.name}: "
                    f"{chunk_count} chunks indexed."
                )

            except Exception as error:

                st.sidebar.error(
                    f"Could not index {uploaded_file.name}: {error}"
                )


st.sidebar.divider()

# Display indexed documents
st.sidebar.subheader("Indexed Documents")

indexed_documents = get_indexed_documents()

if not indexed_documents:

    st.sidebar.info("No documents have been indexed yet.")

else:

    for document in indexed_documents:

        source = document["source"]
        filename = Path(source).name

        st.sidebar.write(f"📄 {filename}")

        st.sidebar.caption(
            f"{document['chunks']} indexed chunks"
        )

        if st.sidebar.button(
            f"Delete {filename}",
            key=f"delete_{source}",
            use_container_width=True
        ):

            try:

                delete_document(source)

                st.sidebar.success(
                    f"{filename} deleted."
                )

                st.rerun()

            except Exception as error:

                st.sidebar.error(str(error))

# Initialise conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display existing conversation
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("View source documents"):

                for source in message["sources"]:

                    st.write(
                        f"**Document:** {source['source']}"
                    )

                    st.write(
                        f"**Chunk:** {source['chunk']}"
                    )


# Clear conversation button
if st.sidebar.button("Clear conversation"):

    st.session_state.messages = []
    st.rerun()


# Chat input
question = st.chat_input(
    "Ask something about your documents..."
)


if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            try:

                answer, sources = ask_chatbot(question)

                st.markdown(answer)

                # Display document sources
                if sources:

                    with st.expander("View source documents"):

                        for source in sources:

                            st.write(
                                f"**Document:** {source['source']}"
                            )

                            st.write(
                                f"**Chunk:** {source['chunk']}"
                            )

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:

                st.error(
                    f"An error occurred: {error}"
                )

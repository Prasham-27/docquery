"""Streamlit entry point for docquery."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (  # noqa: E402
    ANSWER_ERROR_PREFIX,
    ANSWER_SPINNER,
    APP_TAGLINE,
    APP_TITLE,
    ASSISTANT_ROLE,
    CHAT_INPUT_PLACEHOLDER,
    CHUNK_COUNT_LABEL,
    CLEAR_CONVERSATION_LABEL,
    CONTENT_KEY,
    CURRENT_DOCUMENT_LABEL,
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_LABEL,
    INDEX_ERROR_PREFIX,
    INDEX_SUCCESS_MESSAGE,
    INDEXING_SPINNER,
    NO_DOCUMENT_LABEL,
    NO_API_KEY_ERROR,
    NO_DOCUMENT_WARNING,
    OPENAI_API_KEY_ENV,
    ROLE_KEY,
    SUPPORTED_FILE_TYPES,
    UPLOAD_LABEL,
    USER_ROLE,
)
from src.ingestion import ingest_uploaded_file, load_vectorstore  # noqa: E402
from src.retrieval import answer_question  # noqa: E402


def initialize_session_state() -> None:
    """Initialize Streamlit session state values.

    Args:
        None.

    Returns:
        None.

    Raises:
        None.
    """
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = load_vectorstore()
    if "document_name" not in st.session_state:
        st.session_state.document_name = None
    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = 0
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = set()


def render_sidebar() -> None:
    """Render upload controls and document metadata.

    Args:
        None.

    Returns:
        None.

    Raises:
        None.
    """
    with st.sidebar:
        st.header(APP_TITLE)
        uploaded_file = st.file_uploader(
            UPLOAD_LABEL,
            type=SUPPORTED_FILE_TYPES,
            accept_multiple_files=False,
        )

        if uploaded_file is not None:
            process_upload(uploaded_file)

        if st.button(CLEAR_CONVERSATION_LABEL, use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.caption(CURRENT_DOCUMENT_LABEL)
        st.write(st.session_state.document_name or NO_DOCUMENT_LABEL)
        st.caption(CHUNK_COUNT_LABEL)
        st.write(st.session_state.chunk_count)
        st.caption(EMBEDDING_MODEL_LABEL)
        st.write(EMBEDDING_MODEL)


def process_upload(uploaded_file: Any) -> None:
    """Ingest an uploaded document once per Streamlit session.

    Args:
        uploaded_file: Streamlit uploaded file object.

    Returns:
        None.

    Raises:
        None.
    """
    file_key = f"{uploaded_file.name}:{uploaded_file.size}"
    if file_key in st.session_state.processed_files:
        return

    try:
        with st.spinner(INDEXING_SPINNER):
            vectorstore, chunk_count = ingest_uploaded_file(
                file=uploaded_file,
                filename=uploaded_file.name,
            )
        st.session_state.vectorstore = vectorstore
        st.session_state.document_name = uploaded_file.name
        st.session_state.chunk_count = chunk_count
        st.session_state.processed_files.add(file_key)
        st.success(INDEX_SUCCESS_MESSAGE)
    except Exception as exc:
        st.error(f"{INDEX_ERROR_PREFIX}: {exc}")


def render_chat() -> None:
    """Render the chat transcript and handle new questions.

    Args:
        None.

    Returns:
        None.

    Raises:
        None.
    """
    st.title(APP_TITLE)
    st.caption(APP_TAGLINE)

    for message in st.session_state.messages:
        with st.chat_message(message[ROLE_KEY]):
            st.markdown(message[CONTENT_KEY])

    question = st.chat_input(CHAT_INPUT_PLACEHOLDER)
    if question is None:
        return

    st.session_state.messages.append({ROLE_KEY: USER_ROLE, CONTENT_KEY: question})
    with st.chat_message(USER_ROLE):
        st.markdown(question)

    if st.session_state.vectorstore is None:
        with st.chat_message(ASSISTANT_ROLE):
            st.warning(NO_DOCUMENT_WARNING)
        st.session_state.messages.append(
            {ROLE_KEY: ASSISTANT_ROLE, CONTENT_KEY: NO_DOCUMENT_WARNING}
        )
        return

    with st.chat_message(ASSISTANT_ROLE):
        with st.spinner(ANSWER_SPINNER):
            try:
                result = answer_question(
                    question=question,
                    vectorstore=st.session_state.vectorstore,
                    chat_history=st.session_state.messages[:-1],
                )
                st.markdown(result.answer)
                st.session_state.messages.append(
                    {ROLE_KEY: ASSISTANT_ROLE, CONTENT_KEY: result.answer}
                )
            except Exception as exc:
                message = f"{ANSWER_ERROR_PREFIX}: {exc}"
                st.error(message)
                st.session_state.messages.append(
                    {ROLE_KEY: ASSISTANT_ROLE, CONTENT_KEY: message}
                )


def main() -> None:
    """Run the Streamlit application.

    Args:
        None.

    Returns:
        None.

    Raises:
        None.
    """
    load_dotenv()
    st.set_page_config(page_title=APP_TITLE, page_icon="DQ", layout="wide")
    initialize_session_state()

    if not os.getenv(OPENAI_API_KEY_ENV):
        st.sidebar.warning(NO_API_KEY_ERROR)

    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()

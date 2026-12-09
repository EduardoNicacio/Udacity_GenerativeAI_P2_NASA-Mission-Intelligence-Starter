#!/usr/bin/env python3
"""NASA Mission Intelligence Chat with integrated RAGAS Evaluation.

Interactive Streamlit chat application that combines RAG retrieval,
LLM generation, and real-time RAGAS evaluation for NASA missions Q&A.
"""

import logging
from pathlib import Path

import streamlit as st
import os

import ragas_evaluator
import rag_client
import llm_client

from typing import Any, Dict, List, Optional, Tuple

# RAGAS imports
try:
    from ragas import SingleTurnSample

    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False
    st.warning("RAGAS not available. Install with: pip install ragas")

# Page configuration
st.set_page_config(
    page_title="NASA Space Mission Chat",
    page_icon="👨🏻‍🚀",
    layout="centered",
    initial_sidebar_state="auto",
    menu_items={
        "Get Help": "https://github.com/EduardoNicacio/cd13318-exercises-project/blob/main/Project-NASA-Mission-Intelligence-Starter/Readme.md",
        "Report a bug": "mailto:eduardo.nicacio@accenture.com",
        "About": """
        # NASA Space Mission Chat.
        
        Interactive Streamlit chat application that combines RAG retrieval, LLM generation, and real-time RAGAS evaluation for NASA mission Q&A.
        
        This project is the author's submission for the Course 2 (CD13318) of the **Generative AI** nanodegree on [Udacity](https://www.udacity.com/).
        
        Copyright 2026 Eduardo Nicacio. All rights reserved.""",
    },
)

# Configure logging.  The log directory is git-ignored, so it may be missing in
# a fresh checkout; create it (or fall back to console logging) before building
# the FileHandler so startup never fails on a missing folder.
LOG_DIR = Path(__file__).resolve().parent / "logs"
try:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _log_handlers = [logging.FileHandler(LOG_DIR / "chat.log")]
except OSError:
    _log_handlers = []
_log_handlers.append(logging.StreamHandler())

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=_log_handlers,
)
logger = logging.getLogger(__name__)


def process_documents(docs_result: Any) -> Tuple[str, List[str]]:
    """
    Safely extracts documents from `docs_result` and returns:
        - A formatted context string (empty if no docs).
        - A list of document strings that can be safely consumed by downstream code.

    ChromaDB returns nested lists (one per query), so the raw dictionary is
    handled by :func:`rag_client.build_context`, which unpacks the first
    query's documents/metadatas, pairs them, deduplicates snippets and returns
    the exact excerpt strings that were formatted into the context.
    """
    return rag_client.build_context(docs_result)


def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """
    Discover available ChromaDB backends in the project directory.

    This helper scans the configured data directories for pre-computed embeddings and returns a mapping of backend keys to metadata describing each collection.
    The returned dictionary has the following structure:

        {
            "backend_key": {
                "display_name": str,
                "directory": str,
                "collection_name": str,
                ...
            },
            ...
        }

    The function is used by the Streamlit sidebar to populate the document-collection selector.

    Parameters
    ----------
    None

    Returns
    -------
    Dict[str, Dict[str, str]]
        A mapping of backend identifiers to their metadata.
        An empty dictionary indicates that no backends were found.

    Notes
    -----
    * The discovery logic is delegated to :func:`rag_client.discover_chroma_backends`.
    * Errors are logged by the underlying implementation but never raised; an empty result simply means “no collections available”.
    """
    return rag_client.discover_chroma_backends()


def start_rag_system(
    chroma_dir: str, collection_name: str, openai_api_key: Optional[str] = None
):
    """
    Initialize a ChromaDB collection for retrieval.

    The function wraps :func:`rag_client.initialize_rag_system` and captures any exception, converting it into a user-friendly tuple rather than propagating the exception.
    This behavior allows the Streamlit UI to display an informative error message without crashing.

    Parameters
    ----------
    chroma_dir : str
        Path to the directory containing the Chroma database files.
    collection_name : str
        Name of the collection within the Chroma database that holds the document embeddings.
    openai_api_key : str, optional
        Key used to attach the same OpenAI embedding function that the
        ingestion pipeline used, so question embeddings match document
        embeddings.  Falls back to OPENAI_API_KEY / CHROMA_OPENAI_API_KEY.

    Returns
    -------
    Tuple[Collection, bool, Optional[str]]
        * ``collection`` - The loaded Chroma collection object used for subsequent retrieval operations.
        It may be ``None`` if initialization failed.
        * ``success`` - ``True`` when the collection was loaded successfully; otherwise ``False``.
        * ``error`` - A human-readable error message in case of failure, or ``None`` on success.

    Notes
    -----
    * The returned ``collection`` is passed to :func:`retrieve_documents`.
    * If ``success`` is ``False``, the UI should abort further processing and display ``error``.
    """
    try:
        return rag_client.initialize_rag_system(
            chroma_dir, collection_name, openai_api_key
        )
    except Exception as e:
        return None, False, str(e)


def retrieve_documents(
    collection,
    query: str,
    n_results: int = 3,
    mission_filter: Optional[str] = None,
) -> Optional[Dict]:
    """
    Retrieve relevant documents from a ChromaDB collection with optional filtering.

    The underlying call is delegated to :func:`rag_client.retrieve_documents`.  Errors are caught and reported in the Streamlit UI rather than raising an exception.

    Parameters
    ----------
    collection : Collection
        The Chroma collection object returned by :func:`start_rag_system`.
        It is used to perform similarity search.
    query : str
        Natural-language question or prompt for which the system should retrieve supporting documents.
    n_results : int, default=3
        Number of top-ranked documents to return.  The value must be a positive integer; values larger than the number of available documents are silently capped by Chroma.
    mission_filter : Optional[str], default=None
        If provided, restricts the search to documents whose metadata contains a ``mission`` field matching this string.
        Pass ``None`` or an empty string to disable filtering.

    Returns
    -------
    Optional[Dict]
        A dictionary with two keys:

            * ``documents`` - List[str] of retrieved document texts.
            * ``metadatas`` - List[Dict] containing the metadata for each corresponding document.

        If an error occurs during retrieval, the function logs the exception via :func:`streamlit.error` and returns ``None``.

    Notes
    -----
    * The returned lists are guaranteed to have equal length (up to ``n_results``).
    * The ``mission_filter`` is applied at the metadata level; it does **not** affect the similarity score.
    """
    try:
        return rag_client.retrieve_documents(
            collection, query, n_results, mission_filter
        )
    except Exception as e:
        logger.error(f"Error retrieving documents: {e}")
        st.error("Error retrieving documents...")
        return None


def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """
    Format retrieved documents into a single context string.

    The resulting string is intended to be concatenated with the user prompt and passed as the ``context`` argument to :func:`generate_response`.  It provides the LLM with the relevant background material in a readable format.

    Parameters
    ----------
    documents : List[str]
        The raw text of the documents returned by the retrieval step.
    metadatas : List[Dict]
        Metadata dictionaries corresponding to each document.
        These are typically used for provenance or display purposes but are not required for the LLM prompt.

    Returns
    -------
    str
        A single string that concatenates all documents in a readable format suitable for inclusion in an LLM prompt.  The exact formatting is defined by :func:`rag_client.format_context`.

    Notes
    -----
    * This helper simply forwards its arguments to the implementation in ``rag_client``; it does not perform any additional processing.
    """
    return rag_client.format_context(documents, metadatas)


def generate_response(
    openai_key: str,
    user_message: str,
    context: str,
    conversation_history: List[Dict],
    model: str = "gpt-4o-mini",
) -> str:
    """
    Generate an LLM response using OpenAI's API.

    The function calls :func:`llm_client.generate_response` and catches any exception, converting it into an error message rather than propagating the exception.  This allows the Streamlit UI to continue running even if the OpenAI request fails.

    Parameters
    ----------
    openai_key : str
        The OpenAI API key used for authentication.
    user_message : str
        The latest user prompt that should be answered by the model.
    context : str
        A string containing relevant documents or background information to condition the generation.
        This is typically produced by :func:`format_context`.
    conversation_history : List[Dict]
        A list of previous chat messages in the form ``{"role": ..., "content": ...}`` that represents the dialogue context up to but excluding the current user message.
    model : str, default="gpt-4o-mini"
        Identifier of the OpenAI model to use for generation.

    Returns
    -------
    str
        The assistant's reply text if the request succeeds; otherwise a human-readable error string prefixed with ``"Error generating response:"``.

    Notes
    -----
    * ``conversation_history`` is passed verbatim to the LLM API, so it should include all prior exchanges in chronological order.
    * If an exception occurs (e.g., network failure or rate limit), the returned string will start with “Error generating response…”.
    """
    try:
        return llm_client.generate_response(
            openai_key, user_message, context, conversation_history, model
        )
    except Exception as e:
        logger.error(f"Error generating response: {e}")
        return "Error generating response..."


def verify_response_quality(
    question: str, answer: str, contexts: List[str], reference: str
) -> Dict[str, Any]:
    """
    Evaluate the quality of an LLM response using RAGAS metrics.

    The function delegates to :func:`ragas_evaluator.evaluate_response_quality` and handles any exception by returning an error entry.  This design keeps the Streamlit UI responsive even when RAGAS fails.

    Parameters
    ----------
    question : str
        The original user query that prompted the assistant's reply.
    answer : str
        The text generated by the model that is being evaluated.
    contexts : List[str]
        A list of document texts that were used as context during generation.
        These are passed to RAGAS for relevance and faithfulness scoring.

    Returns
    -------
    Dict[str, float]
        A mapping from metric names (e.g., ``"faithfulness"``, ``"relevance"``,
        ``"answer_extraction"``) to their corresponding scores in the range [0.0, 1.0].
        If an exception occurs during evaluation, a dictionary containing a single key ``"error"`` with a descriptive message is returned instead.

    Notes
    -----
    * The ``contexts`` list should match the documents that were actually fed into the LLM prompt; otherwise the metrics may be misleading.
    * RAGAS requires the original question and answer to compute faithfulness, so both are mandatory arguments.
    """
    try:
        return ragas_evaluator.evaluate_response_quality(
            question, answer, contexts, reference
        )
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        return {"error": "Evaluation failed..."}  # type: ignore


def show_evaluation_metrics(scores: Dict[str, Any]):
    """
    Render RAGAS evaluation metrics in the Streamlit sidebar.

    The sidebar UI shows each metric as a percentage and includes a progress bar visualizing the score.  Errors are displayed using :func:`streamlit.sidebar.error`.

    Parameters
    ----------
    scores : Dict[str, float]
        A dictionary of metric names to numeric scores produced by :func:`verify_response_quality`.
        If the dictionary contains an ``"error"``, the function displays the error message instead of rendering metrics.

    Returns
    -------
    None

    Notes
    -----
    * The progress bar is clamped between 0.0 and 1.0; values outside this range are automatically capped.
    * Metrics that could not be computed are reported under ``"score_errors"``
    and displayed as a warning; they are not shown as a 0% score.
    * This function should be called after a successful evaluation to provide immediate visual feedback to the user.
    """
    if "error" in scores:
        st.sidebar.error(f"Evaluation Error: {scores['error']}")
        return

    st.sidebar.subheader("🎯 Response Quality")

    for metric_name, score in scores.items():
        if isinstance(score, (int, float)):
            st.sidebar.metric(
                label=metric_name.replace("_", " ").title(),
                value=f"{score*100:.1f}%",
                delta=None,
            )
            st.sidebar.progress(min(max(score, 0.0), 1.0))

    score_errors = scores.get("score_errors") or {}
    if isinstance(score_errors, dict) and score_errors:
        st.sidebar.warning("Some metrics could not be computed")
        for metric_name, message in score_errors.items():
            st.sidebar.caption(
                f"**{metric_name.replace('_', ' ').title()}**: {message}"
            )


def main():
    """
    Entry point for the NASA Space Mission Chat Streamlit application.

    This function orchestrates the UI layout, handles user input, performs document retrieval, LLM generation, and optional RAGAS evaluation.  It also manages session state to preserve chat history across interactions.

    Key responsibilities:

    1. **Configuration Sidebar** - Allows selection of backend collection, OpenAI key, model, retrieval settings (number of documents, mission filter), and toggling of RAGAS evaluation.
    2. **RAG System Initialization** - Loads the selected ChromaDB collection via :func:`start_rag_system`.  If initialization fails, an error is shown and the app stops.
    3. **Chat Rendering** - Displays all messages stored in ``st.session_state["messages"]`` using Streamlit's chat components.
    4. **User Prompt Handling** - Captures a new user prompt with :func:`streamlit.chat_input`, then:
    - Retrieves relevant documents via :func:`retrieve_documents`.
    - Formats the retrieved context with :func:`format_context`.
    - Generates an assistant reply with :func:`generate_response`.
    - Optionally evaluates the reply using :func:`verify_response_quality` and displays metrics via :func:`show_evaluation_metrics`.
    5. **Session State Management** - Stores chat history, selected backend, last evaluation scores, and last retrieved contexts in ``st.session_state`` to persist across reruns.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Notes
    -----
    * The function is intended to be called only once, typically via ``if __name__ == "__main__": main()`` at the bottom of the script.
    * Session state keys used:
    - ``messages`` - List[Dict] of chat messages.
    - ``current_backend`` - Key of the currently selected backend collection.
    - ``last_evaluation`` - Most recent RAGAS score dictionary (or ``None``).
    - ``last_contexts`` - List[str] of document texts used for the last response.
    * The call to :func:`st.cache_resource.clear()` ensures that a new backend selection forces re-initialization of the Chroma collection.
    """
    st.title("🚀 NASA Space Mission Chat")
    st.markdown(
        "Engage with an AI-powered system to discuss NASA space missions, featuring real-time quality assessment to ensure accuracy and reliability."
    )

    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "current_backend" not in st.session_state:
        st.session_state.current_backend = None
    if "last_evaluation" not in st.session_state:
        st.session_state.last_evaluation = None
    if "last_contexts" not in st.session_state:
        st.session_state.last_contexts = []

    # Sidebar for configuration
    with st.sidebar:
        # Sidebar Header
        st.header("🛠️ Configuration")

        # Discover available backends
        with st.spinner("Discovering ChromaDB backends..."):
            available_backends = discover_chroma_backends()

        if not available_backends:
            st.error("No ChromaDB backends found!")
            st.info(
                "Please run the embeddings pipeline first:\n"
                "`python embedding_pipeline.py --openai-key YOUR_KEY --data-path ./data_text`"
            )
            st.stop()

        st.divider()

        # 1. Document collection
        st.subheader("🗂️ Document collections")
        backend_options = {k: v["display_name"] for k, v in available_backends.items()}

        selected_backend_key = st.selectbox(
            "Select Document Collection",
            options=list(backend_options.keys()),
            format_func=lambda x: backend_options[x],
            help="Choose which document collection to use in the Chat",
        )

        selected_backend = available_backends[selected_backend_key]

        st.divider()

        # API Key input
        st.subheader("✦ OpenAI settings")
        openai_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=os.getenv("OPENAI_API_KEY", ""),
            help="Enter your OpenAI API key",
        )

        if not openai_key:
            st.warning("Please enter your OpenAI API key")
            st.stop()
        else:
            os.environ["CHROMA_OPENAI_API_KEY"] = openai_key

        # Model selection
        model_choice = st.selectbox(
            "OpenAI Model",
            options=["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
            help="Choose the OpenAI model for responses",
        )

        st.divider()

        # Retrieval settings
        st.subheader("📥 Retrieval settings")
        num_docs = st.slider("Documents to retrieve", 1, 10, 3)

        # Mission filtering
        mission_filter = st.selectbox(
            "Filter by Mission",
            options=["all", "apollo_11", "apollo_13", "challenger"],
            help="Restrict sources to a specific mission",
        )

        st.divider()

        st.subheader("📊 Batch evaluation")

        if st.button("Run batch evaluation on dataset"):
            with st.spinner("Running retrieval, generation and evaluation…"):
                results = ragas_evaluator.evaluate_batch(
                    "data_text/evaluation_dataset.txt",
                    chroma_dir=selected_backend["directory"],
                    collection_name=selected_backend["collection_name"],
                    openai_api_key=openai_key,
                    model=model_choice,
                    n_results=num_docs,
                    mission_filter=(
                        None if mission_filter == "all" else mission_filter
                    ),
                )
                if "error" in results and "per_question" not in results:
                    st.error(results["error"])
                else:
                    summary = results.get("evaluation_summary", {})
                    if summary.get("with_metric_errors") or summary.get(
                        "pipeline_errors"
                    ):
                        st.warning(
                            "Batch evaluation completed with errors "
                            "(retrieval → generation → metrics). "
                            "See per-question status and score_errors."
                        )
                    else:
                        st.success(
                            "Batch evaluation completed "
                            "(retrieval → generation → metrics)."
                        )
                    st.caption(
                        "Results saved to: "
                        f"{results.get('metadata', {}).get('output_path', 'n/a')}"
                    )
                    st.markdown("**Aggregate metrics**")
                    st.json(results.get("aggregate", {}))
                    with st.expander("Per-question details"):
                        st.json(results.get("per_question", []))

        st.divider()

        # Real-time evaluation settings
        st.subheader("🧠 Real-time evaluation settings")
        enable_evaluation = st.checkbox(
            "Enable Quality feedback", value=RAGAS_AVAILABLE
        )

        # New: optional reference answer for BLEU/ROUGE
        reference_answer = st.text_area(
            "Reference Answer (optional)",
            height=80,
            help="If provided, BLEU and ROUGE will be computed against this text.",
        )

        # Display evaluation metrics if available
        if st.session_state.last_evaluation and enable_evaluation:
            show_evaluation_metrics(st.session_state.last_evaluation)

        st.divider()

        st.html(
            "<span>Crafted with ❤️ by <a href='https://github.com/eduardonicacio' target='_blank'>Eduardo Nicacio</a></span>"
        )

        # Initialize RAG system when backend changes
        if st.session_state.current_backend != selected_backend_key:
            st.session_state.current_backend = selected_backend_key
            st.cache_resource.clear()

    # Initialize RAG system
    with st.spinner("Initializing datasets..."):
        collection, success, error = start_rag_system(
            selected_backend["directory"],
            selected_backend["collection_name"],
            openai_key,
        )

    if not success:
        st.error(f"Failed to initialize datasets: {error}")
        st.stop()

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input(
        "Explore the universe with NASA! Ask anything about space missions, from Apollo to Artemis and beyond."
    ):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating response..."):
                # Retrieve relevant documents with optional mission filter
                docs_result = retrieve_documents(
                    collection,
                    prompt,
                    num_docs,
                    mission_filter if mission_filter != "all" else None,
                )

                # Format context
                context, contexts_list = process_documents(docs_result)

                # Generate response
                try:
                    response = generate_response(
                        openai_key,
                        prompt,
                        context,  # may be empty if no docs
                        st.session_state.messages[:-1],
                        model_choice,
                    )
                except ValueError as e:
                    logger.error(f"LLM generation error: {e}")
                    response = (
                        "I couldn't find enough information to answer your question."
                    )

                logger.info(f"User query: {prompt}")
                logger.info(f"Model response: {response}")
                st.markdown(response)

                # Evaluate response quality if enabled
                if enable_evaluation and RAGAS_AVAILABLE:
                    with st.spinner("Evaluating response quality..."):
                        evaluation_scores = verify_response_quality(
                            prompt, response, contexts_list, reference=reference_answer
                        )
                        st.session_state.last_evaluation = evaluation_scores

        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()


if __name__ == "__main__":
    main()

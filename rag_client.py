"""
RAG Client for NASA Mission Intelligence System.

The module exposes a small API that allows users to discover
ChromaDB persistence back-ends, initialise a connection to a specific
collection, query the collection for relevant documents and format the
results into a single context string suitable for feeding to an LLM.

Typical usage flow:

>>> backends = discover_chroma_backends()
>>> key, info = next(iter(backends.items()))
>>> collection, ok, err = initialize_rag_system(info["directory"], info["collection_name"])
>>> if not ok:
...     raise RuntimeError(f"Failed to initialise RAG: {err}")
>>> results = retrieve_documents(collection, "What was the launch date of Apollo 11?")
>>> context, excerpts = build_context(results)

Dependencies
------------
* `chromadb` - The persistence layer used by NASA's Mission Intelligence System.
* Standard library modules: :mod:`os`, :mod:`sys`, :mod:`pathlib`, :mod:`logging`, and :mod:`typing`.

Logging
-------
All functions log informational messages to ``logs/rag_client.log`` as well
as to the console.  The log directory is created automatically when the module
is imported, so a fresh checkout (where ``logs/`` is git-ignored) still starts
cleanly.  Errors are logged with level ``ERROR`` but never raised, so callers
can safely inspect return values for failure status.

Notes
-----
* The module is intentionally lightweight; it does not perform any network I/O or heavy computation beyond what ChromaDB provides.
* All functions are synchronous and thread-safe as long as the underlying :class:`chromadb.PersistentClient` instance is used from a single thread.
"""

import os
import sys

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import logging

# The log directory is git-ignored, so a fresh checkout does not contain it.
# Create it *before* constructing the FileHandler, otherwise importing this
# module raises FileNotFoundError and prevents the application from starting.
LOG_DIR = Path(__file__).resolve().parent / "logs"
try:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _log_handlers: List[logging.Handler] = [
        logging.FileHandler(LOG_DIR / "rag_client.log")
    ]
except OSError as exc:  # pragma: no cover - read-only or restricted checkouts
    _log_handlers = []
    print(f"Warning: could not create log directory {LOG_DIR}: {exc}", file=sys.stderr)
_log_handlers.append(logging.StreamHandler())

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=_log_handlers,
)
logger = logging.getLogger(__name__)

# Default embedding model; must match the model used during ingestion.
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """
    Discover available ChromaDB persistence back-ends in the current project directory.

    The function recursively scans the working directory for subdirectories whose
    names contain the substring ``chroma`` (case-insensitive).  For each candidate
    it attempts to instantiate a :class:`chromadb.PersistentClient` and list its
    collections.  A mapping is returned that associates a unique key of the form
    ``<dir>_<collection>`` with a metadata dictionary describing the backend.

    Parameters
    ----------
    None

    Returns
    -------
    Dict[str, Dict[str, str]]
        Mapping from a unique key to a backend information dictionary.  Each value
        contains:

        * ``directory`` - Absolute path to the ChromaDB persistence directory.
        * ``collection_name`` - Name of the collection.
        * ``display_name`` - Human-readable string summarizing the collection and document
            count, e.g. ``"MissionDocs (chroma_01) [42 docs]"``.
        * ``doc_count`` - Number of documents in the collection; 0 if unknown or an error
            occurred.

    Notes
    -----
    * If a directory cannot be accessed or an exception occurs while connecting,
        a fallback entry is added with key ``<dir>_error`` and ``doc_count`` set to 0.
        The error message is truncated to 80 characters for display.
    * All errors are logged at level ``ERROR`` but never raised; callers should
        inspect the returned dictionary for any entries ending in ``"_error"``.
    * The function does **not** perform any network I/O - it only interacts with
        local persistence stores.

    Examples
    --------
    >>> backends = discover_chroma_backends()
    >>> for key, info in backends.items():
    ...     print(key, info['display_name'])
    """
    chromadb_backends: Dict[str, Dict[str, str]] = {}
    current_dir = Path(".")

    # Find directories matching the 'chroma' naming pattern
    chroma_dirs = [
        d for d in current_dir.rglob("*") if d.is_dir() and "chroma" in d.name.lower()
    ]

    for chroma_dir in chroma_dirs:
        try:
            client = chromadb.PersistentClient(path=str(chroma_dir))
            collections = client.list_collections()

            for col in collections:
                key = f"{chroma_dir.name}_{col.name}"
                try:
                    doc_count = col.count()
                except Exception:
                    doc_count = 0

                chromadb_backends[key] = {  # type: ignore
                    "directory": str(chroma_dir),
                    "collection_name": col.name,
                    "display_name": f"{col.name} ({chroma_dir.name}) [{doc_count} docs]",
                    "doc_count": doc_count,
                }

                logger.info(f"ChromaDB collection found: '{col.name}'")

        except Exception as e:
            fallback_key = f"{chroma_dir.name}_error"
            chromadb_backends[fallback_key] = {  # type: ignore
                "directory": str(chroma_dir),
                "collection_name": "unknown",
                "display_name": f"{chroma_dir.name} (error: {str(e)[:80]})",
                "doc_count": 0,
            }
            logger.error(f"An error has occurred: {str(e)}")

    return chromadb_backends


def normalize_api_key(api_key: Optional[str]) -> Optional[str]:
    """Strip whitespace and optional surrounding quotes from an API key.

    Keys are sometimes copied from a ``.env`` file with quotes (e.g.
    ``OPENAI_API_KEY="voc-..."``).  Normalizing here keeps the vocareum
    endpoint detection (and therefore the embedding model/endpoint match with
    ingestion) working in that case.
    """
    if not api_key:
        return api_key
    return api_key.strip().strip('"').strip("'")


def _resolve_openai_api_key(openai_api_key: Optional[str] = None) -> Optional[str]:
    """Return the first available OpenAI API key.

    Priority: explicit argument, then ``OPENAI_API_KEY`` and finally
    ``CHROMA_OPENAI_API_KEY`` (the variable populated by the Streamlit app).
    """
    return normalize_api_key(
        openai_api_key
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("CHROMA_OPENAI_API_KEY")
    )


def build_embedding_function(
    api_key: str, embedding_model: Optional[str] = None
) -> OpenAIEmbeddingFunction:
    """Build the OpenAI embedding function shared by ingestion and retrieval.

    The configuration mirrors ``ChromaEmbeddingPipelineTextOnly`` (model name,
    API key and vocareum base URL) so that questions are embedded with the same
    model and endpoint that produced the stored document embeddings.
    """
    api_key = normalize_api_key(api_key) or ""
    model_name = embedding_model or os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    api_base = (
        "https://openai.vocareum.com/v1"
        if api_key.lower().startswith("voc")
        else None
    )
    return OpenAIEmbeddingFunction(
        api_key=api_key,
        api_base=api_base,
        model_name=model_name,
    )


def initialize_rag_system(
    chroma_dir: str,
    collection_name: str,
    openai_api_key: Optional[str] = None,
    embedding_model: Optional[str] = None,
) -> Tuple:
    """
    Initialise a connection to a specific ChromaDB collection.

    Parameters
    ----------
    chroma_dir : str
        Path to the directory containing the persistent ChromaDB store.
    collection_name : str
        Name of the collection to retrieve.
    openai_api_key : str, optional
        Key used to build the OpenAI embedding function.  When omitted,
        ``OPENAI_API_KEY`` and ``CHROMA_OPENAI_API_KEY`` are tried.
    embedding_model : str, optional
        OpenAI embedding model used during ingestion.  Defaults to
        ``EMBEDDING_MODEL`` or ``text-embedding-3-small``.

    Returns
    -------
    Tuple[Optional[chromadb.Collection], bool, str]
        * The first element is a :class:`chromadb.Collection` instance if
            successful; otherwise ``None``.
        * The second element is a boolean indicating success (`True`) or failure
            (`False`).
        * The third element contains an error message string on failure;
            empty string on success.

    Notes
    -----
    * Internally the function creates a :class:`chromadb.PersistentClient`
        pointing at ``chroma_dir`` and then calls :meth:`get_collection` with
        the **same OpenAI embedding function** used by the ingestion pipeline.
        Attaching it explicitly avoids ChromaDB falling back to its default
        embedding function, which would produce incompatible question vectors.
    * Any exception raised during client creation or collection retrieval is
        caught; the tuple indicates failure.  No exceptions are propagated.
    * The returned collection can be passed directly to
        :func:`retrieve_documents` for querying.

    Examples
    --------
    >>> collection, ok, err = initialize_rag_system("/path/to/chroma", "MissionDocs")
    >>> if not ok:
    ...     raise RuntimeError(f"Failed to initialise RAG: {err}")
    """
    try:
        api_key = _resolve_openai_api_key(openai_api_key)
        if not api_key:
            message = (
                "No OpenAI API key available for query embeddings. Provide one "
                "or set OPENAI_API_KEY / CHROMA_OPENAI_API_KEY."
            )
            logger.error(message)
            return None, False, message

        embedding_function = build_embedding_function(api_key, embedding_model)
        client = chromadb.PersistentClient(path=chroma_dir)
        collection = client.get_collection(
            name=collection_name,
            embedding_function=embedding_function,  # type: ignore[arg-type]
        )
        logger.info(
            f"Reopened collection '{collection_name}' at '{chroma_dir}' using "
            f"embedding model '{getattr(embedding_function, 'model_name', embedding_model or DEFAULT_EMBEDDING_MODEL)}'"
        )
        return collection, True, ""
    except Exception as e:
        logger.error(f"An error has occurred: {str(e)}")
        return None, False, str(e)


def retrieve_documents(
    collection,
    query: str,
    n_results: int = 3,
    mission_filter: Optional[str] = None,
) -> Optional[Dict]:
    """
    Query a ChromaDB collection for documents relevant to the given query.

    Parameters
    ----------
    collection : chromadb.Collection
        The collection instance to search.
    query : str
        Natural-language question or prompt used as the query.
    n_results : int, default 3
        Number of top-k results to return; must be a positive integer.
    mission_filter : Optional[str], default None
        If provided and not one of ``("all", "none", "")``, a filter dictionary
        ``{"mission": mission_filter}`` is applied to restrict the search.

    Returns
    -------
    Dict
        The dictionary returned by :meth:`chromadb.Collection.query`,
        typically containing keys such as ``"documents"``, ``"metadatas"``,
        ``"ids"``, and ``"distances"``.  If an exception occurs during querying,
        it propagates to the caller.

    Notes
    -----
    * The function constructs a *where* filter only when `mission_filter` is
        specified and not one of the default values.
    * The query is passed as a single-element list to
        :meth:`chromadb.Collection.query`; ChromaDB expects ``query_texts`` to be
        an iterable of strings.
    * The returned dictionary is a standard ChromaDB result where each field
        holds one list per query.  Pass it to :func:`build_context` (or
        :func:`unpack_query_results`) rather than indexing it directly.

    Examples
    --------
    >>> results = retrieve_documents(collection, "What was the launch date of Apollo 11?")
    >>> context, excerpts = build_context(results)
    """
    where_filter = None

    if mission_filter and mission_filter.lower() not in ("all", "none", ""):
        where_filter = {"mission": mission_filter}

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter,
    )

    return results


def unpack_query_results(results: Optional[Dict]) -> Tuple[List[str], List[Dict]]:
    """Flatten ChromaDB's nested query result into paired lists.

    :meth:`chromadb.Collection.query` returns one list per query, so a single
    query yields ``{"documents": [[doc1, doc2]], "metadatas": [[meta1, meta2]]}``.
    This helper returns the flat document/metadata lists for the first (and
    only) query, while tolerating ``None``, empty and already-flat inputs.

    Parameters
    ----------
    results : Optional[Dict]
        Raw dictionary returned by :func:`retrieve_documents`.

    Returns
    -------
    Tuple[List[str], List[Dict]]
        The first query's documents and their corresponding metadata
        dictionaries.  Missing metadata is replaced with an empty dictionary so
        the lists always stay aligned.
    """
    if not isinstance(results, dict):
        return [], []

    documents = results.get("documents") or []
    metadatas = results.get("metadatas") or []

    if documents and isinstance(documents[0], (list, tuple)):
        documents = documents[0]
    if metadatas and isinstance(metadatas[0], (list, tuple)):
        metadatas = metadatas[0]

    flat_documents = [doc if isinstance(doc, str) else str(doc) for doc in documents]
    flat_metadatas = [meta if isinstance(meta, dict) else {} for meta in metadatas]
    return flat_documents, flat_metadatas


def _deduplicate_pairs(
    documents: List[str], metadatas: List[Dict]
) -> List[Tuple[str, Dict]]:
    """Pair documents with metadata and drop duplicate snippets.

    Duplicates are detected on a normalized key (whitespace collapsed, first
    200 characters).  The first occurrence - including its source metadata -
    is kept, so the same excerpt re-scored by ChromaDB is only shown once.
    """
    seen_keys = set()
    pairs: List[Tuple[str, Dict]] = []

    for doc, meta in zip(documents, metadatas):
        key = " ".join(doc.split())[:200]
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        pairs.append((doc, meta or {}))

    return pairs


def _render_pairs(pairs: List[Tuple[str, Dict]]) -> str:
    """Render paired excerpts as a numbered, source-attributed context string."""
    if not pairs:
        return ""

    context_parts = ["=== Retrieved Context ===\n"]

    for idx, (doc, meta) in enumerate(pairs, start=1):
        mission = str(meta.get("mission", "Unknown")).replace("_", " ").title()

        source = meta.get("source", "Unknown source")

        category = str(meta.get("document_category", "General")).replace("_", " ").title()

        header = f"--- Source {idx}: {mission} | {category} | {source} ---"
        context_parts.append(header)

        # Truncate very long chunks to keep context manageable
        if len(doc) > 2000:
            context_parts.append(doc[:2000] + " [truncated]")
        else:
            context_parts.append(doc)

    return "\n".join(context_parts)


def build_context(results: Optional[Dict]) -> Tuple[str, List[str]]:
    """Build the LLM context directly from raw ChromaDB query results.

    This is the safe entry point for query results: it extracts the first
    query's document and metadata lists, pairs them, removes duplicate
    snippets and formats the remainder.

    Parameters
    ----------
    results : Optional[Dict]
        Raw dictionary returned by :func:`retrieve_documents`.

    Returns
    -------
    Tuple[str, List[str]]
        ``(context, excerpts)`` where ``context`` is the formatted string and
        ``excerpts`` contains the exact retained excerpt strings (duplicates
        removed) it was built from.  The excerpt list should be handed to the
        evaluator so metrics are computed against the same evidence the model
        received.  Both values are empty when no documents were retrieved.
    """
    documents, metadatas = unpack_query_results(results)
    pairs = _deduplicate_pairs(documents, metadatas)
    return _render_pairs(pairs), [doc for doc, _ in pairs]


def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """
    Format retrieved documents and their metadata into a single context string.

    The function deduplicates similar documents, truncates overly long chunks,
    and includes source attribution headers suitable for feeding to an LLM.

    Parameters
    ----------
    documents : List[str]
        Text content of each retrieved document in the order returned by the
        query.  Pass the flat list (``results["documents"][0]``); use
        :func:`build_context` to handle raw ChromaDB results directly.
    metadatas : List[Dict]
        Metadata dictionary corresponding to each document; expected keys
        include ``"mission"``, ``"source"``, and ``"document_category"``.

    Returns
    -------
    str
        A formatted string beginning with a header ``=== Retrieved Context ===``
        followed by numbered source sections.  Each section includes a header
        line of the form::

            --- Source {idx}: {Mission} | {Category} | {Source} ---

        and then the document text (truncated to 2000 characters if necessary).
        If no documents are provided, an empty string is returned.

    Notes
    -----
    * Deduplication is performed on a normalized key built from the first 200
        non-whitespace characters of each document.
    * Truncation appends ``" [truncated]"`` when a document exceeds 2000
        characters.
    * Documents and metadata are consumed as aligned pairs; a missing metadata
        entry is treated as an empty dictionary rather than raising an error.
    * The returned string is ready for concatenation with prompts or other
        context before being sent to a language model.

    Examples
    --------
    >>> context = format_context(documents, metadatas)
    >>> print(context.splitlines()[:5])  # show first few lines of the formatted context
    """
    return _render_pairs(_deduplicate_pairs(documents, metadatas))

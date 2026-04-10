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
>>> context = format_context(results["documents"], results["metadatas"])

Dependencies
------------
* `chromadb` - The persistence layer used by NASA's Mission Intelligence System.
* Standard library modules: :mod:`pathlib`, :mod:`logging`, and :mod:`typing`.

Logging
-------
All functions log informational messages to ``logs/rag_client.log`` as well
as to the console.  Errors are logged with level ``ERROR`` but never raised,
so callers can safely inspect return values for failure status.

Notes
-----
* The module is intentionally lightweight; it does not perform any network I/O or heavy computation beyond what ChromaDB provides.
* All functions are synchronous and thread-safe as long as the underlying :class:`chromadb.PersistentClient` instance is used from a single thread.
"""

import chromadb
from chromadb.config import Settings
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/rag_client.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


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


def initialize_rag_system(chroma_dir: str, collection_name: str) -> Tuple:
    """
    Initialise a connection to a specific ChromaDB collection.

    Parameters
    ----------
    chroma_dir : str
        Path to the directory containing the persistent ChromaDB store.
    collection_name : str
        Name of the collection to retrieve.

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
        pointing at ``chroma_dir`` and then calls :meth:`get_collection`.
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
        client = chromadb.PersistentClient(path=chroma_dir)
        collection = client.get_collection(name=collection_name)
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
    * The returned dictionary can be unpacked into the arguments for
        :func:`format_context` (e.g. ``results["documents"]`` and
        ``results["metadatas"]``).

    Examples
    --------
    >>> results = retrieve_documents(collection, "What was the launch date of Apollo 11?")
    >>> documents = results.get("documents", [])
    >>> metadatas = results.get("metadatas", [])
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


def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """
    Format retrieved documents and their metadata into a single context string.

    The function deduplicates similar documents, truncates overly long chunks,
    and includes source attribution headers suitable for feeding to an LLM.

    Parameters
    ----------
    documents : List[str]
        Text content of each retrieved document in the order returned by the
        query.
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
    * Deduplication is performed by comparing the first 200 non-whitespace
        characters of each document after stripping.
    * Truncation appends ``" [truncated]"`` when a document exceeds 2000
        characters.
    * The function assumes that `documents` and `metadatas` lists are of equal
        length; mismatches may lead to an :class:`IndexError`.
    * The returned string is ready for concatenation with prompts or other
        context before being sent to a language model.

    Examples
    --------
    >>> context = format_context(documents, metadatas)
    >>> print(context.splitlines()[:5])  # show first few lines of the formatted context
    """
    if not documents:
        return ""

    context_parts = ["=== Retrieved Context ===\n"]
    seen_texts = set()

    for idx, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        # Deduplicate by checking normalized content
        doc_key = doc[idx].strip()[:200]
        if doc_key in seen_texts:
            continue
        seen_texts.add(doc_key)

        mission = meta[idx].get("mission", "Unknown")
        mission = mission.replace("_", " ").title()

        source = meta[idx].get("source", "Unknown source")

        category = meta[idx].get("document_category", "General")
        category = category.replace("_", " ").title()

        header = f"--- Source {idx}: {mission} | {category} | {source} ---"
        context_parts.append(header)

        # Truncate very long chunks to keep context manageable
        if len(doc[idx]) > 2000:
            context_parts.append(doc[idx][:2000] + " [truncated]")
        else:
            context_parts.append(doc[idx])

    return "\n".join(context_parts)

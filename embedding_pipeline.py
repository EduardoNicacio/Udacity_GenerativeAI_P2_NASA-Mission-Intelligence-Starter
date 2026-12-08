#!/usr/bin/env python3
"""ChromaDB Embedding Pipeline for NASA Space Mission Data.

This module implements a data ingestion pipeline that reads plain-text files from
NASA mission directories (e.g. ``apollo11``, ``apollo13`` or ``challenger``),
splits the content into manageable chunks, generates OpenAI embeddings,
and stores them in a persistent :mod:`chromadb` collection.  The resulting vector store
can be queried for Retrieval-Augmented Generation (RAG) or semantic search.

Dependencies
------------
* :mod:`chromadb` - local vector database.
* :mod:`openai` - to call the embedding endpoint.
* :mod:`argparse`, :mod:`logging`, :mod:`pathlib`, :mod:`datetime`, :mod:`time`
    - standard library modules used for CLI, logging and file handling.

Typical usage
-------------
The module is intended to be executed as a script:

.. code-block:: bash

    python3 embedding_pipeline.py --openai-key <YOUR_KEY> \
        --data-path ./data_text \
        --chroma-dir ./chroma_db \
        --update-mode replace

After ingestion, you can query the collection via the CLI or import
``ChromaEmbeddingPipelineTextOnly`` into your own code.

Supported data sources (text files only)
---------------------------------------
- Apollo 11 extracted data.
- Apollo 13 extracted data.
- Challenger space shuttle audio transcripts.
"""

import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple

import chromadb
from openai import OpenAI
import time
from datetime import datetime
import argparse
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction


# Configure logging.  ``logs/`` is git-ignored, so a fresh checkout does not
# contain it; create it (or fall back to console logging) before building the
# FileHandler so the pipeline always starts in a clean environment.
LOG_DIR = Path(__file__).resolve().parent / "logs"
try:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _log_handlers: List[logging.Handler] = [
        logging.FileHandler(LOG_DIR / "embeddings.log")
    ]
except OSError:
    _log_handlers = []
_log_handlers.append(logging.StreamHandler())

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=_log_handlers,
)
logger = logging.getLogger(__name__)


# For handling ChromaDB connection errors
class ChromaDBConnectionError(Exception):
    """Raised when a connection or operation with ChromaDB fails."""


class ChromaEmbeddingPipelineTextOnly:
    """Pipeline for creating and managing a ChromaDB collection with OpenAI embeddings.

    The pipeline ingests plain-text files from NASA mission directories,
    splits the content into chunks, generates embeddings via an OpenAI model,
    and stores them in a persistent :mod:`chromadb` collection.  It supports
    incremental updates (``skip``, ``update`` or ``replace``) and offers helper
    methods for querying, statistics and cleanup.

    Parameters
    ----------
    openai_api_key : str
        OpenAI API key used for both embeddings generation and the ChromaDB
        embedding function.  If the key starts with ``voc``, a custom base URL
        is automatically configured.
    chroma_persist_directory : str, default="./chroma_db"
        Filesystem path where the persistent ChromaDB store will be written.
        The directory is created on first use if it does not exist.
    collection_name : str, default="nasa_space_missions"
        Name of the ChromaDB collection to create or retrieve.
    embedding_model : str, default="text-embedding-3-small"
        OpenAI model identifier used for generating embeddings.  The
        embedding dimension is determined by this model.
    chunk_size : int, default=768
        Maximum number of characters per text chunk.  The actual size may be
        slightly smaller if a sentence boundary is found earlier.  Larger
        values reduce the number of chunks but increase memory usage.
    chunk_overlap : int, default=192
        Number of overlapping characters between consecutive chunks to
        preserve context across boundaries.

    Notes
    -----
    * A persistent ChromaDB client is created using ``chromadb.PersistentClient``.
        It will automatically create the directory if it does not exist.
    * The OpenAI embedding function is wrapped by ``OpenAIEmbeddingFunction`` and
        attached to the collection at creation time.  This ensures that all
        embeddings added via :meth:`add` or :meth:`update` use the same model.
    * If an invalid ``openai_api_key`` is supplied, a :class:`ValueError`
        will be raised during initialization.
    """

    def __init__(
        self,
        openai_api_key: str,
        chroma_persist_directory: str = "./chroma_db",
        collection_name: str = "nasa_space_missions",
        embedding_model: str = "text-embedding-3-small",
        chunk_size: int = 768,
        chunk_overlap: int = 192,
    ):
        """Initialise the embedding pipeline.

        Parameters
        ----------
        openai_api_key : str
            OpenAI API key used for both embeddings generation and the ChromaDB
            embedding function.  If the key starts with ``voc``, a custom base URL
            is automatically configured.
        chroma_persist_directory : str, default="./chroma_db"
            Filesystem path where the persistent ChromaDB store will be written.
            The directory is created on first use if it does not exist.
        collection_name : str, default="nasa_space_missions"
            Name of the ChromaDB collection to create or retrieve.
        embedding_model : str, default="text-embedding-3-small"
            OpenAI model identifier used for generating embeddings.  The
            embedding dimension is determined by this model.
        chunk_size : int, default=768
            Maximum number of characters per text chunk.  The actual size may be
            slightly smaller if a sentence boundary is found earlier.  Larger
            values reduce the number of chunks but increase memory usage.
        chunk_overlap : int, default=192
            Number of overlapping characters between consecutive chunks to
            preserve context across boundaries.

        Returns
        -------
        None

        Notes
        -----
        * A persistent ChromaDB client is created using ``chromadb.PersistentClient``.
            It will automatically create the directory if it does not exist.
        * The OpenAI embedding function is wrapped by ``OpenAIEmbeddingFunction`` and
            attached to the collection at creation time.  This ensures that all
            embeddings added via :meth:`add` or :meth:`update` use the same model.
        * If an invalid ``openai_api_key`` is supplied, a :class:`ValueError`
            will be raised during initialization.
        """

        # Validates the inputs
        if not openai_api_key:
            logger.error(f"Invalid value for openai_api_key: {openai_api_key}")
            raise ValueError("OpenAI API key is required.")

        # Initialize OpenAI client
        self.openai_client = OpenAI(
            api_key=openai_api_key,
            base_url=(
                "https://openai.vocareum.com/v1"
                if openai_api_key.lower().startswith("voc")
                else None
            ),
        )
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.collection_name = collection_name
        self.chroma_persist_directory = chroma_persist_directory

        # Initialize ChromaDB client with persistence
        self.chroma_client = chromadb.PersistentClient(path=chroma_persist_directory)

        # Create or get the collection (using OpenAI embedding function)
        self.embedding_function = OpenAIEmbeddingFunction(
            api_key=openai_api_key,
            api_base=(
                "https://openai.vocareum.com/v1"
                if openai_api_key.lower().startswith("voc")
                else None
            ),
            model_name=embedding_model,
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,  # type: ignore
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"Initialized pipeline: collection='{collection_name}', "
            f"chunk_size={chunk_size}, chunk_overlap={chunk_overlap}"
        )

    def chunk_text(
        self, text: str, metadata: Dict[str, Any]
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """Split a large string into smaller chunks suitable for embedding.

        The method attempts to break the input at sentence boundaries when
        possible.  Each resulting chunk is guaranteed not to exceed
        ``self.chunk_size`` characters and consecutive chunks share
        ``self.chunk_overlap`` characters of overlap.

        Parameters
        ----------
        text : str
            Raw text content to be split.
        metadata : dict[str, Any]
            Base metadata that will be copied into every chunk.  Two additional keys
            are added: ``chunk_index`` (zero-based) and ``total_chunks``.

        Returns
        -------
        list[tuple[str, dict[str, Any]]]
            A list of tuples where the first element is a text chunk and the second
            element is its associated metadata dictionary.

        Notes
        -----
        * If ``text`` is empty or contains only whitespace, an empty list is returned.
        * The function preserves leading/trailing whitespace within each chunk.
        * Sentence boundaries are detected by searching for common punctuation
            patterns (e.g. ``". "`, ``"! "``, ``"? "``, etc.) in the last quarter of
            the current chunk window.  If no suitable break is found, a hard cut at
            ``self.chunk_size`` is used.
        * The returned metadata dictionary contains all original keys plus
            ``chunk_index`` and ``total_chunks`` (the latter is filled after all
            chunks are generated).
        """
        if not text or not text.strip():
            return []

        text = text.strip()

        # If the text fits in a single chunk, return it directly
        if len(text) <= self.chunk_size:
            chunk_meta = {**metadata, "chunk_index": 0, "total_chunks": 1}
            return [(text, chunk_meta)]

        chunks: List[Tuple[str, Dict[str, Any]]] = []
        start = 0
        chunk_index = 0

        while start < len(text):
            end = start + self.chunk_size

            # If we're not at the very end, try to break at a sentence boundary
            if end < len(text):
                # Look backward from `end` for a sentence-ending punctuation
                search_region = text[start:end]
                best_break = -1
                for punct in (". ", ".\n", "! ", "!\n", "? ", "?\n"):
                    idx = search_region.rfind(punct)
                    if idx != -1 and idx > best_break:
                        best_break = idx + len(punct)

                if best_break > self.chunk_size // 4:
                    end = start + best_break

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk_meta = {**metadata, "chunk_index": chunk_index}
                chunks.append((chunk_text, chunk_meta))
                chunk_index += 1

            # Advance with overlap
            start = end - self.chunk_overlap
            if start <= (end - self.chunk_size):
                # Safety: always advance at least a bit
                start = end

        # Fill in total_chunks now that we know the final count
        for i, (ct, cm) in enumerate(chunks):
            cm["total_chunks"] = len(chunks)

        return chunks

    def check_document_exists(self, doc_id: str) -> bool:
        """Determine whether a document with the given ID already exists.

        Parameters
        ----------
        doc_id : str
            Identifier of the document to look up in the collection.

        Returns
        -------
        bool
            ``True`` if the document is present; otherwise ``False``.

        Notes
        -----
        * The method performs a lightweight lookup using ``collection.get(ids=[doc_id])``
            and returns ``False`` on any exception (e.g., network or API error).
        * It only checks for existence - it does not retrieve the full document.
        * For very large collections, this operation may still incur some latency
            because ChromaDB must search its index.
        """
        try:
            result = self.collection.get(ids=[doc_id])
            return len(result["ids"]) > 0
        except Exception:
            return False

    def update_document(self, doc_id: str, text: str, metadata: Dict[str, Any]) -> bool:
        """Update an existing document in the collection.

        Parameters
        ----------
        doc_id : str
            Identifier of the document to be updated.
        text : str
            New textual content for the document.
        metadata : dict[str, Any]
            Updated metadata dictionary.

        Returns
        -------
        bool
            ``True`` if the update succeeded; otherwise ``False``.

        Notes
        -----
        * The method generates a fresh embedding for ``text`` before performing the
            update.  If the OpenAI API call fails or ChromaDB raises an exception,
            the error is logged and ``False`` is returned.
        * ``collection.update`` replaces the existing document's text, metadata
            and embedding but preserves its ID.
        """
        try:
            embedding = self.get_embedding(text)
            self.collection.update(
                ids=[doc_id],
                documents=[text],
                metadatas=[metadata],
                embeddings=[embedding],
            )
            logger.debug(f"Updated document: {doc_id}")
            return True
        except Exception as e:
            logger.error(f"Error updating document {doc_id}: {e}")
            return False

    def delete_documents_by_source(self, source_pattern: str) -> int:
        """Delete all documents whose ``source`` metadata matches a pattern.

        Parameters
        ----------
        source_pattern : str
            Substring to search for in the ``source`` field of each document's
            metadata.  The match is case-sensitive and performed using Python's
            ``in`` operator.

        Returns
        -------
        int
            Number of documents that were removed from the collection.

        Notes
        -----
        * If no matching documents are found, zero is returned.
        * All deletions are executed in a single call to ``collection.delete``.
        * The function first retrieves all document metadata via ``collection.get()``,
            which can be expensive for very large collections.  For production use,
            consider indexing the ``source`` field or using ChromaDB's filtering
            capabilities if available.
        """
        try:
            all_docs = self.collection.get()
            ids_to_delete = []
            for i, metadata in enumerate(all_docs["metadatas"]):  # type: ignore
                if source_pattern in metadata.get("source", ""):  # type: ignore
                    ids_to_delete.append(all_docs["ids"][i])

            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
                logger.info(
                    f"Deleted {len(ids_to_delete)} documents matching: {source_pattern}"
                )
                return len(ids_to_delete)
            else:
                logger.info(f"No documents found matching: {source_pattern}")
                return 0
        except Exception as e:
            logger.error(f"Error deleting documents by source: {e}")
            return 0

    def get_file_documents(self, file_path: Path) -> List[str]:
        """Retrieve all document IDs that belong to a specific source file.

        Parameters
        ----------
        file_path : pathlib.Path
            Path of the original text file; the method extracts the ``source``
            (file stem) and ``mission`` from the path and matches them against
            each document's metadata.

        Returns
        -------
        list[str]
            List of matching document identifiers.  An empty list is returned if
            no documents are found or an error occurs.

        Notes
        -----
        * The function performs a linear scan over ``collection.get()`` and may be
            expensive for very large collections.
        * Matching criteria: ``metadata["source"] == file_path.stem`` **and**
            ``metadata["mission"] == extract_mission_from_path(file_path)``.
        """
        try:
            source = file_path.stem
            mission = self.extract_mission_from_path(file_path)
            all_docs = self.collection.get()
            file_doc_ids = []
            for i, metadata in enumerate(all_docs["metadatas"]):  # type: ignore
                if (
                    metadata.get("source") == source
                    and metadata.get("mission") == mission
                ):
                    file_doc_ids.append(all_docs["ids"][i])
            return file_doc_ids
        except Exception as e:
            logger.error(f"Error parsing chunks from file: {e}")
            return []

    def get_embedding(self, text: str) -> List[float]:
        """Generate an OpenAI embedding vector for the supplied text.

        Parameters
        ----------
        text : str
            Text to embed.  The method forwards this string directly to the
            OpenAI embeddings API using ``self.embedding_model``.

        Returns
        -------
        list[float]
            A list of floating-point values representing the embedding.
            The dimensionality matches that of ``self.embedding_model`` (e.g.
            1536 for ``text-embedding-3-small``).

        Raises
        ------
        Exception
            Propagated if the OpenAI client raises an error.  The exception is
            logged before being re-raised, allowing callers to decide whether
            to retry or skip the document.
        """
        try:
            response = self.openai_client.embeddings.create(
                input=text, model=self.embedding_model
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise

    def generate_document_id(self, file_path: Path, metadata: Dict[str, Any]) -> str:
        """Create a deterministic document identifier.

        Parameters
        ----------
        file_path : pathlib.Path
            Path of the source text file.  The file stem is used as part of the ID.
        metadata : dict[str, Any]
            Chunk metadata that must contain ``chunk_index``; other keys are ignored.

        Returns
        -------
        str
            A unique identifier in the form
            ``{mission}_{source}_chunk_{chunk_index:04d}``.  If the mission cannot be
            extracted from the path, ``unknown`` is used as a placeholder.

        Notes
        -----
        * The function does not check for collisions; it relies on the caller to
            ensure that each chunk receives a distinct ``chunk_index``.
        * ``mission`` is derived by calling :meth:`extract_mission_from_path`.
        * This ID is used as the primary key in ChromaDB, so it must be unique
            across all documents added to the collection.
        """
        mission = metadata.get("mission", "unknown")
        source = file_path.stem
        chunk_index = metadata.get("chunk_index", 0)
        return f"{mission}_{source}_chunk_{chunk_index:04d}"

    def process_text_file(self, file_path: Path) -> List[Tuple[str, Dict[str, Any]]]:
        """Read a plain text file and split it into chunks with enriched metadata.

        Parameters
        ----------
        file_path : pathlib.Path
            Path to the source file.  The file is read using UTF-8 encoding.

        Returns
        -------
        list[tuple[str, dict[str, Any]]]
            A list of (chunk_text, chunk_metadata) tuples produced by ``chunk_text``.
            An empty list is returned if the file contains only whitespace or an
            error occurs during reading.

        Notes
        -----
        * The metadata dictionary includes fields such as ``source``, ``file_path``,
            ``mission``, ``data_type``, and a timestamp of when processing occurred.
        * ``extract_mission_from_path`` and ``extract_data_type_from_path`` are used to infer
            the mission name and data type from the file path.
        * The returned chunks are ready for embedding generation and insertion into
            ChromaDB via :meth:`add_documents_to_collection`.
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            if not content.strip():
                return []

            metadata = {
                "source": file_path.stem,
                "file_path": str(file_path),
                "file_type": "text",
                "content_type": "full_text",
                "mission": self.extract_mission_from_path(file_path),
                "data_type": self.extract_data_type_from_path(file_path),
                "document_category": self.extract_document_category_from_filename(
                    file_path.name
                ),
                "file_size": len(content),
                "processed_timestamp": datetime.now().isoformat(),
            }

            return self.chunk_text(content, metadata)
        except Exception as e:
            logger.error(f"Error processing text file {file_path}: {e}")
            return []

    def extract_mission_from_path(self, file_path: Path) -> str:
        """Infer the mission name from a file path.

        Parameters
        ----------
        file_path : pathlib.Path
            Full path to the text file.  The method searches for known mission
            identifiers in the lower-cased string representation of the path.

        Returns
        -------
        str
            Mission identifier (e.g., ``apollo_11``).  If no known pattern is found,
            ``unknown`` is returned.

        Notes
        -----
        * The function looks for substrings such as ``"apollo11"``, ``"apollo13"``,
            and ``"challenger"`` in the path.  It does not perform a full regex
            match, so variations like ``Apollo_11`` or ``apollo-11`` will be
            classified as ``unknown``.
        """
        folder_name = str(file_path).lower()
        if "apollo11" in folder_name:
            return "apollo_11"
        elif "apollo13" in folder_name:
            return "apollo_13"
        elif "challenger" in folder_name:
            return "challenger"
        return "unknown"

    def extract_data_type_from_path(self, file_path: Path) -> str:
        """Determine the data type based on filename heuristics.

        Parameters
        ----------
        file_path : pathlib.Path
            Path to the text file.  The method inspects the lower-cased file name
            for keywords such as ``transcript`` or ``audio``.

        Returns
        -------
        str
            One of ``transcript``, ``flight_plan``, ``audio_transcript``,
            ``text_extract``, or ``document`` if no keyword matches.

        Notes
        -----
        * The function contains a deliberate typo: it checks for the string
        ``"transscript"`` in addition to ``"transcript"``.  This means that
        files with the misspelled word will still be classified as ``transcript``.
        * If none of the known keywords are present, the function falls back
        to ``document``.
        """
        file_name = str(file_path).lower()
        # Dev note: yes, there's a typo in one of the files name's. If one isn't
        # paying attention, this file won't be processed and context will be missing.
        if "transcript" in file_name or "transscript" in file_name:
            return "transcript"
        elif "flight_plan" in file_name:
            return "flight_plan"
        elif "audio" in file_name:
            return "audio_transcript"
        elif "textract" in file_name:
            return "text_extract"
        # default value
        return "document"

    def extract_document_category_from_filename(self, file_path: str) -> str:
        """Classify a document based on its filename.

        Parameters
        ----------
        file_path : str
            The full path or just the filename of the text file.  The method
            normalizes to lower case and looks for specific substrings that map
            to predefined categories.

        Returns
        -------
        str
            Category label such as ``public_affairs_officer``, ``technical``,
            ``mission_audio`` etc.  If no pattern matches, ``general_document`` is returned.

        Notes
        -----
        * The mapping is hard-coded and covers common NASA document types.
            It is used to populate the ``document_category`` metadata field,
            which can be leveraged for filtering or analysis later on.
        """
        # Dev note: yes, I've opened each one of these values to understand what they're about
        file_name = file_path.lower()
        if "pao" in file_name:
            return "public_affairs_officer"
        elif "cm" in file_name:
            return "command_module"
        elif "tec" in file_name:
            return "technical"
        elif "flight_plan" in file_name:
            return "flight_plan"
        elif "mission_audio" in file_name:
            return "mission_audio"
        elif "archive" in file_name:
            return "nasa_archive"
        elif "19900066485" in file_name:
            return "evaluation_report"
        elif "19710015566" in file_name:
            return "mission_report"
        elif "full_text" in file_name:
            return "complete_document"
        return "general_document"

    def scan_text_files_only(self, base_path: str) -> List[Path]:
        """Recursively locate all plain text files in the supported mission folders.

        Parameters
        ----------
        base_path : str
            Root directory that contains sub-directories for each mission
            (e.g., ``apollo11``, ``apollo13``, ``challenger``).

        Returns
        -------
        list[pathlib.Path]
            Paths of all discovered ``.txt`` files after filtering out hidden
            files, those containing the word ``summary``, and any non-text
            extensions.

        Notes
        -----
        * The function logs the number of files found per mission for auditability.
        * It uses :meth:`pathlib.Path.glob("**/*.txt")` to recursively find all
            text files.  Hidden files (starting with ``"."``) and any file whose
            name contains ``"summary"`` are excluded.
        * The returned list is not sorted; it reflects the order in which
            :class:`pathlib.Path.glob` yields paths.
        """
        root_folder = Path(base_path)
        files: List[Path] = []

        folders = ["apollo11", "apollo13", "challenger"]

        for folder in folders:
            directory = Path(f"{root_folder}/{folder}")
            if directory.exists():
                logger.info(f"Scanning directory: {directory}")
                text_files = list(directory.glob("**/*.txt"))
                files.extend(text_files)
                logger.info(f"Found {len(text_files)} text files in {folder}")

        # Filter out unwanted files: hidden files, files containing "summary", and non-TXT files
        filtered = [
            fp
            for fp in files
            if not fp.name.startswith(".")  # Exclude hidden files
            and "summary"
            not in fp.name.lower()  # Exclude files with "summary" in their name
            and fp.suffix.lower() == ".txt"  # Only include txt files
        ]

        logger.info(f"Number of files to process: {len(filtered)}")

        mission_counts: Dict[str, int] = {}
        for fp in filtered:
            m = self.extract_mission_from_path(fp)
            mission_counts[m] = mission_counts.get(m, 0) + 1
        logger.info("Files by mission:")
        for mission, count in mission_counts.items():
            logger.info(f"  {mission}: {count} files")

        return filtered

    def add_documents_to_collection(
        self,
        documents: List[Tuple[str, Dict[str, Any]]],
        file_path: Path,
        batch_size: int = 50,
        update_mode: str = "skip",
    ) -> Dict[str, int]:
        """Persist a list of chunked documents to the ChromaDB collection.

        Parameters
        ----------
        documents : list[tuple[str, dict[str, Any]]]
            Chunked text and associated metadata produced by ``process_text_file``.
        file_path : pathlib.Path
            Path of the source file; used for generating document IDs.
        batch_size : int, default=50
            Number of documents to add in a single call to ``collection.add``.
        update_mode : str, {"skip", "update", "replace"}, default="skip"
            * ``skip`` - ignore existing documents.
            * ``update`` - overwrite embeddings and metadata for matching IDs.
            * ``replace`` - delete all existing chunks from the file before
                inserting new ones.

        Returns
        -------
        dict[str, int]
            Counts of documents that were created, updated, or skipped during this
            operation.  Keys are ``created``, ``updated``, and ``skipped``.

        Notes
        -----
        * The method performs a lightweight existence check for each chunk ID.
            In ``replace`` mode the entire file's documents are removed first,
            ensuring no stale chunks remain.
        * Documents are processed in batches of size ``batch_size`` to avoid
            exceeding ChromaDB's request limits.  Each batch is added via
            :meth:`chromadb.Collection.add`.
        * When ``update_mode`` is ``update``, the helper method
            :meth:`update_document` is called for each existing chunk.
        """
        if not documents:
            return {"created": 0, "updated": 0, "skipped": 0}

        stats = {"created": 0, "updated": 0, "skipped": 0}

        # Handles replace mode: deletes all existing chunks for a given document
        if update_mode == "replace":
            existing_ids = self.get_file_documents(file_path)
            if existing_ids:
                self.collection.delete(ids=existing_ids)
                logger.info(
                    f"Replace mode: deleted {len(existing_ids)} existing chunks for document {file_path.name}"
                )

        # Batch processing
        for batch_start in range(0, len(documents), batch_size):
            batch = documents[batch_start : batch_start + batch_size]

            batch_ids: List[str] = []
            batch_chunks: List[str] = []
            batch_metadata: List[Dict[str, Any]] = []

            for text, meta in batch:
                doc_id = self.generate_document_id(file_path, meta)
                exists = self.check_document_exists(doc_id)

                if exists and update_mode == "skip":
                    stats["skipped"] += 1
                    continue
                elif exists and update_mode == "update":
                    if self.update_document(doc_id, text, meta):
                        stats["updated"] += 1
                    continue

                # Append a new document (on first load, or if already deleted)
                batch_ids.append(doc_id)
                batch_chunks.append(text)
                batch_metadata.append(meta)

            if batch_ids:
                try:
                    self.collection.add(
                        ids=batch_ids,
                        documents=batch_chunks,
                        metadatas=batch_metadata,  # type: ignore
                    )
                    stats["created"] += len(batch_ids)
                except Exception as e:
                    logger.error(f"Error processing batches: {e}")

        return stats

    def process_all_text_data(
        self, root_dir: str, update_mode: str = "skip"
    ) -> Dict[str, Any]:
        """Process every text file under ``root_dir`` and ingest them into ChromaDB.

        Parameters
        ----------
        root_dir : str
            Base directory containing the mission sub-folders.
        update_mode : str, {"skip", "update", "replace"}, default="skip"
            Strategy for handling documents that already exist in the collection.

        Returns
        -------
        dict[str, Any]
            Aggregated statistics including:
            * ``files_processed`` - number of files successfully processed.
            * ``chunks_created``, ``chunks_updated``, ``chunks_skipped`` -
            cumulative counts across all files.
            * ``errors`` - number of files that raised an exception during
            processing.
            * ``total_chunks`` - total number of chunks generated.
            * ``missions`` - nested dictionary with per-mission breakdowns.

        Notes
        -----
        * The function logs progress for each file and aggregates per-mission
            metrics to aid in monitoring ingestion quality.
        * It first calls :meth:`scan_text_files_only` to discover all relevant
            text files, then iterates over them calling :meth:`process_text_file`
            and :meth:`add_documents_to_collection`.
        * Any exception raised while processing a file is caught, logged,
            counted in ``errors`` and the loop continues with the next file.
        """
        stats: Dict[str, Any] = {
            "files_processed": 0,
            "chunks_created": 0,
            "chunks_updated": 0,
            "chunks_skipped": 0,
            "errors": 0,
            "total_chunks": 0,
            "missions": {},
        }

        files = self.scan_text_files_only(root_dir)

        for file in files:
            mission = self.extract_mission_from_path(file)
            if mission not in stats["missions"]:
                stats["missions"][mission] = {
                    "files": 0,
                    "chunks": 0,
                    "created": 0,
                    "updated": 0,
                    "skipped": 0,
                }

            try:
                documents = self.process_text_file(file)
                if not documents:
                    logger.warning(f"No chunks generated for the file: {file}")
                    continue

                result = self.add_documents_to_collection(
                    documents, file, update_mode=update_mode
                )

                stats["files_processed"] += 1
                stats["chunks_created"] += result["created"]
                stats["chunks_updated"] += result["updated"]
                stats["chunks_skipped"] += result["skipped"]
                stats["total_chunks"] += len(documents)

                stats["missions"][mission]["files"] += 1
                stats["missions"][mission]["chunks"] += len(documents)
                stats["missions"][mission]["created"] += result["created"]
                stats["missions"][mission]["updated"] += result["updated"]
                stats["missions"][mission]["skipped"] += result["skipped"]

                logger.info(
                    f"Processed {file.name}: {len(documents)} chunks "
                    f"(created={result['created']}, updated={result['updated']}, "
                    f"skipped={result['skipped']})"
                )
            except Exception as e:
                stats["errors"] += 1
                logger.error(f"Error processing {file}: {e}")

        return stats

    def get_collection_info(self) -> Dict[str, Any]:
        """Return basic metadata about the current ChromaDB collection.

        Returns
        -------
        dict[str, Any]
            Keys include:
            * ``collection_name`` - name of the ChromaDB collection.
            * ``document_count`` - total number of documents stored (via
                :meth:`chromadb.Collection.count`).
            * ``persist_directory`` - filesystem path where the collection is persisted.

        Notes
        -----
        * This method does not return any embedding data; it only provides
            high-level statistics useful for monitoring or debugging.
        """
        return {
            "collection_name": self.collection_name,
            "document_count": self.collection.count(),
            "persist_directory": self.chroma_persist_directory,
        }

    def query_collection(self, query_text: str, n_results: int = 5) -> Dict[str, Any]:
        """Execute a similarity search against the collection.

        Parameters
        ----------
        query_text : str
            Natural-language prompt or question to be embedded and compared.
        n_results : int, default=5
            Number of top-matching documents to return.

        Returns
        -------
        dict[str, Any]
            The raw result dictionary from ChromaDB.  On success it typically contains
            keys such as ``ids``, ``documents`` (the matching text chunks), and
            ``distances`` (similarity scores).  If an error occurs, the returned
            dictionary will contain an ``error`` key with the exception message.

        Notes
        -----
        * The method uses the collection's default embedding function for the query.
            Therefore the same model used during ingestion is applied here.
        """
        try:
            results = self.collection.query(
                query_texts=[query_text], n_results=n_results
            )
            return results  # type: ignore
        except Exception as e:
            logger.error(f"Error querying collection: {e}")
            return {"error": str(e)}

    def get_collection_stats(self) -> Dict[str, Any]:
        """Compile a detailed statistical summary of the collection contents.

        Returns
        -------
        dict[str, Any]
            Includes:
            * ``total_documents`` - total number of stored documents.
            * ``missions``, ``data_types``, ``document_categories``,
                ``file_types`` - each is a mapping from category value to its count.

        Notes
        -----
        * The method iterates over all document metadata; for very large
            collections this may be time-consuming and memory intensive.
        * Returned dictionaries can be used to verify that ingestion covered
            the expected missions, data types, etc., or to spot missing categories.
        """
        try:
            all_docs = self.collection.get()
            if not all_docs["metadatas"]:
                return {"error": "No documents in collection"}

            stats: Dict[str, Any] = {
                "total_documents": len(all_docs["metadatas"]),
                "missions": {},
                "data_types": {},
                "document_categories": {},
                "file_types": {},
            }

            for metadata in all_docs["metadatas"]:
                for field in (
                    "missions",
                    "data_types",
                    "document_categories",
                    "file_types",
                ):
                    key_name = field.rstrip("s") if field != "missions" else "mission"
                    if field == "data_types":
                        key_name = "data_type"
                    elif field == "document_categories":
                        key_name = "document_category"
                    elif field == "file_types":
                        key_name = "file_type"
                    val = metadata.get(key_name, "unknown")
                    stats[field][val] = stats[field].get(val, 0) + 1

            return stats
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {"error": str(e)}


def main():
    """Entry point for the command-line interface.

    Parses arguments that control data location, OpenAI credentials,
    ChromaDB persistence directory, collection name, embedding model,
    chunking parameters, batch size, update strategy, and optional
    post-processing actions such as a test query or statistics dump.

    Typical usage::

        python3 embeddings.py --openai-key <YOUR_KEY> \
            --data-path ./data_text \
            --chroma-dir ./chroma_db \
            --update-mode replace

    The script supports the following sub-commands:

    * ``--delete-source`` - delete all documents whose ``source`` metadata contains a given substring.
    * ``--stats-only`` - print collection statistics and exit.
    * ``--test-query`` - run a single query against the freshly ingested data.

    All arguments are optional except ``--openai-key`` which is required to
    authenticate with OpenAI.  The defaults match those used in the class
    constructor, making the CLI a thin wrapper around :class:`ChromaEmbeddingPipelineTextOnly`.
    """
    parser = argparse.ArgumentParser(
        description="ChromaDB Embeddings Pipeline for NASA Documents"
    )
    parser.add_argument(
        "--data-path", default="./data_text", help="Path to data directory"
    )
    parser.add_argument("--openai-key", required=True, help="OpenAI API key")
    parser.add_argument(
        "--chroma-dir", default="./chroma_db", help="ChromaDB persistent directory"
    )
    parser.add_argument(
        "--collection-name",
        default="nasa_space_missions",
        help="Collection name (Apollo, Artemis, Rover, etc.)",
    )
    parser.add_argument(
        "--embedding-model",
        default="text-embedding-3-small",
        help="OpenAI embedding model",
    )
    parser.add_argument("--chunk-size", type=int, default=768, help="Text chunk size")
    parser.add_argument(
        "--chunk-overlap", type=int, default=192, help="Chunk overlap size"
    )
    parser.add_argument(
        "--batch-size", type=int, default=50, help="Batch size for processing"
    )
    parser.add_argument(
        "--update-mode",
        choices=["skip", "update", "replace"],
        default="skip",
        help="How to handle existing documents: skip, update, or replace",
    )
    parser.add_argument("--test-query", help="Test query after processing")
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Only shows statistics",
    )
    parser.add_argument(
        "--delete-source",
        help="Delete all documents from a specific source",
    )

    args = parser.parse_args()

    logger.info("Initializing ChromaDB Embedding Pipeline...")
    pipeline = ChromaEmbeddingPipelineTextOnly(
        openai_api_key=args.openai_key,
        chroma_persist_directory=args.chroma_dir,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    # Handles the 'delete' source operation
    if args.delete_source:
        deleted_count = pipeline.delete_documents_by_source(args.delete_source)
        logger.info(f"Deleted {deleted_count} documents matching: {args.delete_source}")
        return

    # If 'stats only', show them and exit
    if args.stats_only:
        print("Statistics:")
        stats = pipeline.get_collection_stats()
        for key, value in stats.items():
            print(f"{key}: {value}")
        return

    # Process all data
    logger.info(f"Starting text data processing with update mode: {args.update_mode}")
    start_time = time.time()

    stats = pipeline.process_all_text_data(args.data_path, update_mode=args.update_mode)

    processing_time = time.time() - start_time

    logger.info("*" * 120)
    logger.info("Process finished.")
    logger.info("*" * 120)

    logger.info(f"Files processed: {stats['files_processed']}")
    logger.info(f"Created chunks: {stats['chunks_created']}")
    logger.info(f"Updated chunks: {stats['chunks_updated']}")
    logger.info(f"Skipped chunks: {stats['chunks_skipped']}")
    logger.info(f"Total chunks: {stats['total_chunks']}")
    logger.info(f"Errors: {stats['errors']}")
    logger.info(f"Processing time: {processing_time:.2f} seconds")

    logger.info("*" * 120)
    logger.info("PROCESSING BREAKDOWN:")
    logger.info("*" * 120)

    for mission, mission_stats in stats["missions"].items():
        logger.info(
            f"  {mission}: {mission_stats['files']} files, "
            f"{mission_stats['chunks']} chunks"
        )
        logger.info(
            f"Created: {mission_stats['created']}, "
            f"Updated: {mission_stats['updated']}, "
            f"Skipped: {mission_stats['skipped']}"
        )

    collection_info = pipeline.get_collection_info()

    logger.info("*" * 120)
    logger.info(f"COLLECTION: {collection_info.get('collection_name', 'n/a')}")
    logger.info("*" * 120)

    logger.info(f"Total documents: {collection_info.get('document_count', 'n/a')}")

    if args.test_query:
        logger.info(f"\nTesting query: '{args.test_query}'")
        results = pipeline.query_collection(args.test_query)
        if results and "documents" in results:
            logger.info(f"Found {len(results['documents'][0])} results:")
            for i, doc in enumerate(results["documents"][0][:3]):
                logger.info(f"Result {i + 1}: {doc[:200]}...")

    logger.info("Batch completed successfully!")


if __name__ == "__main__":
    main()

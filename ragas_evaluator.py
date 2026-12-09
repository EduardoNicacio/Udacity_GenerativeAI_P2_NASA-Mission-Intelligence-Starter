"""RAGAS Evaluator for NASA Mission Intelligence RAG System.

This module provides utilities for evaluating Retrieval-Augmented Generation (RAG)
responses in both real-time and batch modes using the :mod:`ragas` library.  It
supports a suite of metrics including **Response Relevancy**, **Faithfulness**,
**BLEU**, and **ROUGE**.  The evaluator is lightweight: it creates an LLM wrapper
(`gpt-4o-mini` by default, override with ``RAGAS_EVALUATOR_MODEL``) and an
embeddings model (`text-embedding-3-small`) on demand.
If the :mod:`ragas` package is not available, all public functions return a
dictionary containing an ``"error"`` key with a human-readable message.

Environment variables
--------------------
* ``OPENAI_API_KEY`` - Primary key used for OpenAI API calls. If unset, the
    evaluator falls back to ``CHROMA_OPENAI_API_KEY``.
* ``CHROMA_OPENAI_API_KEY`` - Secondary key used when the primary is missing.

Public entry points
-------------------
* :func:`evaluate_response_quality` - Evaluate a single question/answer pair.
* :func:`evaluate_batch` - Run evaluation over an entire dataset file.

Return format
-------------
Both functions return plain Python dictionaries that can be serialized to JSON
for downstream analysis or reporting.  In normal operation the keys are metric
names (e.g., ``response_relevancy``) mapped to numeric scores; in error cases a
single key ``"error"`` is present.

Notes
-----
* The evaluator uses :class:`ragas.llms.LangchainLLMWrapper` and
    :class:`ragas.embeddings.LangchainEmbeddingsWrapper`.  These wrappers are
    instantiated once per evaluation call to minimize overhead.
* All metric calculations are performed asynchronously; the helper function
    :func:`_run_async` ensures compatibility with both synchronous and asynchronous
    execution contexts (e.g., Streamlit, Jupyter).
* The module is intentionally lightweight: it does not cache embeddings or LLM
    responses across calls.  For large-scale evaluation pipelines consider
    reusing the wrapper instances externally.
"""

import os
import sys
import json
import math
import asyncio
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import llm_client
import rag_client

# Configure logging.  The log directory is git-ignored and absent in a fresh
# checkout; create it (or fall back to console logging) before building the
# FileHandler so importing this module never fails at startup.
LOG_DIR = Path(__file__).resolve().parent / "logs"
try:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _log_handlers = [logging.FileHandler(LOG_DIR / "ragas_evaluator.log")]
except OSError:
    _log_handlers = []
_log_handlers.append(logging.StreamHandler())

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=_log_handlers,
)
logger = logging.getLogger(__name__)

# Defaults shared by the Streamlit app and the command-line batch runner.
DEFAULT_CHROMA_DIR = "./chroma_db"
DEFAULT_COLLECTION_NAME = "nasa_space_missions"
DEFAULT_RESULTS_PATH = os.path.join("test_results", "batch_evaluation_results.json")
# Model used by the RAGAS metrics (LLM-as-judge).  Override with
# RAGAS_EVALUATOR_MODEL if the default is unavailable for your organization.
DEFAULT_EVALUATOR_MODEL = os.getenv("RAGAS_EVALUATOR_MODEL", "gpt-4o-mini")
DEFAULT_GENERATION_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# RAGAS imports
try:
    from ragas import SingleTurnSample
    from ragas.metrics import (
        Faithfulness,  # Measures how factually consistent a response is with the retrieved context
        ResponseRelevancy,  # Measures how relevant a response is to the user input. It ranges from 0 to 1
        BleuScore,  # Measures the similarity between the response and the reference based on n-gram precision and brevity penalty
        RougeScore,  # Measures the overlap between the generated response and the reference text based on n-gram recall
    )
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False


# A single, long-lived event loop is reused for every synchronous evaluation
# call.  RAGAS keeps async executors bound to the loop that first used them, so
# creating (and closing) a new loop per metric produced
# ``RuntimeError: Event loop is closed`` on the second metric, which previously
# degraded Faithfulness to a silent 0.0 score.
_EVENT_LOOP: Optional[asyncio.AbstractEventLoop] = None


def _get_event_loop() -> asyncio.AbstractEventLoop:
    """Return a persistent event loop used for synchronous metric execution."""
    global _EVENT_LOOP
    if _EVENT_LOOP is None or _EVENT_LOOP.is_closed():
        _EVENT_LOOP = asyncio.new_event_loop()
        asyncio.set_event_loop(_EVENT_LOOP)
    return _EVENT_LOOP


def _run_async(coroutine):
    """Execute an awaitable coroutine in a synchronous context.

    The helper abstracts the differences between running inside an existing
    event loop (e.g., Streamlit, Jupyter) and running in a plain synchronous
    Python process.  If a loop is already running it patches the loop with
    :mod:`nest_asyncio` to allow nested ``run_until_complete`` calls;
    otherwise it reuses a **persistent** event loop so that objects created by
    RAGAS on that loop (executors, async clients) stay usable across metrics.

    Parameters
    ----------
    coroutine : Awaitable[Any]
        The coroutine object returned by an async function that should be
        executed immediately (typically :func:`_score_metrics`).

    Returns
    -------
    Any
        The result yielded by the awaited coroutine.  If the coroutine raises,
        the exception propagates to the caller and is logged by the calling
        function.

    Notes
    -----
    * This wrapper is used internally by :func:`evaluate_response_quality`
    to run asynchronous metric calculations in a synchronous workflow.
    * When an event loop is already running (e.g., inside Streamlit), the
    ``nest_asyncio`` patch ensures that nested calls to
    ``loop.run_until_complete`` do not raise ``RuntimeError: This event
    loop is already running``.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # Already in an async context (e.g., Streamlit) -- use nest_asyncio
        import nest_asyncio

        nest_asyncio.apply()
        return loop.run_until_complete(coroutine)

    return _get_event_loop().run_until_complete(coroutine)


async def _score_metrics(
    metrics_to_run, sample
) -> Tuple[Dict[str, float], Dict[str, str]]:
    """Compute every RAGAS metric for one sample inside a single event loop.

    Parameters
    ----------
    metrics_to_run : list[tuple[str, ragas.metrics.Metric]]
        Ordered ``(metric_name, metric)`` pairs (e.g. ``response_relevancy``,
        ``faithfulness``, ``bleu_score``, ``rouge_score``).
    sample : ragas.SingleTurnSample
        The sample containing the user query, model response, retrieved
        contexts and optional reference answer.

    Returns
    -------
    tuple[dict[str, float], dict[str, str]]
        ``(scores, score_errors)``.  ``scores`` contains only successfully
        computed numeric values.  ``score_errors`` maps a metric name to the
        reason it could not be computed (raised exception, non-numeric or
        non-finite result), so failures are never reported as a valid ``0.0``
        score.  A failing metric does not prevent the remaining metrics (and
        questions) from being evaluated.
    """
    results: Dict[str, float] = {}
    score_errors: Dict[str, str] = {}
    for metric_name, metric in metrics_to_run:
        try:
            score = await metric.single_turn_ascore(sample)
        except Exception as e:
            message = f"{type(e).__name__}: {e}"
            logger.warning(
                f"Couldn't calculate the score for metric {metric_name}: {e}"
            )
            score_errors[metric_name] = message
            continue

        if score is None:
            message = "metric returned no score (None)"
            logger.warning(
                f"Couldn't calculate the score for metric {metric_name}: {message}"
            )
            score_errors[metric_name] = message
            continue

        try:
            numeric_score = float(score)
        except (TypeError, ValueError):
            message = f"metric returned a non-numeric score: {score!r}"
            logger.warning(
                f"Couldn't calculate the score for metric {metric_name}: {message}"
            )
            score_errors[metric_name] = message
            continue

        if not math.isfinite(numeric_score):
            message = f"metric returned a non-finite score: {numeric_score!r}"
            logger.warning(
                f"Couldn't calculate the score for metric {metric_name}: {message}"
            )
            score_errors[metric_name] = message
            continue

        results[metric_name] = numeric_score

    return results, score_errors


def evaluate_response_quality(
    question: str,
    answer: str,
    contexts: List[str],
    reference: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate the quality of a single RAG response.

    The function computes **Response Relevancy** and **Faithfulness** for every
    call.  If a ``reference`` string is supplied it also calculates **BLEU**
    and **ROUGE** scores against that reference.  All metrics are evaluated
    asynchronously via :func:`_run_async`.

    Parameters
    ----------
    question : str
        The user's original query.
    answer : str
        The model-generated response to be evaluated.
    contexts : list[str]
        A list of context snippets retrieved by the RAG system.  At least one
        non-empty string is required; otherwise an error dictionary is returned.
    reference : str, optional
        An expected or ground-truth answer used for BLEU and ROUGE comparison.
        If omitted or empty, only relevancy and faithfulness are computed.

    Returns
    -------
    dict[str, float | dict]
        A mapping from metric names to their numeric scores.  The keys are:
        ``response_relevancy`` and ``faithfulness``; optionally
        ``bleu_score`` and ``rouge_score`` when a reference is provided.
        When one or more metrics could not be computed, the dictionary also
        contains ``"score_errors"`` mapping each failed metric name to an
        explicit error message; the failed metric is omitted from the numeric
        scores instead of being reported as ``0.0``.  In error cases where the
        evaluation cannot run at all, the dictionary contains a single key
        ``"error"`` with a human-readable message.

    Notes
    -----
    * The function requires the :mod:`ragas` package.  If it is not installed,
    an error dictionary ``{"error": "RAGAS not available"}`` is returned.
    * It looks for an OpenAI API key in the environment variables
    ``OPENAI_API_KEY`` and, as a fallback, ``CHROMA_OPENAI_API_KEY``.  If no
    key is found, evaluation fails with an error message.
    * The LLM wrapper uses ``gpt-4o-mini`` by default (override it with the
    ``RAGAS_EVALUATOR_MODEL`` environment variable); if the API key
    starts with ``"voc"``, it points to the Vocareum endpoint.
    * Metric failures are logged as warnings and returned under
    ``"score_errors"``; they are never converted into valid ``0.0`` scores.
    * The function is stateless: each call creates fresh LLM and embeddings
    wrappers, which keeps memory usage low but may incur API latency on large
    batches.  For high-throughput pipelines consider reusing the wrapper
    instances externally.
    """
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}  # type: ignore
    
    try:
        # Validate inputs
        if not question or not question.strip():
            return {"error": "Question cannot be empty"}  # type: ignore
        if not answer or not answer.strip():
            return {"error": "Answer cannot be empty"}  # type: ignore
        if not contexts or all(not c.strip() for c in contexts):
            return {"error": "Context cannot be empty"}  # type: ignore
    except Exception as e:
        logger.error(f"Function call error: {e}")
        

    try:
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("CHROMA_OPENAI_API_KEY")
        if not api_key:
            return {"error": "No OpenAI API key found in environment variables."}  # type: ignore

        evaluator_llm = LangchainLLMWrapper(  # type: ignore
            ChatOpenAI(  # type: ignore
                model=DEFAULT_EVALUATOR_MODEL,
                api_key=api_key,  # type: ignore
                base_url=(
                    "https://openai.vocareum.com/v1"
                    if api_key.lower().startswith("voc")
                    else None
                ),
            )
        )
        evaluator_embeddings = LangchainEmbeddingsWrapper(  # type: ignore
            OpenAIEmbeddings(  # type: ignore
                model="text-embedding-3-small",
                api_key=api_key,  # type: ignore
                base_url=(
                    "https://openai.vocareum.com/v1"
                    if api_key.lower().startswith("voc")
                    else None
                ),
            )
        )

        # Response relevancy - focus of the response
        response_relevancy = ResponseRelevancy(  # type: ignore
            llm=evaluator_llm, embeddings=evaluator_embeddings
        )

        # Faithfulness - groundedness of answers
        faithfulness = Faithfulness(llm=evaluator_llm)  # type: ignore

        # Build metrics list - always include groundedness and faithfulness
        metrics_to_run = [
            ("response_relevancy", response_relevancy),
            ("faithfulness", faithfulness),
        ]

        # BLEU (precision) and ROUGE (recall) metrics
        if reference and reference.strip():
            metrics_to_run.append(("bleu_score", BleuScore()))  # type: ignore
            metrics_to_run.append(("rouge_score", RougeScore()))  # type: ignore

        # Build the sample
        sample = SingleTurnSample(  # type: ignore
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
            reference=reference if reference and reference.strip() else None,
        )

        # Evaluate every metric inside one coroutine (and therefore one event
        # loop); this keeps RAGAS executors valid across metrics.
        results, score_errors = _run_async(_score_metrics(metrics_to_run, sample))
        if score_errors:
            # Surface metric failures explicitly instead of returning a fake 0.0
            results["score_errors"] = score_errors  # type: ignore[assignment]

        logger.debug(
            f"Computed metrics: {list(results.keys())}; errors: {list(score_errors)}"
        )
        return results

    except Exception as e:
        logger.error(f"Evaluation error: {e}")
        return {"error": f"Evaluation failed: {str(e)}"}  # type: ignore


def _extract_sources(results: Optional[Dict]) -> List[Dict[str, Any]]:
    """Return source identifiers for the chunks retrieved for a question.

    Each entry corresponds to one raw ChromaDB result (before deduplication)
    and carries the document id plus the mission/source/category metadata, so
    the saved batch report shows exactly which evidence was retrieved.
    """
    if not isinstance(results, dict):
        return []

    ids = results.get("ids") or []
    metadatas = results.get("metadatas") or []

    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    if metadatas and isinstance(metadatas[0], (list, tuple)):
        metadatas = metadatas[0]

    sources: List[Dict[str, Any]] = []
    for index, metadata in enumerate(metadatas):
        metadata = metadata if isinstance(metadata, dict) else {}
        sources.append(
            {
                "id": ids[index] if index < len(ids) else None,
                "mission": metadata.get("mission"),
                "source": metadata.get("source"),
                "document_category": metadata.get("document_category"),
                "data_type": metadata.get("data_type"),
                "chunk_index": metadata.get("chunk_index"),
            }
        )
    return sources


def evaluate_batch(
    dataset_path: str,
    chroma_dir: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    openai_api_key: Optional[str] = None,
    model: str = DEFAULT_GENERATION_MODEL,
    n_results: int = 3,
    mission_filter: Optional[str] = None,
    output_path: Optional[str] = DEFAULT_RESULTS_PATH,
) -> Dict[str, Any]:
    """Run the full RAG pipeline over a dataset and evaluate generated answers.

    For every question the function performs the same steps as the chat
    application instead of scoring the reference answer against itself:

    1. retrieve the top ``n_results`` chunks from the configured collection
       (optionally restricted to one mission),
    2. build the source-attributed context string from those excerpts,
    3. generate the model's answer from that context,
    4. score the **generated** answer with RAGAS using the retrieved excerpts,
       keeping the dataset's ``expected_answer`` only as an independent
       reference for BLEU/ROUGE.

    Parameters
    ----------
    dataset_path : str
        Path to a plain-text (``Q:``/``A:``/``Category:``) or JSON dataset.
        The text parser stores ``A:`` lines as ``expected_answer``, which is
        used as the evaluation reference only.
    chroma_dir : str
        Persistence directory of the ChromaDB collection to query.
    collection_name : str
        Name of the collection created by the embedding pipeline.
    openai_api_key : str, optional
        Key used for retrieval embeddings, answer generation and evaluation.
        Falls back to ``OPENAI_API_KEY`` / ``CHROMA_OPENAI_API_KEY``.
    model : str
        Chat model used to generate the answers.
    n_results : int
        Number of chunks retrieved per question (runtime top-k).
    mission_filter : str, optional
        Restrict retrieval to a single mission (e.g. ``apollo_13``).
    output_path : str, optional
        Where to write the JSON report.  Pass ``None`` to skip saving.

    Returns
    -------
    dict[str, Any]
        ``metadata`` (configuration + output path), ``evaluation_summary``
        (per-status question counts and metric error counts), ``per_question``
        (question, status, reference, generated answer, retrieved excerpts,
        source identifiers and metric scores or error) and ``aggregate``
        (mean/min/max/count/errors per metric, computed only from successful
        numeric scores; mean/min/max are ``None`` when no valid score exists).

    Notes
    -----
    * The collection is opened once, with the same OpenAI embedding function
      used during ingestion, so question embeddings match document embeddings.
    * If a question yields no retrieved context or the generation fails, the
      per-question record carries an ``error`` instead of a fake context; the
      remaining questions still run.
    * Metric failures are never converted into ``0.0`` scores.  Each record
      gets a ``status`` and the failed metrics appear under
      ``scores["score_errors"]``; aggregates report ``count`` (successful
      scores) and ``errors`` separately.
    * Retrieval always runs against the configured collection: any
      dataset-provided ``contexts`` are ignored, so every answer is grounded
      in the same persisted evidence the chat application uses.
    """
    if not os.path.exists(dataset_path):
        return {"error": f"Dataset file not found: {dataset_path}"}

    try:
        questions = _load_dataset(dataset_path)
    except Exception as e:
        return {"error": f"Failed to load dataset {dataset_path}: {e}"}

    if not questions:
        return {"error": "No questions loaded from dataset"}

    api_key = rag_client.normalize_api_key(
        openai_api_key
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("CHROMA_OPENAI_API_KEY")
    )
    if not api_key:
        return {
            "error": (
                "No OpenAI API key available. Provide --openai-key or set "
                "OPENAI_API_KEY / CHROMA_OPENAI_API_KEY."
            )
        }

    # Make the key used for generation visible to the RAGAS wrappers as well.
    if openai_api_key:
        os.environ["OPENAI_API_KEY"] = openai_api_key
    else:
        os.environ.setdefault("OPENAI_API_KEY", api_key)

    collection, success, error = rag_client.initialize_rag_system(
        chroma_dir, collection_name, openai_api_key=api_key
    )
    if not success:
        return {"error": f"Failed to initialise RAG system: {error}"}

    per_question: List[Dict[str, Any]] = []
    all_scores: Dict[str, List[float]] = {}
    metric_error_counts: Dict[str, int] = {}

    for item in questions:
        question = (item.get("question") or "").strip()
        reference = (
            item.get("expected_answer") or item.get("reference") or ""
        ).strip()
        record: Dict[str, Any] = {
            "question": question,
            "category": item.get("category", ""),
            "reference": reference,
            "generated_answer": "",
            "retrieved_contexts": [],
            "retrieved_sources": [],
            "status": "scored",
        }

        if not question:
            record["scores"] = {"error": "Question cannot be empty"}
            record["status"] = "invalid_question"
            per_question.append(record)
            continue

        try:
            retrieved = rag_client.retrieve_documents(
                collection,
                question,
                n_results=n_results,
                mission_filter=mission_filter,
            )
            context, contexts = rag_client.build_context(retrieved)
            record["retrieved_contexts"] = contexts
            record["retrieved_sources"] = _extract_sources(retrieved)

            if contexts:
                answer = llm_client.generate_response(
                    api_key,
                    question,
                    context,
                    conversation_history=[],
                    model=model,
                )
            else:
                answer = ""

            record["generated_answer"] = answer or ""

            if not contexts:
                record["scores"] = {
                    "error": "No documents retrieved for this question"
                }
                record["status"] = "no_context"
                per_question.append(record)
                continue

            if not answer or not answer.strip() or answer.startswith(
                "An error has occurred"
            ):
                record["scores"] = {
                    "error": f"Answer generation failed: {answer!r}"
                }
                record["status"] = "generation_error"
                per_question.append(record)
                continue

            scores = evaluate_response_quality(
                question, answer, contexts, reference=reference
            )
            record["scores"] = scores
            if "error" in scores:
                record["status"] = "evaluation_error"
            elif scores.get("score_errors"):
                numeric = [
                    key for key, value in scores.items()
                    if isinstance(value, (int, float))
                ]
                record["status"] = (
                    "partial_metric_error" if numeric else "metric_error"
                )
            else:
                record["status"] = "scored"
        except Exception as e:
            logger.error(f"Batch evaluation failed for question {question!r}: {e}")
            record["scores"] = {"error": f"Batch evaluation failed: {e}"}
            record["status"] = "evaluation_error"
            per_question.append(record)
            continue

        per_question.append(record)

        for metric, value in scores.items():
            if metric in ("error", "score_errors"):
                continue
            if isinstance(value, (int, float)):
                all_scores.setdefault(metric, []).append(value)

        for metric in scores.get("score_errors", {}):
            metric_error_counts[metric] = metric_error_counts.get(metric, 0) + 1

    # Count how each question finished so the report can distinguish a genuine
    # low score from a metric that could not be computed.
    status_counts: Dict[str, int] = {}
    for record in per_question:
        status = record.get("status", "scored")
        status_counts[status] = status_counts.get(status, 0) + 1

    # Compute aggregates over valid numeric scores only.  ``count`` is the
    # number of successful scores and ``errors`` the number of metric failures
    # for that metric; no fake 0.0 values are included.
    aggregate: Dict[str, Dict[str, Any]] = {}
    for metric in sorted(set(all_scores) | set(metric_error_counts)):
        vals = all_scores.get(metric, [])
        aggregate[metric] = {
            "mean": sum(vals) / len(vals) if vals else None,
            "min": min(vals) if vals else None,
            "max": max(vals) if vals else None,
            "count": len(vals),
            "errors": metric_error_counts.get(metric, 0),
        }

    evaluation_summary: Dict[str, Any] = {
        "questions": len(questions),
        "scored": status_counts.get("scored", 0),
        "with_metric_errors": (
            status_counts.get("partial_metric_error", 0)
            + status_counts.get("metric_error", 0)
        ),
        "pipeline_errors": (
            status_counts.get("invalid_question", 0)
            + status_counts.get("no_context", 0)
            + status_counts.get("generation_error", 0)
            + status_counts.get("evaluation_error", 0)
        ),
        "metric_error_counts": metric_error_counts,
        "status_counts": status_counts,
    }

    results: Dict[str, Any] = {
        "metadata": {
            "dataset": dataset_path,
            "chroma_dir": chroma_dir,
            "collection_name": collection_name,
            "generation_model": model,
            "n_results": n_results,
            "mission_filter": mission_filter,
            "questions": len(questions),
            "generated_at": datetime.now().isoformat(),
            "output_path": None,
        },
        "evaluation_summary": evaluation_summary,
        "per_question": per_question,
        "aggregate": aggregate,
    }

    if output_path:
        try:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            results["metadata"]["output_path"] = str(output_file.resolve())
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            logger.info(
                f"Batch evaluation results saved to {output_file.resolve()}"
            )
        except OSError as e:
            logger.error(f"Could not save batch evaluation results: {e}")
            results["save_error"] = str(e)

    return results


def main(argv: Optional[List[str]] = None) -> int:
    """Command-line entry point for headless batch evaluation.

    Usage::

        python ragas_evaluator.py --dataset data_text/evaluation_dataset.txt \
            --chroma-dir ./chroma_db --collection-name nasa_space_missions

    The OpenAI key is read from ``--openai-key`` or the environment.  Results
    are printed to the console and written to ``--output`` (JSON by default).
    """
    parser = argparse.ArgumentParser(
        description="Run retrieval + generation + RAGAS evaluation over a dataset"
    )
    parser.add_argument(
        "--dataset",
        default="data_text/evaluation_dataset.txt",
        help="Question dataset (Q:/A:/Category: text file or JSON)",
    )
    parser.add_argument(
        "--chroma-dir", default=DEFAULT_CHROMA_DIR, help="ChromaDB directory"
    )
    parser.add_argument(
        "--collection-name",
        default=DEFAULT_COLLECTION_NAME,
        help="ChromaDB collection name",
    )
    parser.add_argument(
        "--openai-key",
        default=None,
        help="OpenAI API key (defaults to OPENAI_API_KEY / CHROMA_OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_GENERATION_MODEL,
        help="Chat model for answer generation",
    )
    parser.add_argument(
        "--n-results", type=int, default=3, help="Chunks retrieved per question"
    )
    parser.add_argument(
        "--mission-filter",
        default=None,
        help="Restrict retrieval to a mission (e.g. apollo_13)",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_RESULTS_PATH,
        help="JSON results path (pass an empty string to disable saving)",
    )
    args = parser.parse_args(argv)

    results = evaluate_batch(
        args.dataset,
        chroma_dir=args.chroma_dir,
        collection_name=args.collection_name,
        openai_api_key=args.openai_key,
        model=args.model,
        n_results=args.n_results,
        mission_filter=args.mission_filter,
        output_path=args.output or None,
    )

    if "error" in results and "per_question" not in results:
        print(f"ERROR: {results['error']}")
        return 1

    print("=" * 80)
    print("BATCH EVALUATION RESULTS")
    print("=" * 80)
    for index, record in enumerate(results["per_question"], start=1):
        print(f"\n[{index}] {record['question']}")
        print(f"    status    : {record.get('status', 'unknown')}")
        print(f"    reference : {record['reference'][:160]}")
        print(f"    answer    : {record['generated_answer'][:160]}")
        print(
            f"    evidence  : {len(record['retrieved_contexts'])} excerpts, "
            f"{len(record['retrieved_sources'])} sources"
        )
        for source in record["retrieved_sources"][:3]:
            print(
                f"      - {source['id']} "
                f"({source['mission']} | {source['document_category']})"
            )
        scores = record.get("scores", {})
        numeric_scores = {
            key: value
            for key, value in scores.items()
            if isinstance(value, (int, float))
        }
        print(f"    scores    : {numeric_scores}")
        if "error" in scores:
            print(f"    error     : {scores['error']}")
        for metric, message in scores.get("score_errors", {}).items():
            print(f"    metric ERR: {metric}: {message}")

    print("\n" + "=" * 80)
    print("AGGREGATE (valid scores only; 'errors' counts failures)")
    print("=" * 80)
    for metric, statistics in results["aggregate"].items():
        print(f"{metric}: {statistics}")

    summary = results.get("evaluation_summary", {})
    if summary:
        print("\n" + "=" * 80)
        print("EVALUATION SUMMARY")
        print("=" * 80)
        print(f"questions          : {summary.get('questions', 0)}")
        print(f"fully scored       : {summary.get('scored', 0)}")
        print(f"with metric errors : {summary.get('with_metric_errors', 0)}")
        print(f"pipeline errors    : {summary.get('pipeline_errors', 0)}")
        if summary.get("metric_error_counts"):
            print(f"metric error counts: {summary['metric_error_counts']}")

    saved_path = results.get("metadata", {}).get("output_path")
    if saved_path:
        print(f"\nSaved JSON: {saved_path}")

    if summary.get("with_metric_errors") or summary.get("pipeline_errors"):
        print(
            "\nWARNING: some questions or metrics could not be evaluated; "
            "see status/score_errors above."
        )
        return 1
    return 0


def _load_dataset(path: str) -> List[Dict[str, Any]]:
    """Load evaluation questions from a JSON or plain-text file.

    Parameters
    ----------
    path : str
        Path to the dataset file.  The function accepts files ending in
        ``.json`` (a list of dictionaries) or any other extension treated as
        the legacy text format used by ``evaluation_dataset.txt``.

    Returns
    -------
    list[dict[str, Any]]
        A list of question objects.  Each object may contain the keys:
        ``question``, ``expected_answer`` (or ``answer``), and optionally
        ``category``.  For JSON files the original dictionary is returned;
        for text files a minimal mapping with those keys is constructed.

    Notes
    -----
    * The text parser treats lines starting with ``#`` or ``=`` as comments.
    Blank lines separate individual questions.
    * Lines beginning with ``Q:``/``Question:``, ``A:``/``Expected Answer:``,
    and ``Category:`` are extracted; the first occurrence of each field
    within a block is used.  Subsequent occurrences in the same block are
    ignored to avoid accidental duplication.
    * If the file cannot be read or parsed, an exception propagates to the
    caller.  The calling functions catch these exceptions and return an
    error dictionary instead.
    * When parsing text files, if a question block lacks an ``A:`` line,
    the evaluator will treat the answer as empty, which will later trigger
    an error in :func:`evaluate_response_quality`.
    """
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)

    # Parse plain-text format
    questions: List[Dict[str, Any]] = []
    current: Dict[str, Any] = {}

    # utf-8-sig transparently strips a BOM if present, so datasets saved by
    # Windows editors still parse (otherwise the first "Q:" line is missed).
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip().lstrip("\ufeff")
            if not line or line.startswith("#") or line.startswith("="):
                if current.get("question"):
                    questions.append(current)
                    current = {}
                continue

            if line.lower().startswith("q:") or line.lower().startswith("question:"):
                if current.get("question"):
                    questions.append(current)
                    current = {}
                current["question"] = line.split(":", 1)[1].strip()
            elif line.lower().startswith("a:") or line.lower().startswith(
                "expected answer:"
            ):
                current["expected_answer"] = line.split(":", 1)[1].strip()
            elif line.lower().startswith("category:"):
                current["category"] = line.split(":", 1)[1].strip()

    if current.get("question"):
        questions.append(current)

    return questions


if __name__ == "__main__":
    sys.exit(main())

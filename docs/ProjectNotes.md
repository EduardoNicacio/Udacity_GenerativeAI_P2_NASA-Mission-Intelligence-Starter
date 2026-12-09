# 📝 Project Notes

```txt
Project Name: 👨🏻‍🚀 NASA Mission Intelligence Starter (Udacity)
Author: Eduardo Nicacio (<eduardo.nicacio@accenture.com>)
Date: Feb-2026
```

## ⚙️ Initial Setup

### 🖥️ Hardware

The Project was developed on a high-performance Windows system, consisting in:

- Motherboard: [Gigabyte Aorus B550 Elite AX V2](https://www.gigabyte.com/Motherboard/B550-AORUS-ELITE-AX-V2-rev-10)
- CPU: [AMD Ryzen 9 5900X (12c/24t) @4.7GHz](https://www.amd.com/en/products/processors/desktops/ryzen/5000-series/amd-ryzen-9-5900x.html)
- RAM: [G.Skill F4-3200C16D-32GVK](https://www.gskill.com/product/165/184/1536110922/F4-3200C16D-32GVK)
- Storage: [Crucial P5 Plus 1TB Gen4 NVMe M.2 SSD](https://www.crucial.com/ssd/p5-plus/ct1000p5pssd5)
- Graphics card: [Sapphire PURE AMD Radeon™ RX 9070 XT](https://www.sapphiretech.com/en/consumer/pure-radeon-rx-9070-xt-16g-gddr6)
- Operating System: [Microsoft Windows 11 Professional 25-H2 (OS build 26200.7840)](https://www.microsoft.com/en-ca/windows/windows-11)

This configuration represents a typical high-end local development environment, also capable of running local LLMs via [LM Studio](https://lmstudio.ai/) or [ollama](https://ollama.com/).

### 🪟 Environment Setup

1. Navigate to the Project directory:

    In a Linux environment, user the following command:

    ```sh
    cd ./Project-NASA-Mission-Intelligence-Starter/
    ```

    In a Windows environment, user the following command instead:

    ```cmd
    cd .\Project-NASA-Mission-Intelligence-Starter\
    ```

2. Create a new Python virtual environment:

    In a Linux environment, use the following command:

    ```sh
    python3 -m venv .venv
    ```

    In a Windows environment, use the following command instead:

    ```cmd
    python -m venv .venv
    ```

3. Activate your Python environment

    In a Linux environment, use the following command:

    ```sh
    ./venv/Scripts/activate
    ```

    In a Windows environment, user the following command instead:

    ```cmd
    .\.venv\Scripts\activate
    ```

4. Install the project requirements (Linux/Windows):

    ```sh
    pip install -r requirements.txt
    ```

5. Run the embeddings pipeline

    ```sh
    python embedding_pipeline.py --openai-key YOUR_API_KEY --data-path ./data_text
    ```

    💡Note: to just verify the embeddings statistics, run:

    ```sh
    python embedding_pipeline.py --openai-key YOUR_API_KEY --stats-only
    ```

6. Start Streamlit

    ```sh
    streamlit run chat.py
    ```

7. Have fun! 😊

### ⚠️ Setup issues

1. Git clone didn't work, returning the error below. The only way to get these files is by downloading a Zip file of the repository.

    ```sh
    > git clone <repo_url>:
    error: invalid path 'Implementing Tokens Embeddings and Vector Search /demo_embeddings_and_vector_search.ipynb'
    fatal: unable to checkout working tree
    warning: Clone succeeded, but checkout failed.
    ...
    > git restore --staged *:
    error: invalid path 'Implementing Tokens Embeddings and Vector Search /demo_embeddings_and_vector_search.ipynb'
    ```

    > Note: the project folder was created successfully, but without any content.

2. The file `requirements.txt` is missing, preventing `pip` to install all the necessary dependencies. I needed to figure out by myself which ones to manually download/install.

## 🔁 Resubmission updates (review fixes)

The reviewer requested four changes; each is implemented and demonstrated with saved evidence under [`/test_results`](../test_results/):

1. **Logging startup** - `logs/` is git-ignored and absent from a fresh checkout. Every module that logs to a file (`embedding_pipeline.py`, `rag_client.py`, `llm_client.py`, `chat.py`, `ragas_evaluator.py`) now creates the directory with `Path.mkdir(parents=True, exist_ok=True)` *before* constructing its `FileHandler`, falling back to console logging if the directory cannot be created. No manual setup step is required.
2. **Embedding model on reopen** - `rag_client.initialize_rag_system()` now attaches the same `OpenAIEmbeddingFunction` (model, key and vocareum endpoint) that the ingestion pipeline used, so question embeddings are compatible with the stored document embeddings.
3. **Context construction** - `rag_client.unpack_query_results()` / `build_context()` extract the first query's `documents`/`metadatas` lists from ChromaDB's nested result, pair them, deduplicate snippets and return the exact excerpt strings (used by both the LLM prompt and the RAGAS evaluation).
4. **Batch evaluation** - `ragas_evaluator.evaluate_batch()` now retrieves the evidence, generates the answer and scores *that* answer; the dataset `A:` line is used only as an independent reference. Metric failures are no longer converted into `0.0` scores: each question has a `status`, failed metrics are listed under `scores.score_errors` with their reason, aggregates report valid `count` and `errors` separately, and the CLI exits non-zero when evaluation is incomplete. Non-finite results (NaN/Inf) are treated as metric errors too. Results are saved as JSON.
5. **Import/annotation safety** - `ragas_evaluator.py` imports `Tuple` explicitly, so the module loads on Python 3.8-3.13 (where annotations are evaluated at definition time) and `typing.get_type_hints()` works on 3.14. `scripts/check_annotation_imports.py` scans every module for annotation names that are not imported, catching this class of defect without external tooling.

Reproduce the end-to-end batch run (after ingestion):

```sh
python ragas_evaluator.py --dataset data_text/evaluation_dataset.txt \
    --chroma-dir ./chroma_db --collection-name nasa_space_missions \
    --model gpt-4o-mini --n-results 3
```

A reopened-collection retrieval round trip can be reproduced with:

```sh
python scripts/demo_reopened_query.py --mission-filter apollo_13 --n-results 7
```

and the context-construction behaviour (including duplicate handling) with:

```sh
python scripts/demo_context_formatting.py
```

and the metric-error reporting behaviour with:

```sh
python scripts/demo_metric_error_handling.py
```

Annotation imports can be checked repo-wide with:

```sh
python scripts/check_annotation_imports.py
```

## 📑 Project files

### 📄 chat.py

Overall Completion: 100% (with room for additional enhancements).

### 📄 embedding_pipeline.py

Overall Completion: 100% (with room for additional enhancements).

### 📄 llm_client.py

Overall Completion: 100% (with room for additional enhancements).

### 📄 rag_client.py

Overall Completion: 100% (with room for additional enhancements).

### 📄 ragas_evaluator.py

Overall Completion: 100% (with room for additional enhancements).

## 🎯 Code review

Code review was performed thoroughly using LLM Studio + gpt-oss-20b, specifically to: 1. identify the overall completeness of each file regarding its requirements; and 2. to generate docstring comments across the board. This saved me a lot of time.

## 🧾 Log files and screenshots

You can find several log files under the folder `/logs`. Please check them out. Below are a few screenshots showing the Chat-bot in action.

<a href="../images/Screenshot 2026-02-21 165802.png" target="_blank">
    <img src="../images/Screenshot 2026-02-21 165802.png" alt="Screenshot 2" width="300" />
</a>
<a href="../images/Screenshot 2026-02-21 174250.png" target="_blank">
    <img src="../images/Screenshot 2026-02-21 174250.png" alt="Screenshot 1" width="300" />
</a>
<a href="../images/Screenshot 2026-02-21 174230.png" target="_blank">
    <img src="../images/Screenshot 2026-02-21 174230.png" alt="Screenshot 3" width="300" />
</a>
<a href="../images/Screenshot 2026-02-21 174302.png" target="_blank">
    <img src="../images/Screenshot 2026-02-21 174302.png" alt="Screenshot 4" width="300" />
</a>

## 📍 Checkpoint results

### **Checkpoint 1: Basic Functionality**

- ✅ LLM client generates responses
- ✅ RAG client discovers ChromaDB backends
- ✅ Embedding pipeline processes sample files
- ✅ Evaluation system calculates basic metrics

### **Checkpoint 2: Integration**

- ✅ Components work together seamlessly
- ✅ Chat interface loads and responds to queries
- ✅ Real-time evaluation displays metrics
- ✅ Error handling works correctly

### **Checkpoint 3: Advanced Features**

- ✅ Mission-specific filtering works
- ✅ Conversation history is maintained
- ✅ Batch processing handles large datasets
- ✅ Performance is acceptable for interactive use

## Additional files

Check the additional files added to this project in the list below:

- .streamlit/config.toml - Streamlit custom configuration file.
- [/data_text/evaluation_dataset.txt](../data_text/evaluation_dataset.txt) - RAGAS evaluation data-set.
- [/docs](../docs/) - directory containing extra documentation for this project (ProjectNotes.md, ProjectRubrics.md)
- [/images](../images/) - directory containing a few screenshots showing Streamlit running locally.
- [/logs](../logs/) - log files (chat.log, embeddings.log, llm_client.log, rag_client.log, ragas_evaluator.log) are generated at runtime; the folder is created automatically on startup and is git-ignored.
- [/test_results/test_results.txt](../test_results/test_results.txt) - text file containing information about a few manual tests I've performed.
- [/test_results](../test_results/) - resubmission evidence: fresh-checkout ingestion + statistics log (`fresh_startup_ingestion.log`), reopened-collection query (`reopened_collection_query.txt`), context-formatting examples (`context_formatting_example.txt`), the batch evaluation console/JSON (`batch_evaluation_console.txt`, `batch_evaluation_results.json`), forced metric-error evidence (`metric_error_handling.txt`, `metric_error_handling.json`) and the annotation/import check (`annotation_import_check.txt`); the manual test log includes a "Resubmission re-test" section.
- [/scripts](../scripts/) - reproducible demo scripts for the reopened-collection query, context construction and metric-error reporting (`demo_reopened_query.py`, `demo_context_formatting.py`, `demo_metric_error_handling.py`), plus an annotation-import checker (`check_annotation_imports.py`).
- [requirements.txt](./requirements.txt) - this file is missing in the original repository on Github, so I needed to add it.
- [ProjectNotes.md](./ProjectNotes.md) - this document.
- [ProjectRubrics.md](./ProjectRubrics.md) - evaluation rubrics for this project.

## 📋 Closing notes

This was a really interesting pet project, and I'm planning to extend it by:

1. Incorporating more NASA transcripts from other missions and projects (Jupiter and Saturn programs, space shuttle program, NASA's space telescopes, key personnel biographies, etc.).
2. Modifying the embedding pipeline to accept other file formats, such as Markdown.
3. Creating unit and integration tests for all the Python code.
4. Integrate the project to my local SonarQube server, which will help me to identify vulnerabilities, security hotspots, bugs and code smells in this code, and implement the fixes accordingly.
5. Refactoring this code to accept a local LLM setup (like ollama.cpp or LM Studio) instead of relying solely on OpenAI calls.

By incorporating the improvements above, I would ensure enhancements in the robustness, the quality, and the maintainability of this code, all while improving its flexibility.

## 🌐 Sources and resources

- [HuggingFace](https://huggingface.co/)
- [LM Studio](https://lmstudio.ai/)
- [openai/gpt-oss-20b](openai/gpt-oss-20b)
- [Code a simple RAG from scratch](https://huggingface.co/blog/ngxson/make-your-own-rag)
- [Python Documentation](https://docs.python.org/3/)
- [Ragas.io](https://docs.ragas.io/en/stable/concepts/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Accenture](https://www.accenture.com/us-en) Internal Material (not publicly available)

# University Knowledge Assistant: RAG with Corrective and Evidence-Verified Retrieval

A retrieval-augmented generation (RAG) application that answers questions about university PDF documents. It runs fully on your own machine using Ollama, ChromaDB and Streamlit.

The project has two parts:

1. Baseline RAG (lab task): ingest PDFs, search by meaning, and answer from the retrieved text. Users can add their own PDFs from the chat window.
2. Corrective and Evidence-Verified RAG (group project, Group 3): a retrieval-quality checker, a retry mechanism and an answer verifier, with an evaluation script that measures whether they reduce unsupported answers and improve abstention accuracy.

## How it works

INGESTION (run once per PDF)
PDF -> read pages -> split into chunks -> embed (Qwen3) -> ChromaDB

QUESTION ANSWERING
Question
  -> Search the vector database (top 4)
  -> Retrieval-quality checker: the LLM judges each chunk as relevant or not
  -> Enough relevant chunks?
       no  -> Retry with a reworded query (up to 2 times); if still nothing, ABSTAIN
       yes -> continue
  -> Generate the answer from the relevant chunks (Llama 3.2 3B)
  -> Evidence verifier: LLM fact-check, plus a check that course codes and numbers in the answer appear in the evidence
  -> Supported?
       no  -> regenerate once with strict rules; if still not supported, ABSTAIN
       yes -> answer with sources (file and page)

Each of the three corrective stages can be switched off. That gives the baseline and the ablation variants used in the evaluation.

## Technology

- Language model: Llama 3.2 3B via Ollama (llama3.2:3b)
- Embedding model: Qwen3 Embedding 0.6B via Ollama (qwen3-embedding:0.6b)
- Vector database: ChromaDB (stored in chroma_db/)
- Framework: LangChain
- PDF reading: PyMuPDF
- User interface: Streamlit

## Project structure

RAG_test/
  ingest.py          PDF loading, chunking, embedding and storage in ChromaDB
  crag.py            Corrective RAG pipeline (checker, retry, verifier)
  app.py             Streamlit chat app with switches for each component
  app_basic.py       Baseline chat app without the corrective pipeline (optional)
  evaluate.py        Compares baseline and corrective configurations
  eval_dataset.csv   40 evaluation questions with reference answers
  requirements.txt   Python dependencies
  docs/              Put the PDFs to be indexed here
  chroma_db/         Created automatically: the vector database
  rag_env/           Created by you: the Python virtual environment

## Setup (Windows, PowerShell)

### 1. Install the prerequisites

- Python 3.12 from https://www.python.org/downloads/ (tick "Add python.exe to PATH" in the installer). Versions 3.10 to 3.13 also work.
- Ollama from https://ollama.com/download

Open a new PowerShell window after installing, then check both:

    py -3.12 --version
    ollama --version

### 2. Create the project folder and virtual environment

Use a normal PowerShell (not "Run as administrator") and a folder in your own user area:

    cd $HOME\Documents
    mkdir RAG_test
    cd RAG_test
    py -3.12 -m venv rag_env
    .\rag_env\Scripts\Activate.ps1

Your prompt should now start with (rag_env).

If PowerShell says running scripts is disabled, run this once and try again:

    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

### 3. Install the Python libraries

    python -m pip install --upgrade pip
    pip install langchain langchain-community langchain-ollama langchain-chroma chromadb streamlit pymupdf python-docx python-dotenv
    pip freeze > requirements.txt

To recreate the environment later from the saved list:

    pip install -r requirements.txt

### 4. Download the models

    ollama pull llama3.2:3b
    ollama pull qwen3-embedding:0.6b
    ollama list

ollama list should show both models. Ollama must be running while you use the project (the llama icon in the system tray). You can also open http://localhost:11434, which should say "Ollama is running".

### 5. Add your PDFs

    mkdir docs
    copy "C:\path\to\your_document.pdf" docs\

## Usage

### Ingest the documents

    python ingest.py

Example output:

    COMPUTING AWARD HANDBOOK_MOHE (2).pdf: 39 chunks added

What ingestion does:

1. Reads each PDF page by page with PyMuPDF.
2. Splits the text into chunks of 1000 characters with 150 characters of overlap.
3. Turns each chunk into a vector with the Qwen3 embedding model.
4. Stores the vectors, the text, and the source file and page number in ChromaDB.

Running it again is safe. Each file is fingerprinted (MD5 hash), and a file that is already stored is reported as "already ingested" and skipped.

### Run the chat app

    streamlit run app.py

If the streamlit command is not found, run it through the environment's Python:

    .\rag_env\Scripts\python.exe -m streamlit run app.py

The app opens at http://localhost:8501. The first answer is slower while the model loads.

In the sidebar you can:

- Upload PDFs and index them without restarting the app.
- Limit the search to chosen documents, or remove a document from the database.
- Turn the pipeline stages on or off (retrieval-quality checker, retry, evidence verifier). With all three off you get the baseline RAG.
- Choose what happens when verification fails: abstain, or show the answer with a warning.
- Adjust thresholds (maximum retries and the distance cut-offs).

Every answer shows its sources (file and page) and a "How this was checked" panel listing each pipeline step, the number of retries, the number of LLM calls and the time taken.

## Configuration

The main settings are in the Config class in crag.py and in the sidebar of the app.

- top_k (default 4): chunks sent to the language model
- retry_top_k (default 8): chunks fetched when retrying
- max_distance (default 1.0): without the checker, chunks further away than this are treated as irrelevant
- skip_distance (default 1.3): with the checker, chunks further away than this are rejected without asking the LLM
- min_relevant (default 1): relevant chunks needed to call retrieval good
- max_retries (default 2): query rewrites attempted before giving up
- on_verify_fail (default abstain): either abstain or warn

The model names are at the top of crag.py and ingest.py, and the chunk size and overlap are in ingest.py. If you change the embedding model or the chunk settings, delete the chroma_db folder and run python ingest.py again, because vectors from different models cannot be mixed.

The distance values depend on your documents and embedding model. Tune them by asking a few questions the documents answer and a few they do not, then compare the distances shown by the app.

## Evaluation

evaluate.py runs every question in eval_dataset.csv through several configurations and measures the results.

    python evaluate.py --configs baseline,full --limit 5
    python evaluate.py

The first command is a quick test. The second runs all configurations.

Configurations compared:

- baseline: checker off, retry off, verifier off
- checker: checker on, retry off, verifier off
- checker+retry: checker on, retry on, verifier off
- verifier: checker off, retry off, verifier on
- full: checker on, retry on, verifier on

### Dataset format

eval_dataset.csv contains 40 questions based on the NSBM Computing Awards Handbook: 30 answerable and 10 unanswerable. Its columns are:

- id: question number
- question: the question asked
- reference_answer: the correct answer (empty for unanswerable questions)
- answerable: yes or no
- gold_file: part of the source filename (for example HANDBOOK_MOHE)
- gold_page: page(s) holding the answer, separated by ;
- category: question type (single-fact, list, table-lookup, out-of-domain, false-premise and so on)

The unanswerable questions cover three kinds: out of domain, plausible but missing from the document, and false premise. To use your own documents, replace the rows and keep the same columns.

### Output files

- results_summary.csv: one row per configuration
- results_per_question.csv: every answer, with empty human_correct and human_supported columns for hand labelling a sample

### Metrics

- abstention_accuracy: share of questions handled correctly (answered if answerable, refused if not)
- abstain_precision, abstain_recall, abstain_f1: how well refusals match the unanswerable questions
- false_abstain_rate: answerable questions that were wrongly refused
- answered_when_unanswerable: unanswerable questions that got an answer anyway
- correct_of_answerable: answerable questions answered correctly
- unsupported_answer_rate: answers containing claims not backed by the retrieved text
- retrieval_hit_rate: answerable questions where a gold page was among the final evidence
- avg_latency_s, avg_llm_calls, avg_retries: the cost of the extra checking

The correctness and support judgements are made automatically by a language model. By default this is the same 3B model being tested, which is a limitation. Set JUDGE_MODEL in evaluate.py to a larger model if you have one, and hand-label a sample to check how well the automatic judge agrees with you.

The full pipeline makes several LLM calls per question, so a full evaluation run can take a long time on a CPU. Use --limit and --configs while testing.

## Troubleshooting

- ollama is not recognized: install Ollama, then open a new PowerShell window.
- streamlit is not recognized, or "No module named streamlit": activate the environment, or run .\rag_env\Scripts\python.exe -m pip install streamlit and start the app with .\rag_env\Scripts\python.exe -m streamlit run app.py
- "No suitable Python runtime found": Python 3.12 is not installed. Install it, or use the version shown by py --list.
- Activation blocked ("running scripts is disabled"): run Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
- Project folder created in C:\WINDOWS\system32: PowerShell was opened as administrator. Reopen it normally and create the folder under Documents.
- Connection refused when running the app or ingestion: Ollama is not running. Start the Ollama app.
- "model not found": run the matching ollama pull command again.
- "0 chunks added" for a new PDF: the PDF is probably scanned images with no selectable text.
- The answer says it could not find something that is in the document: the distance cut-offs may be too strict. Raise them in the sidebar, or check the trace to see which stage rejected the evidence.
- Off-topic questions still get answers: lower the cut-offs, and turn on the checker and verifier.

## Known limitations

- Scanned PDFs are not supported because there is no OCR step.
- Tables are read as plain text. A module table page is split into several chunks, and the chunks do not always say which degree programme they belong to. This can confuse questions such as whether a module is core in one programme but elective in another.
- The small model is an imperfect judge. A 3B model used as the relevance grader and the fact-checker can be wrong, and may say "yes" too often.
- Retries can drift. A reworded query can retrieve loosely related text, and an answer that is supported by that text is not necessarily relevant to the question.
- Latency. Checking every chunk and verifying every answer is much slower than the baseline.
- Only vector search is used. There is no keyword search or reranking.

## Acknowledgements and AI use

The code, the evaluation dataset and the user interface were developed with the help of Claude (Anthropic) as an AI assistant. The use of AI for this assessment is declared in the accompanying Student Declaration of AI Tool Use form.
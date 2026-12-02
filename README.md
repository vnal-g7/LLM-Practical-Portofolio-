# PUSL 3205 – Large Language Models and Generative AI: Project Portfolio

A combined README covering six projects, from classical machine learning through Transformers, fine-tuning, RAG and agents.

## Contents

1. [Portfolio Overview](#portfolio-overview)
2. [Lab 01: Sentiment Analysis with Traditional ML](#1-lab-01-sentiment-analysis-with-traditional-ml)
3. [Lab 02: TillThen (AI in Everyday Challenges, Group 8)](#2-lab-02-tillthen-ai-in-everyday-challenges-group-8)
4. [TinyStories Character-Level Decoder Transformer](#3-tinystories-character-level-decoder-transformer)
5. [PixelBot: QLoRA Fine-Tuning of Qwen2.5-0.5B-Instruct](#4-pixelbot-qlora-fine-tuning-of-qwen25-05b-instruct)
6. [University Knowledge Assistant: Corrective and Evidence-Verified RAG](#5-university-knowledge-assistant-corrective-and-evidence-verified-rag)
7. [Intelligent Student AI Agent](#6-intelligent-student-ai-agent)
8. [Cross-Project Comparison](#cross-project-comparison)
9. [Notes](#notes)

---

## Portfolio Overview

| # | Project | Topic | Core Tools |
| :-- | :--- | :--- | :--- |
| 1 | Lab 01: Sentiment Analysis | Text preprocessing, BoW / TF-IDF, classical ML | pandas, nltk, scikit-learn |
| 2 | Lab 02: TillThen | LLM as a product-development partner | HTML/JS prototype |
| 3 | TinyStories Transformer | Decoder-only Transformer trained from scratch | PyTorch, Hugging Face `datasets` |
| 4 | PixelBot | 4-bit QLoRA fine-tuning for customer support | transformers, peft, trl, bitsandbytes |
| 5 | University Knowledge Assistant | Corrective RAG with verification and evaluation | Ollama, ChromaDB, LangChain, Streamlit |
| 6 | Intelligent Student AI Agent | Local agent with memory, RAG, calculator, Calendar | Ollama, LangChain, SQLite, Google Calendar API |

---

## 1. Lab 01: Sentiment Analysis with Traditional ML

**Topic:** Text preprocessing, TF-IDF / Bag-of-Words (BoW), and machine learning
**Dataset:** [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences)

### Objective
Practise foundational NLP tasks: text cleaning, exploratory data analysis, BoW and TF-IDF feature extraction, model training, evaluation, and inference on unseen sentences. Libraries: `pandas`, `numpy`, `nltk`, `scikit-learn`, `matplotlib`, `seaborn`.

### Repository Structure (`Lab-01-Machine-Learning/`)
* `README.md`: tasks, methodology and results
* `notebook/`: executed Jupyter/Colab notebook
* `screenshots/`: plots exported from the notebook

### Steps Completed
1. **Dataset loading:** Combined `amazon_cells_labelled.txt`, `imdb_labelled.txt` and `yelp_labelled.txt` into a 3,000-row DataFrame (1,500 negative / 1,500 positive) with a `source` column.
2. **Preprocessing:** `clean_text()` lowercases, replaces non-alphabetic characters with spaces, collapses whitespace and strips. Empty cleaned strings were filtered out.
3. **EDA:** Sample reviews, class distribution plot, top 15 non-stopword tokens per class, and average word counts (12.1280 negative vs. 11.9760 positive).
4. **Split:** 80/20 stratified, `random_state=42` (2,398 train / 600 test).
5. **BoW:** `CountVectorizer(ngram_range=(1, 2), min_df=2)` giving 4,560 features.
6. **Training:** `LogisticRegression(max_iter=1000)` and `LinearSVC()`.
7. **Evaluation and TF-IDF comparison:** Accuracy, Precision, Recall, F1, a classification report and confusion matrix heatmaps, then the same models on `TfidfVectorizer(ngram_range=(1, 2), min_df=2)`.
8. **New sentence testing:** `predict_sentiment()` (defaults to `svm` + `bow`).

### Results (600 test samples)

| Model & Vectorizer | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression + BoW | 0.8083 | 0.8136 | 0.8000 | 0.8067 |
| Linear SVM + BoW | 0.7983 | 0.7954 | 0.8033 | 0.7993 |
| Logistic Regression + TF-IDF | 0.8167 | 0.8231 | 0.8067 | 0.8148 |
| **Linear SVM + TF-IDF** | **0.8350** | **0.8252** | **0.8500** | **0.8374** |

**Unseen sentence predictions (SVM + BoW):** all six custom sentences were classified correctly, e.g. "This phone is not good at all." → Negative and "Great battery life and very easy to use." → Positive.

### Key Observations
* TF-IDF with bigrams improved both linear models; SVM + TF-IDF was best overall.
* Domain words (`movie`, `phone`, `food`) appear in both polarities, while `great` (201) and `good` (178) lead positive reviews and `bad` (100) leads negative reviews.

---

## 2. Lab 02: TillThen (AI in Everyday Challenges, Group 8)

**Challenge:** Group 8, the Budget-Challenged Student
**Product concept:** **TillThen** (*Know what you can spend today*)

### Objective
Use an LLM as a product-development partner to help budget-challenged students understand, control and manage small daily expenses.

### Repository Structure (`Lab-02-LLM-Everyday-Life/`)
* `README.md`: concept, features, LLM role, process and presentation overview
* `prototype.html`: interactive demo of Quick Log and Can I Afford It?
* `group-activity/group-members.md`: members and responsibilities (to be filled in)
* `group-activity/activity-outcomes.md`: deliverables
* `group-activity/discussion-summary.md`: ideation, review and presentation notes
* `screenshots/`: `mockup.png` and demo screenshots

### Problem and Target User
Students make many small payments (food, transport, coffee, printing, subscriptions, shopping, outings). They seem minor but add up, monthly summaries arrive too late, and manual expense forms are tedious. The target user is a university student (about 18–25) on a monthly allowance or part-time income, using a smartphone, who wants quick answers without spreadsheets.

### Product Concept
TillThen answers one question: *"How much can I safely spend today and still last until my next allowance?"*

`Safe to spend today = (balance - upcoming bills - savings goal) / days until next allowance`

Example: `(18,400 - 2,400 - 3,000) / 13 = Rs. 1,000` per day. The daily figure is computed at the start of each day and that day's logged spending is deducted from it.

### Key Features

| Feature | What it does | Why it helps |
| :--- | :--- | :--- |
| Safe-to-Spend | Shows one daily spending figure | Simpler to act on than multi-chart dashboards |
| Quick Log | Parses entries like `"kottu 650"` into item, amount, category | Keeps logging fast |
| Small-Leak Detector | Groups recurring small purchases | Exposes hidden drains |
| Can I Afford It? | Simulates a planned purchase before buying | Proactive control |
| Subscription Radar | Warns before recurring renewals | Avoids surprise deductions |
| Social Split | Tracks shared expenses in group outings | Simplifies splitting costs |
| Weekly Recap | Short summary plus one practical adjustment | Builds habits without guilt |

### How the LLM Is Used
* Parses free-text entries into structured fields (item, amount, category).
* Writes brief plain-language explanations and one actionable suggestion.
* **Deterministic math boundary:** all arithmetic stays in ordinary code so figures are exact and consistent.
* Users can override categories, and only task-relevant inputs are sent to the model.

### Prototype
`prototype.html` is a standalone page demonstrating **Quick Log** and **Can I Afford It?** with sample data (Rs. 13,000 over 13 days). Keyword rules stand in for a live LLM, nothing is saved, and there is no banking integration.

### Development Process
Define → Ideate → Prioritise → Prototype → Review. An LLM helped draft the concept, naming, features, documentation and prototype code, followed by manual review.

### Limitations and Next Steps
* User interviews and usability tests with 5–8 students.
* Gentle reminders or receipt/SMS support for missed logs.
* Support for irregular or variable income.
* Explicit consent, encryption and data-deletion controls for financial data.

---

## 3. TinyStories Character-Level Decoder Transformer

A PyTorch decoder-only Transformer (`TinyTransformer`) trained from scratch on a subset of `roneneldan/TinyStories` with a character-level tokenizer. The notebook covers baseline training on a T4 GPU, text generation with temperature and top-k sampling, and ablations over depth, heads and epochs.

### Overview
* **Data:** 10,000 training and 1,000 validation stories streamed via Hugging Face `datasets`, separated by `\x03`.
* **Tokenization:** 95 unique characters; about 8.68M training and 792k validation tokens.
* **Architecture:** Pre-LayerNorm decoder with causal multi-head attention, 4× GELU feed-forward blocks, learned positional embeddings and weight tying between embeddings and output head.
* **Training:** AdamW, linear warmup then cosine decay, fp16 mixed precision with `GradScaler`. Decoding uses temperature plus top-k.

### Default Configuration

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `d_model` | 128 | Embedding dimension |
| `n_heads` | 4 | Attention heads (`head_dim = 32`) |
| `n_layers` | 4 | Transformer blocks |
| `block_size` | 128 | Context length |
| `batch_size` | 64 | Train/eval batch size |
| `epochs` | 10 | 200 steps/epoch, 2,000 total |
| `lr` | 3e-4 | Peak LR (`warmup_steps=100`, `min_lr=3e-5`) |
| `dropout` | 0.1 | Dropout probability |

### Results
**Baseline (4 layers, 4 heads, about 0.82M parameters):** validation loss fell from about 2.00 to 0.9736, and perplexity from about 95 (random over 95 characters) to 2.65.

**Epoch comparison (4 layers, 4 heads)**

| Epochs | Steps | Val Loss | Val Perplexity |
| :--- | :--- | :--- | :--- |
| 2 | 400 | 1.6184 | 5.04 |
| 5 | 1,000 | 1.1296 | 3.10 |
| 10 | 2,000 | 0.9736 | 2.65 |

**Architecture comparison (5 epochs)**

| Layers | Heads | Head Dim | Val Loss | Val Perplexity |
| :--- | :--- | :--- | :--- | :--- |
| 1 | 2 | 64 | 1.3115 | 3.71 |
| 2 | 4 | 32 | 1.2056 | 3.34 |
| 4 | 4 | 32 | 1.1296 | 3.10 |
| 4 | 8 | 16 | 1.1679 | 3.22 |

### Key Observations
* More depth (1 → 2 → 4 layers) steadily lowers validation loss, while splitting `d_model=128` across 8 heads instead of 4 slightly hurts (1.1679 vs. 1.1296).
* The small model learns story structure, punctuation and common words, but produces occasional spelling slips and non-ASCII artifacts (`â€`) from the raw text.

### Usage
Open the notebook in Colab (T4 GPU preferred) or local Jupyter with PyTorch and `datasets`. Run cells in order: stream and tokenize, train and sample, then run the ablations.

> **Note:** The final cell in the shared notebook was truncated mid-code. Complete or verify trailing cells before running end-to-end.

---

## 4. PixelBot: QLoRA Fine-Tuning of Qwen2.5-0.5B-Instruct

A Colab notebook that fine-tunes `Qwen/Qwen2.5-0.5B-Instruct` with **4-bit QLoRA** (`peft` + `bitsandbytes` + `trl`) into **PixelBot**, a customer support assistant for **Pixel & Byte Computers**.

### Workflow
1. **Environment check:** Installs `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `datasets`; detects the GPU (tested on a Tesla T4, compute capability 7.5, about 14.6 GB VRAM).
2. **Tokenizer:** `pad_token` set to `eos_token` if unset, `padding_side="right"`.
3. **Dataset:** 40 Q&A examples (store info, payments/policies, repairs, products/services) formatted as `system`/`user`/`assistant` chat messages via `apply_chat_template`.
4. **Evaluation prompts:** 11 questions: 2 `SEEN`, 7 `UNSEEN` (reworded or combined), 2 `OUT-OF-SCOPE`.
5. **Model and LoRA:** `BitsAndBytesConfig` (4-bit, `nf4`, double quantization, fp16 compute on T4, bf16 on SM ≥ 8.0). `LoraConfig` with `r=16`, `lora_alpha=32`, `lora_dropout=0.05` on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
6. **Baseline evaluation:** Greedy generation (`do_sample=False`, `max_new_tokens=60`) before fine-tuning.
7. **SFT (in progress):** `SFTTrainer`/`SFTConfig` setup, including a T4 compatibility guard for `trl.kernels.chunked_logprob._MM_OUT_DTYPE`. The notebook currently ends at `training_args =`.

### Requirements
Python 3 with a CUDA GPU (T4 used) and: `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `datasets`, `torch`, `pandas`.

### Usage
Open in Colab with a GPU runtime, run setup/version checks, then the tokenizer, dataset and `test_questions` cells. Load the quantized model and LoRA config, run the baseline `ask()` cell, complete the final training cell, and re-run `ask()` to compare against the baseline.

### Known Issues
* **Incomplete final cell:** `SFTConfig`/`SFTTrainer` are not instantiated and `.train()` is never called.
* Colab `pip` may log dependency resolver notes (e.g. `cudf-cu13` vs. `pyarrow`).
* `torch_dtype` is deprecated in favour of `dtype`.
* Downloads without `HF_TOKEN` trigger an unauthenticated-request warning.

---

## 5. University Knowledge Assistant: Corrective and Evidence-Verified RAG

A RAG application that answers questions about university PDFs, running fully locally on Ollama, ChromaDB and Streamlit. It has two parts:
1. **Baseline RAG (lab task):** ingest PDFs, search by meaning, answer from retrieved text, with PDF upload from the chat window.
2. **Corrective and Evidence-Verified RAG (group project, Group 3):** a retrieval-quality checker, a retry mechanism and an answer verifier, plus an evaluation script measuring whether they reduce unsupported answers and improve abstention.

### How It Works
```
INGESTION (once per PDF)
PDF -> read pages -> split into chunks -> embed (Qwen3) -> ChromaDB

QUESTION ANSWERING
Question
  -> Vector search (top 4)
  -> Retrieval-quality checker: LLM judges each chunk relevant or not
  -> Enough relevant chunks?
       no  -> Retry with reworded query (up to 2x); if still nothing, ABSTAIN
       yes -> continue
  -> Generate answer from relevant chunks (Llama 3.2 3B)
  -> Evidence verifier: LLM fact-check + check that course codes/numbers appear in evidence
  -> Supported?
       no  -> regenerate once with strict rules; if still unsupported, ABSTAIN
       yes -> answer with sources (file and page)
```
Each corrective stage can be switched off, which gives the baseline and ablation variants.

### Technology
Llama 3.2 3B (`llama3.2:3b`) and Qwen3 Embedding 0.6B (`qwen3-embedding:0.6b`) via Ollama; ChromaDB (`chroma_db/`); LangChain; PyMuPDF; Streamlit.

### Project Structure
```
RAG_test/
  ingest.py          PDF loading, chunking, embedding, ChromaDB storage
  crag.py            Corrective RAG pipeline (checker, retry, verifier)
  app.py             Streamlit chat app with per-component switches
  app_basic.py       Baseline chat app (optional)
  evaluate.py        Compares baseline and corrective configurations
  eval_dataset.csv   40 evaluation questions with reference answers
  requirements.txt   Dependencies
  docs/              PDFs to index
  chroma_db/         Auto-created vector database
  rag_env/           Your virtual environment
```

### Setup (Windows, PowerShell)
1. **Prerequisites:** Python 3.12 (3.10–3.13 also work) and Ollama. Open a new PowerShell afterwards and check `py -3.12 --version` and `ollama --version`.
2. **Environment** (normal, not administrator, PowerShell):
   ```powershell
   cd $HOME\Documents
   mkdir RAG_test
   cd RAG_test
   py -3.12 -m venv rag_env
   .\rag_env\Scripts\Activate.ps1
   ```
   If scripts are disabled: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
3. **Libraries:**
   ```powershell
   python -m pip install --upgrade pip
   pip install langchain langchain-community langchain-ollama langchain-chroma chromadb streamlit pymupdf python-docx python-dotenv
   pip freeze > requirements.txt
   ```
4. **Models:** `ollama pull llama3.2:3b`, `ollama pull qwen3-embedding:0.6b`, then `ollama list`. Ollama must be running (http://localhost:11434 should say "Ollama is running").
5. **PDFs:** `mkdir docs` and copy your PDFs into it.

### Usage
* **Ingest:** `python ingest.py`. Reads pages with PyMuPDF, splits into 1000-character chunks with 150 overlap, embeds with Qwen3, and stores vectors, text, file and page in ChromaDB. Re-running is safe: files are MD5-fingerprinted and already-ingested files are skipped.
* **Chat app:** `streamlit run app.py` (or `.\rag_env\Scripts\python.exe -m streamlit run app.py`), opening at http://localhost:8501.

The sidebar lets you upload PDFs, restrict or remove documents, toggle each pipeline stage (all off = baseline), choose abstain or warn on failed verification, and adjust thresholds. Every answer shows sources and a "How this was checked" panel with steps, retries, LLM calls and time.

### Configuration (`Config` class in `crag.py`)

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `top_k` | 4 | Chunks sent to the LLM |
| `retry_top_k` | 8 | Chunks fetched on retry |
| `max_distance` | 1.0 | Without checker, farther chunks count as irrelevant |
| `skip_distance` | 1.3 | With checker, farther chunks are rejected without an LLM call |
| `min_relevant` | 1 | Relevant chunks needed for good retrieval |
| `max_retries` | 2 | Query rewrites before giving up |
| `on_verify_fail` | abstain | `abstain` or `warn` |

If you change the embedding model or chunk settings, delete `chroma_db` and re-ingest. Tune distance cut-offs using a few answerable and unanswerable questions.

### Evaluation
`python evaluate.py --configs baseline,full --limit 5` (quick test) or `python evaluate.py` (all configurations).

**Configurations:** `baseline`, `checker`, `checker+retry`, `verifier`, `full`.

**Dataset:** `eval_dataset.csv` has 40 questions on the NSBM Computing Awards Handbook (30 answerable, 10 unanswerable: out of domain, plausible but missing, false premise). Columns: `id`, `question`, `reference_answer`, `answerable`, `gold_file`, `gold_page`, `category`.

**Outputs:** `results_summary.csv` (one row per configuration) and `results_per_question.csv` (with empty `human_correct` / `human_supported` columns for hand labelling).

**Metrics:** `abstention_accuracy`, `abstain_precision/recall/f1`, `false_abstain_rate`, `answered_when_unanswerable`, `correct_of_answerable`, `unsupported_answer_rate`, `retrieval_hit_rate`, `avg_latency_s`, `avg_llm_calls`, `avg_retries`.

Correctness and support are judged automatically by an LLM, by default the same 3B model under test, which is a limitation. Set `JUDGE_MODEL` in `evaluate.py` to a larger model and hand-label a sample to check agreement.

### Troubleshooting
* `ollama` not recognized: install Ollama and open a new PowerShell.
* `streamlit` missing: activate the environment or install it via `rag_env\Scripts\python.exe -m pip`.
* "No suitable Python runtime found": install Python 3.12 or check `py --list`.
* Folder created in `C:\WINDOWS\system32`: PowerShell was run as administrator; reopen normally.
* Connection refused: Ollama is not running. "model not found": re-run `ollama pull`.
* "0 chunks added": the PDF is probably scanned images.
* Answers say "not found" though the document has it: cut-offs too strict. Off-topic questions still answered: lower cut-offs and enable checker and verifier.

### Known Limitations
No OCR (scanned PDFs unsupported); tables are read as plain text and chunks may lose which programme they belong to; the 3B model is an imperfect grader and fact-checker; retries can drift; the full pipeline is much slower than baseline; only vector search is used (no keyword search or reranking).

### AI Use
Code, evaluation dataset and UI were developed with Claude (Anthropic) as an AI assistant, declared in the Student Declaration of AI Tool Use form.

---

## 6. Intelligent Student AI Agent

A local AI assistant for students running entirely on your machine with Ollama and LangChain. It remembers facts about you, answers questions from a university handbook, does maths, and reads and creates Google Calendar events.

### Capabilities
* **Short-term memory:** last 20 messages of the conversation.
* **Long-term memory:** facts (name, degree, interests, goals) saved in a local SQLite database and recalled in later sessions.
* **Working memory:** tracks the current request and last tool used.
* **Calculator:** safe maths without `eval`.
* **University knowledge (RAG):** indexes a PDF handbook into Chroma and answers questions about programmes, modules, credits and regulations, citing the source page.
* **Google Calendar:** shows today's schedule and creates events, asking you to type `y` to approve first.
* **Router:** calendar requests are detected with simple rules and sent straight to the right tool, since a small 3B model often picks the wrong tool when given many.

### Files
| File | Purpose |
| :--- | :--- |
| `ragagent.py` | Main program (run this) |
| `calendar_tools.py` | Google Calendar tools, imported by `ragagent.py` |
| `credentials.json` | Google OAuth Desktop client file from Cloud Console |
| `token.json` | Auto-created saved Google login |
| `student_memory.db` | Auto-created long-term memory database |
| `chroma_db/` | Auto-created index of the handbook |
| `agent.py`, `multi.py`, `mem.py` | Earlier versions (calculator; Windows desktop assistant; memory only), not needed for the final agent |

### Requirements
Windows 10/11 recommended (older scripts use Windows Calculator and Notepad; `ragagent.py` works anywhere), Python 3.10+, Ollama running, and a Google account with a Cloud project that has the Calendar API enabled.

### Setup
1. Put all project files in one folder.
2. Pull models: `ollama pull llama3.2:3b` and `ollama pull qwen3-embedding:0.6b`.
3. Install packages:
   ```
   pip install langchain-ollama langchain-core langchain-chroma langchain-text-splitters pypdf google-api-python-client google-auth-oauthlib google-auth-httplib2 pyautogui pygetwindow psutil
   ```
   (`pyautogui`, `pygetwindow` and `psutil` are only for the older scripts.)
4. Edit `PDF_PATH` in `ragagent.py` to point to your handbook PDF.
5. **Google Calendar (first time):** enable the Calendar API, add your account as a test user on the OAuth consent screen, create a **Desktop app** OAuth client, download it and save it as `credentials.json`. To switch accounts or fix login problems, delete `token.json`.

### Running
```
python ragagent.py
```
On first run the handbook is indexed when you first ask a university question ("[RAG] Indexing the handbook", a few minutes, once only). The first calendar command opens a browser for Google login and saves `token.json`. Type `exit` or `quit` to stop.

**Try:** "My name is Alex." / "I study Computer Science." / "What is my name?" / "What is 25 * 4?" / "How many credits does the degree need?" / "What is on my schedule today?" / "Create an event called Study session tomorrow at 3pm." (then `y` or `n`).

### Settings (top of `ragagent.py`)
`MODEL` (default `llama3.2:3b`), `EMBED_MODEL` (default `qwen3-embedding:0.6b`), `PDF_PATH`, `MAX_MESSAGES` (default 20), `DEBUG` (set `False` to hide memory-extraction output). The time zone is `Asia/Colombo` in `calendar_tools.py` (`TZ_NAME`) and in the system prompt; change both if needed.

### Troubleshooting
* **"Calendar tools NOT loaded":** usually a missing Google package or `calendar_tools.py` not beside `ragagent.py`.
* **"PDF not found":** fix `PDF_PATH`.
* **Connection errors:** Ollama is not running; check `ollama list`.
* **Wrong handbook answers after changing the PDF:** delete `chroma_db` to re-index.
* **Google login blocked:** add your account as a test user, delete `token.json`, retry.
* **Odd tool choices:** the 3B model is small; use a larger `MODEL` if your hardware allows.

### Security Notes
`credentials.json` holds your Google client secret and `token.json` grants calendar access. Never share, upload or commit them. Add both, plus `student_memory.db`, to `.gitignore`. If they were ever exposed, reset the client secret in Cloud Console, revoke the token at https://myaccount.google.com/permissions, delete `token.json` and generate new credentials. The calculator in `ragagent.py` uses a safe parser, but `open_calculator` in `agent.py` and `multi.py` uses `eval` on a filtered string, so avoid untrusted input there. All language-model processing is local; only the Calendar tools use the internet.

---

## Cross-Project Comparison

| Aspect | Lab 01 | Lab 02 | TinyStories | PixelBot | RAG (CRAG) | Student Agent |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Approach | Classical ML | LLM-assisted product design | Train from scratch | Parameter-efficient fine-tuning | Retrieval + verification | Tool-using agent |
| Model | LogReg / LinearSVC | LLM (concept) | 0.82M-param Transformer | Qwen2.5-0.5B + LoRA | Llama 3.2 3B + Qwen3 embeddings | Llama 3.2 3B + Qwen3 embeddings |
| Runs on | Colab/Jupyter | Browser | Colab T4 | Colab T4 | Local (Ollama) | Local (Ollama) |
| Status | Complete | Complete (members to fill in) | Final cell truncated | Training cell incomplete | Complete, with evaluation | Complete |
| Best result | SVM + TF-IDF, 83.5% acc | Safe-to-spend prototype | Val loss 0.9736, ppl 2.65 | Baseline evaluated | 5 configs compared on 40 questions | Memory, RAG, Calendar working |

## Notes
* Several projects share Ollama models (`llama3.2:3b`, `qwen3-embedding:0.6b`), so one install serves both the RAG app and the Student Agent.
* Two notebooks (TinyStories, PixelBot) have unfinished final cells; complete them before running end-to-end.
* Keep secrets (`credentials.json`, `token.json`) and personal data (`student_memory.db`) out of version control.
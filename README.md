# Research team: cited briefs from local files

A small beginner Python project. You ask a research question. A
**researcher** searches your local `.txt` files and hands the best
matching pieces of text to a **writer**. The writer returns a short
brief with citations, or says the evidence is not enough. With the
default settings the writer is a local Ollama model: no account, no
API key, no hosted service. If you point the writer at a hosted or
cloud endpoint instead (see `writer.py`), the question and the
retrieved evidence are sent there.

This is step 1 of a ladder. A reviewer agent and one bounded
revision come in step 2, and comparing two briefs comes in step 3.
Neither is built yet.

## How the handoff works

There is no framework and no hidden shared state. The pass between
agents is one typed object:

1. The **researcher** loads `.txt` files, splits them into chunks,
   embeds the chunks and your question with a small local model,
   and keeps the best matches.
2. It hands the writer a `ResearchPackage`: the question plus only
   those retrieved chunks, each with a stable ID like `notes.txt#2`.
3. The **writer** sees that package and nothing else. It writes a
   brief from those chunks alone and lists the IDs it relied on —
   or abstains if it judges that the evidence cannot answer.
4. Local code then checks the writer's work before anything is
   shown: every cited ID must be one of the handed-off chunks, a
   brief must cite at least one, and the brief text must not carry
   its own citation markers.

The ID check proves a brief points at real chunks you handed off.
It does **not** prove the chunks support every claim, and whether
the model abstains at the right moments depends on the model — the
code cannot guarantee that either. Always read the cited evidence
itself before trusting a brief.

## Run it

You need Python 3.11 or newer. Ollama is only needed for the real
`brief` command, not for the tests.

```bash
git clone https://github.com/santhoshreddy789/multi-agent-research.git
cd multi-agent-research
```

### 1. Set up (macOS/Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[embeddings]"
```

### 1. Set up (Windows PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[embeddings]"
```

The `embeddings` extra installs NumPy and Sentence Transformers.
That pip install downloads Python packages only.

Two model downloads are separate from pip:

- The **first brief** downloads the embedding model
  `all-MiniLM-L6-v2` (about 90 MB, CPU) once, then caches it.
- The **writer model** is downloaded only when you run
  `ollama pull` yourself in step 2 (about 2 GB).

### 2. Get the writer model (local Ollama)

Install Ollama from <https://ollama.com/download>, then start it:
open the Ollama app, or run `ollama serve` in another terminal so
the model is served at `http://127.0.0.1:11434` on this machine
only. With Ollama running, pull the default writer model:

```bash
ollama pull llama3.2:3b
```

That model needs no API key. It runs locally under the default
settings; if you change the model or base URL in `writer.py` to a
hosted endpoint, the question and evidence go to that endpoint
instead.

### 3. Ask for a brief

```bash
python -m research_team brief "How do I start a small Python project?"
```

`--path` picks the `.txt` file or folder to search (default:
`examples/docs`). `--top-k` picks how many best-matching chunks the
researcher hands to the writer (default: 3).

Expected shape of the output:

```text
Question: How do I start a small Python project?

Create a virtual environment first, then install the project with
pip and run the tests before changing any code.

Sources:
- getting-started.txt#1
```

If the evidence cannot answer, you get an abstention instead, plus
the list of sources that were checked:

```text
Question: What is the capital of Norway?

The handed-off evidence does not support an answer to this
question, so the writer abstains.

Checked sources:
- getting-started.txt#1
- library-visit.txt#1
```

Errors (missing folder, Ollama not running, a citation that does
not match a handed-off chunk) print one readable line and no
partial brief.

### 4. Run the tests

```bash
python -m pip install -e ".[dev]"
pytest -q
ruff check .
```

Tests use fake embedders and generators. They need no network, no
model downloads, and no keys, so CI runs the same way.

## Exercise

Add a fourth sample note to `examples/docs/` on a topic the other
notes do not cover. Ask a question only that note can answer, and
check with `--top-k 1` that the brief cites your new file. Then ask
a question no note can answer and read the abstention: which
sources were checked, and does that list make sense?

## Credits and license

The retrieval ideas (load, chunk, embed, cosine search) are adapted
from the MIT-licensed
[rag-bot](https://github.com/santhoshreddy789/rag-bot) project at
revision `606107af686e5e2dd3289dae51aecae7a9f4c376`. The writer's
local Ollama generator is likewise adapted from rag-bot's
`generator.py` at the same revision. The full upstream copyright
and MIT notice live at the top of `research_team/retrieval.py`, and
the matching `LICENSE` in this repository covers the adapted
generator code too. This repository is MIT licensed; see `LICENSE`.
Sample documents in `examples/docs/` are original texts released
under CC0; see `examples/README.md`.


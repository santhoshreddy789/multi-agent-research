# Research team: cited briefs from local files

A small beginner Python project. You ask a research question. A
**researcher** searches your local `.txt` files and hands the best
matching pieces of text to a **writer**. The writer returns a short
brief with citations, or says the evidence is not enough. A
**reviewer** then checks any draft against your question and the
same evidence: it accepts the draft, or sends back specific
feedback and the writer gets exactly one chance to rewrite. With
the default settings the writer and the reviewer are local Ollama
models: no account, no API key, no hosted service. Only loopback
Ollama addresses are accepted — a non-loopback base URL is
rejected (see `writer.py` and `reviewer.py`). One caution: a
cloud-backed model chosen through local Ollama can still send
the question and evidence off-device.

This is step 2 of a ladder. Step 1 made the cited briefs; this
step adds the reviewer and one bounded revision. Comparing two
briefs comes in step 3 and is not built yet.

## How the handoff works

There is no framework and no hidden shared state. The passes
between roles are typed objects: a `ResearchPackage` from
researcher to writer, a `BriefResult` back, and a `ReviewVerdict`
from reviewer to writer.

1. The **researcher** loads `.txt` files, splits them into chunks,
   embeds the chunks and your question with a small local model,
   and keeps the best matches.
2. It hands the writer a `ResearchPackage`: the question plus only
   those retrieved chunks, each with a stable ID like `notes.txt#2`.
3. The **writer** sees that package and nothing else. It writes a
   brief from those chunks alone and lists the IDs it relied on —
   or abstains if it judges that the evidence cannot answer.
4. Local code then checks the writer's work before anything else
   happens: every cited ID must be one of the handed-off chunks, a
   brief must cite at least one, and the brief text must not carry
   its own citation markers.
5. The **reviewer** sees the original question, the same chunks,
   and the draft with its cited IDs — nothing more. It replies
   with a typed verdict: accept the draft as it stands (with no
   feedback), or reject it and say specifically what to fix, such
   as a claim the evidence does not support or a wrong citation.
6. An acceptance makes the draft final. A rejection sends the
   draft and the feedback back to the writer, which rewrites
   **exactly once** from the same chunks. The revision goes
   through the same citation checks as a first draft, and it may
   abstain instead if the evidence still cannot answer.
7. That revision is the final brief. It is **not** reviewed
   again: one rewrite is the bound, so there is no loop.

If the writer abstains in step 3, that abstention is the final
answer. The reviewer is not called and nothing is rewritten.

The ID check proves a brief points at real chunks you handed off.
It does **not** prove the chunks support every claim, and whether
the model abstains at the right moments depends on the model — the
code cannot guarantee that either. The reviewer has the same
limits, plus two of its own. It judges with the same evidence
only, so its feedback can never fetch a missing chunk; at best it
asks the writer to fix a claim, fix a citation, or abstain. And
by default the writer and reviewer are the same local model, so
the reviewer can share the writer's blind spots — an acceptance
is one model's judgment, not proof. Because the revision is not
re-reviewed, a flawed rewrite can still be shown as long as its
citations pass the checks in step 4. Always read the cited
evidence itself before trusting a brief.

Two practical costs come with step 2. An answerable question now
takes two or three local model calls instead of one, so it is
slower. And if the reviewer or the rewrite returns something the
local validation rejects — a rejection with no feedback, an
acceptance that also carries feedback, a made-up citation — the
command prints one error line and no partial brief.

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
- The **writer and reviewer model** (the same local Ollama model
  by default) is downloaded only when you run `ollama pull`
  yourself in step 2 below (about 2 GB).

### 2. Get the writer and reviewer model (local Ollama)

Install Ollama from <https://ollama.com/download>, then start it:
open the Ollama app, or run `ollama serve` in another terminal so
the model is served at `http://127.0.0.1:11434` on this machine
only. With Ollama running, pull the default writer model:

```bash
ollama pull llama3.2:3b
```

That model needs no API key and runs locally under the default
settings. The code accepts only loopback base URLs, so pointing
`writer.py` at a hosted endpoint is rejected — but a cloud-backed
model chosen through local Ollama can still send the question
and evidence off-device.

### 3. Ask for a brief

```bash
python -m research_team brief "How do I start a small Python project?"
```

`--path` picks the `.txt` file or folder to search (default:
`examples/docs`). `--top-k` picks how many best-matching chunks the
researcher hands to the writer (default: 3).

Expected shape of the output. The reviewer step happens before
anything is printed, so the shape is unchanged: the brief below is
either the writer's accepted draft or its single validated
rewrite, and you cannot tell which from the output alone:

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
not match a handed-off chunk, an invalid review) print one
readable line and no partial brief.

### 4. Run the tests

```bash
python -m pip install -e ".[dev]"
pytest -q
ruff check .
```

Tests use fake embedders, generators, and reviewers — including
counting fakes that prove the flow accepts without rewriting,
rewrites at most once, leaves abstentions alone, and makes no
extra model calls. They need no network, no model downloads, and
no keys, so CI runs the same way.

## Exercise

Add a fourth sample note to `examples/docs/` on a topic the other
notes do not cover. Ask a question only that note can answer, and
check with `--top-k 1` that the brief cites your new file. Then ask
a question no note can answer and read the abstention: which
sources were checked, and does that list make sense?

Now ask a question the evidence only partly fits — for example,
one that adds a small detail no note states. The writer may draft
an answer anyway, and then the reviewer is your second line of
defense: the printed brief is the accepted draft or the single
rewrite, never a second review. Read the cited chunks and judge
whether the reviewer step earned its extra model call here.

## Credits and license

The retrieval ideas (load, chunk, embed, cosine search) are adapted
from the MIT-licensed
[rag-bot](https://github.com/santhoshreddy789/rag-bot) project at
revision `606107af686e5e2dd3289dae51aecae7a9f4c376`. The local
Ollama transport behind the writer — reused unchanged by the
step-2 reviewer — is likewise adapted from rag-bot's
`generator.py` at the same revision. The full upstream copyright
and MIT notice live at the top of `research_team/retrieval.py`, and
the matching `LICENSE` in this repository covers the adapted
generator code too. This repository is MIT licensed; see `LICENSE`.
Sample documents in `examples/docs/` are original texts released
under CC0; see `examples/README.md`.


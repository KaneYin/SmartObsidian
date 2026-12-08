# SmartObsidian

A private AI assistant for personal notes. It answers questions from an
[Obsidian](https://obsidian.md) vault, cites the notes behind each answer, and can run
entirely offline.

The Python package and command are named `weft`.

## How it works

1. **Index.** Notes are split into chunks and embedded locally. Private folders are
   skipped before any file is read.
2. **Search.** Semantic search, keyword search (BM25), and links between notes each
   suggest candidates, which are merged by reciprocal rank fusion. A cross-encoder can
   then rerank them.
3. **Answer.** Only the selected chunks go to the language model, either a local one
   through [Ollama](https://ollama.com) or a remote API.

Three modes trade speed for accuracy:

| Mode | Semantic + links | Keyword | Reranking |
|---|:---:|:---:|:---:|
| `fast` | ✓ | | |
| `balanced` (default) | ✓ | ✓ | |
| `best` | ✓ | ✓ | ✓ |

## Results

Search quality on [SciFact](https://github.com/allenai/scifact): 300 scientific claims,
each matched against 5,183 paper abstracts.

| Search | nDCG@10 | Recall@10 | Top-1 accuracy |
|---|---:|---:|---:|
| Semantic only | 0.645 | 78.3% | 50.3% |
| Keyword only | 0.664 | 78.5% | 54.3% |
| Hybrid | **0.680\*** | 82.1% | 52.7% |
| Semantic + reranking | **0.691\*** | 81.0% | **58.7%\*** |
| Hybrid + reranking | **0.688\*** | 81.3% | **57.7%\*** |

\* Better than semantic only: the 95% paired bootstrap interval excludes zero.

Hybrid search improves on semantic search, but adds nothing measurable once results are
reranked. Settings are the defaults and were not tuned on these claims. Note links and
generated answers are not part of this test. To reproduce:

```bash
uv run python -m weft.benchmarks.scifact
```

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/KaneYin/SmartObsidian.git
cd SmartObsidian
uv sync --extra dev
```

Choose a language model. To stay offline, install Ollama, then:

```bash
uv run weft config set provider ollama
uv run weft models pull        # recommends a model for your GPU and asks first
```

Or use a remote API:

```bash
uv run weft config set provider anthropic
export ANTHROPIC_API_KEY=...
```

Then index a vault and ask:

```bash
uv run weft index "/path/to/your/Vault"
uv run weft ask "What did I decide about X?"
uv run weft ask "What are my priorities?" --mode best
```

| Command | Purpose |
|---|---|
| `weft` | Interactive menu |
| `weft ask` | Ask one question |
| `weft chat` | Multi-turn conversation |
| `weft suggest` | Propose missing links between notes, for review |
| `weft remember` | Save a preference, fact, or decision for later questions |

## Privacy

- Search always runs locally. With a remote provider, only the retrieved chunks, your
  question, and any saved memory or chat history it uses are sent.
- `Private/`, `.obsidian/`, `.trash/`, and `.weft/` are excluded by default. Use
  `--include`, `--exclude`, and `--redact` to adjust what is indexed.
- Symbolic links inside a vault are refused.
- Local data lives in `.weft/`, readable only by you. It contains note text and a log of
  every prompt sent to a model, so treat it as sensitive.

## Tests

```bash
uv run --extra dev pytest
```

## Documentation

- [Setup and CLI guide](docs/how-to/configure-env-and-use-cli.md)
- [Command reference](docs/how-to/cli-command-reference.md)
- [Changing model providers](docs/how-to/change-model-providers.md)
- [Running the CRAG benchmark](docs/how-to/run-crag-benchmark.md)
- [Security notes](docs/security/2026-08-08-security-hardening.md)
- [Design documents](docs/design/)

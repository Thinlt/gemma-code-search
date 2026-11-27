# Gemma Code Search

Semantic code search for coding agents — powered by Google **EmbeddingGemma-2**, **tree-sitter** AST
chunking, and a shared model daemon.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![M8ven Score](https://m8ven.ai/badge/mcp/thinlt-gemma-code-search-1of2up?v=ddf87760f23c6ea9bcb823184395ad81)](https://m8ven.ai/mcp/thinlt-gemma-code-search-1of2up?s=readme)

Ask for behavior, not for strings:

```bash
code-search "where is rate limiting applied?"
code-search "refresh token rotation"
code-search "AuthService login method"
```

Works as a **skill** for Claude Code, Cursor, Antigravity, opencode and Gemini CLI, and as a plain
CLI from any project.

---

## Why

`grep` finds strings; LSP finds symbols. Neither finds *meaning*. Gemma Code Search complements
them: it returns the smallest semantic unit — a function, method or class — ranked by a hybrid of
BM25 (identifier-aware, camelCase-split) and dense embedding similarity fused with RRF.

- **Google EmbeddingGemma-2** — text/code embeddings with Matryoshka dimensions (768 / 512 / 256 / 128).
- **Tree-sitter AST chunking** — Python, JavaScript, JSX, TypeScript, TSX, Go, Rust, PHP (+ markdown fallback).
- **Shared daemon** — one model in RAM for every project; auto-starts on first search, unloads when idle.
- **Commit-based incremental index** — updates when `git HEAD` advances; files you are editing stay
  untouched until *you* say so.
- **.gitignore-aware** — nested `.gitignore`, `.git/info/exclude`, negations and `**` are honored.

Read [DESIGN.md](DESIGN.md) (Tiếng Việt) for the full design rationale.

## Requirements

- Python **3.12** (managed automatically by [uv](https://docs.astral.sh/uv/))
- `git`
- macOS (Apple Silicon — MPS, optional ANE backend), Linux (CUDA or CPU), or Windows (TCP transport)

The first run downloads the EmbeddingGemma-2 weights from Hugging Face (a few GB) and caches them.

## Install

```bash
git clone https://github.com/Thinlt/gemma-code-search.git
cd gemma-code-search

./install.sh                  # uv sync + fastest backend for your hardware + `code-search` on PATH
./install.sh --skills-global  # + register the skill for every known agent (recommended)
./install.sh --project <repo> # …or register inside a single repository
```

By default (`--backend auto`), `./install.sh` detects your hardware and provisions the fastest
supported backend automatically:

| Platform / Hardware | Provisioned backend | Fallback |
|---|---|---|
| Apple Silicon (`arm64`), **macOS 27+** | **ANE** (`anemll` Core AI, `coreai-venv` + text tower) | PyTorch (`mps`) |
| Apple Silicon (`arm64`), **macOS < 27** | **PyTorch (`mps`)** | PyTorch (`cpu`) |
| Linux / NVIDIA GPU (`cuda`) | **PyTorch (`cuda`)** | PyTorch (`cpu`) |
| CPU-only machine | **ONNX int8** (`models/embeddinggemma2-int8/`) | PyTorch (`cpu`) |

Pass `--backend torch`, `--backend ane`, or `--backend onnx` to `./install.sh` to force a specific
backend setup. See `./install.sh --help` for per-agent registration (`--agent claude,cursor,opencode,…`).

Then, in any git repository:

```bash
code-search index --force   # first full build
code-search "authentication middleware"
```

## Usage

There is one command, `code-search`. Searching is the default action; index
maintenance lives in the `index` subcommand, and the shared daemon in `daemon`.

```bash
code-search "query"          # search
code-search index [...]      # build or update the index
code-search daemon [...]     # daemon status / stop
code-search --help           # full usage
```

### Search

```bash
code-search "your natural language query" --top-k 6
```

| Flag | Meaning |
|------|---------|
| `--top-k N` | Number of results (default `6`) |
| `--min-score F` | Minimum similarity score (default `0.12`) |
| `--max-per-file N` | Cap chunks per file (`0` = off) |
| `--no-bm25` | Dense-only ranking (skip hybrid fusion) |
| `--no-reindex` | Skip the automatic commit-based reindex before searching |
| `--dim N` | Matryoshka dimension: `768` / `512` / `256` / `128` |
| `--json` | Machine-readable output |

Exhaustive listing of one topic — every matching chunk, no per-file cap:

```bash
code-search "webhook retry" --top-k 100 --max-per-file 0 --json
```

### Index

```bash
code-search index                     # commit-only incremental (same as the auto step before search)
code-search index --force             # full rebuild
code-search index --paths src/auth.py # reindex specific files (the agent-controlled path)
code-search index --working-tree      # include uncommitted dirty files
code-search index --subdir services/api    # index one subtree into the shared index
```

### Agent workflow

```text
search  →  discover paths
edit    →  dirty files are NOT auto-reindexed
need fresh semantics for edited files?
        →  code-search index --paths <files>
        →  search again
```

Long text documents (`.md`, READMEs) return an excerpt plus a `=> continue reading in <file>: lines …`
hint. Trust the line ranges — read the real file before acting on the snippet.

### Daemon

```bash
code-search daemon --status
code-search daemon --stop
```

The daemon idle-unloads after `EMBEDDINGGEMMA_IDLE_SEC` (default `900`). Every environment
variable is documented in [SKILL.md](SKILL.md#environment-optional).

## Apple Neural Engine (ANE) backend (optional)

On Apple Silicon Macs running **macOS 27+**, `./install.sh` provisions this backend automatically
(or pass `./install.sh --backend ane` to require it). At runtime, `EMBEDDINGGEMMA_BACKEND` defaults
to `auto`: it uses **ANEMLL / Apple Core AI** (`anemll`) when the ANE bundle and Core AI runtime
are installed, otherwise GPU PyTorch (`mps` / `cuda`), or int8 ONNX / PyTorch on CPU-only machines.

### Requirements

- **Apple Silicon Mac** (`arm64`)
- **macOS 27+** (older Core AI builds such as macOS 26 return all-zero vectors and automatically
  fall back to PyTorch)
- **Python 3.13** (managed automatically by `uv` when running `./install.sh`, or installed separately
  from the main `scripts/.venv` Python 3.12 environment, e.g. `brew install python@3.13`)

### Manual setup (if you skipped auto-provisioning or want a custom setup)

From the `gemma-code-search` repository root:

1. **Create the isolated Core AI Python 3.13 environment:**

   ```bash
   python3.13 -m venv models/embeddinggemma2-ane/coreai-venv
   models/embeddinggemma2-ane/coreai-venv/bin/pip install coreai-core==1.0.0b2 numpy
   ```

2. **Download the ANE text tower and host files (~596 MB)** from
   [`anemll/anemll-embeddinggemma-2-ane`](https://huggingface.co/anemll/anemll-embeddinggemma-2-ane)
   (this fetches only `host/*` and `text_embeds_s320/*`, skipping `vision_s280/` and `audio_s280/`),
   then move `text_embeds_s320.aimodel` to the bundle root:

   ```bash
   scripts/.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('anemll/anemll-embeddinggemma-2-ane', local_dir='models/embeddinggemma2-ane', allow_patterns=['host/*', 'text_embeds_s320/*', 'LICENSE', 'NOTICE', 'README.md', 'config.json', 'towers.yaml'])"
   mv models/embeddinggemma2-ane/text_embeds_s320/text_embeds_s320.aimodel models/embeddinggemma2-ane/text_embeds_s320.aimodel
   rmdir models/embeddinggemma2-ane/text_embeds_s320
   ```

   Expected files under `models/embeddinggemma2-ane/` (already gitignored via `models/`):

   - `coreai-venv/bin/python`
   - `text_embeds_s320.aimodel/main.mlirb`
   - `host/embed_tokens.safetensors`
   - `host/tokenizer.json`
   - `host/config_sentence_transformers.json`

### Switching & verification

If you previously indexed or ran the daemon with PyTorch (`mps`), stop the daemon so it reloads
with the ANE backend and rebuild the repository index to avoid encoder mismatches:

```bash
code-search daemon --stop
code-search index --force
```

Verify that ANE is active:

- `code-search index --force` prints `[model] backend=anemll coreai placement=...` (e.g.
  `fullyOnANE`, or `unknown` depending on the `coreai-core` build) followed by `Model ready on anemll`.
- `.code_index/meta.json` records `"encoder": "embeddinggemma-2:anemll-ane:512"` (reflecting your
  active `--dim` / `TRUNCATE_DIM`).
- Running `code-search "your query"` returns results with no `_encoder mismatch_` warning.

### ANE options & notes

| Variable | Default | Meaning |
|----------|---------|---------|
| `EMBEDDINGGEMMA_BACKEND` | `auto` | `auto` (uses `anemll` if installed, else `torch`), `anemll` (fail if bundle missing), `torch`, or `onnx` |
| `EMBEDDINGGEMMA_ANE_PYTHON` | *(auto-discovered)* | Override path to the Python 3.13 Core AI interpreter (`models/embeddinggemma2-ane/coreai-venv/bin/python` or `~/.anemll-embeddings/coreai-venv/bin/python`) |
| `EMBEDDINGGEMMA_ANE_COMPUTE` | `ane` | `ane` (Apple Neural Engine) or `cpu` (run the Core AI tower on CPU) |
| `EMBEDDINGGEMMA_ANE_RECYCLE_EVERY` | `2000` | Periodically recycle the Core AI worker after N chunks to release ANE/IOSurface state (`0` = off) |

- **Fixed 320-token window:** the ANE tower runs with a fixed `320`-token input contract
  (`TOKEN_LIMIT = 320` in `scripts/chunker.py` keeps indexed chunks within this limit).
- **Memory pressure (`GenericObjCError` / `no memory`):** mapping the program onto the Neural Engine
  requires free RAM. Close memory-heavy apps and retry, or fall back temporarily with
  `EMBEDDINGGEMMA_ANE_COMPUTE=cpu` or `EMBEDDINGGEMMA_BACKEND=torch`.

## Repository layout

```text
.
├── DESIGN.md             # design intent (Tiếng Việt)
├── SKILL.md              # agent-facing skill instructions
├── README.md
├── install.sh            # venv + shims + agent registration
├── shim/
│   └── code-search.sh    # PATH shim, resolves the skill at run time
└── scripts/
    ├── cli.py            # `code-search` entry point (search / index / daemon)
    ├── chunker.py        # tree-sitter AST chunking
    ├── repo_ignore.py    # git-ignore filtering (nested-repo aware)
    ├── quiet_logs.py     # mutes harmless import-time warnings (torch/ST)
    ├── index.py          # index CLI implementation
    ├── search.py         # search CLI implementation
    ├── daemon.py         # shared model daemon + BM25/dense fusion
    ├── client_ipc.py     # Unix socket / TCP client
    ├── onnx_embedder.py  # optional int8 ONNX backend
    ├── export_onnx.py    # export + quantize + validate the ONNX bundle
    ├── anemll_embedder.py   # optional Apple ANE backend
    ├── anemll_worker.py
    ├── pyproject.toml
    └── requirements.txt
```

## Troubleshooting

**`error: gemma-code-search not found`** — set `EMBEDDINGGEMMA_HOME` to the clone directory,
or re-run `./install.sh`.

**`_encoder mismatch_` warning** — the index was built with a different backend (torch vs ANE vs ONNX int8).
Rebuild with `code-search index --force`.

**`[error] … full rebuild first`** — the chunk text format changed after an update. Run
`code-search index --force` once to migrate.

**`[partial-index]` warning** — a previous build was interrupted. Run `code-search index` again
(without `--force`) to resume from the last checkpoint.

**Slow first search** — the daemon is loading the model into RAM. Later searches reuse it.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and our
[Code of Conduct](CODE_OF_CONDUCT.md). Please read [DESIGN.md](DESIGN.md) before changing architecture.

## Security

See [SECURITY.md](SECURITY.md) for how to report a vulnerability.

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attributions.

The EmbeddingGemma-2 model weights are published by Google under Apache 2.0; they are downloaded at
install time and are not distributed with this repository.

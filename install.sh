#!/bin/bash
# install.sh — bootstrap the gemma-code-search skill.
#
#   ./install.sh                                    # venv (uv sync) + shims in ~/.local/bin
#   ./install.sh --skills-global                    # + register for ALL known agents
#   ./install.sh --agent claude,cursor              # + register for the named agents only
#   ./install.sh --project PATH                     # + register inside ONE project
#   ./install.sh --project PATH --agent claude      # combine freely
#
# Shim resolution order at run time:
#   1. EMBEDDINGGEMMA_HOME env override
#   2. nearest .claude|.cursor|.agents/skills/{gemma-code-search,embeddinggemma-code-search} up the tree
#   3. baked-in global skill home (this repo)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BIN_DIR="$HOME/.local/bin"
# skill name follows the frontmatter in SKILL.md (survives folder renames)
SKILL_NAME="$(grep -m1 '^name:' "$HERE/SKILL.md" | sed 's/^name:[[:space:]]*//' | xargs)"
SKILL_NAME="${SKILL_NAME:-gemma-code-search}"
# pre-rename name: stale registrations under this name are cleaned up on install
LEGACY_SKILL_NAME="${LEGACY_SKILL_NAME:-embeddinggemma-code-search}"

# agent name -> global skills dir (project variants are the same path under the project root)
AGENT_DIRS=(
  "claude:$HOME/.claude/skills"
  "cursor:$HOME/.cursor/skills"
  "antigravity:$HOME/.agents/skills"
  "opencode:$HOME/.config/opencode/skills"
  "gemini:$HOME/.gemini/skills"
)

agent_list() {
  printf '%s' "all, $(printf '%s, ' "${AGENT_DIRS[@]%%:*}" | sed 's/, $//')"
}

usage() {
  cat <<EOF
install.sh — bootstrap the $SKILL_NAME skill

Usage:
  ./install.sh [options]

Options:
  -h, --help            Show this help.
  --backend MODE        Compute backend to provision: auto (default), ane,
                        torch, or onnx.
                        auto selects:
                          Apple Silicon + macOS 27+ -> ANE (fallback: MPS)
                          Apple Silicon + macOS <27 -> PyTorch (MPS)
                          NVIDIA GPU (CUDA)         -> PyTorch (CUDA)
                          CPU-only                  -> ONNX int8 (fallback: CPU)
  --skills-global       Register for ALL known agents (machine-wide skill dirs).
  --agent LIST          Comma-separated agents to register (repeatable, combines
                        with --project). Choices: $(agent_list)
  --project PATH        Register inside ONE project (project-local skill dirs
                        instead of machine-wide). PATH may also be positional.
  --skills-dir PATH     Registration target dir override (--project/--agent follow it).

Default (no flags): set up scripts/.venv, provision the fastest backend for
this machine (--backend auto), and install the code-search shim (no registration).

What each step does:
  1. uv sync      one shared venv at scripts/.venv (uv manages python too).
  2. backend      auto-provision ANE (Apple Silicon macOS 27+), GPU PyTorch
                  (MPS/CUDA), or ONNX int8 (CPU-only), unless overridden.
  3. shim         a single `code-search` command into $BIN_DIR; it resolves the
                  skill at run time (EMBEDDINGGEMMA_HOME -> nearest skills dir
                  up the tree -> this copy) and targets the git repo you run it
                  from. Search with `code-search "..."`; index with
                  `code-search index ...`.
  4. registration symlink this skill dir into skills dirs:

                    agent        global dir                 project dir
                    claude       ~/.claude/skills           PATH/.claude/skills
                    cursor       ~/.cursor/skills           PATH/.cursor/skills
                    antigravity  ~/.agents/skills           PATH/.agents/skills
                    opencode     ~/.config/opencode/skills  PATH/.config/opencode/skills
                    gemini       ~/.gemini/skills           PATH/.gemini/skills

Examples:
  ./install.sh                          # venv + shims only
  ./install.sh --skills-global          # venv + shims + every agent, machine-wide
  ./install.sh --agent claude,opencode  # only Claude Code and opencode
  ./install.sh --project ~/work/api     # per-project registration (all agents in that repo)
  ./install.sh --project ~/work/api --agent claude
EOF
}

die() { echo "error: $*" >&2; echo "run './install.sh --help' for usage" >&2; exit 2; }

PROJECT_DIR=""
PROJECT_MODE=0
SKILLS_DIR_OVERRIDE=""
WANT_GLOBAL=0
BACKEND_MODE="auto"
GLOBAL_AGENTS=()
PROJECT_AGENTS=()

set_backend_mode() {
  local val
  val="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "$val" in
    auto|torch|onnx) BACKEND_MODE="$val" ;;
    ane|anemll) BACKEND_MODE="ane" ;;
    *) die "unknown backend '$1' (choices: auto, ane, torch, onnx)" ;;
  esac
}

case_agent() { # case_agent <name> — exit on unknown
  [ "$1" = all ] && return 0
  for e in "${AGENT_DIRS[@]}"; do
    [ "${e%%:*}" = "$1" ] && return 0
  done
  die "unknown agent '$1' (choices: $(agent_list))"
}

split_agents() { # split_agents <target:global|project> "a,b,c"
  local target="$1"
  for a in ${2//,/ }; do
    a="$(printf '%s' "$a" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')"
    [ -n "$a" ] || continue
    case_agent "$a"
    if [ "$target" = global ]; then
      GLOBAL_AGENTS+=("$a")
    else
      PROJECT_AGENTS+=("$a")
    fi
  done
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --skills-global) WANT_GLOBAL=1 ;;
    --agent|--agents)
      shift
      if [ $# -eq 0 ]; then die "--agent needs a value"; fi
      split_agents global "$1" ;;
    --agent=*|--agents=*) split_agents global "${1#*=}" ;;
    --project)
      shift
      case "${1:-}" in ""|--*) die "--project needs a PATH" ;; esac
      PROJECT_DIR="$1" ; PROJECT_MODE=1 ;;
    --project=*) PROJECT_DIR="${1#*=}" ; PROJECT_MODE=1 ;;
    --backend)
      shift
      case "${1:-}" in ""|--*) die "--backend needs a value" ;; esac
      set_backend_mode "$1" ;;
    --backend=*) set_backend_mode "${1#*=}" ;;
    --skills-dir)
      shift
      case "${1:-}" in ""|--*) die "--skills-dir needs a PATH" ;; esac
      SKILLS_DIR_OVERRIDE="$1" ;;
    --skills-dir=*) SKILLS_DIR_OVERRIDE="${1#*=}" ;;
    -) die "unknown option '$1'" ;;
    -*) die "unknown option '$1'" ;;
    *)
      if [ -n "$PROJECT_DIR" ]; then die "unexpected extra argument '$1'"; fi
      PROJECT_DIR="$1" ; PROJECT_MODE=1 ;;
  esac
  shift
done

command -v uv >/dev/null 2>&1 || die "uv is required — install from https://docs.astral.sh/uv/"

# ---- 1. venv: one uv-managed env inside scripts/ -------------------------
echo "[install] uv sync (wheels cached; first run may download torch)..."
# --no-active: the skill owns scripts/.venv; an activated VIRTUAL_ENV elsewhere
# only makes uv print a mismatch warning
( set -e; cd "$HERE/scripts" && uv sync --no-active )

VENV_PY="$HERE/scripts/.venv/bin/python"
echo "[install] venv ready: $HERE/scripts/.venv"

# ---- 1b. backend: auto-provision fastest supported backend ---------------
ANE_BUNDLE="$HERE/models/embeddinggemma2-ane"
ANE_COREAI_SPEC="${EMBEDDINGGEMMA_COREAI_SPEC:-coreai-core==1.0.0b2}"
ACTIVE_BACKEND="PyTorch"

find_python313() {
  local cand
  for cand in /opt/homebrew/bin/python3.13 /usr/local/bin/python3.13 "$(command -v python3.13 2>/dev/null || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

ane_coreai_ok() {
  local py="$1"
  [ -x "$py" ] || return 1
  "$py" -c "from coreai.runtime import AIModel, NDArray, ComputeUnitKind, SpecializationOptions; assert SpecializationOptions.is_supported()" 2>/dev/null
}

ane_ready() {
  local coreai_py
  if ! "$VENV_PY" -c "import sys; sys.path.insert(0, sys.argv[1]); import anemll_embedder as ae; sys.exit(0 if ae.bundle_available() else 1)" "$HERE/scripts" 2>/dev/null; then
    return 1
  fi
  coreai_py="$(
    "$VENV_PY" -c "import sys; sys.path.insert(0, sys.argv[1]); import anemll_embedder as ae; print(ae._coreai_python())" "$HERE/scripts" 2>/dev/null || true
  )"
  ane_coreai_ok "$coreai_py"
}

detect_hardware_backend() {
  local os_name arch macos_ver macos_major
  os_name="$(uname -s)"
  arch="$(uname -m)"
  if [ "$os_name" = "Darwin" ] && [ "$arch" = "arm64" ]; then
    macos_ver="$(sw_vers -productVersion 2>/dev/null || echo 0)"
    macos_major="${macos_ver%%.*}"
    if [ -n "$macos_major" ] && [ "$macos_major" -eq "$macos_major" ] 2>/dev/null && [ "$macos_major" -ge 27 ]; then
      echo "ane"
    else
      echo "mps"
    fi
    return 0
  fi
  if "$VENV_PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "cuda"
  else
    echo "onnx"
  fi
}

setup_ane() {
  local strict="$1"
  local os_name arch macos_ver macos_major existing_py py313 venv_py
  os_name="$(uname -s)"
  arch="$(uname -m)"
  if [ "$os_name" != "Darwin" ] || [ "$arch" != "arm64" ]; then
    if [ "$strict" = "1" ]; then
      die "ANE backend requires an Apple Silicon Mac (detected $os_name/$arch)"
    fi
    return 1
  fi
  macos_ver="$(sw_vers -productVersion 2>/dev/null || echo 0)"
  macos_major="${macos_ver%%.*}"
  if ! [ "$macos_major" -eq "$macos_major" ] 2>/dev/null || [ "$macos_major" -lt 27 ]; then
    if [ "$strict" = "1" ]; then
      die "ANE backend requires macOS 27+ (detected macOS $macos_ver)"
    fi
    echo "[install] macOS $macos_ver < 27 — skipping ANE (using PyTorch MPS)"
    return 1
  fi

  if ane_ready; then
    echo "[install] ANE backend already ready: $ANE_BUNDLE"
    return 0
  fi

  mkdir -p "$ANE_BUNDLE"
  existing_py=""
  for cand in "${EMBEDDINGGEMMA_ANE_PYTHON:-}" "${ANEMLL_COREAI_PYTHON:-}" "$ANE_BUNDLE/coreai-venv/bin/python" "$HOME/.anemll-embeddings/coreai-venv/bin/python"; do
    if [ -n "$cand" ] && ane_coreai_ok "$cand"; then
      existing_py="$cand"
      break
    fi
  done

  if [ -z "$existing_py" ]; then
    venv_py="$ANE_BUNDLE/coreai-venv/bin/python"
    echo "[install] setting up Python 3.13 Core AI venv ($ANE_COREAI_SPEC)..."
    rm -rf "$ANE_BUNDLE/coreai-venv"
    if uv venv --python 3.13 "$ANE_BUNDLE/coreai-venv" && uv pip install --python "$venv_py" "$ANE_COREAI_SPEC" numpy; then
      :
    elif py313="$(find_python313)" && "$py313" -m venv "$ANE_BUNDLE/coreai-venv" && "$ANE_BUNDLE/coreai-venv/bin/pip" install "$ANE_COREAI_SPEC" numpy; then
      :
    else
      rm -rf "$ANE_BUNDLE/coreai-venv"
      if [ "$strict" = "1" ]; then
        die "failed to install Python 3.13 + $ANE_COREAI_SPEC"
      fi
      echo "[install] warn: failed to set up Core AI venv; falling back to PyTorch (MPS)" >&2
      return 1
    fi
    if ! ane_coreai_ok "$venv_py"; then
      rm -rf "$ANE_BUNDLE/coreai-venv"
      if [ "$strict" = "1" ]; then
        die "coreai.runtime check failed in $ANE_BUNDLE/coreai-venv"
      fi
      echo "[install] warn: coreai.runtime check failed; falling back to PyTorch (MPS)" >&2
      return 1
    fi
  fi

  if [ ! -f "$ANE_BUNDLE/text_embeds_s320.aimodel/main.mlirb" ] || \
     [ ! -f "$ANE_BUNDLE/host/embed_tokens.safetensors" ] || \
     [ ! -f "$ANE_BUNDLE/host/tokenizer.json" ] || \
     [ ! -f "$ANE_BUNDLE/host/config_sentence_transformers.json" ]; then
    echo "[install] downloading ANE text tower + host files (anemll/anemll-embeddinggemma-2-ane)..."
    if ! "$VENV_PY" -c "import sys; from huggingface_hub import snapshot_download; snapshot_download('anemll/anemll-embeddinggemma-2-ane', local_dir=sys.argv[1], allow_patterns=['host/*', 'text_embeds_s320/*', 'LICENSE', 'NOTICE', 'README.md', 'config.json', 'towers.yaml'])" "$ANE_BUNDLE"; then
      if [ "$strict" = "1" ]; then
        die "failed to download anemll/anemll-embeddinggemma-2-ane"
      fi
      echo "[install] warn: ANE model download failed; falling back to PyTorch (MPS)" >&2
      return 1
    fi
    if [ -d "$ANE_BUNDLE/text_embeds_s320/text_embeds_s320.aimodel" ] && [ ! -e "$ANE_BUNDLE/text_embeds_s320.aimodel" ]; then
      mv "$ANE_BUNDLE/text_embeds_s320/text_embeds_s320.aimodel" "$ANE_BUNDLE/text_embeds_s320.aimodel"
      rmdir "$ANE_BUNDLE/text_embeds_s320" 2>/dev/null || true
    fi
  fi

  if ! ane_ready; then
    if [ "$strict" = "1" ]; then
      die "ANE bundle verification failed under $ANE_BUNDLE"
    fi
    echo "[install] warn: ANE bundle incomplete; falling back to PyTorch (MPS)" >&2
    return 1
  fi
  echo "[install] ANE backend ready: $ANE_BUNDLE"
  return 0
}

setup_onnx() {
  local strict="$1"
  if "$VENV_PY" -c "import sys; sys.path.insert(0, sys.argv[1]); import onnx_embedder as oe; sys.exit(0 if oe.bundle_available() else 1)" "$HERE/scripts" 2>/dev/null; then
    echo "[install] ONNX int8 backend already ready: $HERE/models/embeddinggemma2-int8"
    return 0
  fi
  echo "[install] provisioning int8 ONNX backend (CPU-only machine)..."
  if ( set -e; cd "$HERE/scripts" && uv sync --no-active --extra onnx ) && "$VENV_PY" "$HERE/scripts/export_onnx.py"; then
    if "$VENV_PY" -c "import sys; sys.path.insert(0, sys.argv[1]); import onnx_embedder as oe; sys.exit(0 if oe.bundle_available() else 1)" "$HERE/scripts" 2>/dev/null; then
      echo "[install] ONNX int8 backend ready: $HERE/models/embeddinggemma2-int8"
      return 0
    fi
  fi
  if [ "$strict" = "1" ]; then
    die "failed to export/verify ONNX int8 backend"
  fi
  echo "[install] warn: ONNX int8 export failed; falling back to PyTorch (CPU)" >&2
  return 1
}

case "$BACKEND_MODE" in
  auto)
    detected_backend="$(detect_hardware_backend)"
    case "$detected_backend" in
      ane)
        if setup_ane 0; then
          ACTIVE_BACKEND="ANE (Apple Neural Engine)"
        else
          ACTIVE_BACKEND="PyTorch (MPS)"
        fi ;;
      mps)
        echo "[install] backend: PyTorch (MPS) — Apple Silicon ANE requires macOS 27+ (detected macOS $(sw_vers -productVersion 2>/dev/null || echo unknown))"
        ACTIVE_BACKEND="PyTorch (MPS)" ;;
      cuda)
        echo "[install] backend: PyTorch (CUDA)"
        ACTIVE_BACKEND="PyTorch (CUDA)" ;;
      onnx)
        if setup_onnx 0; then
          ACTIVE_BACKEND="ONNX int8 (CPU)"
        else
          ACTIVE_BACKEND="PyTorch (CPU)"
        fi ;;
    esac ;;
  ane)
    setup_ane 1
    ACTIVE_BACKEND="ANE (Apple Neural Engine)" ;;
  torch)
    echo "[install] backend: PyTorch (requested via --backend torch)"
    ACTIVE_BACKEND="PyTorch (explicit)" ;;
  onnx)
    setup_onnx 1
    ACTIVE_BACKEND="ONNX int8 (CPU)" ;;
esac

# ---- 2. shims: substitute the global skill home, install to PATH ---------
mkdir -p "$BIN_DIR"
sed "s|@SKILL_HOME@|$HERE|g" "$HERE/shim/code-search.sh" > "$BIN_DIR/code-search"
chmod +x "$BIN_DIR/code-search"
echo "[install] shim: $BIN_DIR/code-search"

# the pre-merge release shipped a separate `code-index` binary; folding index
# into `code-search index` leaves its shim orphaned, so remove the one we own
if [ -f "$BIN_DIR/code-index" ] && grep -qs 'EmbeddingGemma indexer shim' "$BIN_DIR/code-index"; then
  rm -f "$BIN_DIR/code-index"
  echo "[install] removed obsolete shim $BIN_DIR/code-index (use: code-search index)"
fi

# ---- 3. harness registration --------------------------------------------
register() { # register <skills-dir>
  mkdir -p "$1"
  # drop a stale registration left by the pre-rename release — only if it still
  # points at a copy of this skill (never remove a user's unrelated dir)
  if [ "$LEGACY_SKILL_NAME" != "$SKILL_NAME" ] && [ -L "$1/$LEGACY_SKILL_NAME" ]; then
    if [ -f "$1/$LEGACY_SKILL_NAME/scripts/search.py" ]; then
      rm -f "$1/$LEGACY_SKILL_NAME"
      echo "[install] removed legacy link $1/$LEGACY_SKILL_NAME"
    fi
  fi
  ln -sfn "$HERE" "$1/$SKILL_NAME"
  echo "[install] linked $1/$SKILL_NAME -> $HERE"
}

dir_for() { # dir_for <agent-name> -> echo global dir
  for e in "${AGENT_DIRS[@]}"; do
    if [ "${e%%:*}" = "$1" ]; then echo "${e#*:}"; return; fi
  done
}

register_list() { # register_list <global|project> [agent...] — "all" expands
  local mode="$1"; shift
  local -a names=()
  for a in "$@"; do
    if [ "$a" = all ]; then
      for e in "${AGENT_DIRS[@]}"; do names+=("${e%%:*}"); done
    else
      names+=("$a")
    fi
  done
  for a in "${names[@]}"; do
    local dir
    if [ -n "$SKILLS_DIR_OVERRIDE" ]; then
      dir="$SKILLS_DIR_OVERRIDE"
    elif [ "$mode" = project ]; then
      dir="$PROJECT_DIR$(dir_for "$a" | sed "s|^$HOME||")"
    else
      dir="$(dir_for "$a")"
    fi
    register "$dir"
  done
}

if [ $PROJECT_MODE -eq 1 ]; then
  if [ ! -e "$PROJECT_DIR" ]; then die "project path '$PROJECT_DIR' does not exist"; fi
  PROJECT_DIR="$(cd "$PROJECT_DIR" && pwd)"
  # --agent values travel with --project: they register inside the project
  for a in ${GLOBAL_AGENTS[@]+"${GLOBAL_AGENTS[@]}"}; do PROJECT_AGENTS+=("$a"); done
  GLOBAL_AGENTS=()
  if [ ${#PROJECT_AGENTS[@]} -eq 0 ]; then PROJECT_AGENTS=(all); fi
fi
if [ $WANT_GLOBAL -eq 1 ] && [ ${#GLOBAL_AGENTS[@]} -eq 0 ]; then
  GLOBAL_AGENTS=(all)
fi

registered=0
if [ ${#GLOBAL_AGENTS[@]} -gt 0 ]; then
  register_list global ${GLOBAL_AGENTS[@]+"${GLOBAL_AGENTS[@]}"}
  registered=1
fi
if [ ${#PROJECT_AGENTS[@]} -gt 0 ]; then
  register_list project ${PROJECT_AGENTS[@]+"${PROJECT_AGENTS[@]}"}
  registered=1
fi
if [ $registered -eq 0 ]; then
  echo "[install] no agents registered (run again with --skills-global, --agent ... or --project PATH)"
fi

echo "[install] active backend: $ACTIVE_BACKEND"
echo "[install] done. Try: cd <any-git-repo> && code-search \"rate limiting\" --top-k 4"
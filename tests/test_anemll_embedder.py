"""Unit tests for AnemllEmbedder hardening (stderr capture, input sanitization,
and periodic worker recycling) using a mock subprocess worker."""

from __future__ import annotations

import contextlib
import io
import json
import struct
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


class _DummyTokenizer:
    pad_token_id = 0

    def __call__(self, text: str, return_tensors=None, padding=False, truncation=False):
        if not text:
            ids = np.zeros((1, 0), dtype=np.int64)
            mask = np.zeros((1, 0), dtype=np.int64)
        else:
            vals = [min(7, (ord(ch) % 7) + 1) for ch in text]
            ids = np.array([vals], dtype=np.int64)
            mask = np.ones((1, len(vals)), dtype=np.int64)
        return {"input_ids": ids, "attention_mask": mask}


def _write_fake_bundle(root: Path, table: np.ndarray | None = None) -> Path:
    host = root / "host"
    tower = root / "text_embeds_s320.aimodel"
    host.mkdir(parents=True, exist_ok=True)
    tower.mkdir(parents=True, exist_ok=True)
    (tower / "main.mlirb").write_bytes(b"fake")
    (host / "tokenizer.json").write_text("{}", encoding="utf-8")
    (host / "config_sentence_transformers.json").write_text(
        json.dumps({"prompts": {"Document": "doc: "}}),
        encoding="utf-8",
    )

    if table is None:
        table = np.ones((8, 512), dtype=np.float32) * 0.25
    # float32 -> bf16 bytes (top 16 bits)
    u32 = table.astype(np.float32).view(np.uint32)
    bf16 = (u32 >> 16).astype(np.uint16).tobytes()
    header = json.dumps(
        {
            "embed_tokens.weight": {
                "dtype": "BF16",
                "shape": list(table.shape),
                "data_offsets": [0, len(bf16)],
            }
        }
    ).encode("utf-8")
    raw = struct.pack("<Q", len(header)) + header + bf16
    (host / "embed_tokens.safetensors").write_bytes(raw)
    return root


def _write_mock_worker(path: Path) -> Path:
    path.write_text(
        '''#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path
import numpy as np

state_file = Path(os.environ["MOCK_STATE_FILE"])
dump_dir = os.environ.get("MOCK_DUMP_DIR", "")
mode = os.environ.get("MOCK_MODE", "ok")

count = 0
if state_file.exists():
    count = int(state_file.read_text().strip() or "0")
count += 1
state_file.write_text(str(count))

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    cmd = req.get("cmd")
    if cmd == "load":
        sys.stdout.write(json.dumps({"ok": True, "placement": "fullyOnANE"}) + "\\n")
        sys.stdout.flush()
    elif cmd == "embed":
        if mode == "crash_once" and count == 1:
            sys.stderr.write("Fatal error: simulated CoreAIRuntime trap\\n")
            sys.stderr.flush()
            os._exit(133)
        if mode == "crash_always":
            sys.stderr.write("Fatal error: simulated CoreAIRuntime trap\\n")
            sys.stderr.flush()
            os._exit(133)
        with np.load(req["npz"]) as data:
            embeds = data["embeds"].copy()
            mask = data["mask"].copy()
        if dump_dir:
            idx = len(list(Path(dump_dir).glob("batch_*.npz")))
            np.savez(Path(dump_dir) / f"batch_{idx}.npz", embeds=embeds, mask=mask)
        out = np.ones((embeds.shape[0], 768), dtype=np.float16) * np.float16(count)
        np.save(req["out"], out)
        sys.stdout.write(json.dumps({"ok": True, "n": int(embeds.shape[0])}) + "\\n")
        sys.stdout.flush()
    elif cmd == "shutdown":
        sys.stdout.write(json.dumps({"ok": True}) + "\\n")
        sys.stdout.flush()
        break
''',
        encoding="utf-8",
    )
    return path


@contextlib.contextmanager
def _patched_embedder(
    bundle_dir: Path,
    worker_script: Path,
    state_file: Path,
    *,
    mode: str = "ok",
    dump_dir: Path | None = None,
    recycle_every: int = 2000,
):
    import anemll_embedder as ae
    import transformers

    env = {
        "MOCK_STATE_FILE": str(state_file),
        "MOCK_MODE": mode,
        "MOCK_DUMP_DIR": str(dump_dir) if dump_dir else "",
    }
    with (
        mock.patch.dict(ae.os.environ, env, clear=False),
        mock.patch.object(ae, "_coreai_python", return_value=Path(sys.executable)),
        mock.patch.object(ae, "WORKER_SCRIPT", worker_script),
        mock.patch.object(transformers.AutoTokenizer, "from_pretrained", return_value=_DummyTokenizer()),
    ):
        emb = ae.AnemllEmbedder(bundle_dir=bundle_dir, recycle_every=recycle_every)
        try:
            yield emb
        finally:
            emb.close()


def test_stderr_captured_on_worker_crash_and_recovery() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bundle = _write_fake_bundle(root / "bundle")
        worker = _write_mock_worker(root / "mock_worker.py")

        # 1. Crash on first worker -> respawns, logs stderr tail, succeeds on retry
        state_once = root / "state_once.txt"
        stderr_buf = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr_buf),
            _patched_embedder(bundle, worker, state_once, mode="crash_once") as emb,
        ):
            out = emb.encode(["hello"], normalize_embeddings=False, batch_size=1)
            assert emb._worker_gen == 2, emb._worker_gen
            assert out.shape == (1, 768)
        assert "simulated CoreAIRuntime trap" in stderr_buf.getvalue(), stderr_buf.getvalue()

        # 2. Persistent crash -> RuntimeError surfaces worker stderr tail
        state_always = root / "state_always.txt"
        stderr_buf2 = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr_buf2),
            _patched_embedder(bundle, worker, state_always, mode="crash_always") as emb,
        ):
            try:
                emb.encode(["hello"], normalize_embeddings=False, batch_size=1)
            except RuntimeError as exc:
                assert "simulated CoreAIRuntime trap" in str(exc), str(exc)
            else:  # pragma: no cover
                raise AssertionError("expected RuntimeError on persistent crash")


def test_input_sanitization_empty_and_nonfinite() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        table = np.ones((8, 512), dtype=np.float32) * 0.25
        table[1, 0] = np.nan
        table[1, 1] = np.inf
        table[1, 2] = -np.inf
        table[2, :] = 1e6
        bundle = _write_fake_bundle(root / "bundle", table=table)
        worker = _write_mock_worker(root / "mock_worker.py")
        dump_dir = root / "dumps"
        dump_dir.mkdir()
        state = root / "state.txt"

        with _patched_embedder(bundle, worker, state, dump_dir=dump_dir) as emb:
            # Force corrupted values directly onto _table too (since bf16 header write above cast through float32)
            emb._table[1, 0] = np.float16(np.nan)
            emb._table[1, 1] = np.float16(np.inf)
            emb._table[1, 2] = np.float16(-np.inf)
            emb._table[2, 0] = np.float16(65504.0)
            out = emb.encode(["", "abc"], prompt_name=None, normalize_embeddings=True, batch_size=2)
            assert np.isfinite(out).all()

        saved = list(dump_dir.glob("batch_*.npz"))
        assert len(saved) == 1
        with np.load(saved[0]) as data:
            embeds = data["embeds"]
            mask = data["mask"]
            assert np.isfinite(embeds).all(), "embeds passed to worker must be finite"
            assert (mask.sum(axis=1) >= 1.0).all(), f"empty mask row passed to worker: {mask.sum(axis=1)}"


def test_periodic_worker_recycle() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bundle = _write_fake_bundle(root / "bundle")
        worker = _write_mock_worker(root / "mock_worker.py")
        state = root / "state.txt"

        with _patched_embedder(bundle, worker, state, recycle_every=2) as emb:
            out = emb.encode(
                ["a", "b", "c", "d", "e"],
                prompt_name="Document",
                normalize_embeddings=False,
                batch_size=2,
            )
            assert out.shape == (5, 768)
            assert emb._worker_gen == 3, f"expected 3 worker generations, got {emb._worker_gen}"
            # Worker gen 1 handled items 0..1, gen 2 handled 2..3, gen 3 handled 4
            assert float(out[0, 0]) == 1.0
            assert float(out[2, 0]) == 2.0
            assert float(out[4, 0]) == 3.0


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
        except (AssertionError, AttributeError, TypeError, RuntimeError, ValueError, OSError) as e:
            failures += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
        else:
            print(f"ok   {name}")
    raise SystemExit(1 if failures else 0)

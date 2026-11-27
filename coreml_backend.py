"""Core ML / Apple Neural Engine backend for JevLite.

The .mlpackage computes token_logits [1, S] - the score head evaluated at every
position. Everything that makes the schema dynamic stays here on CPU: encoding
the question text, gathering the <<l>> marker positions, dividing by the
per-type temperature, and the per-question softmax. Adding or renaming a
question therefore needs no new weights and no new export.

  from coreml_backend import CoreMLEngine
  eng = CoreMLEngine("artifacts/coreml", ckpt="jevlite.pt",
                     compute_units="cpu_and_ne")
  eng.decide(state, questions)
"""
from __future__ import annotations
import hashlib
import json
import os
import shutil
import time

import numpy as np

SEQ_LENS = (128, 256, 512, 1024)     # default export buckets, largest last


def _pkg_fingerprint(path: str) -> str:
    """Fast deterministic content fingerprint for .mlpackage cache invalidation.

    Uses file contents/sizes rather than mtime so read-only tools that touch
    package timestamps never bust the compiled ANE cache.
    """
    h = hashlib.sha256()
    for rel in (
        "Manifest.json",
        "Data/com.apple.CoreML/model.mlmodel",
        "Data/com.apple.CoreML/weights/weight.bin",
    ):
        fp = os.path.join(path, rel)
        if os.path.exists(fp):
            st = os.stat(fp)
            h.update(f"{rel}:{st.st_size};".encode())
            with open(fp, "rb") as f:
                h.update(f.read(4096))
    return h.hexdigest()[:16]


def _load_mlmodel_cached(path: str, cu, use_cache: bool = True):
    """Load an .mlpackage via a persistent .mlmodelc cache when possible.

    macOS caches compiled ANE binaries keyed by the .mlmodelc path. Calling
    MLModel(mlpackage) directly compiles into a fresh random temp directory
    every process start, missing the ANE cache (~10-30s per startup). Loading
    from a deterministic .mlmodelc path via CompiledMLModel drops repeat load
    time from ~29s to <0.3s.

    Returns (model, user_defined_metadata_dict).
    """
    import coremltools as ct

    if path.endswith(".mlmodelc"):
        return ct.models.CompiledMLModel(path, compute_units=cu), {}

    env_cache = os.environ.get("JEV_COREML_CACHE", "1").lower()
    if not use_cache or env_cache in ("0", "false", "no"):
        m = ct.models.MLModel(path, compute_units=cu)
        return m, dict(getattr(m, "user_defined_metadata", {}) or {})

    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    stem = os.path.splitext(os.path.basename(abs_path))[0]
    fp = _pkg_fingerprint(abs_path)
    cache_dir = os.path.join(parent, ".compiled_cache")
    compiled_path = os.path.join(cache_dir, f"{stem}-{fp}.mlmodelc")
    meta_path = os.path.join(cache_dir, f"{stem}-{fp}.meta.json")

    try:
        os.makedirs(cache_dir, exist_ok=True)
        if not os.path.isdir(compiled_path):
            tmp_compiled = ct.models.utils.compile_model(abs_path)
            stage = f"{compiled_path}.tmp.{os.getpid()}"
            if os.path.exists(stage):
                shutil.rmtree(stage, ignore_errors=True)
            shutil.copytree(tmp_compiled, stage)
            try:
                os.replace(stage, compiled_path)
            except OSError:
                # Another process populated the cache concurrently.
                shutil.rmtree(stage, ignore_errors=True)
        if not os.path.exists(meta_path):
            try:
                spec_m = ct.models.MLModel(abs_path, skip_model_load=True)
                meta = dict(getattr(spec_m, "user_defined_metadata", {}) or {})
            except Exception:
                meta = {}
            tmp_meta = f"{meta_path}.tmp.{os.getpid()}"
            with open(tmp_meta, "w") as f:
                json.dump(meta, f)
            os.replace(tmp_meta, meta_path)
        else:
            with open(meta_path) as f:
                meta = json.load(f)
        return ct.models.CompiledMLModel(compiled_path, compute_units=cu), meta
    except Exception:
        m = ct.models.MLModel(path, compute_units=cu)
        return m, dict(getattr(m, "user_defined_metadata", {}) or {})


def _compute_unit(name):
    import coremltools as ct
    return {
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "all": ct.ComputeUnit.ALL,
    }[name]


def _softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


class CoreMLEngine:
    """Fixed-shape Core ML inference behind the same decide() interface.

    packages:  a .mlpackage path, or a directory of jevlite-<seq>.mlpackage
               bundles (smallest bundle >= input length wins).
    ckpt:      optional .pt checkpoint; supplies encoder name, max_len and the
               calibrated per-type temperatures. Package metadata is used when
               no checkpoint is given.
    """

    def __init__(self, packages="artifacts/coreml", ckpt=None,
                 compute_units="cpu_and_ne", seq_lens=None,
                 use_cache=True, lazy_load=False):
        import coremltools as ct
        from transformers import AutoTokenizer
        from td_data import add_markers

        self.compute_units = compute_units
        self._cu = _compute_unit(compute_units)
        self._use_cache = use_cache
        self._lazy_load = lazy_load

        # -- locate packages -------------------------------------------------
        meta = {}
        if os.path.isdir(packages):
            found = {}
            for f in os.listdir(packages):
                if f.endswith(".mlpackage") and "-b" not in f:
                    try:
                        s = int(f.rsplit("-", 1)[1].split(".")[0])
                    except (ValueError, IndexError):
                        continue
                    found[s] = os.path.join(packages, f)
            if not found:
                raise FileNotFoundError(
                    f"no jevlite-*.mlpackage under {packages} - run "
                    "export_coreml.py first")
            want = seq_lens or sorted(found)
            self._pkg = {s: found[s] for s in want if s in found}
            if not self._pkg:
                raise FileNotFoundError(
                    f"no jevlite-*.mlpackage for seq_lens {sorted(seq_lens)} "
                    f"under {packages} - available: {sorted(found)}")
            manifest = os.path.join(packages, "manifest.json")
            if os.path.exists(manifest):
                with open(manifest) as f:
                    meta = json.load(f)
        else:
            self._pkg = {}

        # -- load models (eager by default, cached .mlmodelc for fast ANE) ---
        self._models, self.load_time_s, self._pkg_meta = {}, {}, {}
        if self._pkg:
            self._buckets = sorted(self._pkg)
            if not lazy_load:
                for s in self._buckets:
                    self._load_bucket(s)
        else:
            # a single package path: load it and read seq_len off its metadata
            t0 = time.perf_counter()
            only, umeta = _load_mlmodel_cached(
                packages, self._cu, use_cache=self._use_cache)
            dt = time.perf_counter() - t0
            s = int(umeta.get("seq_len")
                    or (seq_lens[0] if seq_lens else 0))
            if not s:
                raise ValueError(f"cannot infer seq_len of {packages}")
            self._models[s] = only
            self._pkg_meta[s] = umeta
            self._buckets = [s]
            self.load_time_s = {s: dt}

        # -- model metadata: checkpoint wins, package/manifest fills gaps ----
        ck = None
        if ckpt and os.path.exists(ckpt):
            import torch
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        ck = ck or {}
        first_meta = self._pkg_meta.get(self._buckets[0], {})
        if not first_meta and self._pkg and not meta:
            # Read lightweight metadata if manifest is absent and lazy_load=True
            try:
                spec_m = ct.models.MLModel(
                    self._pkg[self._buckets[0]], skip_model_load=True)
                first_meta = dict(
                    getattr(spec_m, "user_defined_metadata", {}) or {})
            except Exception:
                first_meta = {}
        self.encoder_name = (ck.get("encoder") or meta.get("encoder")
                             or first_meta.get("encoder"))
        self.max_len = int(ck.get("max_len") or meta.get("max_len")
                           or first_meta.get("max_len")
                           or max(self._buckets))
        # per-type temperature; index order matches typed_schema.TYPES. The
        # manifest stores it as a JSON array, the package metadata as a JSON
        # string - accept either shape.
        def _temps(v):
            return v if v is None or isinstance(v, list) else json.loads(v)
        temps = (ck.get("temperatures") or _temps(meta.get("temperatures"))
                 or _temps(first_meta.get("temperatures")))
        self.temperatures = list(temps) if temps else [1.0, 1.0, 1.0]
        # Label serialization the checkpoint was trained under; pre-slots
        # checkpoints get the current default ("lead" - the pos0 fix).
        self.slots = (ck.get("slots") or meta.get("slots")
                      or first_meta.get("slots") or "lead")

        self.tok = AutoTokenizer.from_pretrained(self.encoder_name)
        _, self.qid, self.lid = add_markers(self.tok)
        self.pad_id = self.tok.pad_token_id
        # Predict outputs are ObjC-bridged objects; releasing them lets Core ML
        # destroy a graph containing PyObject* on a background dispatch thread,
        # which corrupts the heap (EXC_BAD_ACCESS in objc_destructInstance ->
        # _PyObject_Free, later faults in unrelated native calls). Retaining the
        # outputs for the engine's lifetime sidesteps the dealloc entirely -
        # each is only a few KB.
        self._keepalive = []
        # Pre-allocated input buffers per bucket (zero per-call allocation).
        self._bufs: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        self.max_seq = max(self._buckets)
        # Never feed the encoder a longer buffer than the largest package.
        self.encode_len = min(self.max_len, self.max_seq)

    def _load_bucket(self, s: int):
        if s not in self._models:
            t0 = time.perf_counter()
            m, umeta = _load_mlmodel_cached(
                self._pkg[s], self._cu, use_cache=self._use_cache)
            self._models[s] = m
            self._pkg_meta[s] = umeta
            self.load_time_s[s] = time.perf_counter() - t0
        return self._models[s]

    # -- inference ----------------------------------------------------------

    def _bucket(self, n):
        for s in self._buckets:
            if s >= n:
                return s
        return self.max_seq

    def token_logits(self, input_ids):
        """Pad to the smallest covering bucket and run the package. -> [S]

        Over-length input raises rather than truncating: the questions live at
        the tail of the sequence, so chopping it would silently drop them. The
        state-absorbs-truncation policy lives in td_data.encode and is applied
        at encode_len before we get here.
        """
        L = len(input_ids)
        if L > self.max_seq:
            raise ValueError(
                f"encoded input is {L} tokens but the largest package is "
                f"{self.max_seq} - export a bigger bucket "
                f"(export_coreml.py --seq-lens {self.max_seq * 2})")
        S = self._bucket(L)
        buf = self._bufs.get(S)
        if buf is None:
            ids = np.full((1, S), self.pad_id, dtype=np.int32)
            att = np.zeros((1, S), dtype=np.int32)
            self._bufs[S] = (ids, att)
        else:
            ids, att = buf
            if L < S:
                ids[0, L:] = self.pad_id
                att[0, L:] = 0
        ids[0, :L] = input_ids[:L]
        att[0, :L] = 1
        model = self._load_bucket(S)
        out = model.predict({"input_ids": ids, "attention_mask": att})
        self._keepalive.append(out)
        return np.array(out["token_logits"], dtype=np.float32)[0]

    def label_logits(self, enc):
        """token_logits gathered at the encoded <<l>> positions. -> [M]"""
        tl = self.token_logits(enc["input_ids"])
        return tl[np.asarray(enc["label_pos"])]

    def decide(self, state, questions, calibrated=True):
        """Same shape as the PyTorch decide(): label/confidence/probabilities."""
        from td_data import encode

        row = {"id": "live", "state": state, "questions": questions, "gold": {}}
        enc = encode(row, self.tok, self.encode_len, self.qid, self.lid,
                     with_gold=False, slots=self.slots)
        return self.decide_enc(enc, calibrated)

    def decide_batch(self, items, calibrated=True):
        """Evaluate a list of (state, questions) pairs. -> list[dict]"""
        return [self.decide(state, questions, calibrated=calibrated)
                for state, questions in items]

    def decide_enc(self, enc, calibrated=True):
        """decide() on a pre-encoded row - the path the parity harness uses."""
        lg = self.label_logits(enc)
        out, i = {}, 0
        for gi, qname in enumerate(enc["qnames"]):
            labels = enc["labels"][gi]
            n = len(labels)
            t = self.temperatures[enc["qtype"][gi]] if calibrated else 1.0
            probs = _softmax(lg[i:i + n] / t)
            dist = dict(zip(labels, (round(float(v), 4) for v in probs)))
            top = max(dist, key=dist.get)
            out[qname] = {"label": top, "confidence": dist[top],
                          "probabilities": dist}
            i += n
        return out

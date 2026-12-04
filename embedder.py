"""ローカル埋め込みモデル (ruri-v3-30m) によるテキストベクトル化と、cache/embeddings.npz へのキャッシュ。"""

from __future__ import annotations

import hashlib
import os
import tempfile
from typing import TYPE_CHECKING, Literal

from scraper import CACHE_DIR

if TYPE_CHECKING:
    import numpy as np

MODEL_NAME = "cl-nagoya/ruri-v3-30m"
STORE_PATH = CACHE_DIR / "embeddings.npz"
PREFIXES = {"query": "検索クエリ: ", "doc": "検索文書: "}

_model = None


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _load_store() -> tuple[list[str], "np.ndarray"]:
    import numpy as np

    if not STORE_PATH.exists():
        return [], np.zeros((0, 0), dtype=np.float16)
    with np.load(STORE_PATH) as data:
        return [str(k) for k in data["keys"]], data["vecs"]


def _save_store(keys: list[str], vecs: "np.ndarray") -> None:
    import numpy as np

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=CACHE_DIR, suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, keys=np.array(keys), vecs=vecs.astype(np.float16))
        os.replace(tmp, STORE_PATH)
    except BaseException:
        os.unlink(tmp)
        raise


def embed(texts: list[str], kind: Literal["doc", "query"]) -> "np.ndarray | None":
    """texts と同順の単位ベクトル行列を返す。保存済みはストアから読み、欠けた分だけモデルで計算して保存する。
    numpy が無い、または欠けた分があるのに sentence-transformers が無い場合は None。"""
    global _model
    try:
        import numpy as np
    except ImportError:
        return None

    prefixed = [PREFIXES[kind] + t for t in texts]
    want = [_key(t) for t in prefixed]
    keys, vecs = _load_store()
    index = {k: i for i, k in enumerate(keys)}

    missing = list({k: t for k, t in zip(want, prefixed) if k not in index}.items())
    if missing:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            return None
        if _model is None:
            _model = SentenceTransformer(MODEL_NAME)
        new_vecs = _model.encode(
            [t for _k, t in missing], normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float16)
        vecs = new_vecs if not keys else np.vstack([vecs, new_vecs])
        for k, _t in missing:
            index[k] = len(keys)
            keys.append(k)
        _save_store(keys, vecs)

    out = vecs[[index[k] for k in want]].astype(np.float32)
    # float16 化で崩れた長さを戻す
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
    return out

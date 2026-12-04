"""探索タグ機能の検証（config.json は読むだけ）。.venv/bin/python scripts/verify_explore.py"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import recommender  # noqa: E402

SAMPLE_TAGS = [
    ("事業承継", "後継者不足の町工場や老舗が、技術と経営を次の世代へ引き継ぐ話", ["町工場", "資本主義"]),
    ("工業デザイン", "家電や車や日用品など量産品の形と使いやすさを設計する仕事", ["デザイン", "町工場"]),
    ("電子音楽", "シンセサイザーやコンピューターで作る音楽と、その機材や作り手", ["AI", "名曲考察"]),
    ("監視社会", "国家や企業が個人のデータや行動を見張る社会とプライバシーの問題", ["AI", "資本主義"]),
    ("脱成長", "経済成長を追わず、地域や環境と折り合う暮らしや経済のあり方", ["資本主義"]),
    ("市民参加", "住民が話し合いや投票でまちの政策決定に直接関わる取り組み", ["熟議民主主義"]),
]


def load_inputs() -> tuple[dict, list[dict]]:
    config_path = ROOT / "config.json"
    sha_before = hashlib.sha1(config_path.read_bytes()).hexdigest()
    with config_path.open(encoding="utf-8") as f:
        config = json.load(f)
    cache_file = max(
        (p for p in (ROOT / "cache").glob("*.json")), key=lambda p: p.stat().st_mtime
    )
    programs = json.loads(cache_file.read_text(encoding="utf-8"))
    unseen = recommender.filter_unseen(
        programs,
        config.get("seen_ids", []),
        config.get("exclude_keywords", []),
        exclude_paid_channels=bool(config.get("exclude_paid_channels", True)),
        evaluated_titles={
            i.get("title", "") for i in config["liked"] + config["disliked"] if i.get("title")
        },
        disliked_titles={i.get("title", "") for i in config["disliked"] if i.get("title")},
        disliked_pids=recommender.collect_disliked_pids(config),
    )
    _kw, remaining = recommender.extract_keyword_matches(unseen, config.get("keywords", []))
    print(f"cache={cache_file.name} programs={len(programs)} candidates={len(remaining)}")
    assert hashlib.sha1(config_path.read_bytes()).hexdigest() == sha_before
    return config, remaining


def with_tags(config: dict, tags: list) -> dict:
    cfg = copy.deepcopy(config)
    cfg["explore_tags"] = [
        {"name": n, "desc": d, "from": f, "shown": 0, "liked": 0, "disliked": 0} for n, d, f in tags
    ]
    return cfg


def load_head_recommender() -> types.ModuleType:
    src = subprocess.run(
        ["git", "show", "HEAD:recommender.py"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout
    mod = types.ModuleType("recommender_head")
    mod.__file__ = str(ROOT / "recommender_head.py")
    sys.modules["recommender_head"] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


def ids(items: list[dict]) -> list[str]:
    return [i["id"] for i in items]


def child_laziness() -> None:
    config, remaining = load_inputs()
    cfg = with_tags(config, SAMPLE_TAGS)
    t0 = time.perf_counter()
    picks = recommender.score_fallback_local(remaining, cfg, top_k=50, explore_only=True)
    elapsed = time.perf_counter() - t0
    guided = [p for p in picks if p.get("_explore_tag")]
    assert guided, "2回目の誘導選定で1件も選ばれなかった"
    assert "torch" not in sys.modules, "torch が import された"
    assert "sentence_transformers" not in sys.modules, "sentence_transformers が import された"
    print(f"  child: guided={len(guided)} wall={elapsed:.3f}s torch/sentence_transformers 未import OK")


def main() -> None:
    config, remaining = load_inputs()
    limit = 50
    base_cfg = copy.deepcopy(config)
    base_cfg["explore_tags"] = []

    print("\n[b] 探索タグ空のときの HEAD との同一性")
    head = load_head_recommender()
    for explore_only in (True, False):
        old = head.score_fallback_local(remaining, copy.deepcopy(config), top_k=limit, explore_only=explore_only)
        new = recommender.score_fallback_local(remaining, base_cfg, top_k=limit, explore_only=explore_only)
        assert ids(old) == ids(new), f"explore_only={explore_only} で HEAD と不一致"
        print(f"  explore_only={explore_only}: {len(new)}件 同一 OK")
    missing_key = copy.deepcopy(config)
    missing_key.pop("explore_tags", None)
    assert ids(recommender.score_fallback_local(remaining, missing_key, top_k=limit)) == ids(
        head.score_fallback_local(remaining, copy.deepcopy(config), top_k=limit)
    )
    print("  explore_tags キー無し: 同一 OK")

    print("\n[c] サンプル探索タグ6件での誘導選定")
    cfg = with_tags(config, SAMPLE_TAGS)
    t0 = time.perf_counter()
    for explore_only in (False, True):
        baseline = recommender.score_fallback_local(remaining, base_cfg, top_k=limit, explore_only=explore_only)
        picks = recommender.score_fallback_local(remaining, cfg, top_k=limit, explore_only=explore_only)
        if explore_only:
            slots = limit
        else:
            slots = limit - max(1, int(limit * 0.82))
        guided = [p for p in picks if p.get("_explore_tag")]
        print(f"  --- explore_only={explore_only}: 探索枠{slots} / 誘導上限{math.ceil(slots / 2)} / 誘導{len(guided)}件")
        assert len(guided) <= math.ceil(slots / 2)
        for p in guided:
            assert p["_is_explore"] and p["_explore_from"] and p["_explore_z"] >= recommender.EXPLORE_Z_MIN
            print(f"    z={p['_explore_z']:5.2f} [{p['_explore_tag']}] {p['title'][:40]}")
            print(f"           reason: {p['reason']}")
        if not explore_only:
            assert ids([p for p in picks if not p.get("_is_explore")]) == ids(
                [p for p in baseline if not p.get("_is_explore")]
            ), "通常枠が変わった"
            print("    通常枠（非探索）は基準と同一 OK")
        zs = sorted(p["_explore_z"] for p in guided)
        if zs:
            print(f"    z 分布: min={zs[0]} median={zs[len(zs) // 2]} max={zs[-1]}")
    print(f"  (初回呼び出しを含む所要 {time.perf_counter() - t0:.2f}s)")

    print("\n[c'] 閾値付近の確認: 各タグの z 上位8件（候補全体、閾値無視）")
    import embedder

    docs = embedder.embed([f"{c.get('title', '')} {c.get('description', '')}" for c in remaining], "doc")
    queries = embedder.embed([f"{n}。{d}" for n, d, _f in SAMPLE_TAGS], "query")
    sim = queries @ docs.T
    z = (sim - sim.mean(axis=1, keepdims=True)) / sim.std(axis=1, keepdims=True)
    for i, (name, _d, _f) in enumerate(SAMPLE_TAGS):
        print(f"  [{name}]")
        for j in z[i].argsort()[::-1][:8]:
            print(f"    z={z[i, j]:5.2f} {remaining[j]['title'][:44]}")

    print("\n[d] 2回目（別プロセス・全ベクトル保存済み）の遅延 import 確認")
    sys.stdout.flush()
    subprocess.run([sys.executable, __file__, "--child"], check=True)

    print("\n[e] merge_explore_tags / record_explore_feedback")
    existing = [
        {"name": "事業承継", "desc": "a", "from": ["町工場"], "shown": 3, "liked": 1, "disliked": 2},
        {"name": "監視社会", "desc": "b", "from": ["AI"], "shown": 3, "liked": 0, "disliked": 3},
        {"name": "脱成長", "desc": "c", "from": ["資本主義"], "shown": 2, "liked": 0, "disliked": 2},
        {"name": "電子音楽", "desc": "d", "from": ["AI"], "shown": 0, "liked": 0, "disliked": 0},
    ]
    generated = [
        {"name": "事業承継", "desc": "new", "from_tags": ["資本主義"]},
        {"name": "市民参加", "desc": "e", "from_tags": ["熟議民主主義"]},
        {"name": "市民参加", "desc": "dup", "from_tags": ["x"]},
        {"name": "盆栽", "desc": "f", "from_tags": ["見立て"]},
    ]
    merged = recommender.merge_explore_tags(
        existing, generated, [{"name": "電子音楽", "weight": 2}], [{"name": "盆栽", "weight": 1}]
    )
    names = [t["name"] for t in merged]
    assert names == ["事業承継", "脱成長", "市民参加"], names
    assert merged[0] == existing[0], "既存のカウンタ・desc が保持されていない"
    assert merged[2] == {
        "name": "市民参加", "desc": "e", "from": ["熟議民主主義"], "shown": 0, "liked": 0, "disliked": 0
    }
    print("  merge: 3回×0回〇を除外（2回×は残す） / 昇格(関心タグ・お気に入り)を除外 / 重複は既存優先 / カウンタ保持 OK")

    fb_cfg = {"explore_tags": copy.deepcopy(merged)}
    for choice in ("like", "record", "dislike", "skip"):
        recommender.record_explore_feedback(fb_cfg, "脱成長", choice)
    recommender.record_explore_feedback(fb_cfg, "存在しない", "like")
    t = fb_cfg["explore_tags"][1]
    assert (t["shown"], t["liked"], t["disliked"]) == (6, 2, 3), t
    assert fb_cfg["explore_tags"][0] == merged[0] and fb_cfg["explore_tags"][2] == merged[2]
    print("  feedback: shown+4 / liked+2 / disliked+1 / 未知タグは無変化 OK")

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    if "--child" in sys.argv:
        child_laziness()
    else:
        main()

from __future__ import annotations

import json
import math
import os
import re
import unicodedata
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Literal

warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"google\.genai.*")

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from scraper import normalize_program_id, normalize_series_key

ENV_PATH = Path(__file__).parent / ".env"


def _load_dotenv() -> None:
    """同ディレクトリの .env が存在すれば読み込み、環境変数より優先して適用する。"""
    if not ENV_PATH.exists():
        return
    for raw_line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip("'").strip('"')
        if key and val:
            os.environ[key] = val


_load_dotenv()
# 選別速度を最優先するため、高速・低遅延な gemini-3.1-flash-lite (約1.5秒) を第一候補にする
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
FALLBACK_MODELS = (
    DEFAULT_MODEL,
    "gemini-3.5-flash",
    "gemini-3.8-flash",
)


def _generate_structured(
    client: genai.Client,
    prompt: str,
    schema: type[BaseModel],
    temperature: float = 0.2,
) -> Any:
    """503 UNAVAILABLE 等の一時エラー時に待たずに即座にフォールバックモデルへ切り替えて呼び出す。"""
    last_err: Exception | None = None
    seen_models: set[str] = set()
    for model_name in FALLBACK_MODELS:
        if model_name in seen_models:
            continue
        seen_models.add(model_name)
        for use_minimal_thinking in (True, False):
            config_kwargs: dict[str, Any] = {
                "response_mime_type": "application/json",
                "response_schema": schema,
                "temperature": temperature,
                "http_options": types.HttpOptions(
                    timeout=30000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            }
            if use_minimal_thinking:
                config_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level="MINIMAL"
                )
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
            except Exception as err:
                last_err = err
                if use_minimal_thinking and "thinking" in str(err).lower():
                    continue
                break
    if last_err is not None:
        raise last_err
    raise RuntimeError("利用可能なLLMモデルがありません。")

GENRE_KEYWORDS_MAP: dict[str, tuple[str, ...]] = {
    "documentary": ("ドキュメンタリー", "教養"),
    "movie": ("映画",),
    "hobby": ("趣味", "教育"),
    "drama": ("ドラマ",),
    "variety": ("バラエティ",),
    "music": ("音楽",),
    "anime": ("アニメ",),
    "sports": ("スポーツ",),
    "news": ("ニュース", "報道"),
    "information": ("情報", "ワイドショー"),
    "theater": ("劇場", "公演"),
}


def is_target_genre(genre_label: str, target_genres: list[str]) -> bool:
    if not genre_label:
        return False
    for tg in target_genres:
        kws = GENRE_KEYWORDS_MAP.get(tg, (tg,))
        if any(k in genre_label for k in kws):
            return True
    return False


class ScoredProgram(BaseModel):
    id: str = Field(description="番組のユニークID")
    score: int = Field(description="おすすめ度スコア (1〜5、5が最高)", ge=1, le=5)
    reason: str = Field(description="なぜユーザーの好みに合うと判断したかの1行解説（40〜60文字程度）")


class RecommendationResponse(BaseModel):
    recommendations: list[ScoredProgram] = Field(
        description="厳選されたおすすめ番組のリスト（指定された件数分）"
    )


class WeightedTag(BaseModel):
    name: str = Field(description="タグ名または番組シリーズ名")
    weight: int = Field(
        description="重要度・出現頻度の重み (1〜5: 5=何度も選んでいる中核の好み、3=明確な関心、1=単発の個別関心)",
        ge=1,
        le=5,
    )


class NegativeWeightedTag(BaseModel):
    name: str = Field(description="除外したい具体的な番組シリーズ名または狭い複合要素名")
    category: Literal["series", "narrow_theme", "subgenre", "broad_genre"] = Field(
        description=(
            "粒度分類: "
            "series=特定の番組名・シリーズ名, "
            "narrow_theme=明確に絞られた複合要素(例:テレビショッピング,幼児向け,韓流時代劇), "
            "subgenre=一般的なサブジャンル(例:料理,旅,釣り,刑事ドラマ,時代劇), "
            "broad_genre=大分類ジャンルや一般名詞(例:アニメ,ドラマ,バラエティ,映画,音楽,スポーツ,歴史,経済)"
        )
    )
    weight: int = Field(
        description="重要度重み (1〜3: series/通販等は最大3、narrow_themeは最大2、subgenreは1)",
        ge=1,
        le=3,
    )


class ExploreTag(BaseModel):
    name: str = Field(description="探索タグ名（関心タグから1歩だけ離れた隣接概念）")
    desc: str = Field(description="この概念を扱うテレビ番組がどんな内容になるかを表す1文")
    from_tags: list[str] = Field(
        description="発想元の関心タグ名（1〜2個。2つの関心の交差なら2個）",
        min_length=1,
        max_length=2,
    )


class ProfileSummaryResponse(BaseModel):
    five_rules: list[str] = Field(
        description="『見たい』履歴から読み取れる好みの全体傾向を表す5箇条（避けるべきジャンル・番組タイプのルールは含めない）",
        min_length=5,
        max_length=5,
    )
    favorite_series: list[WeightedTag] = Field(
        description="『見たい』履歴から抽出した具体的な番組シリーズ名・放送枠名と重み(1〜5)。※放送大学の個別講義名はここに入れずpositive_tagsに入れること"
    )
    positive_tags: list[WeightedTag] = Field(
        description="『見たい』履歴から抽出した具体的な関心テーマ・固有名詞・出演者・企画要素と重み(1〜5)。複数回選ばれているテーマは4〜5、単発の個別判断は1〜2を付与し、『好みと違う』で否定された要素は除外・減衰させること"
    )
    negative_tags: list[NegativeWeightedTag] = Field(
        description=(
            "『好みと違う』履歴から抽出した具体的な除外番組名または複合的で狭い要素と粒度分類・重み(1〜3)。"
            "※『アニメ』『ドラマ』『バラエティ』『映画』『音楽』『スポーツ』『料理』『旅』のような大分類ジャンルや一般的な広い単語は入れないこと"
        )
    )
    explore_tags: list[ExploreTag] = Field(
        description="関心タグから1歩隣の、まだ開拓していない新しい探索タグ（6〜10個）"
    )


# negative_tags への登録を禁止する大分類ジャンル・一般的な広義語
BROAD_NEGATIVE_STOPWORDS: frozenset[str] = frozenset(
    {
        "アニメ",
        "アニメーション",
        "特撮",
        "ドラマ",
        "国内ドラマ",
        "海外ドラマ",
        "連続ドラマ",
        "単発ドラマ",
        "バラエティ",
        "バラエティー",
        "映画",
        "邦画",
        "洋画",
        "ドキュメンタリー",
        "教養",
        "趣味",
        "教育",
        "音楽",
        "音楽番組",
        "ライブ",
        "ニュース",
        "報道",
        "情報",
        "情報番組",
        "劇場",
        "公演",
        "スポーツ",
        "エンタメ",
        "エンターテインメント",
        "番組",
        "テレビ",
        "新番組",
        "再放送",
        "特集",
        "スペシャル",
        "トーク",
        "トーク番組",
        "スタジオ",
        "ランキング",
        "生放送",
        "歴史",
        "科学",
        "文化",
        "社会",
        "経済",
        "政治",
        "芸術",
        "自然",
        "人間",
        "世界",
        "日本",
        "東京",
        "韓国",
        "中国",
        "アメリカ",
    }
)

# やや広いサブジャンル語（negative_tags に入る場合でも重みを最大 2 に制限する）
GENERIC_SUBGENRE_NEGATIVE_WORDS: frozenset[str] = frozenset(
    {
        "料理",
        "料理番組",
        "グルメ",
        "旅",
        "旅番組",
        "旅行",
        "散歩",
        "街ブラ",
        "クイズ",
        "クイズ番組",
        "お笑い",
        "コメディ",
        "恋愛",
        "ラブコメ",
        "青春",
        "学園",
        "ミステリー",
        "サスペンス",
        "刑事",
        "刑事ドラマ",
        "医療ドラマ",
        "時代劇",
        "韓国ドラマ",
        "中国ドラマ",
        "韓流",
        "華流",
        "アイドル",
        "声優",
        "鉄道",
        "ゴルフ",
        "釣り",
        "将棋",
        "囲碁",
        "園芸",
        "体操",
        "健康",
        "美容",
        "ファッション",
        "ペット",
        "動物",
        "キッズ",
        "子ども",
        "幼児",
        "英会話",
        "語学",
        "ワイドショー",
        "経済ニュース",
    }
)


def normalize_weighted_list(raw_list: list[Any] | None) -> list[dict[str, Any]]:
    """
    config.json 内のタグ配列（旧形式の str または新形式の {"name": str, "weight": int}）を
    [{"name": str, "weight": int}, ...] に正規化して重み降順で返す。
    """
    if not raw_list:
        return []
    merged: dict[str, dict[str, Any]] = {}
    for item in raw_list:
        if isinstance(item, str):
            name = item.strip()
            weight = 2
        elif isinstance(item, dict):
            name = str(item.get("name") or item.get("tag") or "").strip()
            try:
                weight = max(1, min(5, int(item.get("weight", 2))))
            except (TypeError, ValueError):
                weight = 2
        else:
            continue
        if not name:
            continue
        key = name.lower()
        if key not in merged or weight > merged[key]["weight"]:
            merged[key] = {"name": name, "weight": weight}
    return sorted(merged.values(), key=lambda x: x["weight"], reverse=True)


def _load_cached_corpus_texts() -> list[str]:
    """cache/*.json から全番組の title + description テキスト一覧を読み込む（DF算出用）。"""
    cache_dir = Path(__file__).parent / "cache"
    if not cache_dir.exists():
        return []
    by_id: dict[str, str] = {}
    for cfile in sorted(cache_dir.glob("*.json")):
        try:
            items = json.loads(cfile.read_text(encoding="utf-8"))
            for p in items:
                pid = p.get("id")
                if pid and pid not in by_id:
                    by_id[pid] = f"{p.get('title', '')} {p.get('description', '')}".lower()
        except Exception:
            pass
    return list(by_id.values())


def _keyword_in_text(kw: str, text: str) -> bool:
    """
    テキスト中にキーワード kw が含まれるかを判定する。
    'AI' が 'HOKKAIDO' / 'DAIGO' に誤一致するのを防ぐため、
    ASCII英数字で始まる場合は直前がASCII英数字でないこと、
    ASCII英数字で終わる場合は直後がASCII英数字でないことを要求する。
    """
    k = unicodedata.normalize("NFKC", kw).lower().strip()
    if not k:
        return False
    t = unicodedata.normalize("NFKC", text).lower()
    if k not in t:
        return False
    starts_ascii = bool(re.match(r"^[a-z0-9]", k))
    ends_ascii = bool(re.search(r"[a-z0-9]$", k))
    if not starts_ascii and not ends_ascii:
        return True
    pattern = re.escape(k)
    if starts_ascii:
        pattern = r"(?<![a-z0-9])" + pattern
    if ends_ascii:
        pattern = pattern + r"(?![a-z0-9])"
    return bool(re.search(pattern, t))


def sanitize_negative_tags(
    raw_list: list[Any] | None,
    liked: list[dict[str, Any]] | None = None,
    disliked: list[dict[str, Any]] | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    3つの高度な検知＋固定辞書＋直近重視の移動平均により negative_tags を精製する：
    1) スキーマ粒度分類 (category) ＆ 固定辞書による大分類・広義語の除外と重み上限
    2) liked（見たい履歴）との衝突検知（過去に選んだ番組にも含まれる一般語は除外）
    3) disliked（好みと違う履歴）での実出現確認・直近移動平均減衰（0件の架空語や古い要素を自然淘汰）
    4) 番組コーパス全体での出現率 (Document Frequency) 検知（2.5%以上は除外、1.2%以上は★1に減衰）
    """
    if not raw_list:
        return []

    # 1. category 属性を保持しつつ正規化
    raw_categories: dict[str, str] = {}
    for item in raw_list:
        if isinstance(item, dict):
            n = str(item.get("name") or item.get("tag") or "").strip().lower()
            cat = str(item.get("category") or "").strip()
            if n and cat:
                raw_categories[n] = cat

    normalized = normalize_weighted_list(raw_list)

    liked_texts: list[str] = [
        unicodedata.normalize(
            "NFKC", f"{x.get('title', '')} {x.get('description', '')}"
        ).lower()
        for x in (liked or [])
    ]
    recent_disliked_texts: list[str] = [
        unicodedata.normalize(
            "NFKC",
            f"{x.get('title', '')} {x.get('description', '')} {x.get('genre', '')}",
        ).lower()
        for x in (disliked or [])[-20:]
    ]
    older_disliked_texts: list[str] = [
        unicodedata.normalize(
            "NFKC",
            f"{x.get('title', '')} {x.get('description', '')} {x.get('genre', '')}",
        ).lower()
        for x in (disliked or [])[-65:-20]
    ]
    if candidates is not None:
        corpus_texts = [
            unicodedata.normalize(
                "NFKC", f"{c.get('title', '')} {c.get('description', '')}"
            ).lower()
            for c in candidates
        ]
    else:
        corpus_texts = [
            unicodedata.normalize("NFKC", ct).lower()
            for ct in _load_cached_corpus_texts()
        ]
    n_corpus = len(corpus_texts)

    scored_neg: list[tuple[int, int, int, dict[str, Any]]] = []
    for item in normalized:
        name = unicodedata.normalize("NFKC", item["name"]).strip()
        low = name.lower()
        cat = raw_categories.get(low, "")
        stripped_prog = re.sub(r"番組$", "", low).strip()

        # ③ 粒度分類 & 固定ストップワードによる大分類除外
        if (
            len(low) < 2
            or cat == "broad_genre"
            or low in BROAD_NEGATIVE_STOPWORDS
            or stripped_prog in BROAD_NEGATIVE_STOPWORDS
        ):
            continue

        is_shopping = any(
            sk.lower() in low for sk in ("ショッピング", "通販", "テレショップ", "買物")
        )

        # ② liked 履歴との衝突検知（過去に「見たい」と選んだ番組のタイトル・概要に含まれる語はNGタグから除外）
        if liked_texts and not is_shopping:
            liked_hits = sum(1 for lt in liked_texts if _keyword_in_text(low, lt))
            if liked_hits >= 1:
                continue

        # disliked 履歴での実出現確認 & 移動平均的な時間減衰
        r_neg_hits = 0
        o_neg_hits = 0
        weight = item["weight"]
        if disliked and not is_shopping:
            r_neg_hits = sum(
                1 for dt in recent_disliked_texts if _keyword_in_text(low, dt)
            )
            o_neg_hits = sum(
                1 for dt in older_disliked_texts if _keyword_in_text(low, dt)
            )
            if r_neg_hits == 0 and o_neg_hits == 0:
                continue
            if r_neg_hits >= 2:
                weight = max(weight, 2)
            elif r_neg_hits == 1:
                weight = max(1, min(2, weight))
            else:
                weight = 1

        if (
            cat == "subgenre"
            or low in GENERIC_SUBGENRE_NEGATIVE_WORDS
            or stripped_prog in GENERIC_SUBGENRE_NEGATIVE_WORDS
        ):
            weight = min(weight, 1)
        elif cat == "narrow_theme":
            weight = min(weight, 2)
        else:
            weight = min(weight, 3)

        # ① 番組コーパスにおける出現率 (DF) 検知
        if n_corpus >= 50 and not is_shopping:
            df_count = sum(1 for ct in corpus_texts if _keyword_in_text(low, ct))
            df_ratio = df_count / n_corpus
            if df_ratio >= 0.025:
                # 全体の2.5%以上にヒットするワードは一般的すぎるため除外
                continue
            if df_ratio >= 0.012:
                # 1.2%〜2.5%にヒットするやや広いワードは重みを最大1に制限
                weight = min(weight, 1)

        scored_neg.append(
            (weight, r_neg_hits, o_neg_hits, {"name": name, "weight": weight})
        )

    scored_neg.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    return [t[3] for t in scored_neg[:16]]


GENERIC_POSITIVE_WORDS: frozenset[str] = frozenset(
    {
        "舞台裏",
        "歴史",
        "伝統",
        "職人",
        "文化",
        "社会",
        "世界",
        "日本",
        "人生",
        "人間",
        "未来",
        "現代",
        "時代",
        "自然",
        "科学",
        "技術",
        "経済",
        "政治",
        "暮らし",
        "生活",
        "日常",
        "家族",
        "仕事",
        "食",
        "料理",
        "グルメ",
        "旅",
        "音楽",
        "映画",
        "アート",
        "芸術",
        "動物",
        "生き物",
        "特集",
        "企画",
        "番組",
        "密着",
        "徹底",
        "秘密",
        "真実",
        "謎",
        "魅力",
        "原点",
        "挑戦",
        "奇跡",
        "物語",
        "ドラマ",
        "ドキュメンタリー",
        "バラエティ",
        "教育",
        "教養",
        "研究",
        "学び",
        "知識",
        "発見",
        "探検",
        "紹介",
        "解説",
        "情報",
        "最新",
        "話題",
        "注目",
        "人気",
        "名作",
        "傑作",
        "秘話",
        "裏側",
        "現場",
        "地域",
        "地方",
        "ふるさと",
        "健康",
        "医療",
        "環境",
        "国際",
        "ニュース",
        "趣味",
        "スポーツ",
        "アニメ",
        "エンタメ",
    }
)

def _strip_encore_suffix(name: str) -> str:
    """番組名の末尾に付くアンコール放送表記『選』を汎用的に除去する。"""
    stripped = re.sub(r"[\s　]*選$", "", name.strip()).strip()
    return stripped if len(stripped) >= 3 else name.strip()


def _extract_recurring_series_from_liked(
    liked: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    liked 履歴全体から2回以上選ばれている定番シリーズ名を抽出し、
    LLMのサマリー更新で定番シリーズが抜け落ちないように補完候補を返す。
    """
    if not liked:
        return []

    counts: Counter[str] = Counter()
    display_names: dict[str, str] = {}

    for x in liked:
        raw_title = str(x.get("title") or "").strip()
        if not raw_title:
            continue
        s_key = normalize_series_key(raw_title)
        if (
            not s_key
            or len(s_key) < 3
            or "放送大学" in s_key
            or s_key in BROAD_NEGATIVE_STOPWORDS
            or s_key in GENERIC_POSITIVE_WORDS
        ):
            continue

        # 大文字・小文字を保った表示用シリーズ名を生成
        base = unicodedata.normalize("NFKC", raw_title)
        base = re.sub(
            r"^(?:中国|韓国|韓流|華流|海外|アジア|時代劇|ドラマ|アニメ|映画)[◇▽▼・\s　]+",
            "",
            base,
        )
        base = re.sub(
            r"(\s*[#♯]\d+.*|\s*第\d+[話回集節章].*|\s*\(\d+\).*|\s*\((?:字幕|吹替|二か国語|全\d+).*|\s+[▽▼◇].*)$",
            "",
            base,
        )
        parts = re.split(r"[\s　▽▼◇【「『〜～]", base, maxsplit=1)
        head = parts[0].strip()
        disp = head if len(head) >= 3 else base.strip()
        disp = _strip_encore_suffix(disp)
        canon_key = unicodedata.normalize("NFKC", disp).lower()
        if len(disp) > 30 or canon_key in BROAD_NEGATIVE_STOPWORDS or canon_key in GENERIC_POSITIVE_WORDS:
            continue

        counts[canon_key] += 1
        # より短いクリーンな表記（または大文字を含む表記）を優先して保持
        if canon_key not in display_names:
            display_names[canon_key] = disp

    recurring: list[dict[str, Any]] = []
    for canon_key, cnt in counts.items():
        if cnt >= 2:
            recurring.append(
                {
                    "name": display_names[canon_key],
                    "weight": 3 if cnt >= 3 else 2,
                }
            )
    return recurring


def _apply_recency_moving_average(
    tags: list[dict[str, Any]],
    liked: list[dict[str, Any]],
    is_series: bool = False,
) -> list[dict[str, Any]]:
    """
    直近20件 (recent) と 21〜65件前 (older) などの出現頻度に基づき、
    タグの重み (1〜5) に移動平均的な時間減衰・トレンド強化・汎用語抑制を適用する。
    """
    if not tags or not liked:
        return tags

    recent_items = liked[-20:]
    older_items = liked[-65:-20]
    old_all_items = liked[:-20]

    def _to_text(x: dict[str, Any]) -> str:
        raw = (
            f"{x.get('title', '')}"
            if is_series
            else f"{x.get('title', '')} {x.get('description', '')}"
        )
        return unicodedata.normalize("NFKC", raw).lower()

    recent_texts = [_to_text(x) for x in recent_items]
    older_texts = [_to_text(x) for x in older_items]
    old_all_texts = [_to_text(x) for x in old_all_items]
    all_liked_texts = [_to_text(x) for x in liked]

    # 末尾『選』の正規化 + 大文字小文字を無視した重複統合
    seen: dict[str, dict[str, Any]] = {}
    for item in tags:
        raw_name = str(item.get("name") or "").strip()
        if not raw_name:
            continue
        name = _strip_encore_suffix(raw_name) if is_series else raw_name
        canon = unicodedata.normalize("NFKC", name).lower()
        w = max(1, min(5, int(item.get("weight", 2))))
        if canon not in seen or w > seen[canon]["weight"]:
            seen[canon] = {"name": name, "weight": w}

    norm_corpus: list[str] = []
    n_corpus = 0
    if not is_series:
        corpus_texts = _load_cached_corpus_texts()
        norm_corpus = [unicodedata.normalize("NFKC", ct).lower() for ct in corpus_texts]
        n_corpus = len(norm_corpus)

    scored: list[tuple[int, int, int, int, dict[str, Any]]] = []
    for item in seen.values():
        name = item["name"]
        low = unicodedata.normalize("NFKC", name).lower().strip()
        stem = re.sub(r"(番組|講座|企画)$", "", low).strip()
        if len(low) < 2:
            continue
        if is_series and (
            low in BROAD_NEGATIVE_STOPWORDS
            or low in GENERIC_POSITIVE_WORDS
            or stem in BROAD_NEGATIVE_STOPWORDS
            or stem in GENERIC_POSITIVE_WORDS
            or "放送大学" in low
        ):
            continue
        keys = [low]
        if len(stem) >= 3 and stem != low:
            keys.append(stem)

        r_hits = sum(1 for txt in recent_texts if any(_keyword_in_text(k, txt) for k in keys))
        o_hits = sum(1 for txt in older_texts if any(_keyword_in_text(k, txt) for k in keys))
        total_old_hits = sum(
            1 for txt in old_all_texts if any(_keyword_in_text(k, txt) for k in keys)
        )
        last_idx = max(
            (idx for idx, txt in enumerate(all_liked_texts) if any(_keyword_in_text(k, txt) for k in keys)),
            default=-1,
        )

        w = int(item.get("weight", 2))
        if r_hits >= 2:
            # 直近20件で複数回選ばれている旬の関心は ★4〜★5 に強化
            w = max(w, 4) if r_hits == 2 else 5
        elif r_hits == 1:
            # 直近20件で1回選ばれている場合、過去通算実績に応じて ★2〜★5 に設定
            if total_old_hits >= 2:
                w = max(4, min(5, w))
            elif total_old_hits == 1:
                w = max(3, min(4, w))
            else:
                w = max(2, min(3, w))
        else:
            # 直近20件で未登場: 21〜65件前にも無ければ自然消滅、あれば時間減衰
            if o_hits == 0:
                continue
            elif o_hits >= 2:
                w = min(w, 3)
            else:
                w = 2

        if not is_series:
            # 1語だけの汎用一般名詞は重み上限を ★2 に制限
            if low in GENERIC_POSITIVE_WORDS or stem in GENERIC_POSITIVE_WORDS:
                w = min(w, 2)
            # コーパス DF 閾値により広すぎる一般語を抑制
            if n_corpus >= 50:
                df_count = sum(
                    1 for ct in norm_corpus if any(_keyword_in_text(k, ct) for k in keys)
                )
                df_ratio = df_count / n_corpus
                if df_ratio >= 0.018:
                    w = min(w, 1)
                elif df_ratio >= 0.008:
                    w = min(w, 2)

        w = max(1, min(5, w))
        scored.append((w, r_hits, o_hits, last_idx, {"name": name, "weight": w}))

    scored.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)
    limit = 16
    return [t[4] for t in scored[:limit]]


def format_weighted_tags(items: list[Any] | None) -> str:
    norm = normalize_weighted_list(items)
    return ", ".join(f"{x['name']}(★{x['weight']})" for x in norm)


# BS/CSの代表的な有料チャンネル判定用キーワード（NFKC正規化・小文字化後に channel 名で部分一致判定）
# ※無料の「BS10」は残し、有料の「BS10プレミアム」のみ除外する
PAID_CHANNEL_KEYWORDS: tuple[str, ...] = (
    "wowow",
    "j:com",
    "jcom",
    "bs10プレミアム",
    "スターチャンネル",
    "日本映画専門",
    "ディズニー",
    "アニマックス",
    "釣りビジョン",
    "j sports",
    "jsports",
    "グリーンチャンネル",
    "衛星劇場",
    "東映チャンネル",
    "キッズステーション",
    "フジテレビone",
    "フジテレビtwo",
    "フジテレビnext",
    "tbsチャンネル",
    "日テレプラス",
    "テレ朝チャンネル",
    "スカパー",
)


_NEW_PROG_RE = re.compile(
    r"🈖|\[新\]|(?:第1[話回]|#1(?:\D|$)|＃1(?:\D|$)|[（(]1[)）]|新番組|新シリーズ|初回SP|初回スペシャル)"
)


def is_new_program(prog: dict[str, Any]) -> bool:
    """新番組・初回放送かどうかを判定する（キャッシュ内の is_new フラグ＋タイトル/概要パターン）。"""
    if prog.get("is_new"):
        return True
    text = f"{prog.get('title', '')} {prog.get('description', '')}"
    return bool(_NEW_PROG_RE.search(text))


SHOPPING_KEYWORDS: tuple[str, ...] = (
    "ショッピング",
    "ショップジャパン",
    "通販",
    "テレショップ",
    "お買物情報",
    "ものスタ",
    "ダイレクトテレショップ",
    "ジャパネット",
)


def is_paid_channel(channel_name: str) -> bool:
    if not channel_name:
        return False
    norm_ch = unicodedata.normalize("NFKC", channel_name).strip().lower()
    return any(pk in norm_ch for pk in PAID_CHANNEL_KEYWORDS)


def collect_disliked_pids(config: dict[str, Any]) -> set[str]:
    """
    disliked 履歴から有効な pid 集合を抽出する。
    liked にも含まれる枠（午後ロー等のオムニバス枠）は誤除外を防ぐため対象外とする。
    """
    liked_pids = {
        normalize_program_id(item.get("pid"))
        for item in (config.get("liked") or [])
        if normalize_program_id(item.get("pid"))
    }
    disliked_pids = {
        normalize_program_id(item.get("pid"))
        for item in (config.get("disliked") or [])
        if normalize_program_id(item.get("pid"))
    }
    return disliked_pids - liked_pids


def filter_unseen(
    programs: list[dict[str, Any]],
    seen_ids: list[str],
    exclude_keywords: list[str] | None = None,
    exclude_paid_channels: bool = True,
    evaluated_titles: set[str] | None = None,
    disliked_titles: set[str] | None = None,
    disliked_pids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    評価済み番組 (seen_ids および evaluated_titles の完全一致別枠放送)、
    過去に Dislike したシリーズ（pid / シリーズ名）の別枠・別話数、有料チャンネル、
    除外キーワード、および同一番組（同一 pid / 同一シリーズ）の重複（本編・長尺枠1件に統合）をフィルタする。
    """
    seen_set = set(seen_ids)
    ev_titles = {
        unicodedata.normalize("NFKC", t).strip().lower()
        for t in (evaluated_titles or set())
        if t and t.strip()
    }
    disliked_series_keys = {
        normalize_series_key(t)
        for t in (disliked_titles or set())
        if t and len(normalize_series_key(t)) >= 3
    }
    disliked_pid_set = {
        normalize_program_id(p)
        for p in (disliked_pids or set())
        if normalize_program_id(p)
    }
    ex_words = [
        unicodedata.normalize("NFKC", kw).strip().lower()
        for kw in (exclude_keywords or [])
        if kw and kw.strip()
    ]
    filtered: list[dict[str, Any]] = []
    seen_pid_idx: dict[str, int] = {}
    seen_series_in_batch: set[str] = set()

    for p in programs:
        if p.get("id") in seen_set:
            continue
        raw_t = p.get("title", "")
        norm_title = unicodedata.normalize("NFKC", raw_t).strip().lower()
        if norm_title and norm_title in ev_titles:
            continue

        pid = normalize_program_id(p.get("pid"))
        if pid and pid in disliked_pid_set:
            continue

        s_key = normalize_series_key(raw_t)
        if s_key and s_key in disliked_series_keys:
            continue

        ch = p.get("channel", "")
        if exclude_paid_channels and is_paid_channel(ch):
            continue
        title_desc = f"{raw_t} {p.get('description', '')}"
        if any(sk in title_desc for sk in SHOPPING_KEYWORDS):
            continue
        if ex_words:
            haystack = unicodedata.normalize(
                "NFKC",
                f"{ch} {raw_t} {p.get('description', '')}",
            ).lower()
            if any(ew in haystack for ew in ex_words):
                continue

        if pid and pid in seen_pid_idx:
            prev_idx = seen_pid_idx[pid]
            if int(p.get("duration") or 0) > int(filtered[prev_idx].get("duration") or 0):
                filtered[prev_idx] = p
                if s_key:
                    seen_series_in_batch.add(s_key)
            continue
        if s_key and s_key in seen_series_in_batch:
            continue

        if pid:
            seen_pid_idx[pid] = len(filtered)
        if s_key:
            seen_series_in_batch.add(s_key)
        filtered.append(p)
    return filtered


def extract_keyword_matches(
    programs: list[dict[str, Any]], keywords: list[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Stage 1: config.json の keywords が title または description に部分一致する番組を
    最優先枠 ([KEYWORD MATCH]) として抽出する。
    """
    active_keywords = [k.strip() for k in keywords if k and k.strip()]
    if not active_keywords:
        return [], list(programs)

    matched: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []

    for prog in programs:
        haystack = f"{prog.get('title', '')} {prog.get('description', '')}".lower()
        hit_words = [kw for kw in active_keywords if _keyword_in_text(kw, haystack)]
        if hit_words:
            enriched = dict(prog)
            enriched["match_type"] = "KEYWORD"
            enriched["score"] = 5
            enriched["reason"] = f"[KEYWORD MATCH] キーワード「{', '.join(hit_words)}」に一致"
            matched.append(enriched)
        else:
            remaining.append(prog)

    return matched, remaining


def _build_scoring_prompt(
    candidates: list[dict[str, Any]],
    config: dict[str, Any],
    top_k: int = 25,
) -> str:
    profile_summary = (config.get("profile_summary") or "").strip()
    favorite_series = normalize_weighted_list(config.get("favorite_series"))
    positive_tags = normalize_weighted_list(config.get("positive_tags"))
    negative_tags = sanitize_negative_tags(
        config.get("negative_tags"),
        liked=config.get("liked"),
        disliked=config.get("disliked"),
        candidates=candidates,
    )
    # タグ蓄積がある場合は直近10件のみ、まだない場合は直近20件をFew-shot例として渡す（プロンプト軽量化・高速化）
    recent_limit = 10 if positive_tags else 20
    liked = (config.get("liked") or [])[-recent_limit:]
    disliked = (config.get("disliked") or [])[-15:]
    target_genres = config.get("target_genres") or ["documentary", "movie", "hobby"]

    lines: list[str] = [
        "あなたはテレビ番組のパーソナライズ推薦キュレーターです。",
        f"以下の候補番組リストから、ユーザーにとって見る価値が高い上位 {top_k} 件を厳選し（必ず {top_k} 件近く選出すること）、",
        "score (1〜5) と 1行の推薦理由 (reason) を付与してJSONで出力してください。",
        "※重要: `[新番組/初回]` マークが付いた番組は、新しい良質な番組との出会いを広げるため積極的に上位候補としてピックアップし、スコアを優遇すること。",
        f"※探索枠の確保: 既存の関心タグに縛られず新しい関心を発掘するため、上位 {top_k} 件のうち 3〜4 件程度は、[探索枠候補] や [新番組/初回]・[ランキング掲載] の中から、既存タグと無関係でも知的好奇心や企画の独自性が高い番組を意図的に選出して混ぜること。",
        "※注意: 「放送大学」の番組はユーザーの関心テーマに強く合致する場合のみ最大1〜2件までに留め、放送大学ばかりを選ばないこと。",
        "",
        f"## ユーザーの関心ジャンル: {', '.join(target_genres)}",
    ]

    if favorite_series:
        lines.extend(
            [
                "",
                "## 蓄積されたお気に入り番組・シリーズ枠（★1〜5は重要度重み）",
                format_weighted_tags(favorite_series),
            ]
        )

    if positive_tags:
        lines.extend(
            [
                "",
                "## 蓄積された関心キーワード・個別テーマ・人物タグ（★5が最重要、★1は単発関心）",
                format_weighted_tags(positive_tags),
            ]
        )

    if negative_tags:
        lines.extend(
            [
                "",
                "## 蓄積されたマイナス評価要素タグ（★に応じて減点。ただしお気に入り枠や強い関心テーマが上回る場合は推薦可）",
                format_weighted_tags(negative_tags),
            ]
        )

    if profile_summary:
        lines.extend(
            [
                "",
                "## ユーザーの好みの全体傾向（5箇条）",
                profile_summary,
            ]
        )

    if liked:
        lines.append("")
        lines.append("## 過去に「見たい (Positive)」と評価した番組履歴（直近最大30件）")
        for item in liked:
            lines.append(
                f"- [{item.get('genre', '')}] {item.get('title', '')}: {item.get('description', '')}"
            )
    else:
        lines.append("")
        lines.append(
            "※まだ「見たい」履歴が少ないため、対象ジャンル（ドキュメンタリー・映画・趣味/教養など）の中から、"
            "テーマの独自性・知的好奇心・作品性の高い良質な番組を優先して推薦してください。"
            "通販番組・単なる番宣・定時ニュース・講義の単調な羅列は除外してください。"
        )

    if disliked:
        lines.append("")
        lines.append("## 過去に「好みと違う (Negative)」と評価した番組履歴（直近最大15件）")
        lines.append(
            "※これらは個別番組の不採用シグナル。同じシリーズや、具体的な企画・出演者・題材が共通する候補のみ減点し、"
            "ジャンルや番組タイプ（ドラマ・バラエティ・ニュース等）全体を避ける根拠にはしないこと。"
        )
        for item in disliked:
            lines.append(
                f"- [{item.get('genre', '')}] {item.get('title', '')}: {item.get('description', '')}"
            )

    lines.append("")
    lines.append("## 候補番組リスト")
    for c in candidates:
        if c.get("_explore_tag"):
            explore_badge = f"[探索枠候補: {c['_explore_tag']}←{'×'.join(c.get('_explore_from') or [])}] "
        else:
            explore_badge = "[探索枠候補] " if c.get("_is_explore") else ""
        new_badge = "[新番組/初回] " if is_new_program(c) else ""
        rank_badge = "[ランキング掲載] " if c.get("is_ranked") else ""
        desc = (c.get("description") or "")[:120]
        lines.append(
            f"- ID: {c['id']} | {explore_badge}{new_badge}{rank_badge}[{c.get('genre', '')}] "
            f"{c.get('title', '')} ({c.get('datetime', '')} / {c.get('channel', '')}) "
            f"| 概要: {desc}"
        )

    return "\n".join(lines)


def _char_bigrams(text: str) -> Counter[str]:
    cleaned = "".join(c for c in text.lower() if not c.isspace())
    if len(cleaned) < 2:
        return Counter([cleaned]) if cleaned else Counter()
    return Counter(cleaned[i : i + 2] for i in range(len(cleaned) - 1))


def _apply_channel_cap(
    items: list[dict[str, Any]],
    limit: int,
    ouj_max: int = 2,
    default_ch_max: int = 5,
) -> list[dict[str, Any]]:
    """
    特定チャンネル（特に講義枠が大量にある『放送大学』など）が推薦枠を独占しないよう、
    放送局ごとの上限件数キャップを適用して上位 limit 件を返す。
    """
    selected: list[dict[str, Any]] = []
    ch_counts: Counter[str] = Counter()
    for item in items:
        ch = item.get("channel") or ""
        is_ouj = "放送大学" in ch
        cap = ouj_max if is_ouj else default_ch_max
        key = "放送大学" if is_ouj else ch
        if key and ch_counts[key] >= cap:
            continue
        ch_counts[key] += 1
        selected.append(item)
        if len(selected) >= limit:
            break
    return selected


# 探索タグと番組の類似度 z 値（候補全体でタグごとに標準化）がこれ未満なら誘導枠に採らない。
# 5日分281組をLLMで関連判定した結果、z 3.0〜3.25 は無関係が63%、3.25以上は約37%で、それ以上に上げても改善しなかった
EXPLORE_Z_MIN = 3.25


def _select_guided_explore(
    candidates: list[dict[str, Any]],
    explore_tags: list[dict[str, Any]],
    eligible: list[dict[str, Any]],
    quota: int,
) -> list[dict[str, Any]]:
    """
    探索タグごとに、埋め込み類似度の z 値が最も高い探索候補を順番に1件ずつ拾う（未検証のタグを優先）。
    埋め込みが使えない場合は空リストを返し、従来の探索枠だけになる。
    """
    if quota <= 0 or not explore_tags or not eligible:
        return []
    import embedder

    docs = embedder.embed(
        [f"{c.get('title', '')} {c.get('description', '')}" for c in candidates], "doc"
    )
    queries = embedder.embed(
        [f"{t['name']}。{t.get('desc', '')}" for t in explore_tags], "query"
    )
    if docs is None or queries is None:
        return []
    sim = queries @ docs.T
    z = (sim - sim.mean(axis=1, keepdims=True)) / (sim.std(axis=1, keepdims=True) + 1e-9)

    col_of = {c["id"]: j for j, c in enumerate(candidates)}
    order = sorted(
        range(len(explore_tags)),
        key=lambda i: (explore_tags[i].get("shown", 0), -explore_tags[i].get("liked", 0)),
    )
    queues: dict[int, list[tuple[float, dict[str, Any]]]] = {}
    for i in order:
        row = [(float(z[i, col_of[e["id"]]]), e) for e in eligible]
        queues[i] = sorted(
            [(zv, e) for zv, e in row if zv >= EXPLORE_Z_MIN], key=lambda x: x[0], reverse=True
        )

    picked: list[dict[str, Any]] = []
    picked_ids: set[str] = set()
    while len(picked) < quota:
        added = False
        for i in order:
            q = queues[i]
            while q and q[0][1]["id"] in picked_ids:
                q.pop(0)
            if not q:
                continue
            zv, item = q.pop(0)
            item["_is_explore"] = True
            item["_explore_tag"] = explore_tags[i]["name"]
            item["_explore_from"] = list(explore_tags[i].get("from") or [])
            item["_explore_z"] = round(zv, 2)
            picked.append(item)
            picked_ids.add(item["id"])
            added = True
            if len(picked) >= quota:
                break
        if not added:
            break
    return picked


def rank_candidates_locally(
    candidates: list[dict[str, Any]],
    config: dict[str, Any],
    limit: int = 35,
    explore_only: bool = False,
) -> list[dict[str, Any]]:
    """
    文字バイグラム TF-IDF ベクトル類似度（個別Liked番組とのMaxSim）＋ 重み付き蓄積タグ・シリーズ照合により、
    1,000件規模の候補から約0.03秒で上位候補に高速一次選別する（放送大学などの同一局独占も抑制）。
    """
    fav_series = [
        x for x in normalize_weighted_list(config.get("favorite_series")) if len(x["name"]) >= 2
    ]
    pos_tags = [
        x for x in normalize_weighted_list(config.get("positive_tags")) if len(x["name"]) >= 2
    ]
    neg_tags = [
        x
        for x in sanitize_negative_tags(
            config.get("negative_tags"),
            liked=config.get("liked"),
            disliked=config.get("disliked"),
            candidates=candidates,
        )
        if len(x["name"]) >= 2
    ]
    liked: list[dict[str, Any]] = config.get("liked") or []
    disliked: list[dict[str, Any]] = config.get("disliked") or []
    explore_tags: list[dict[str, Any]] = config.get("explore_tags") or []

    # IDF 計算（全候補＋履歴から高速算出）
    n_docs = max(1, len(candidates) + len(liked))
    df_counts: Counter[str] = Counter()
    doc_vecs: list[Counter[str]] = []
    for c in candidates:
        vec = _char_bigrams(f"{c.get('title', '')} {c.get('description', '')}")
        doc_vecs.append(vec)
        for bg in vec.keys():
            df_counts[bg] += 1

    # ジャンル親和度は liked のみから算出（時間減衰付き）。
    # disliked は個別番組のシグナルとして TF-IDF 類似度・negative_tags でのみ扱い、ジャンルには一般化しない
    pos_genre_weights: Counter[str] = Counter()

    total_liked = len(liked)
    liked_vecs: list[tuple[str, Counter[str], float]] = []
    for i, item in enumerate(liked):
        l_title = item.get("title", "")
        vec = _char_bigrams(f"{l_title} {item.get('description', '')}")
        dist_from_newest = total_liked - 1 - i
        recency_factor = (
            1.0
            if dist_from_newest < 20
            else (0.85 if dist_from_newest < 50 else 0.70)
        )
        liked_vecs.append((l_title, vec, recency_factor))
        for bg in vec.keys():
            df_counts[bg] += 1
        for tok in re.split(r"[／・/]", item.get("genre") or ""):
            t = tok.strip()
            if t:
                pos_genre_weights[t] += recency_factor

    disliked_vecs: list[Counter[str]] = [
        _char_bigrams(f"{item.get('title', '')} {item.get('description', '')}")
        for item in disliked
    ]

    def _genre_affinity(genre_str: str) -> float:
        toks = [t.strip() for t in re.split(r"[／・/]", genre_str or "") if t.strip()]
        if not toks:
            return 0.0
        vals = [pos_genre_weights[t] / (pos_genre_weights[t] + 4.0) for t in toks]
        return sum(vals) / len(vals)

    idf: dict[str, float] = {
        bg: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
        for bg, df in df_counts.items()
    }

    def _to_unit_tfidf(v: Counter[str]) -> dict[str, float]:
        if not v:
            return {}
        weighted = {k: cnt * idf.get(k, 1.0) for k, cnt in v.items()}
        norm = math.sqrt(sum(val * val for val in weighted.values()))
        if norm == 0.0:
            return {}
        return {k: val / norm for k, val in weighted.items()}

    unit_liked = [
        (title, _to_unit_tfidf(vec), recency_factor)
        for title, vec, recency_factor in liked_vecs
    ]
    unit_disliked = [_to_unit_tfidf(vec) for vec in disliked_vecs]

    def _dot(u1: dict[str, float], u2: dict[str, float]) -> float:
        if not u1 or not u2:
            return 0.0
        if len(u1) > len(u2):
            u1, u2 = u2, u1
        return sum(val * u2[k] for k, val in u1.items() if k in u2)

    def _pos_tag_matches(tag_name: str, hay_text: str) -> bool:
        if _keyword_in_text(tag_name, hay_text):
            return True
        stem = re.sub(r"(番組|講座|企画)$", "", tag_name.strip()).strip()
        if len(stem) >= 3 and _keyword_in_text(stem, hay_text):
            return True
        return False

    def _neg_tag_matches(tag_name: str, hay_text: str) -> bool:
        # NGタグは語幹切り詰め（「韓国ドラマ」→「韓国」など）を行わず境界付きで照合する
        return _keyword_in_text(tag_name, hay_text)

    scored_items: list[tuple[float, dict[str, Any]]] = []
    explore_pool: list[tuple[float, dict[str, Any]]] = []
    # 探索タグ誘導枠の候補。dislike 履歴との類似は「liked より近い」ではなく「どれにも似ていない」で判定する
    # （dislike が多いと大半の番組が liked より dislike にわずかに近くなり、explore_pool が十数件まで痩せるため）
    guided_pool: list[dict[str, Any]] = []
    for idx, c in enumerate(candidates):
        title_desc_hay = f"{c.get('title', '')} {c.get('description', '')}".lower()
        hay = f"{title_desc_hay} {c.get('genre', '')}".lower()
        ch = c.get("channel") or ""

        # 学習された negative_tags（事前精製済み）に合致した場合は緩やかに減点し、合計上限 (1.0) を設ける
        neg_hits = [nt for nt in neg_tags if _neg_tag_matches(nt["name"], hay)]
        neg_tag_penalty = min(1.0, sum(nt["weight"] * 0.25 for nt in neg_hits))

        u_doc = _to_unit_tfidf(doc_vecs[idx])

        # 個別Liked番組との最大類似度 (MaxSim・時間減衰付き) と最も似た過去番組名を取得
        # ※放送大学同士の定型文（「第○回」「放送大学」）だけで類似度が跳ねないよう、放送大学はタグ一致を重視
        best_sim = 0.0
        best_liked_title = ""
        for l_title, u_l, recency_factor in unit_liked:
            sim = _dot(u_doc, u_l) * recency_factor
            if sim > best_sim:
                best_sim = sim
                best_liked_title = l_title

        max_neg_sim = max((_dot(u_doc, u_d) for u_d in unit_disliked), default=0.0)

        title_only = c.get("title") or ""
        series_hits = [s for s in fav_series if _keyword_in_text(s["name"], title_only)]
        tag_hits = [t for t in pos_tags if _pos_tag_matches(t["name"], hay)]

        series_boost = max((s["weight"] * 0.9 for s in series_hits), default=0.0)
        tag_boost = min(5.0, sum(t["weight"] * 0.55 for t in tag_hits))

        # 放送大学は具体的な関心タグにヒットしていない場合、スコアを少し抑える
        ouj_penalty = 0.8 if ("放送大学" in ch and not tag_hits) else 0.0
        # liked 履歴から動的に計算されたジャンル親和度（0〜1）
        genre_affinity = _genre_affinity(c.get("genre") or "")
        is_new = is_new_program(c)
        # 新番組ボーナスは強いNGタグに該当しない番組に対して加算
        new_boost = 0.95 if (is_new and "放送大学" not in ch and neg_tag_penalty < 0.75) else 0.0

        total_score = (
            best_sim * 7.5
            - max_neg_sim * 5.0
            - neg_tag_penalty
            - ouj_penalty
            + genre_affinity * 1.2
            + series_boost
            + tag_boost
            + new_boost
            + (0.25 if c.get("is_ranked") else 0.0)
            + (0.15 if len(c.get("description") or "") >= 50 else 0.0)
        )

        enriched = dict(c)
        enriched["is_new"] = is_new
        enriched["_local_score"] = round(total_score, 3)
        enriched["_series_hits"] = [s["name"] for s in series_hits]
        enriched["_tag_hits"] = [f"{t['name']}(★{t['weight']})" for t in tag_hits]
        enriched["_best_liked_title"] = best_liked_title if best_sim >= 0.14 else ""
        scored_items.append((total_score, enriched))

        explore_ok = (
            not series_hits and not tag_hits and neg_tag_penalty == 0 and "放送大学" not in ch
        )
        if explore_ok and max_neg_sim < 0.14:
            guided_pool.append(enriched)
        if explore_ok and best_sim >= max_neg_sim:
            desc_str = c.get("description") or ""
            explore_score = (
                genre_affinity * 1.5
                + (best_sim - max_neg_sim) * 3.0
                + (1.0 if is_new else 0.0)
                + (0.8 if c.get("is_ranked") else 0.0)
                + min(0.5, len(desc_str) / 150.0)
            )
            explore_pool.append((explore_score, enriched))

    if explore_only:
        # 探索専用モードでは、評価済み番組の別回・別曜日（類似度が高いもの）も新規開拓とみなさない
        explore_pool.sort(key=lambda x: x[0], reverse=True)
        fresh = [item for _es, item in explore_pool if not item["_best_liked_title"]]
        # 探索枠の半分は探索タグに近い番組で埋め、残りは従来順
        guided = _select_guided_explore(
            candidates,
            explore_tags,
            [item for item in guided_pool if not item["_best_liked_title"]],
            math.ceil(limit / 2),
        )
        guided_ids = {item["id"] for item in guided}
        fresh = guided + [item for item in fresh if item["id"] not in guided_ids]
        for item in fresh:
            item["_is_explore"] = True
        return _apply_channel_cap(fresh, limit=limit, default_ch_max=4)

    scored_items.sort(key=lambda x: x[0], reverse=True)
    ordered_all = [item for _s, item in scored_items]

    # 通常枠（約82%）＋探索枠（約18%：既存タグに縛られない新番組・ランキング注目番組）を確保
    main_limit = max(1, int(limit * 0.82))
    main_selected = _apply_channel_cap(
        ordered_all, limit=main_limit, ouj_max=2, default_ch_max=7
    )
    selected_ids = {item["id"] for item in main_selected}
    explore_needed = max(0, limit - len(main_selected))

    explore_selected: list[dict[str, Any]] = []
    if explore_needed > 0 and explore_pool:
        explore_pool.sort(key=lambda x: x[0], reverse=True)
        # 探索枠の半分は探索タグに近い番組で埋め、残りは従来順
        explore_selected = _select_guided_explore(
            candidates,
            explore_tags,
            [item for item in guided_pool if item["id"] not in selected_ids],
            math.ceil(explore_needed / 2),
        )
        selected_ids.update(item["id"] for item in explore_selected)
        for _es, item in explore_pool:
            if len(explore_selected) >= explore_needed:
                break
            if item["id"] in selected_ids:
                continue
            item["_is_explore"] = True
            explore_selected.append(item)
            selected_ids.add(item["id"])

    combined = main_selected + explore_selected
    if len(combined) < limit:
        for item in ordered_all:
            if item["id"] not in selected_ids:
                combined.append(item)
                selected_ids.add(item["id"])
                if len(combined) >= limit:
                    break
    return combined


def score_with_llm(
    candidates: list[dict[str, Any]],
    config: dict[str, Any],
    top_k: int = 25,
) -> list[dict[str, Any]]:
    """
    Stage 2: ローカルTF-IDF＋タグ照合で上位候補に高速一次選別した上で、
    Gemini Structured Outputs で上位 top_k 件をピックアップしてスコアリングする。
    """
    if not candidates:
        return []

    _load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "環境変数 GEMINI_API_KEY が設定されていません。"
            "`.env` ファイルの `GEMINI_API_KEY=` にキーを記入して再実行してください。"
        )

    # ローカルTF-IDF＋タグ照合で上位候補（表示件数の約1.8倍、最低45件）に一次選別（0.03秒）してからLLMに渡す
    pool_size = max(45, int(top_k * 1.8))
    sorted_candidates = rank_candidates_locally(candidates, config, limit=pool_size)

    prompt = _build_scoring_prompt(sorted_candidates, config, top_k=top_k)

    client = genai.Client(api_key=api_key)
    response = _generate_structured(
        client,
        prompt=prompt,
        schema=RecommendationResponse,
        temperature=0.3,
    )

    parsed = RecommendationResponse.model_validate_json(response.text)
    by_id = {c["id"]: c for c in sorted_candidates}

    results: list[dict[str, Any]] = []
    seen_rec_ids: set[str] = set()
    for rec in parsed.recommendations:
        orig = by_id.get(rec.id)
        if not orig or rec.id in seen_rec_ids:
            continue
        seen_rec_ids.add(rec.id)
        enriched = dict(orig)
        enriched["match_type"] = "LLM"
        enriched["score"] = rec.score
        enriched["reason"] = rec.reason
        results.append(enriched)

    # もしLLMが top_k より少ない件数しか返さなかった場合、ローカル一次選別の上位で補完して件数を満たす
    if len(results) < top_k:
        for fallback_item in score_fallback_local(sorted_candidates, config, top_k=top_k):
            if fallback_item["id"] not in seen_rec_ids:
                seen_rec_ids.add(fallback_item["id"])
                results.append(fallback_item)
                if len(results) >= top_k:
                    break

    results.sort(key=lambda x: x.get("score", 0), reverse=True)
    return _apply_channel_cap(results, limit=top_k, ouj_max=2, default_ch_max=6)


def score_fallback_local(
    candidates: list[dict[str, Any]],
    config: dict[str, Any],
    top_k: int = 15,
    explore_only: bool = False,
) -> list[dict[str, Any]]:
    """
    ローカルTF-IDFベクトル類似度＋蓄積タグ・シリーズ一致による高速スコアリング（--fast / --explore モードやAPI上限時用）。
    """
    ranked_local = rank_candidates_locally(
        candidates, config, limit=top_k, explore_only=explore_only
    )
    results: list[dict[str, Any]] = []
    for idx, c in enumerate(ranked_local):
        reasons: list[str] = []
        if c.get("_explore_tag"):
            reasons.append(
                f"🔭 探索枠「{c['_explore_tag']}」（{'×'.join(c.get('_explore_from') or [])} から）"
            )
        elif c.get("_is_explore"):
            reasons.append("🔭 探索枠（新規開拓）")
        if is_new_program(c):
            reasons.append("新番組・初回放送")
        if c.get("_series_hits"):
            reasons.append(f"お気に入り枠「{', '.join(c['_series_hits'][:2])}」")
        if c.get("_tag_hits"):
            reasons.append(f"関心タグ「{', '.join(c['_tag_hits'][:3])}」")
        if c.get("_best_liked_title"):
            reasons.append(f"履歴「{c['_best_liked_title'][:18]}…」に類似")
        if c.get("is_ranked"):
            reasons.append("ランキング注目")
        if not reasons:
            reasons.append("過去の視聴履歴と内容が類似（TF-IDFベクトル選別）")

        score = 5 if idx < 5 else (4 if idx < 12 else 3)
        enriched = dict(c)
        enriched["match_type"] = "LOCAL_VEC"
        enriched["score"] = score
        enriched["reason"] = " / ".join(reasons)
        results.append(enriched)
    return results


def recommend_programs(
    programs: list[dict[str, Any]],
    config: dict[str, Any],
    top_k: int = 25,
) -> list[dict[str, Any]]:
    """未評価かつ有料局・除外キーワード外の番組から Stage 1 (キーワード一致) + Stage 2 (LLM推薦) を結合して返す。"""
    evaluated_titles = {
        item.get("title", "")
        for item in (config.get("liked") or []) + (config.get("disliked") or [])
        if item.get("title")
    }
    disliked_titles = {
        item.get("title", "")
        for item in (config.get("disliked") or [])
        if item.get("title")
    }
    disliked_pids = collect_disliked_pids(config)
    unseen = filter_unseen(
        programs,
        config.get("seen_ids", []),
        config.get("exclude_keywords", []),
        exclude_paid_channels=bool(config.get("exclude_paid_channels", True)),
        evaluated_titles=evaluated_titles,
        disliked_titles=disliked_titles,
        disliked_pids=disliked_pids,
    )
    kw_matches, remaining = extract_keyword_matches(unseen, config.get("keywords", []))
    llm_matches = score_with_llm(remaining, config, top_k=top_k)
    return kw_matches + llm_matches


def merge_explore_tags(
    existing: list[dict[str, Any]] | None,
    generated: list[dict[str, Any]],
    positive_tags: list[dict[str, Any]],
    favorite_series: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    既存の探索タグ（表示・評価カウンタ付き）に新規生成分を足す。
    3回以上 × されて一度も 〇 されていないタグと、関心タグ・お気に入り枠へ昇格したタグは外す。
    （誘導枠の番組は3件に1件ほどタグと無関係なので、× 2回ではタグ自体が外れとは言えない）
    """
    promoted = {
        str(t.get("name", "")).strip().lower() for t in list(positive_tags) + list(favorite_series)
    }
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for t in existing or []:
        key = str(t.get("name", "")).strip().lower()
        if not key or key in seen or key in promoted:
            continue
        if t.get("disliked", 0) >= 3 and t.get("liked", 0) == 0:
            continue
        seen.add(key)
        merged.append(t)
    for g in generated:
        key = str(g.get("name", "")).strip().lower()
        if not key or key in seen or key in promoted:
            continue
        seen.add(key)
        merged.append(
            {
                "name": g["name"].strip(),
                "desc": g.get("desc", ""),
                "from": list(g.get("from_tags") or g.get("from") or []),
                "shown": 0,
                "liked": 0,
                "disliked": 0,
            }
        )
    return merged


def record_explore_feedback(config: dict[str, Any], tag_name: str, choice: str) -> None:
    """探索枠で表示した番組への評価を、その探索タグのカウンタに加算する。"""
    for t in config.get("explore_tags") or []:
        if t.get("name") != tag_name:
            continue
        t["shown"] = t.get("shown", 0) + 1
        if choice in ("like", "record"):
            t["liked"] = t.get("liked", 0) + 1
        elif choice == "dislike":
            t["disliked"] = t.get("disliked", 0) + 1
        return


def summarize_profile(config: dict[str, Any]) -> dict[str, Any]:
    """
    蓄積された liked / disliked と現在のタグ群から、
    1) 全体傾向の5箇条 (profile_summary)
    2) 重み付き(1〜5)の具体タグ群 (favorite_series, positive_tags, negative_tags)
    を再評価・統合（頻出要素の重み強化、否定された要素の減衰・整理）して返す。
    """
    liked = config.get("liked") or []
    disliked = config.get("disliked") or []
    if not liked and not disliked:
        raise ValueError("liked / disliked の履歴がまだありません。まずは番組を選択して履歴を蓄積してください。")

    _load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("`.env` または環境変数に GEMINI_API_KEY が設定されていません。")

    existing_explore = "、".join(t.get("name", "") for t in config.get("explore_tags") or [])
    recent_liked = liked[-20:]
    older_liked = liked[-65:-20]
    recent_disliked = disliked[-20:]
    older_disliked = disliked[-65:-20]

    lines = [
        "以下はユーザーが過去に「見たい (Liked)」または「好みと違う (Disliked)」と分類したテレビ番組の履歴です。",
        "過去の固定観念に縛られず、**直近の関心トレンドを最重視しつつ、新陳代謝（強化・減衰・入れ替え）** を行って以下の1〜4をゼロから再抽出し、5の探索タグを新しく提案してください：",
        "",
        "1. five_rules: 『見たい』履歴から読み取れる好みの全体傾向（5箇条）",
        "   - ※絶対禁止: 『〜は避ける』『〜よりも〜を重視』のような、ジャンルや番組タイプを否定・回避するルールを書かないこと。『好みと違う』は個別番組のシグナルであり、negative_tags でのみ扱う。",
        "2. favorite_series: 『見たい』に含まれる番組のシリーズ名・枠名と重み(1〜5)。",
        "   - ※絶対禁止: 一般ジャンル名や汎用的な一般名詞を favorite_series に入れてはいけない（必ず履歴中の固有番組シリーズ名にすること）。",
        "   - 直近20件で複数回選ばれている定番シリーズは weight=4〜5、直近で選ばれていない古いシリーズは重みを下げ（weight=1〜3）自然減衰させること。",
        "   - ※注意: 『放送大学』の個別講義名はシリーズ枠ではないため favorite_series には入れず、positive_tags 側でテーマとして扱うこと。",
        "   - 『好みと違う (Disliked)』に後から入ったシリーズは削除または減衰させること。",
        "3. positive_tags: 『見たい』の各番組から読み取れる具体的な関心キーワード・テーマ・人物名・監督名・企画要素と重み(1〜5)。※番組名や説明文と部分一致しやすいよう、余計な接尾語（〜番組、〜企画など）を省いた短いキーワードにすること。",
        "   - ※1語だけの広い一般名詞は避け、履歴のタイトルや概要に実際に登場する具体的なテーマ語・固有名詞・専門用語を抽出すること。",
        "   - **直近20件** に現れる新しい関心テーマや、直近＋過去を通して複数回選ばれている中核テーマは weight=4〜5 に強化する。",
        "   - 過去履歴（21〜65件前）にしか現れない古い要素は重みを抑え（weight=1〜3）、1回だけ選ばれた個別具体的な固有名詞・トピックは weight=1〜2 として残す。",
        "   - 『好みと違う (Disliked)』で否定された要素や、広すぎてノイズになる一般語は整理・除外する。",
        "4. negative_tags: 『好みと違う (Disliked)』に含まれる番組のタイトル・概要・サブジャンルに**実際に登場する**具体的なシリーズ名、サブジャンル名、または特徴的なキーワードと重み(1〜3)。",
        "   - **重要**: 『〜向け』『〜系』のように履歴本文に存在しない架空の合成語を作らず、番組テキストに実在して候補照合できる具体的な語（番組シリーズ名・出演者/枠名・サブジャンル語など）を抽出すること。",
        "   - **絶対禁止**: 大分類ジャンル名や、広すぎる一般名詞を入れてはいけない。",
        "   - **直近20件** の『好みと違う』履歴を最重視し、古い履歴（21〜65件前）にしか現れない要素は重みを減衰させること（重みは原則 weight=1〜2、繰り返し除外されている明確な対象のみ最大3）。",
        "5. explore_tags: 関心を広げるための **新しい** 探索タグを6〜10個。関心タグから1歩だけ離れた隣接概念にすること。",
        "   - **絶対禁止**: 関心タグの言い換え・同義語・下位語（悪い例: 登山→トレッキング）。",
        "   - 次の関係軸からバランスよく選ぶこと: 上位・兄弟概念（登山→地質学）、担い手・場所（寿司→漁師町）、"
        "歴史・由来（コーヒー→植民地貿易）、異分野での現れ方（書道→書体設計）、2つの関心タグの交差（落語×建築→芝居小屋）。",
        "   - 上の例は関係の種類を示すだけなので、例の語そのものは使わず、このユーザーの関心タグから発想すること。",
        "   - from_tags には発想元の関心タグ名を入れる（交差の場合は2つ、それ以外は1つ）。",
        "   - desc は、その概念を扱うテレビ番組がどんな内容になるかを1文で書くこと。",
        "   - negative_tags に当たる要素や、『好みと違う』履歴の題材に該当する探索タグは禁止。",
        f"   - 既存の探索タグと同じものは出さないこと: {existing_explore or '（なし）'}",
        "",
        "## 1. 直近の「見たい (Liked)」履歴（最新最大20件・現在のトレンドとして最重視）",
    ]
    for item in recent_liked:
        lines.append(
            f"- [{item.get('genre', '')}] {item.get('title', '')}: {item.get('description', '')}"
        )

    if older_liked:
        lines.append("")
        lines.append(
            "## 2. 過去の「見たい (Liked)」ベース履歴（21〜65件前・直近で選ばれていない要素は重みを減衰させること）"
        )
        for item in older_liked:
            lines.append(
                f"- [{item.get('genre', '')}] {item.get('title', '')}: {item.get('description', '')}"
            )

    lines.append("")
    lines.append(
        "## 3. 直近の「好みと違う (Disliked)」履歴（最新最大20件・現在の除外トレンドとして重視）"
    )
    for item in recent_disliked:
        lines.append(
            f"- [{item.get('genre', '')}] {item.get('title', '')}: {item.get('description', '')}"
        )

    if older_disliked:
        lines.append("")
        lines.append(
            "## 4. 過去の「好みと違う (Disliked)」ベース履歴（21〜65件前・直近で選ばれていない要素は減衰させること）"
        )
        for item in older_disliked:
            lines.append(
                f"- [{item.get('genre', '')}] {item.get('title', '')}: {item.get('description', '')}"
            )

    client = genai.Client(api_key=api_key)
    response = _generate_structured(
        client,
        prompt="\n".join(lines),
        schema=ProfileSummaryResponse,
        temperature=0.2,
    )
    parsed = ProfileSummaryResponse.model_validate_json(response.text)
    summary_text = "\n".join(
        f"{idx}. {rule}" for idx, rule in enumerate(parsed.five_rules, start=1)
    )
    merged_series_raw = (
        [t.model_dump() for t in parsed.favorite_series]
        + _extract_recurring_series_from_liked(liked)
        + list(config.get("favorite_series") or [])
    )
    fav_series = _apply_recency_moving_average(
        normalize_weighted_list(merged_series_raw),
        liked,
        is_series=True,
    )
    merged_pos_raw = [t.model_dump() for t in parsed.positive_tags] + list(
        config.get("positive_tags") or []
    )
    pos_tags = _apply_recency_moving_average(
        normalize_weighted_list(merged_pos_raw),
        liked,
        is_series=False,
    )
    merged_neg_raw = (
        [t.model_dump() for t in parsed.negative_tags]
        + _extract_recurring_series_from_liked(disliked)
        + list(config.get("negative_tags") or [])
    )
    return {
        "profile_summary": summary_text,
        "favorite_series": fav_series,
        "positive_tags": pos_tags,
        "negative_tags": sanitize_negative_tags(
            merged_neg_raw,
            liked=liked,
            disliked=disliked,
        ),
        "explore_tags": merge_explore_tags(
            config.get("explore_tags"),
            [t.model_dump() for t in parsed.explore_tags],
            pos_tags,
            fav_series,
        ),
    }

"""生成笔记忠实度评测（规则层）：笔记 chunk 的事实断言 vs 转写原文的召回率。

评测对象：LLM 生成的「知识笔记」（knowledge_note_markdown）切成的 chunk，是否忠实
于该视频的原始转写（transcript）。

算法（纯规则，无需 LLM-as-Judge，无需校准）：
1. 对每个笔记 chunk，抽取「可核查的关键词/枚举项」（技术名词、赛道名、专名等）；
2. 在该视频的转写原文里查这些关键词是否出现；
3. 召回率 = 命中词数 / 总词数，作为该 chunk 的「事实覆盖率」。

限制：只覆盖「硬事实」（名词、枚举、专名），不覆盖「同义改写」和「软结论」。
同义改写和软结论需另外用语义方法（LLM）判断，本脚本只做可规则、可复现的第一层。

用法（在仓库根目录）：
    uv run python scripts/eval_note_faithfulness.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from video_sum_infra.db import connect_sqlite
from video_sum_infra.runtime import default_database_url
from video_sum_service.repository import SqliteTaskRepository


# 每类笔记内容里的「可核查关键词」，用于在转写里查存在性。
# 这里以「混子实习攻略」为例抽取技术赛道/面试相关的硬词。
CHECKABLE_KEYWORDS = [
    "算法", "搜广推", "AI 基建", "AI基建", "后端", "前端", "运维", "测试",
    "测开", "Agent", "安全", "黑马点评", "消息队列", "MQ", "Redis", "Redis",
    "MySQL", "缓存", "分布式", "微服务", "秋招", "暑期实习", "春招",
    "海投", "八股", "简历", "竞赛", "实习", "大厂", "offer", "Offer",
]


def _extract_keywords(text: str) -> list[str]:
    """从笔记文本里抽取命中的可核查关键词（去重、保持顺序）。"""
    found: list[str] = []
    seen: set[str] = set()
    for kw in CHECKABLE_KEYWORDS:
        if kw in text and kw not in seen:
            found.append(kw)
            seen.add(kw)
    return found


def _transcript_hits(keywords: list[str], transcript: str) -> tuple[int, list[str]]:
    """返回 (命中数, 命中的关键词列表)。"""
    hits = [kw for kw in keywords if kw in transcript]
    return len(hits), hits


def main() -> int:
    repository = SqliteTaskRepository(connect_sqlite(default_database_url()))
    repository.initialize()

    # 遍历所有视频的笔记 chunk（绕过 list_video_assets 的 is_global_visible 过滤）
    total_hit = 0
    total_kw = 0
    per_chunk: list[dict] = []

    video_ids = [row[0] for row in repository._connection.execute(
        "SELECT video_id FROM video_assets"
    ).fetchall()]

    for video_id in video_ids:
        asset = repository.get_video_asset(video_id)
        if asset is None or asset.latest_result is None:
            continue
        transcript = asset.latest_result.transcript_text
        if not transcript.strip():
            continue

        note = asset.latest_result.knowledge_note_markdown
        if not note.strip():
            continue

        # 把笔记按 markdown 标题切块（复用 index_service 的切分逻辑）
        from video_sum_infra.config import ServiceSettings
        from video_sum_service.knowledge.index_service import KnowledgeIndexService

        svc = KnowledgeIndexService(repository, ServiceSettings(_env_file=None))
        sections = svc._split_markdown_sections(note)

        for title, body in sections:
            chunk_text = f"{title}\n{body}"
            keywords = _extract_keywords(chunk_text)
            if not keywords:
                continue
            hit_count, hit_kws = _transcript_hits(keywords, transcript)
            total_hit += hit_count
            total_kw += len(keywords)
            per_chunk.append(
                {
                    "video": asset.title[:20],
                    "section": title[:24],
                    "hit": hit_count,
                    "total": len(keywords),
                    "missing": [kw for kw in keywords if kw not in hit_kws],
                }
            )

    print("=== 笔记忠实度（规则层：关键词转写召回率）===\n")
    for item in per_chunk:
        bar = "█" * item["hit"] + "░" * (item["total"] - item["hit"])
        print(f"[{bar}] {item['hit']}/{item['total']}  {item['video']} | {item['section']}")
        if item["missing"]:
            print(f"        未在转写命中: {item['missing']}")

    print("\n=== 汇总 ===")
    print(f"总关键词数: {total_kw}")
    print(f"转写命中数: {total_hit}")
    print(f"事实覆盖率（关键词召回率）: {total_hit}/{total_kw} = {total_hit/max(1,total_kw):.3f}")

    # 保存结果
    out_path = Path(__file__).resolve().parent.parent / "docs" / "eval" / "note_faithfulness_result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "total_keywords": total_kw,
                "hit": total_hit,
                "coverage": round(total_hit / max(1, total_kw), 3),
                "per_chunk": per_chunk,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n结果已保存到 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

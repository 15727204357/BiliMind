"""端到端 trace 评测（Langfuse 思想，不依赖 Langfuse 工具）。

按 Langfuse 的四层可观测思想，把一次完整问答拆成四段 span 并记录中间状态，
从而定位"问题出在意图路由 / 检索 / 证据溯源 / 生成 哪一层"。

四层 trace：
  span 1  intent_route    意图路由（content / system / task）
  span 2  retrieval       混合检索（召回 chunk + relevance_score + anchor_seconds）
  span 3  evidence_fuse   证据溯源（来源视频 + 时间戳 + 相关度）
  span 4  generation      生成（最终答案，及证据是否被使用）

用法（仓库根目录）：
    uv run python scripts/eval_trace.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from video_sum_infra.config import ServiceSettings
from video_sum_infra.db import connect_sqlite
from video_sum_infra.runtime import app_data_root, default_database_url
from video_sum_service.knowledge.index_service import KnowledgeIndexService
from video_sum_service.knowledge.rag_service import KnowledgeAgent
from video_sum_service.knowledge.tag_service import TagService
from video_sum_service.repository import SqliteTaskRepository


def _load_settings() -> ServiceSettings:
    settings_path = app_data_root() / "data" / "settings.json"
    stored = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
    base = ServiceSettings(_env_file=None)
    merged = {**base.model_dump(), **stored}
    merged["knowledge_enabled"] = True
    merged["knowledge_embedding_provider"] = "siliconflow"
    merged["siliconflow_embedding_model"] = "BAAI/bge-m3"
    merged["knowledge_embedding_model"] = "BAAI/bge-m3"
    if not merged.get("siliconflow_embedding_api_key"):
        merged["siliconflow_embedding_api_key"] = merged.get("siliconflow_asr_api_key", "")
    merged["knowledge_llm_mode"] = "same_as_main"
    merged["llm_enabled"] = True
    return ServiceSettings.model_validate(merged)


def _build_trace(agent: KnowledgeAgent, query: str, context_limit: int = 5) -> dict:
    """跑一次完整问答，记录四层 span。"""
    run = agent.execute(query, context_limit=context_limit)

    # span 1: 意图路由
    intent_span = {
        "name": "intent_route",
        "output": run.plan.intent,
        "search_query": run.plan.search_query,
    }

    # span 2: 检索
    retrieval_span = {
        "name": "retrieval",
        "chunks": [
            {
                "chunk_id": str(c["chunk_id"]),
                "index_type": str((c["metadata"] or {}).get("index_type", "?")),
                "anchor_label": str((c["metadata"] or {}).get("anchor_label", "")),
                "anchor_seconds": (c["metadata"] or {}).get("anchor_seconds"),
                "relevance_score": float(c["relevance_score"]),
                "snippet": str(c["document"])[:80],
            }
            for c in run.chunks
        ],
    }

    # span 3: 证据溯源
    evidence_span = {
        "name": "evidence_fuse",
        "sources": [
            {
                "video_id": s.video_id,
                "title": s.title,
                "relevance_score": s.relevance_score,
                "timestamp": s.timestamp,
            }
            for s in run.sources
        ],
    }

    # span 4: 生成
    generation_span = {
        "name": "generation",
        "answer": run.answer,
        "used_evidence_count": len(run.sources),
    }

    return {
        "query": query,
        "spans": [intent_span, retrieval_span, evidence_span, generation_span],
    }


def main() -> int:
    settings = _load_settings()
    repository = SqliteTaskRepository(connect_sqlite(default_database_url()))
    repository.initialize()
    index_service = KnowledgeIndexService(repository, settings)
    tag_service = TagService(repository, settings)
    agent = KnowledgeAgent(repository, index_service, settings)

    # 选取有代表性的题目：正样本 + 负样本 + 跨视频
    queries = [
        "本科生在技术方向选择上，视频推荐优先走什么路线？",
        "作者推荐用什么方式租房？",
        "视频里有没有讲怎么做饭、怎么炒股？",
        "这两个视频的核心思想是什么？",
    ]

    traces = []
    print("=== 端到端 trace 评测 ===\n")
    for q in queries:
        trace = _build_trace(agent, q)
        traces.append(trace)

        # 人类可读输出
        print(f"Q: {q}")
        for span in trace["spans"]:
            if span["name"] == "intent_route":
                print(f"  [意图]  → {span['output']}")
            elif span["name"] == "retrieval":
                print(f"  [检索]  → 召回 {len(span['chunks'])} 个 chunk")
                for c in span["chunks"][:3]:
                    sec = c["anchor_seconds"]
                    sec_str = f"{float(sec):.0f}s" if sec not in (None, "", -1, -1.0) else "无"
                    print(f"           · {c['index_type']:14s} {c['anchor_label'][:16]:16s} {sec_str:>6}  相关度={c['relevance_score']:.3f}")
            elif span["name"] == "evidence_fuse":
                print(f"  [溯源]  → {len(span['sources'])} 个来源")
                for s in span["sources"]:
                    print(f"           · {s['title'][:20]:20s} 时间={s['timestamp'] or '无'} 相关度={s['relevance_score']:.3f}")
            elif span["name"] == "generation":
                ans = span["answer"][:60].replace("\n", " ")
                print(f"  [生成]  → {ans}...")
        print()

    # 保存 trace JSON
    out_path = Path(__file__).resolve().parent.parent / "docs" / "eval" / "trace_result.json"
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "trace_count": len(traces),
        "traces": traces,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"trace 已保存到 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

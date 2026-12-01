"""用硅基流动免费 embedding（BAAI/bge-m3）为已完成视频建立知识库检索索引。

背景：早期任务结果已回填 task_results 表，但 knowledge_index 表与 ChromaDB 仍是空的。
本脚本读取 settings.json，在内存中把 embedding provider 覆盖为 siliconflow、
模型覆盖为 BAAI/bge-m3（免费、1024 维），复用现有 ASR key 作为 embedding key，
然后为所有已完成视频调用 index_video 建索引。

用法（在仓库根目录）：
    uv run python scripts/build_knowledge_index.py
"""

from __future__ import annotations

import json
from pathlib import Path

from video_sum_infra.config import ServiceSettings
from video_sum_infra.db import connect_sqlite
from video_sum_infra.runtime import app_data_root, default_database_url
from video_sum_service.knowledge.index_service import KnowledgeIndexService
from video_sum_service.repository import SqliteTaskRepository


def _load_settings() -> ServiceSettings:
    settings_path = app_data_root() / "data" / "settings.json"
    stored: dict = {}
    if settings_path.exists():
        stored = json.loads(settings_path.read_text(encoding="utf-8"))

    base = ServiceSettings(_env_file=None)
    merged = {**base.model_dump(), **stored}

    # 覆盖 embedding 配置：走硅基流动免费 bge-m3，复用现有 ASR key。
    merged["knowledge_enabled"] = True
    merged["knowledge_embedding_provider"] = "siliconflow"
    merged["siliconflow_embedding_model"] = "BAAI/bge-m3"
    merged["knowledge_embedding_model"] = "BAAI/bge-m3"
    if not merged.get("siliconflow_embedding_api_key"):
        # 复用 ASR key（实测同一账户 key 可调 embedding 接口）。
        merged["siliconflow_embedding_api_key"] = merged.get("siliconflow_asr_api_key", "")

    return ServiceSettings.model_validate(merged)


def main() -> int:
    settings = _load_settings()
    if not settings.siliconflow_embedding_api_key:
        print("[error] 未找到可用的硅基流动 embedding key（siliconflow_embedding_api_key 或 ASR key 均为空）")
        return 1

    print(f"embedding provider={settings.knowledge_embedding_provider} "
          f"model={settings.siliconflow_embedding_model}")

    repository = SqliteTaskRepository(connect_sqlite(default_database_url()))
    repository.initialize()

    index_service = KnowledgeIndexService(repository, settings)

    # 直接遍历全部视频逐个索引。rebuild_index() 内部依赖 list_video_assets()，
    # 后者带 is_global_visible=1 过滤，会漏掉被隐藏/归档的视频；index_video()
    # 走 get_video_asset()（无该过滤），因此这里直接按 video_id 索引，语义更贴合
    # 「为所有已完成视频建索引」的目标。
    video_ids = [row[0] for row in repository._connection.execute(
        "SELECT video_id FROM video_assets"
    ).fetchall()]
    indexed = 0
    for video_id in video_ids:
        asset = repository.get_video_asset(video_id)
        if asset is None or asset.latest_result is None:
            continue
        if index_service.index_video(video_id):
            indexed += 1
            print(f"[ok] indexed {video_id} title={asset.title[:24]}")

    count = repository.get_knowledge_chunk_count()
    print(f"\n完成：索引 {indexed} 个视频，knowledge_index 共 {count} 个 chunk")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

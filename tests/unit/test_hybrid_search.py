import sqlite3
from datetime import datetime, timezone

from video_sum_service.knowledge.index_service import KnowledgeIndexService
from video_sum_service.repository import SqliteTaskRepository
from video_sum_service.schemas import KnowledgeIndexChunkRecord


def _chunk(
    chunk_id: str,
    video_id: str,
    content: str,
    *,
    index_type: str = "chapter",
    anchor_label: str | None = None,
    anchor_seconds: float | None = None,
) -> KnowledgeIndexChunkRecord:
    now = datetime.now(timezone.utc)
    return KnowledgeIndexChunkRecord(
        chunk_id=chunk_id,
        video_id=video_id,
        embedding_json="[]",
        indexed_content=content,
        index_type=index_type,
        segment_order=0,
        anchor_label=anchor_label,
        anchor_seconds=anchor_seconds,
        created_at=now,
        updated_at=now,
    )


def _repository_with_chunks() -> SqliteTaskRepository:
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.row_factory = sqlite3.Row
    repository = SqliteTaskRepository(connection)
    repository.initialize()
    repository.replace_knowledge_chunks(
        "vidA",
        [
            _chunk(
                "vidA:chapter:0",
                "vidA",
                "二叉树的前序遍历：根节点、左子树、右子树",
                anchor_label="前序遍历",
                anchor_seconds=120.0,
            )
        ],
    )
    repository.replace_knowledge_chunks(
        "vidB",
        [
            _chunk(
                "vidB:chapter:0",
                "vidB",
                "梯度下降优化算法的原理与学习率",
                anchor_label="梯度下降",
                anchor_seconds=300.0,
            )
        ],
    )
    repository.replace_knowledge_chunks(
        "vidC",
        [
            _chunk(
                "vidC:summary:0",
                "vidC",
                "机器学习基础概念总结",
                index_type="video_summary",
            )
        ],
    )
    return repository


def test_fts5_keyword_search_matches_chinese_terms() -> None:
    repository = _repository_with_chunks()

    assert repository.keyword_search_supported() is True

    result = repository.search_knowledge_chunks_by_keyword("二叉树", limit=5)
    assert [chunk_id for chunk_id, _score in result] == ["vidA:chapter:0"]

    result = repository.search_knowledge_chunks_by_keyword("梯度下降", limit=5)
    assert [chunk_id for chunk_id, _score in result] == ["vidB:chapter:0"]

    result = repository.search_knowledge_chunks_by_keyword("机器学习", limit=5)
    assert [chunk_id for chunk_id, _score in result] == ["vidC:summary:0"]


def test_fts5_keyword_search_filters_by_video_ids() -> None:
    repository = _repository_with_chunks()

    result = repository.search_knowledge_chunks_by_keyword("二叉树", limit=5, video_ids={"vidB"})
    assert result == []

    result = repository.search_knowledge_chunks_by_keyword("二叉树", limit=5, video_ids={"vidA"})
    assert [chunk_id for chunk_id, _score in result] == ["vidA:chapter:0"]


def test_fts5_syncs_on_replace_and_delete() -> None:
    repository = _repository_with_chunks()

    assert repository.search_knowledge_chunks_by_keyword("二叉树", limit=5)

    # 替换为不同内容后，旧内容的关键词不应再命中。
    repository.replace_knowledge_chunks(
        "vidA",
        [_chunk("vidA:chapter:0", "vidA", "完全不同的主题内容")],
    )
    assert repository.search_knowledge_chunks_by_keyword("二叉树", limit=5) == []

    # 删除视频后，其关键词也应消失。
    repository.delete_knowledge_chunks("vidB")
    assert repository.search_knowledge_chunks_by_keyword("梯度下降", limit=5) == []


def test_rrf_fuse_promotes_keyword_hit() -> None:
    vector_chunks = [
        {"chunk_id": "a", "video_id": "v1", "document": "A", "metadata": {}, "relevance_score": 0.9},
        {"chunk_id": "b", "video_id": "v2", "document": "B", "metadata": {}, "relevance_score": 0.7},
        {"chunk_id": "c", "video_id": "v3", "document": "C", "metadata": {}, "relevance_score": 0.5},
    ]
    # 关键词路：c 精确命中排第一，b 第二。
    keyword_ranked = [("c", -0.9), ("b", -0.5)]

    fused = KnowledgeIndexService._rrf_fuse(vector_chunks, keyword_ranked, limit=3)

    # c 在向量路只排第 3，但关键词精确命中使其被提升到第 1。
    assert [item["chunk_id"] for item in fused] == ["c", "b", "a"]


def test_rrf_fuse_falls_back_to_vector_when_no_keyword() -> None:
    vector_chunks = [
        {"chunk_id": "a", "video_id": "v1", "document": "A", "metadata": {}, "relevance_score": 0.9},
        {"chunk_id": "b", "video_id": "v2", "document": "B", "metadata": {}, "relevance_score": 0.7},
    ]

    fused = KnowledgeIndexService._rrf_fuse(vector_chunks, [], limit=2)
    assert [item["chunk_id"] for item in fused] == ["a", "b"]

"""检索层评测（v2）：基于 docs/eval/retrieval_ground_truth_v2.json 的完整 IR 指标。

在 v1 基础上修正两处致命问题：
1. 视频映射：v1/v2 别名与真实 video_id 颠倒，已按数据库修正；
2. 时间定位：gold_timestamp 单点 → gold_interval 区间，改用区间命中判定（Temporal Hit Rate）。

指标（业界 RAG 检索标准口径）：
- Recall@k：top-k 是否命中至少一个 gold chunk
- Precision@k：top-k 中 gold chunk 占比
- MRR：第一个正确 chunk 的排名倒数均值
- nDCG@k：带排序折扣的增益（gold 视为相关度 1）
- Temporal Hit Rate：top-k 召回 chunk 的锚点时间戳落在 gold_interval 内即命中（视频段级时间定位）。
  注意：这是「二值命中率」（hit/miss），不是严格的 Temporal IoU（交并比）。未实现真 IoU 的原因是
  当前检索层只返回 chunk 级锚点（anchor_seconds）而非预测时间区间，无法计算 |预测区间 ∩ 真值区间| / |并集|。
  命名为 Hit Rate 是诚实的口径，避免与信息检索学界定义的 Temporal IoU 混淆。

用法（仓库根目录）：
    uv run python scripts/eval_retrieval.py --k 5
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from video_sum_infra.config import ServiceSettings
from video_sum_infra.db import connect_sqlite
from video_sum_infra.runtime import app_data_root, default_database_url
from video_sum_service.knowledge.index_service import KnowledgeIndexService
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
    return ServiceSettings.model_validate(merged)


def _build_gold_chunk_ids(item: dict, videos: dict) -> set[str]:
    ids = set()
    for gc in item["gold_chunks"]:
        video_id = videos[gc["video"]]
        ids.add(f"{video_id}:{gc['index_type']}:{gc['segment_order']}")
    return ids


def _dcg(rels: list[int]) -> float:
    return sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(rels))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5, help="top-k 值")
    parser.add_argument(
        "--ground-truth",
        type=str,
        default="retrieval_ground_truth_v3.json",
        help="ground truth 文件名（默认 v3）",
    )
    args = parser.parse_args()
    k = args.k

    truth_path = Path(__file__).resolve().parent.parent / "docs" / "eval" / args.ground_truth
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    videos = truth["videos"]
    items = truth["items"]

    settings = _load_settings()
    repository = SqliteTaskRepository(connect_sqlite(default_database_url()))
    repository.initialize()
    index_service = KnowledgeIndexService(repository, settings)

    cat = defaultdict(lambda: {"n": 0, "recall": 0, "precision": 0.0, "rr": [], "ndcg": [], "hit": []})

    recall_hits = 0
    positive_n = 0
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    precision_list: list[float] = []
    temporal_hits = 0
    temporal_total = 0
    abstention_hits = 0
    abstention_total = 0

    print(f"=== 检索评测 v2（k={k}）===\n")

    for item in items:
        gold_ids = _build_gold_chunk_ids(item, videos)
        chunks = index_service.search_chunks(item["question"], limit=k)
        returned_ids = [c["chunk_id"] for c in chunks]

        # 负样本（abstention）：gold_chunks 为空，期望检索层不召回强相关内容。
        # 注意：最终拒答由生成层 LLM 判断（见 rag_service system prompt），检索层只测
        # "top1 相关性是否足够低"，此处记录 top1 分数供诊断，而非硬判"返回空"。
        if not gold_ids:
            abstention_total += 1
            top1_score = float(chunks[0]["relevance_score"]) if chunks else 0.0
            print(f"[?] #{item['id']:2d} {item['question'][:26]}  (top1分数={top1_score:.3f}，返回{len(chunks)}个chunk)")
            continue

        positive_n += 1
        c = cat[item["category"]]
        c["n"] += 1

        topk_ids = returned_ids[:k]
        hit_set = set(topk_ids) & gold_ids

        hit = bool(hit_set)
        if hit:
            recall_hits += 1
            c["recall"] += 1

        prec = len(hit_set) / max(1, len(topk_ids))
        precision_list.append(prec)
        c["precision"] += prec

        rank = None
        for idx, cid in enumerate(topk_ids, start=1):
            if cid in gold_ids:
                rank = idx
                break
        rr = (1.0 / rank) if rank is not None else 0.0
        reciprocal_ranks.append(rr)
        c["rr"].append(rr)

        rels = [1 if cid in gold_ids else 0 for cid in topk_ids]
        ideal_rels = sorted([1] * len(gold_ids) + [0] * max(0, k - len(gold_ids)), reverse=True)[:k]
        dcg = _dcg(rels)
        idcg = _dcg(ideal_rels)
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcgs.append(ndcg)
        c["ndcg"].append(ndcg)

        interval = item.get("gold_interval")
        if interval:
            temporal_total += 1
            hit_interval = False
            for chunk in chunks:
                md = chunk["metadata"] if isinstance(chunk["metadata"], dict) else {}
                anchor = md.get("anchor_seconds")
                if anchor in {None, "", -1, -1.0}:
                    continue
                if interval[0] <= float(anchor) <= interval[1]:
                    hit_interval = True
                    break
            if hit_interval:
                temporal_hits += 1
                c["hit"].append(1.0)
            else:
                c["hit"].append(0.0)

        mark = "✓" if hit else "✗"
        types = ",".join(str((c_["metadata"] or {}).get("index_type", "?")) for c_ in chunks[:3])
        print(f"[{mark}] #{item['id']:2d} {item['question'][:26]}  (top3 types: {types})")

    print("\n=== 汇总（正样本）===")
    print(f"Recall@{k}:    {recall_hits}/{positive_n} = {recall_hits/positive_n:.3f}")
    print(f"Precision@{k}:  {sum(precision_list)/positive_n:.3f}")
    print(f"MRR:           {sum(reciprocal_ranks)/positive_n:.3f}")
    print(f"nDCG@{k}:       {sum(ndcgs)/positive_n:.3f}")
    if abstention_total:
        print(f"\n负样本（abstention）共 {abstention_total} 题：检索层返回的 top1 分数见上方 [?] 行，"
              f"最终拒答由生成层 LLM 判断（已通过 system prompt 修复，见 rag_service.py）。")
    if temporal_total:
        print(f"Temporal Hit Rate（chunk 锚点时间戳落在真值区间内）: {temporal_hits}/{temporal_total} = {temporal_hits/temporal_total:.3f}")

    print("\n=== 分 category ===")
    for name in ["retrieval", "temporal", "aggregation", "abstention"]:
        c = cat.get(name)
        if not c or c["n"] == 0:
            continue
        print(f"[{name:12s}] n={c['n']:2d}  Recall@{k}={c['recall']/c['n']:.3f}  "
              f"Precision@{k}={c['precision']/c['n']:.3f}  "
              f"MRR={sum(c['rr'])/c['n']:.3f}  nDCG={sum(c['ndcg'])/c['n']:.3f}")

    out_path = Path(__file__).resolve().parent.parent / "docs" / "eval" / "retrieval_result_v3.json"
    result = {
        "k": k,
        "positive_n": positive_n,
        "recall_at_k": recall_hits / positive_n,
        "precision_at_k": sum(precision_list) / positive_n,
        "mrr": sum(reciprocal_ranks) / positive_n,
        "ndcg_at_k": sum(ndcgs) / positive_n,
        "abstention_accuracy": (abstention_hits / abstention_total) if abstention_total else None,
        "temporal_hit_rate": (temporal_hits / temporal_total) if temporal_total else None,
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存到 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

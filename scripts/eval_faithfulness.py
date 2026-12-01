"""忠实度（Faithfulness）评测：答案 vs 检索到的证据片段原文。

这是"忠实度"的正确定义——不是「答案 vs 人拍的事实点」，而是「答案 vs 它实际
引用的证据原文」：答案里的每一个陈述，能否在检索到的证据片段（带时间戳）里找到
支撑，有没有证据之外、模型自己编造的内容。

流程：
1. 端到端跑 RagService.ask()，拿到答案 + sources（时间戳）；
2. 回查 knowledge_index 表，取出 agent 引用的 chunk 的证据原文（indexed_content）；
3. LLM-as-Judge 读「问题 + 答案 + 证据原文」，判断每句是否有据可依、有无幻觉。

这是 Langfuse 里 Faithfulness 指标的标准做法。真值就是证据原文本身，无需人拍。

用法（在仓库根目录）：
    uv run python scripts/eval_faithfulness.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from video_sum_infra.config import ServiceSettings
from video_sum_infra.db import connect_sqlite
from video_sum_infra.runtime import app_data_root, default_database_url
from video_sum_service.knowledge.index_service import KnowledgeIndexService
from video_sum_service.knowledge.rag_service import RagService
from video_sum_service.knowledge.tag_service import TagService
from video_sum_service.repository import SqliteTaskRepository


JUDGE_SYSTEM_PROMPT = (
    "你是评测裁判，负责判断一个视频问答模型生成答案的「忠实度」。"
    "给定：问题、模型答案、以及模型检索到的证据片段（带时间戳）。"
    "判断：答案里的陈述是否都能被证据片段支撑，有没有证据未提及、模型自己编造的内容。"
    "只输出一个 JSON 对象，不要输出任何其他文字。JSON 结构：\n"
    "{\"faithful\": true|false, "
    "\"unsupported_claims\": [\"答案中无证据支撑的具体陈述1\", \"...\"], "
    "\"verdict\": \"faithful|partially_faithful|hallucinated\", "
    "\"reason\": \"一句话说明判断依据\"}"
)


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


def _collect_evidence_text(repository: SqliteTaskRepository, video_ids: list[str]) -> str:
    """把 agent 引用的 chunk 的证据原文拼出来，供 judge 核对。"""
    blocks: list[str] = []
    for video_id in video_ids:
        for chunk in repository.list_knowledge_chunks(video_id):
            anchor = chunk.anchor_seconds
            ts = f"{int(anchor // 60):02d}:{int(anchor % 60):02d}" if anchor is not None else "未标注"
            blocks.append(f"[视频片段 @{ts}] {chunk.indexed_content}")
    return "\n\n".join(blocks)


def _judge_faithfulness(settings: ServiceSettings, question: str, answer: str, evidence: str) -> dict:
    from video_sum_service.knowledge.local_llm import chat_knowledge_llm

    user_prompt = (
        f"问题：{question}\n\n"
        f"模型答案：\n{answer}\n\n"
        f"证据片段（模型检索到的原文）：\n{evidence}\n\n"
        "请按 system prompt 的要求，判断答案是否忠实于证据片段，输出 JSON。"
    )
    text, _body = chat_knowledge_llm(
        settings,
        system_prompt=JUDGE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=1500,
        temperature=0.0,
    )
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        import re

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except (ValueError, TypeError):
                pass
        return {"verdict": "unknown", "parse_error": text[:200]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全部）")
    args = parser.parse_args()

    questions_path = Path(__file__).resolve().parent.parent / "docs" / "eval" / "retrieval_ground_truth.json"
    truth = json.loads(questions_path.read_text(encoding="utf-8"))
    items = truth["items"]
    if args.limit > 0:
        items = items[: args.limit]

    settings = _load_settings()
    repository = SqliteTaskRepository(connect_sqlite(default_database_url()))
    repository.initialize()
    index_service = KnowledgeIndexService(repository, settings)
    tag_service = TagService(repository, settings)
    rag_service = RagService(repository, index_service, tag_service, settings)

    print(f"=== 忠实度评测（{len(items)} 条，答案 vs 证据原文）===\n")

    faithful_count = 0
    partial_count = 0
    hallucinated_count = 0

    for item in items:
        qid = item["id"]
        question = item["question"]

        # 端到端跑 agent
        resp = rag_service.ask(question, context_limit=3)

        # 收集 agent 引用的证据原文（按 video_id 去重）
        video_ids = sorted({s.video_id for s in resp.sources})
        evidence = _collect_evidence_text(repository, video_ids)

        # LLM-as-Judge 判忠实度
        judge = _judge_faithfulness(settings, question, resp.answer, evidence)
        verdict = judge.get("verdict", "unknown")

        if verdict == "faithful":
            faithful_count += 1
        elif verdict == "partially_faithful":
            partial_count += 1
        elif verdict == "hallucinated":
            hallucinated_count += 1

        mark = {"faithful": "✓", "partially_faithful": "△", "hallucinated": "✗"}.get(verdict, "?")
        print(f"[{mark}] #{qid:2d} {question[:26]:26} {verdict}")

    n = len(items)
    print("\n=== 汇总 ===")
    print(f"忠实（faithful）: {faithful_count}/{n} = {faithful_count/n:.3f}")
    print(f"部分忠实（partially）: {partial_count}/{n} = {partial_count/n:.3f}")
    print(f"幻觉（hallucinated）: {hallucinated_count}/{n} = {hallucinated_count/n:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

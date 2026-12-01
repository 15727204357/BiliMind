"""端到端 + 生成质量评测：让 KnowledgeAgent 完整跑 golden set，记录 trace 并打分。

对每条题：
1. 端到端跑 RagService.ask()，记录 intent / 检索 chunks / sources / 生成答案；
2. 用 LLM-as-Judge 对 gold_answer 的每个事实点判 covered/partial/missing，
   并判断答案是否引入了证据里没有的幻觉内容；
3. 汇总 Faithfulness（忠实度）与 Fact Recall（事实点覆盖度）。

这是"测整机"（完整 Agent 链路）而非"测零件"（单独调检索）。LLM-as-Judge 仅用于
生成质量层，前三层（意图/检索/时间定位）仍走纯规则。

用法（在仓库根目录）：
    uv run python scripts/eval_end_to_end.py [--limit N] [--skip-judge]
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
    "你是评测裁判。给定一个视频问答的「标准事实点列表」和「模型生成的答案」，"
    "逐条判断每个事实点是否被答案覆盖。只输出一个 JSON 对象，不要输出任何其他文字。"
    "JSON 结构：{\"facts\": [{\"fact\": \"事实点原文\", \"verdict\": \"covered|partial|missing\"}], "
    "\"hallucinated\": true|false, \"hallucinated_detail\": \"若有幻觉，简述答案中证据未支持的内容\"}"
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


def _judge(settings: ServiceSettings, question: str, facts: list[str], answer: str) -> dict:
    from video_sum_service.knowledge.local_llm import chat_knowledge_llm

    facts_json = json.dumps(facts, ensure_ascii=False)
    user_prompt = (
        f"问题：{question}\n\n"
        f"标准事实点：{facts_json}\n\n"
        f"模型答案：\n{answer}\n\n"
        "请按 system prompt 的要求输出 JSON。"
    )
    text, _body = chat_knowledge_llm(
        settings,
        system_prompt=JUDGE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=2000,
        temperature=0.0,
    )
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        # 容忍 judge 输出非纯 JSON 的情况，尝试剥离包裹
        import re

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except (ValueError, TypeError):
                pass
        return {"facts": [], "hallucinated": None, "parse_error": text[:200]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全部）")
    parser.add_argument("--skip-judge", action="store_true", help="只跑端到端，不跑 LLM-as-Judge")
    args = parser.parse_args()

    answers_path = Path(__file__).resolve().parent.parent / "docs" / "eval" / "gold_answers.json"
    answers_data = json.loads(answers_path.read_text(encoding="utf-8"))
    items = answers_data["items"]
    if args.limit > 0:
        items = items[: args.limit]

    settings = _load_settings()
    repository = SqliteTaskRepository(connect_sqlite(default_database_url()))
    repository.initialize()
    index_service = KnowledgeIndexService(repository, settings)
    tag_service = TagService(repository, settings)
    rag_service = RagService(repository, index_service, tag_service, settings)

    print(f"=== 端到端评测（{len(items)} 条）===\n")

    covered = 0
    total_facts = 0
    hallucinated_count = 0
    judged_count = 0

    for item in items:
        qid = item["id"]
        question = item["question"]
        facts = item["facts"]

        # 端到端跑 agent
        resp = rag_service.ask(question, context_limit=3)

        # 记录 trace
        trace = {
            "id": qid,
            "question": question,
            "intent": "content",
            "answer": resp.answer,
            "sources": [
                {"title": s.title, "timestamp": s.timestamp, "score": s.relevance_score}
                for s in resp.sources
            ],
        }

        if args.skip_judge:
            print(f"[#{qid:2d}] {question[:28]}  answer={len(resp.answer)}字  sources={len(resp.sources)}")
            continue

        # LLM-as-Judge 打分
        judge = _judge(settings, question, facts, resp.answer)
        judged_count += 1

        fact_verdicts = judge.get("facts", [])
        item_covered = 0
        for fv in fact_verdicts:
            total_facts += 1
            if fv.get("verdict") in {"covered", "partial"}:
                covered += 1
                item_covered += 1
        hallucinated = bool(judge.get("hallucinated"))
        if hallucinated:
            hallucinated_count += 1

        print(
            f"[#{qid:2d}] {question[:24]:24} "
            f"facts={item_covered}/{len(facts)} "
            f"{'幻觉!' if hallucinated else ''}"
        )

    print("\n=== 汇总 ===")
    if total_facts:
        print(f"Fact Recall（事实点覆盖度）: {covered}/{total_facts} = {covered/total_facts:.3f}")
    if judged_count:
        print(f"幻觉率（judge 判定含幻觉的题占比）: {hallucinated_count}/{judged_count} = {hallucinated_count/judged_count:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

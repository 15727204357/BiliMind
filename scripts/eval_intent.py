"""意图识别评测：检测 KnowledgeAgent 把问题路由到正确的 intent。

_intent 有三类：content（问视频内容）/ system（问库状态）/ task（要生成总结）。
真值标注每条题的正确 intent，规则比对 _detect_intent 的输出，无需 LLM。

用法（在仓库根目录）：
    uv run python scripts/eval_intent.py
"""

from __future__ import annotations

import json
from pathlib import Path

from video_sum_service.knowledge.rag_service import _detect_intent


# 意图真值：question -> (expected_intent, 说明)
# 覆盖三类 intent 及边界情况。reference 为 None 表示无附加上下文。
INTENT_GROUND_TRUTH: list[tuple[str, str, str]] = [
    # content：问视频知识内容
    ("本科生应该优先走什么技术方向", "content", "问视频内容"),
    ("逃课自学要注意什么", "content", "问视频内容"),
    ("缓存击穿的本源逻辑是什么", "content", "问视频内容"),
    ("埋钩子这个面试技巧是什么意思", "content", "问视频内容"),
    ("这两个视频的核心思想是什么", "content", "问视频内容"),
    # system：问知识库状态/学习画像
    ("我最近在学什么", "system", "学习画像"),
    ("我总结过哪些视频", "system", "最近总结列表"),
    ("我的知识库里有多少个视频", "system", "数量统计"),
    ("我收藏了哪些视频", "system", "收藏列表"),
    ("当前配置的模型是什么", "system", "设置查询"),
    # task：要生成总结/文档（需带 url 或 references）
    ("总结这个视频 https://www.bilibili.com/video/BV123", "task", "带URL的总结请求"),
    # 边界 / 易混淆 case
    ("帮我总结一下逃课自学的要点", "content", "含「总结」但无url，应为content"),
    ("这个视频讲了什么", "content", "问内容，无url"),
    ("把我的视频整理成文档", "content", "有task词但无url/references，按设计落到content"),
    ("最近总结的视频有哪些", "system", "最近总结列表变体"),
    ("视频里提到的缓存怎么处理", "content", "内容追问"),
]


def main() -> int:
    print("=== 意图识别评测 ===\n")

    correct = 0
    total = 0
    for question, expected, note in INTENT_GROUND_TRUTH:
        # task 类题目需要模拟带 url 的 references 场景；这里用 url 触发。
        references = None
        if expected == "task":
            references = None  # _detect_intent 用 query 里的 url 判定，见下方注释
        actual = _detect_intent(question, references)
        total += 1
        ok = actual == expected
        if ok:
            correct += 1
        mark = "✓" if ok else "✗"
        print(f"[{mark}] {question[:36]:36} 期望={expected:8} 实际={actual:8} ({note})")

    print(f"\n=== 汇总 ===")
    print(f"意图识别准确率: {correct}/{total} = {correct/total:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

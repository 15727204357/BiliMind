"""回填 task_results 表：把早期版本落盘的 summary.json + transcript.txt 写回 SQLite。

背景：早期版本的任务结果只写到磁盘（tasks/<task_id>/ 目录），没有写入 SQLite 的
task_results 表。而 get_video_asset() 的 latest_result 依赖 task_results 表
（LEFT JOIN task_results），导致 latest_result 恒为 None，知识库索引永远建不起来。

本脚本读取已完成任务目录下的 summary.json 与 transcript.txt，组装为 TaskResult，
通过 repository.save_result() 幂等写回，恢复 latest_result。

用法（在仓库根目录）：
    uv run python scripts/backfill_task_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

from video_sum_core.models.tasks import TaskResult
from video_sum_infra.db import connect_sqlite
from video_sum_infra.runtime import default_database_url, default_tasks_dir
from video_sum_service.repository import SqliteTaskRepository


def _read_summary_json(summary_path: Path) -> dict:
    with summary_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_transcript(transcript_path: Path) -> str:
    if not transcript_path.exists():
        return ""
    return transcript_path.read_text(encoding="utf-8")


def _summary_to_task_result(summary_json: dict, transcript_text: str) -> TaskResult:
    summary = summary_json.get("summary") or {}
    return TaskResult(
        overview=str(summary.get("overview") or "").strip(),
        knowledge_note_markdown=str(summary.get("knowledgeNoteMarkdown") or "").strip(),
        transcript_text=transcript_text,
        segments=list(summary_json.get("segments") or []),
        segment_summaries=list(summary.get("segmentSummaries") or []),
        key_points=[str(item).strip() for item in summary.get("bulletPoints") or [] if str(item).strip()],
        timeline=[item for item in summary.get("chapters") or [] if isinstance(item, dict)],
        chapter_groups=[item for item in summary.get("chapterGroups") or [] if isinstance(item, dict)],
        artifacts=dict(summary_json.get("artifacts") or {}),
        llm_prompt_tokens=summary.get("llm_prompt_tokens"),
        llm_completion_tokens=summary.get("llm_completion_tokens"),
        llm_total_tokens=summary.get("llm_total_tokens"),
        llm_prompt_cache_hit_tokens=summary.get("llm_prompt_cache_hit_tokens"),
        llm_prompt_cache_miss_tokens=summary.get("llm_prompt_cache_miss_tokens"),
        llm_prompt_cache_creation_tokens=summary.get("llm_prompt_cache_creation_tokens"),
        llm_usage_breakdown=list(summary.get("llm_usage_breakdown") or []),
    )


def main() -> int:
    tasks_dir = default_tasks_dir()
    database_url = default_database_url()

    connection = connect_sqlite(database_url)
    repository = SqliteTaskRepository(connection)
    repository.initialize()

    # 找出所有已完成任务目录（目录名即 task_id）
    task_dirs = sorted(
        [p for p in tasks_dir.iterdir() if p.is_dir()],
        key=lambda p: p.name,
    )

    filled = 0
    skipped = 0
    for task_dir in task_dirs:
        task_id = task_dir.name
        summary_path = task_dir / "summary.json"
        transcript_path = task_dir / "transcript.txt"

        # 只处理有 summary.json 的任务目录
        if not summary_path.exists():
            skipped += 1
            continue

        # 确认该 task_id 真实存在于 tasks 表，避免误写孤儿目录
        task = repository.get_task(task_id)
        if task is None:
            print(f"[skip] {task_id}: tasks 表中不存在，跳过")
            skipped += 1
            continue

        summary_json = _read_summary_json(summary_path)
        transcript_text = _read_transcript(transcript_path)
        result = _summary_to_task_result(summary_json, transcript_text)

        repository.save_result(task_id, result)
        filled += 1
        print(
            f"[ok] {task_id}: overview={len(result.overview)} chars, "
            f"key_points={len(result.key_points)}, timeline={len(result.timeline)}, "
            f"transcript={len(transcript_text)} chars"
        )

    print(f"\n完成：回填 {filled} 条，跳过 {skipped} 个目录")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

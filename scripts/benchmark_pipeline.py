"""异步流水线 vs 同步串行 加速比 benchmark。

测的是 TaskWorker 四队列异步流水线调度相对同步串行的吞吐提升：
- 同步（serial）：transcription_concurrency=1, llm_concurrency=1
  → 每个任务"转写→摘要"完全串行，一个任务跑完才轮到下一个。
- 异步（pipeline）：transcription_concurrency=N, llm_concurrency=N
  → 转写与摘要阶段解耦并发，前一个任务在跑摘要时，后一个任务已开始转写。

用固定 sleep 模拟转写(T1)与摘要(T2)耗时，使结果只反映调度层的加速，
排除网络/IO/LLM 延迟波动，保证可复现。

用法（仓库根目录）：
    uv run python scripts/benchmark_pipeline.py --tasks 6 --transcribe 1.0 --summarize 1.0
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from video_sum_core.models.tasks import InputType, TaskInput, TaskResult, TaskStatus
from video_sum_core.pipeline.base import PipelineContext, PipelineRunner, PipelineTranscription
from video_sum_service.repository import SqliteTaskRepository
from video_sum_service.schemas import TaskRecord
from video_sum_service.worker import TaskWorker


class FixedLatencyStagedRunner(PipelineRunner):
    """每个阶段固定耗时，用于测纯调度层加速比。"""

    def __init__(self, transcribe_seconds: float, summarize_seconds: float) -> None:
        self._transcribe_seconds = transcribe_seconds
        self._summarize_seconds = summarize_seconds

    def supports_staged_execution(self) -> bool:
        return True

    def run_transcription(self, context: PipelineContext, on_event=None) -> PipelineTranscription:
        time.sleep(self._transcribe_seconds)
        return PipelineTranscription(
            title=context.task_input.title or context.task_id,
            transcript=f"转写-{context.task_id}",
            segments=[],
            task_dir=Path("/tmp") / context.task_id,
        )

    def run_summary(self, context: PipelineContext, transcription: PipelineTranscription, on_event=None) -> TaskResult:
        time.sleep(self._summarize_seconds)
        return TaskResult(overview=context.task_id, transcript_text=transcription.transcript)


def _run_batch(
    repo: SqliteTaskRepository,
    runner: FixedLatencyStagedRunner,
    *,
    transcription_concurrency: int,
    llm_concurrency: int,
    task_count: int,
) -> float:
    worker = TaskWorker(
        repo,
        runner,
        transcription_concurrency=transcription_concurrency,
        llm_concurrency=llm_concurrency,
        task_concurrency=1,
    )
    start = time.monotonic()
    task_ids: list[str] = []
    for i in range(task_count):
        task_input = TaskInput(
            input_type=InputType.TRANSCRIPT_TEXT,
            source='{"text": "x"}',
            title=f"bench任务{i}",
            platform_hint="local",
            options={},
        )
        record = repo.create_task(task_input, video_id=None, page_number=None, page_title=None)
        task_ids.append(record.task_id)
        worker.submit(record)

    # 轮询等待全部完成
    deadline = start + 300
    while time.monotonic() < deadline:
        all_done = all(
            (repo.get_task(tid).status == TaskStatus.COMPLETED)
            for tid in task_ids
        )
        if all_done:
            break
        time.sleep(0.05)

    elapsed = time.monotonic() - start
    worker.shutdown(wait=True, timeout=10)
    return elapsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=6, help="任务数量")
    parser.add_argument("--transcribe", type=float, default=1.0, help="单任务转写耗时(秒)")
    parser.add_argument("--summarize", type=float, default=1.0, help="单任务摘要耗时(秒)")
    parser.add_argument("--concurrency", type=int, default=2, help="异步并发数")
    args = parser.parse_args()

    import sqlite3

    def fresh_repo() -> SqliteTaskRepository:
        connection = sqlite3.connect(":memory:", check_same_thread=False)
        connection.row_factory = sqlite3.Row
        repo = SqliteTaskRepository(connection)
        repo.initialize()
        return repo

    runner = FixedLatencyStagedRunner(args.transcribe, args.summarize)

    # 同步串行
    serial = _run_batch(
        fresh_repo(),
        FixedLatencyStagedRunner(args.transcribe, args.summarize),
        transcription_concurrency=1,
        llm_concurrency=1,
        task_count=args.tasks,
    )

    # 异步流水线
    pipeline = _run_batch(
        fresh_repo(),
        FixedLatencyStagedRunner(args.transcribe, args.summarize),
        transcription_concurrency=args.concurrency,
        llm_concurrency=args.concurrency,
        task_count=args.tasks,
    )

    speedup = serial / pipeline if pipeline > 0 else float("inf")
    print("\n=== 异步流水线 vs 同步串行 加速比 ===")
    print(f"任务数: {args.tasks}，单任务转写 {args.transcribe}s + 摘要 {args.summarize}s，异步并发 {args.concurrency}")
    print(f"同步串行总耗时: {serial:.2f}s")
    print(f"异步流水线总耗时: {pipeline:.2f}s")
    print(f"加速比: {speedup:.2f}x")
    print(f"延迟节省: {(1 - pipeline/serial)*100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

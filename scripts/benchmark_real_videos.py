"""真实视频端到端测速：串行(并发1) vs 并行(并发4) 的多视频异步处理对比。

测的是 TaskWorker 线程池对「多个视频排队处理」的加速：
- 串行：transcription_concurrency=1, llm_concurrency=1 → 视频一个接一个跑完。
- 并行：transcription_concurrency=4, llm_concurrency=4 → 4 个视频同时进入流水线，
  A 在跑 LLM 摘要时 B 已开始转写（字幕命中则转写秒级，主要并发体现在 LLM 阶段）。

真实调用 LLM/ASR，产出「串行 X 秒 → 并行 Y 秒」的绝对延迟数据。

用法（仓库根目录）：
    uv run python scripts/benchmark_real_videos.py
"""
from __future__ import annotations

import time
from pathlib import Path

from video_sum_core.models.tasks import InputType, TaskInput, TaskStatus
from video_sum_service.runtime_support import build_worker
from video_sum_service.repository import SqliteTaskRepository

# 4 个真实 B 站视频（技术原理系列，均有字幕，转写阶段走字幕命中、秒级）。
VIDEO_URLS = [
    "https://www.bilibili.com/video/BV1Pyta66EDh",  # Transformer到底是个啥（1455s）
    "https://www.bilibili.com/video/BV1fcaN6fENi",  # 到底什么是KV Cache（769s）
    "https://www.bilibili.com/video/BV1CjH962EVb",  # Prompt Cache到底是啥（584s）
    "https://www.bilibili.com/video/BV1ukno6YEsF",  # 100万上下文MHA系列（1040s）
]


def _load_settings():
    from video_sum_infra.config import ServiceSettings
    from video_sum_infra.runtime import app_data_root
    import json

    settings_path = app_data_root() / "data" / "settings.json"
    stored = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
    base = ServiceSettings(_env_file=None)
    merged = {**base.model_dump(), **stored}
    return ServiceSettings.model_validate(merged)


def _run_batch(settings, *, transcription_concurrency: int, llm_concurrency: int) -> float:
    from video_sum_infra.db import connect_sqlite
    from video_sum_infra.runtime import default_database_url

    repo = SqliteTaskRepository(connect_sqlite(default_database_url()))
    repo.initialize()

    # 覆盖并发数，其余沿用真实配置。
    settings = settings.model_copy(
        update={
            "transcription_concurrency": transcription_concurrency,
            "llm_concurrency": llm_concurrency,
            "auto_generate_mindmap": False,       # 测速只跑 转写→LLM摘要 主链
            "visual_evidence_enabled": False,     # 图文笔记阶段耗时波动大，先关掉聚焦主链
        }
    )
    worker = build_worker(repo, settings)

    start = time.monotonic()
    task_ids = []
    for url in VIDEO_URLS:
        task_input = TaskInput(
            input_type=InputType.URL,
            source=url,
            title="bench",
            platform_hint="bilibili",
            options={},
        )
        record = repo.create_task(task_input, video_id=None, page_number=None, page_title=None)
        task_ids.append(record.task_id)
        worker.submit(record)

    deadline = start + 3600
    while time.monotonic() < deadline:
        statuses = [repo.get_task(tid).status for tid in task_ids]
        if all(s in (TaskStatus.COMPLETED, TaskStatus.FAILED) for s in statuses):
            break
        time.sleep(1.0)

    elapsed = time.monotonic() - start
    worker.shutdown(wait=True, timeout=30)
    return elapsed


def main() -> int:
    settings = _load_settings()
    print(f"视频数: {len(VIDEO_URLS)}，模型: {settings.llm_model}")

    print("\n[1/2] 串行（并发1）跑 4 个视频……")
    serial = _run_batch(settings, transcription_concurrency=1, llm_concurrency=1)
    print(f"  串行总耗时: {serial:.1f}s")

    print("\n[2/2] 并行（并发4）跑 4 个视频……")
    parallel = _run_batch(settings, transcription_concurrency=4, llm_concurrency=4)
    print(f"  并行总耗时: {parallel:.1f}s")

    speedup = serial / parallel if parallel > 0 else float("inf")
    print("\n=== 结果 ===")
    print(f"串行: {serial:.1f}s → 并行(4并发): {parallel:.1f}s")
    print(f"加速比: {speedup:.2f}x")
    print(f"延迟降低: {(1 - parallel / serial) * 100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

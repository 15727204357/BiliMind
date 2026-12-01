import sqlite3

from video_sum_infra.config import ServiceSettings
from video_sum_service.knowledge import conversation_service
from video_sum_service.knowledge.context_compactor import (
    DEFAULT_CONTEXT_WINDOW_FALLBACK,
    HISTORY_BUDGET_RATIO,
    LARGE_CONTEXT_MODEL_DEFAULT,
    MAX_EFFECTIVE_CONTEXT_WINDOW,
    SUMMARY_TARGET_RATIO,
    HistoryBudgetExceeded,
    _select_recent_messages,
    current_summary_identity,
    effective_context_window,
    estimate_tokens,
    format_messages_as_transcript,
    history_budget,
    is_summary_stale,
    looks_like_large_context_model,
    message_token_count,
    project_conversation_history,
    rebuild_source_budget,
    run_context_compaction,
    sanitize_summary,
    snapshot_hash,
    summary_budget,
    summary_snapshot,
)
from video_sum_service.knowledge.conversation_service import _history, stream_conversation
from video_sum_service.knowledge.local_llm import (
    KnowledgeLlmStreamEvent,
    extract_llm_usage,
    merge_llm_usage,
)
from video_sum_service.knowledge.rag_service import (
    KnowledgeAgent,
    KnowledgeAgentPlan,
    KnowledgeAgentRun,
    RagService,
    _build_knowledge_user_prompt,
)
from video_sum_service.repository import SqliteTaskRepository


def create_repository() -> SqliteTaskRepository:
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.row_factory = sqlite3.Row
    repository = SqliteTaskRepository(connection)
    repository.initialize()
    return repository


def compaction_settings(**overrides: object) -> ServiceSettings:
    values: dict[str, object] = {
        "knowledge_context_compaction_enabled": True,
        "knowledge_context_compaction_dry_run": False,
        "knowledge_context_window_tokens": 1000,
    }
    values.update(overrides)
    return ServiceSettings(_env_file=None, **values)  # type: ignore[arg-type]


def seed_messages(repository: SqliteTaskRepository, conversation_id: str, count: int = 8) -> None:
    for index in range(count):
        role = "user" if index % 2 == 0 else "assistant"
        content = f"第{index}轮：这是需要被压缩的学习对话内容，包含若干事实与判断。" * 8
        repository.create_knowledge_message(conversation_id, role, content)


def test_estimate_tokens_formula() -> None:
    assert estimate_tokens("中文") == 2
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("") == 0
    assert estimate_tokens("中文abcd") == 3


def test_budget_from_context_window() -> None:
    settings = compaction_settings(knowledge_context_window_tokens=1000)
    assert effective_context_window(settings) == 1000
    assert history_budget(settings) == max(256, int(1000 * HISTORY_BUDGET_RATIO))
    assert summary_budget(settings) == max(96, int(history_budget(settings) * SUMMARY_TARGET_RATIO))
    assert rebuild_source_budget(settings) == max(1024, 1000 // 2)


def test_state_roundtrip() -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    assert repo.get_knowledge_context_state(c1) is None
    repo.save_knowledge_context_state(c1, summary_text="摘要内容", up_to_sequence=5)
    state = repo.get_knowledge_context_state(c1)
    assert state is not None
    assert state["summary_text"] == "摘要内容"
    assert state["up_to_sequence"] == 5
    repo.save_knowledge_context_state(c1, summary_text="新摘要", up_to_sequence=9)
    state = repo.get_knowledge_context_state(c1)
    assert state is not None
    assert state["summary_text"] == "新摘要"
    assert state["up_to_sequence"] == 9


def test_state_cleaned_on_delete() -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    repo.save_knowledge_context_state(c1, summary_text="摘要", up_to_sequence=3)
    assert repo.delete_knowledge_conversation(c1) is True
    assert repo.get_knowledge_context_state(c1) is None


def test_select_recent_keeps_newest_turn_even_if_oversized() -> None:
    messages = [
        {"role": "user", "content": "旧问题"},
        {"role": "assistant", "content": "旧回答"},
        {"role": "user", "content": "新问题" * 200},
        {"role": "assistant", "content": "新回答" * 200},
    ]
    older, recent = _select_recent_messages(messages, recent_budget_tokens=10)
    assert older == messages[:2]
    assert recent == messages[2:]


def test_format_messages_as_transcript() -> None:
    text = format_messages_as_transcript([
        {"role": "user", "content": "问题"},
        {"role": "assistant", "content": "回答"},
    ])
    assert "用户: 问题" in text
    assert "助手: 回答" in text


def test_summary_failure_does_not_advance_watermark(monkeypatch) -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    seed_messages(repo, c1)
    settings = compaction_settings()

    def fake_available(_settings):
        return True

    def boom(*_args, **_kwargs):
        raise RuntimeError("llm down")

    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.knowledge_llm_available", fake_available)
    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.chat_knowledge_llm", boom)

    result = run_context_compaction(repo, c1, settings)
    assert result.reason == "summary_failed"
    assert result.summarized_through == 0
    assert repo.get_knowledge_context_state(c1) is None
    # 原文全部保留
    assert len(repo.list_knowledge_messages(c1)) == 8


def test_successful_compaction_advances_watermark(monkeypatch) -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    seed_messages(repo, c1)
    settings = compaction_settings()

    def fake_available(_settings):
        return True

    def fake_chat(*_args, **_kwargs):
        return "这是交接摘要：进展、约束、待办、关键事实。", {}

    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.knowledge_llm_available", fake_available)
    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.chat_knowledge_llm", fake_chat)

    result = run_context_compaction(repo, c1, settings)
    assert result.changed is True
    assert result.reason == "compressed"
    assert result.summarized_through > 0
    state = repo.get_knowledge_context_state(c1)
    assert state is not None
    assert state["summary_text"]
    assert state["up_to_sequence"] == result.summarized_through
    # 原文未删除
    assert len(repo.list_knowledge_messages(c1)) == 8


def test_dry_run_does_not_persist(monkeypatch) -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    seed_messages(repo, c1)
    settings = compaction_settings(knowledge_context_compaction_dry_run=True)

    monkeypatch.setattr(
        "video_sum_service.knowledge.context_compactor.knowledge_llm_available", lambda _s: True
    )
    monkeypatch.setattr(
        "video_sum_service.knowledge.context_compactor.chat_knowledge_llm",
        lambda *_a, **_k: ("摘要内容", {}),
    )

    result = run_context_compaction(repo, c1, settings)
    assert result.dry_run is True
    assert result.changed is True
    assert repo.get_knowledge_context_state(c1) is None


def test_within_budget_no_compaction() -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    repo.create_knowledge_message(c1, "user", "短问题")
    repo.create_knowledge_message(c1, "assistant", "短回答")
    settings = compaction_settings(knowledge_context_window_tokens=128000)
    result = run_context_compaction(repo, c1, settings)
    assert result.reason == "within_budget"
    assert result.changed is False


def test_history_skips_summarized_messages() -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    seed_messages(repo, c1)
    repo.save_knowledge_context_state(c1, summary_text="摘要", up_to_sequence=4)
    history = _history(repo, c1, floor=4)
    history_contents = {item["content"] for item in history}
    retained = [
        int(item["sequence"])
        for item in repo.list_knowledge_messages(c1)
        if str(item["content"]) in history_contents
    ]
    assert retained
    assert all(seq > 4 for seq in retained)


def test_summary_snapshot_position_in_prompt() -> None:
    """摘要快照必须在历史之后、本轮用户输入之前（trailing snapshot 对齐）。"""
    from video_sum_service.schemas import KnowledgeChatHistoryItem

    prompt = _build_knowledge_user_prompt(
        "问题",
        ["片段"],
        [KnowledgeChatHistoryItem(role="user", content="历史")],
        "早期摘要",
    )
    assert "[Conversation summary]" in prompt
    assert "早期摘要" in prompt
    assert "本轮会话上下文" in prompt
    assert prompt.index("本轮会话上下文") < prompt.index("[Conversation summary]")
    assert prompt.index("[Conversation summary]") < prompt.index("相关视频内容：")
    # 稳定部分在前，当前用户输入在最后
    assert prompt.index("本轮会话上下文") < prompt.index("用户问题：")
    assert prompt.rstrip().endswith("用户问题：问题")


def test_disabled_skips_compaction() -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    seed_messages(repo, c1)
    settings = compaction_settings(knowledge_context_compaction_enabled=False)
    result = run_context_compaction(repo, c1, settings)
    assert result.reason == "disabled"
    assert result.changed is False


def test_window_resolution_by_model_and_cap() -> None:
    assert looks_like_large_context_model("qwen3.5-plus") is True
    assert looks_like_large_context_model("some-unknown-model") is False
    # 未知模型回退到默认；qwen 家族回退到大窗口默认
    unknown = compaction_settings(knowledge_context_window_tokens=0, knowledge_llm_model="mystery")
    assert effective_context_window(unknown) == DEFAULT_CONTEXT_WINDOW_FALLBACK
    qwen = compaction_settings(knowledge_context_window_tokens=0, knowledge_llm_model="qwen3.5-plus")
    assert effective_context_window(qwen) == LARGE_CONTEXT_MODEL_DEFAULT
    # 显式配置优先且封顶
    capped = compaction_settings(knowledge_context_window_tokens=999_999_999)
    assert effective_context_window(capped) == MAX_EFFECTIVE_CONTEXT_WINDOW


def test_sanitize_summary_closed_think_tag() -> None:
    raw = "<think>草稿推理，不应保留</think>\n## 摘要\n真正的内容在这里。"
    cleaned = sanitize_summary(raw)
    assert "草稿推理" not in cleaned
    assert "真正的内容" in cleaned


def test_sanitize_summary_unclosed_tag_salvages_body() -> None:
    body = "这是一段足够长的正文内容，用来占位并超过最小抢救长度阈值。" * 8
    raw = "<think>未闭合的草稿\n\n## 摘要\n" + body
    cleaned = sanitize_summary(raw)
    assert cleaned.startswith("## 摘要")
    assert body in cleaned


def test_sanitize_summary_unclosed_tag_without_section() -> None:
    # 无标题时只去掉标记，不丢正文
    raw = "<think>实际摘要正文内容"
    assert sanitize_summary(raw) == "实际摘要正文内容"


def test_summary_snapshot_none_when_empty() -> None:
    assert summary_snapshot("") is None
    assert summary_snapshot("   ") is None
    snap = summary_snapshot("摘要正文")
    assert snap is not None
    assert snap.startswith("[Conversation summary]")
    assert "摘要正文" in snap


def test_watermark_guard_discards_stale_summary(monkeypatch) -> None:
    """水位越过现存最大 sequence 时应丢弃旧摘要、从原文重建。"""
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    seed_messages(repo, c1, count=8)
    repo.save_knowledge_context_state(c1, summary_text="过期摘要", up_to_sequence=999)
    settings = compaction_settings()

    captured: dict[str, str] = {}

    def fake_available(_settings):
        return True

    def fake_chat(*_args, **kwargs):
        captured["prompt"] = str(kwargs.get("user_prompt") or "")
        return "重建后的摘要", {}

    monkeypatch.setattr(
        "video_sum_service.knowledge.context_compactor.knowledge_llm_available", fake_available
    )
    monkeypatch.setattr(
        "video_sum_service.knowledge.context_compactor.chat_knowledge_llm", fake_chat
    )

    result = run_context_compaction(repo, c1, settings)
    assert result.changed is True
    assert "过期摘要" not in captured.get("prompt", "")
    state = repo.get_knowledge_context_state(c1)
    assert state is not None
    assert state["summary_text"] == "重建后的摘要"


def test_second_compaction_rebuilds_entire_covered_prefix(monkeypatch) -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    settings = compaction_settings()
    prompts: list[str] = []

    def fake_chat(*_args, **kwargs):
        prompts.append(kwargs["user_prompt"])
        return ("旧摘要占位" if len(prompts) == 1 else "用户要求按初学者水平解释"), {}

    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.estimate_tokens", len)
    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.knowledge_llm_available", lambda _: True)
    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.chat_knowledge_llm", fake_chat)
    for i in range(6):
        preference = "最早的要求：按初学者水平解释" if i == 0 else ""
        repo.create_knowledge_message(c1, "user", f"问题{i} {preference}" + "甲" * 56)
        repo.create_knowledge_message(c1, "assistant", f"回答{i} " + "乙" * 56)
        if i == 2:
            first = run_context_compaction(repo, c1, settings)
            assert first.changed

    second = run_context_compaction(repo, c1, settings)
    assert second.changed and second.rebuilt_from_raw
    assert second.summarized_through > first.summarized_through
    assert "最早的要求：按初学者水平解释" in prompts[1]
    assert "问题3" in prompts[1]
    assert "问题5" not in prompts[1]
    assert "旧摘要占位" not in prompts[1]
    messages = repo.list_knowledge_messages(c1)
    history, summary = project_conversation_history(messages, repo.get_knowledge_context_state(c1), settings)
    assert len(messages) == 12
    assert summary == "用户要求按初学者水平解释"
    assert len(history) == 2 and history[0]["content"].startswith("问题5")


def test_fold_in_when_raw_too_large(monkeypatch) -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    settings = compaction_settings()
    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.estimate_tokens", len)
    repo.create_knowledge_message(c1, "user", "最早原文" * 400)
    repo.create_knowledge_message(c1, "assistant", "最早回复")
    repo.save_knowledge_context_state(c1, summary_text="已有摘要正文", up_to_sequence=2)
    for i in range(8):
        repo.create_knowledge_message(c1, "user" if i % 2 == 0 else "assistant", f"内容{i}" * 17)

    captured: dict[str, str] = {}

    def fake_available(_settings):
        return True

    def fake_chat(*_args, **kwargs):
        captured["prompt"] = str(kwargs.get("user_prompt") or "")
        return "折叠后的摘要", {}

    monkeypatch.setattr(
        "video_sum_service.knowledge.context_compactor.knowledge_llm_available", fake_available
    )
    monkeypatch.setattr(
        "video_sum_service.knowledge.context_compactor.chat_knowledge_llm", fake_chat
    )

    result = run_context_compaction(repo, c1, settings)
    assert result.changed is True
    assert result.rebuilt_from_raw is False
    assert "已有摘要正文" in captured["prompt"]
    assert "内容0" in captured["prompt"]
    assert "最早原文" not in captured["prompt"]


def test_oversized_source_keeps_state_and_projects_bounded_history(monkeypatch) -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    settings = compaction_settings()
    repo.create_knowledge_message(c1, "user", "已有要求")
    repo.create_knowledge_message(c1, "assistant", "已确认")
    repo.save_knowledge_context_state(c1, summary_text="旧摘要", up_to_sequence=2)
    repo.create_knowledge_message(c1, "user", "过大消息" * 1_000)
    repo.create_knowledge_message(c1, "assistant", "已读")
    repo.create_knowledge_message(c1, "user", "最新问题")
    repo.create_knowledge_message(c1, "assistant", "最新回答")
    state = repo.get_knowledge_context_state(c1)
    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.knowledge_llm_available", lambda _: True)

    def unexpected_chat(*_args, **_kwargs):
        raise AssertionError("source is over budget")

    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.chat_knowledge_llm", unexpected_chat)
    assert run_context_compaction(repo, c1, settings).reason == "source_budget_exceeded"
    assert repo.get_knowledge_context_state(c1) == state
    messages = repo.list_knowledge_messages(c1)
    history, summary = project_conversation_history(messages, state, settings)
    assert len(messages) == 6
    assert summary == "旧摘要"
    assert history == [{"role": "user", "content": "最新问题"}, {"role": "assistant", "content": "最新回答"}]


def test_compaction_does_not_cover_pending_video_job(monkeypatch) -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    settings = compaction_settings()
    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.estimate_tokens", len)
    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.knowledge_llm_available", lambda _: True)
    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.chat_knowledge_llm", lambda *a, **kw: ("摘要", {}))
    for i in range(2):
        repo.create_knowledge_message(c1, "user", "先前问题" * 15)
        repo.create_knowledge_message(c1, "assistant", "先前回答" * 15)
    pending = repo.create_knowledge_message(c1, "user", "请总结视频")
    assert pending is not None
    repo.create_knowledge_message(c1, "assistant", "正在等待视频任务", status="waiting_tasks")
    for i in range(3):
        repo.create_knowledge_message(c1, "user", "跟进问题" * 9)
        repo.create_knowledge_message(c1, "assistant", "跟进回答" * 9)
    result = run_context_compaction(repo, c1, settings)
    assert result.changed
    assert result.summarized_through == int(pending["sequence"]) - 1


def test_concurrent_compaction_keeps_newer_snapshot(monkeypatch) -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    seed_messages(repo, c1)
    repo.save_knowledge_context_state(c1, summary_text="旧摘要", up_to_sequence=2)

    def racing_chat(*_args, **_kwargs):
        repo.save_knowledge_context_state(c1, summary_text="先提交的摘要", up_to_sequence=6)
        return "晚到的摘要", {}

    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.knowledge_llm_available", lambda _: True)
    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.chat_knowledge_llm", racing_chat)
    result = run_context_compaction(repo, c1, compaction_settings())
    state = repo.get_knowledge_context_state(c1)
    assert not result.changed
    assert state is not None and state["summary_text"] == "先提交的摘要"
    assert state["up_to_sequence"] == 6


def test_projected_history_discards_snapshot_after_covered_message_is_updated() -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    repo.create_knowledge_message(c1, "user", "请总结视频")
    assistant = repo.create_knowledge_message(c1, "assistant", "旧的聚合结果")
    assert assistant is not None
    repo.save_knowledge_context_state(c1, summary_text="旧结果摘要", up_to_sequence=2)
    repo.update_knowledge_message(str(assistant["message_id"]), content="重生成后的聚合结果")

    history, summary = project_conversation_history(
        repo.list_knowledge_messages(c1), repo.get_knowledge_context_state(c1), compaction_settings(),
    )
    assert summary == ""
    assert history[-1]["content"] == "重生成后的聚合结果"


def test_compaction_does_not_commit_if_a_source_message_changes(monkeypatch) -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    seed_messages(repo, c1)
    assistant_id = str(repo.list_knowledge_messages(c1)[1]["message_id"])

    def chat_with_update(*_args, **_kwargs):
        repo.update_knowledge_message(assistant_id, content="更新后的聚合结果")
        return "修改前的摘要", {}

    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.knowledge_llm_available", lambda _: True)
    monkeypatch.setattr("video_sum_service.knowledge.context_compactor.chat_knowledge_llm", chat_with_update)
    result = run_context_compaction(repo, c1, compaction_settings())
    assert not result.changed
    assert repo.get_knowledge_context_state(c1) is None


def test_restart_interrupts_transient_streams_but_preserves_video_jobs() -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    repo.create_knowledge_message(c1, "user", "请问答")
    repo.create_knowledge_message(c1, "assistant", status="streaming")
    repo.create_knowledge_message(c1, "user", "请总结视频")
    repo.create_knowledge_message(c1, "assistant", "等待转写", status="waiting_tasks")

    repo.interrupt_knowledge_streams()

    messages = repo.list_knowledge_messages(c1)
    assert [item["status"] for item in messages] == ["completed", "interrupted", "completed", "waiting_tasks"]
    assert messages[-1]["content"] == "等待转写"


def test_history_budget_exceeded_is_error_code() -> None:
    exc = HistoryBudgetExceeded(100, 50)
    assert exc.token_count == 100
    assert exc.budget == 50
    assert "preserved" in str(exc)


def test_summary_instruction_follows_source_text(monkeypatch) -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    seed_messages(repo, c1)
    settings = compaction_settings()
    captured: dict[str, str] = {}

    monkeypatch.setattr(
        "video_sum_service.knowledge.context_compactor.knowledge_llm_available", lambda _s: True
    )

    def fake_chat(*_args, **kwargs):
        captured["prompt"] = str(kwargs.get("user_prompt") or "")
        return "摘要", {}

    monkeypatch.setattr(
        "video_sum_service.knowledge.context_compactor.chat_knowledge_llm", fake_chat
    )
    result = run_context_compaction(repo, c1, settings)
    assert result.changed is True
    prompt = captured["prompt"]
    assert "会话历史" in prompt
    assert "请把上面的会话历史压缩" in prompt
    assert prompt.index("会话历史") < prompt.index("请把上面的会话历史压缩")


def test_extract_llm_usage_openai_compatible() -> None:
    body = {
        "choices": [],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
    }
    assert extract_llm_usage(body) == {
        "prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150
    }
    # 顶层字段与字符串数字也要能读
    assert extract_llm_usage({"prompt_tokens": "7", "completion_tokens": "3"}) == {
        "prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10
    }
    assert extract_llm_usage({"choices": []}) is None


def test_extract_llm_usage_anthropic_and_merge() -> None:
    assert extract_llm_usage({"usage": {"input_tokens": 11, "output_tokens": 4}}) == {
        "prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15
    }
    # Anthropic 流式 message_start 把 input_tokens 嵌在 message 里
    assert extract_llm_usage({"message": {"usage": {"input_tokens": 9}}}) == {
        "prompt_tokens": 9, "completion_tokens": 0, "total_tokens": 9
    }
    first = extract_llm_usage({"usage": {"prompt_tokens": 10, "completion_tokens": 2}})
    second = extract_llm_usage({"usage": {"prompt_tokens": 10, "completion_tokens": 3}})
    merged = merge_llm_usage(first, second)
    assert merged == {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
    # 重试/续写后写回的合并值优先级最高
    assert extract_llm_usage({"usage": {"prompt_tokens": 10}, "_knowledge_usage": merged}) == merged
    assert merge_llm_usage(None, None) is None


def test_message_token_count_prefers_measured() -> None:
    assert message_token_count({"content": "一二三四", "token_count": 999}) == 999
    assert message_token_count({"content": "中文abcd", "token_count": 0}) == estimate_tokens("中文abcd")


def test_state_metadata_roundtrip() -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    repo.save_knowledge_context_state(
        c1,
        summary_text="摘要",
        up_to_sequence=3,
        snapshot_hash="hash-1",
        summary_model="qwen3.5-plus",
        window_tokens=128000,
    )
    state = repo.get_knowledge_context_state(c1)
    assert state is not None
    assert state["snapshot_hash"] == "hash-1"
    assert state["summary_model"] == "qwen3.5-plus"
    assert state["window_tokens"] == 128000


def test_summary_stale_on_model_or_window_change() -> None:
    settings = compaction_settings(
        knowledge_context_window_tokens=1000, knowledge_llm_model="qwen3.5-plus"
    )
    state = {
        "summary_text": "摘要",
        "up_to_sequence": 4,
        "summary_model": "qwen3.5-plus",
        "window_tokens": 1000,
    }
    assert current_summary_identity(settings) == ("qwen3.5-plus", 1000)
    assert is_summary_stale(state, settings) is False
    assert is_summary_stale({**state, "summary_model": "gpt-4o"}, settings) is True
    assert is_summary_stale({**state, "window_tokens": 2000}, settings) is True
    # 老数据没有身份字段，不判废，避免历史摘要一次性全失效
    legacy = {"summary_text": "摘要", "summary_model": "", "window_tokens": 0}
    assert is_summary_stale(legacy, settings) is False


def test_compaction_persists_summary_identity(monkeypatch) -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    seed_messages(repo, c1)
    settings = compaction_settings(
        knowledge_context_window_tokens=1000, knowledge_llm_model="qwen3.5-plus"
    )
    monkeypatch.setattr(
        "video_sum_service.knowledge.context_compactor.knowledge_llm_available", lambda _s: True
    )
    monkeypatch.setattr(
        "video_sum_service.knowledge.context_compactor.chat_knowledge_llm",
        lambda *_a, **_k: ("新摘要", {}),
    )
    result = run_context_compaction(repo, c1, settings)
    assert result.changed is True
    state = repo.get_knowledge_context_state(c1)
    assert state is not None
    assert state["summary_model"] == "qwen3.5-plus"
    assert state["window_tokens"] == 1000
    assert state["snapshot_hash"] == snapshot_hash(state["summary_text"])


def test_stale_summary_rebuilds_from_raw(monkeypatch) -> None:
    """切换模型后旧摘要不进摘要输入，并从原文重建。"""
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    seed_messages(repo, c1)
    repo.save_knowledge_context_state(
        c1,
        summary_text="过期摘要",
        up_to_sequence=4,
        summary_model="old-model",
        window_tokens=999,
    )
    settings = compaction_settings(
        knowledge_context_window_tokens=1000, knowledge_llm_model="new-model"
    )
    captured: dict[str, str] = {}
    monkeypatch.setattr(
        "video_sum_service.knowledge.context_compactor.knowledge_llm_available", lambda _s: True
    )

    def fake_chat(*_args, **kwargs):
        captured["prompt"] = str(kwargs.get("user_prompt") or "")
        return "重建后的摘要", {}

    monkeypatch.setattr(
        "video_sum_service.knowledge.context_compactor.chat_knowledge_llm", fake_chat
    )
    result = run_context_compaction(repo, c1, settings)
    assert result.changed is True
    assert "过期摘要" not in captured.get("prompt", "")
    state = repo.get_knowledge_context_state(c1)
    assert state is not None
    assert state["summary_model"] == "new-model"


def test_token_count_write_through() -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    message = repo.create_knowledge_message(c1, "assistant", "回答", token_count=42)
    assert message is not None
    assert message["token_count"] == 42
    updated = repo.update_knowledge_message(message["message_id"], token_count=7)
    assert updated is not None
    assert updated["token_count"] == 7
    user_message = repo.create_knowledge_message(c1, "user", "问题")
    assert user_message is not None
    assert user_message["token_count"] == 0


def test_stream_done_carries_usage(monkeypatch) -> None:
    repo = create_repository()
    settings = compaction_settings()
    agent = KnowledgeAgent(repo, None, settings)  # type: ignore[arg-type]
    plan = KnowledgeAgentPlan(
        query="问题",
        search_query="问题",
        context_limit=5,
        history=[],
        steps=[],
        intent="content",
    )
    run = KnowledgeAgentRun(plan=plan, context_blocks=["片段"])
    monkeypatch.setattr(agent, "_recent_summary_list_answer", lambda _q: None)

    def fake_stream(*_args, **_kwargs):
        yield KnowledgeLlmStreamEvent(kind="content", delta="回答正文")
        yield KnowledgeLlmStreamEvent(kind="finish", delta="stop")
        yield KnowledgeLlmStreamEvent(
            kind="usage",
            delta="",
            usage={"prompt_tokens": 100, "completion_tokens": 12, "total_tokens": 112},
        )

    monkeypatch.setattr("video_sum_service.knowledge.rag_service.stream_knowledge_llm", fake_stream)
    events = list(agent._stream_answer(run, lambda: False))
    done = [payload for name, payload in events if name == "done"][-1]
    assert done["usage"] == {
        "prompt_tokens": 100, "completion_tokens": 12, "total_tokens": 112
    }


def test_conversation_persists_measured_token_count() -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    settings = compaction_settings(knowledge_context_compaction_enabled=False)

    class FakeRagService:
        def ask_stream(self, *_args, **_kwargs):
            yield ("text_delta", {"delta": "模型回答"})
            yield (
                "done",
                {
                    "query": "问题",
                    "answer": "模型回答",
                    "sources": [],
                    "usage": {
                        "prompt_tokens": 80,
                        "completion_tokens": 9,
                        "total_tokens": 89,
                    },
                },
            )

    events = list(
        stream_conversation(
            object(),
            repo,
            FakeRagService(),  # type: ignore[arg-type]
            c1,
            "问题",
            5,
            [],
            lambda: False,
            lambda _job_id: None,
            settings,
        )
    )
    assert any(name == "done" for name, _payload in events)
    assistant_messages = [
        item for item in repo.list_knowledge_messages(c1) if item["role"] == "assistant"
    ]
    assert assistant_messages[-1]["token_count"] == 9


def test_conversation_prompt_receives_budgeted_history_and_current_evidence(monkeypatch) -> None:
    repo = create_repository()
    c1 = str(repo.create_knowledge_conversation("test")["conversation_id"])
    settings = compaction_settings(knowledge_context_window_tokens=128_000)
    repo.create_knowledge_message(c1, "user", "已覆盖的原文")
    repo.create_knowledge_message(c1, "assistant", "已覆盖的回复")
    repo.save_knowledge_context_state(c1, summary_text="学习者希望先看原理", up_to_sequence=2)
    for i in range(5):
        repo.create_knowledge_message(c1, "user", f"未覆盖问题{i}")
        repo.create_knowledge_message(c1, "assistant", "阶段讨论" * 400 + f"保留结尾{i}")
    captured: dict[str, str] = {}

    class FakeIndex:
        def search_chunks(self, query, **_kwargs):
            captured["search_query"] = query
            return [{
                "video_id": "video-1",
                "document": "来自本轮的 KV Cache 视频片段",
                "metadata": {"title": "KV Cache", "anchor_seconds": 342},
                "relevance_score": 0.9,
            }]

    def fake_stream(*_args, **kwargs):
        captured["prompt"] = kwargs["user_prompt"]
        yield KnowledgeLlmStreamEvent(kind="content", delta="回答正文")
        yield KnowledgeLlmStreamEvent(kind="finish", delta="stop")

    monkeypatch.setattr("video_sum_service.knowledge.rag_service.stream_knowledge_llm", fake_stream)
    service = RagService(repo, FakeIndex(), None, settings)  # type: ignore[arg-type]
    events = list(stream_conversation(
        object(), repo, service, c1, "为什么只保存 K 和 V？", 5, [], lambda: False, lambda _: None, settings,
    ))
    prompt = captured["prompt"]
    assert any(name == "done" for name, _ in events)
    assert "未覆盖问题0" in prompt and "保留结尾0" in prompt
    assert "学习者希望先看原理" in prompt
    assert "来自本轮的 KV Cache 视频片段" in prompt
    assert "已覆盖的原文" not in prompt
    assert "未覆盖问题0" not in captured["search_query"]
    assert "学习者希望先看原理" not in captured["search_query"]

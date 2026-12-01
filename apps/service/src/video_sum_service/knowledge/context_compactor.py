"""Bounded conversation history and rolling summaries inspired by DeepTutor.

The summary and its covered sequence are derived state. Keep the transcript in
SQLite and update the sequence only after a successful condensation. Prefer the
full covered raw prefix when it fits the summary request's source budget.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import math
import os
import re
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from video_sum_infra.config import ServiceSettings
from video_sum_service.knowledge.local_llm import chat_knowledge_llm, knowledge_llm_available
from video_sum_service.repository import SqliteTaskRepository

logger = logging.getLogger("video_sum_service.knowledge.compactor")

# Conversation-history budgets. Retrieval evidence has its own context limit.
HISTORY_BUDGET_RATIO = 0.35
SUMMARY_TARGET_RATIO = 0.40
MAX_HISTORY_PLAN_TOKENS = 131_072
MAX_SUMMARY_OUTPUT_TOKENS = 16_384
MAX_RAW_REBUILD_TOKENS = 131_072
TRUNCATION_GUARD_RATIO = 0.95

DEFAULT_CONTEXT_WINDOW_FALLBACK = 16_384
MAX_EFFECTIVE_CONTEXT_WINDOW = 1_000_000
LARGE_CONTEXT_MODEL_DEFAULT = 65_536
KNOWN_LARGE_CONTEXT_MARKERS = (
    "gpt-4.1", "gpt-4o", "gpt-5", "o1", "o3", "o4", "claude",
    "gemini", "qwen", "deepseek", "moonshot", "kimi", "glm", "grok",
)

SUMMARY_SNAPSHOT_NAME = "conversation_summary"
SUMMARY_SNAPSHOT_HEADER = "[Conversation summary]"

SUMMARY_SYSTEM_PROMPT_ZH = (
    "你在维护一份学习会话的滚动摘要，供后续模型无缝接续。"
    "只输出摘要正文，不要解释、不要寒暄、不要使用 markdown 代码围栏。"
    "摘要必须包含四类信息：当前进展与已达成的结论；用户明确说过的约束与偏好；"
    "尚未完成的待办；后续继续所必需的关键事实。"
    "区分用户明确要求与助手推断。用户修正过的要求以最新一次明确表述为准。"
    "尽量引用原文关键短语而非复述，避免语义漂移。"
)
SUMMARY_SYSTEM_PROMPT_EN = (
    "You maintain a rolling summary of a learning session so a later model "
    "can continue seamlessly. Output only the summary body: no preamble, no "
    "markdown fences. Include current progress and decisions, the user's "
    "explicit constraints and preferences, remaining todos, and the key facts "
    "needed to continue. Distinguish user requirements from assistant inferences. "
    "Keep the most recent explicit user correction. Prefer quoting key phrases from the source over "
    "paraphrasing, to avoid semantic drift."
)

# think 草稿清洗（对齐 DeepTutor sanitize_summary）。
_CLOSED_THINK_RE = re.compile(
    r"<\s*think(?:ing)?\b[^>]*>.*?<\s*/\s*think(?:ing)?\s*>", re.DOTALL | re.IGNORECASE
)
_OPEN_THINK_RE = re.compile(r"^<\s*think(?:ing)?\b[^>]*>", re.IGNORECASE | re.DOTALL)
_SUMMARY_SECTION_RE = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]")
_MIN_SALVAGED_CHARS = 200

# 离线安全 tiktoken（对齐 DeepTutor token_encoding.py 的不下载约束）。
_ENCODING_NAME = "cl100k_base"
_BLOB_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
_CACHE_KEY = hashlib.sha1(_BLOB_URL.encode("utf-8"), usedforsecurity=False).hexdigest()
_EXPECTED_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
_DEFAULT_CACHE_DIRNAME = "data-gym-cache"
_MAX_RANKS_BYTES = 4 * 1024 * 1024
_PAT_STR = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+"""
    r"""| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
)
_SPECIAL_TOKENS = {
    "<|endoftext|>": 100257,
    "<|fim_prefix|>": 100258,
    "<|fim_middle|>": 100259,
    "<|fim_suffix|>": 100260,
    "<|endofprompt|>": 100276,
}

_state_lock = threading.Lock()
_encoding: Any | None = None
_encoding_attempted = False


@dataclass(frozen=True)
class CompactionResult:
    changed: bool = False
    reason: str = "noop"
    budget: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    summarized_through: int = 0
    dry_run: bool = False
    rebuilt_from_raw: bool = False


class HistoryBudgetExceeded(ValueError):
    """保留的历史无法在不切断完整轮次的前提下塞进预算。"""

    def __init__(self, token_count: int, budget: int) -> None:
        self.token_count = token_count
        self.budget = budget
        super().__init__(
            f"Retained conversation history exceeds its budget "
            f"({token_count} estimated tokens for a {budget}-token plan). "
            f"Stored messages have been preserved."
        )


def _cache_dir() -> str | None:
    for variable in ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR"):
        value = os.environ.get(variable)
        if value is not None:
            return value or None
    return os.path.join(tempfile.gettempdir(), _DEFAULT_CACHE_DIRNAME)


def _verified_ranks_bytes() -> bytes | None:
    cache_dir = _cache_dir()
    if not cache_dir:
        return None
    try:
        path = os.path.join(cache_dir, _CACHE_KEY)
        with open(path, "rb") as handle:
            data = handle.read(_MAX_RANKS_BYTES + 1)
    except (OSError, ValueError):
        return None
    if len(data) > _MAX_RANKS_BYTES:
        return None
    if hashlib.sha256(data).hexdigest() != _EXPECTED_SHA256:
        return None
    return data


def _get_local_encoding() -> Any | None:
    """只从已校验的本地 ranks 构建编码；绝不触发下载。"""
    global _encoding, _encoding_attempted
    with _state_lock:
        if _encoding is not None:
            return _encoding
        if _encoding_attempted:
            return None
        _encoding_attempted = True
    ranks_bytes = _verified_ranks_bytes()
    if ranks_bytes is None:
        return None
    try:
        from tiktoken import Encoding

        ranks: dict[bytes, int] = {}
        for line in ranks_bytes.decode("utf-8").splitlines():
            if not line:
                continue
            token_b64, rank_str = line.split(" ")
            ranks[base64.b64decode(token_b64)] = int(rank_str)
        built = Encoding(
            name=_ENCODING_NAME,
            pat_str=_PAT_STR,
            mergeable_ranks=ranks,
            special_tokens=_SPECIAL_TOKENS,
        )
    except Exception as exc:  # tiktoken 不在或 API 漂移，静默回退启发式
        logger.debug("local tiktoken unavailable: %s", type(exc).__name__)
        return None
    with _state_lock:
        _encoding = built
    return built


def estimate_tokens(text: str) -> int:
    """精确计数（本地已校验 tiktoken）或回退到 CJK/1.5 + 其他/4 启发式。"""
    value = str(text or "")
    if not value:
        return 0
    encoding = _get_local_encoding()
    if encoding is not None:
        try:
            return len(encoding.encode(value, disallowed_special=()))
        except Exception:
            pass
    cjk = sum(1 for char in value if "\u4e00" <= char <= "\u9fff")
    return math.ceil(cjk / 1.5 + (len(value) - cjk) / 4)


def _coerce_positive_int(value: Any) -> int | None:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def looks_like_large_context_model(model: str) -> bool:
    normalized = (model or "").strip().lower()
    return any(marker in normalized for marker in KNOWN_LARGE_CONTEXT_MARKERS)


def effective_context_window(settings: ServiceSettings) -> int:
    """优先显式配置，其次按 model 名推断，最后回退默认，并封顶。"""
    configured = _coerce_positive_int(getattr(settings, "knowledge_context_window_tokens", None))
    if configured is not None:
        return min(configured, MAX_EFFECTIVE_CONTEXT_WINDOW)
    model = str(getattr(settings, "knowledge_llm_model", "") or "") or str(
        getattr(settings, "llm_model", "") or ""
    )
    default = (
        LARGE_CONTEXT_MODEL_DEFAULT
        if looks_like_large_context_model(model)
        else DEFAULT_CONTEXT_WINDOW_FALLBACK
    )
    return min(default, MAX_EFFECTIVE_CONTEXT_WINDOW)


def history_budget(settings: ServiceSettings) -> int:
    ratio_budget = max(256, int(effective_context_window(settings) * HISTORY_BUDGET_RATIO))
    return min(ratio_budget, MAX_HISTORY_PLAN_TOKENS)


def summary_budget(settings: ServiceSettings) -> int:
    ratio_budget = max(96, int(history_budget(settings) * SUMMARY_TARGET_RATIO))
    return min(ratio_budget, MAX_SUMMARY_OUTPUT_TOKENS)


def rebuild_source_budget(settings: ServiceSettings) -> int:
    ratio_budget = max(1024, effective_context_window(settings) // 2)
    return min(ratio_budget, MAX_RAW_REBUILD_TOKENS)


def _recent_budget(settings: ServiceSettings) -> int:
    # 与摘要输出上限解耦：调低摘要上限不应反而放宽逐字保留的近期历史。
    return max(128, int(history_budget(settings) * (1 - SUMMARY_TARGET_RATIO)))


def sanitize_summary(text: str) -> str:
    """去掉摘要里泄漏的 think 草稿，绝不丢掉正文。"""
    raw = (text or "").strip()
    if not raw:
        return ""
    cleaned = _CLOSED_THINK_RE.sub("", raw).strip()
    match = _OPEN_THINK_RE.match(cleaned)
    if match is None:
        return cleaned
    body = cleaned[match.end():]
    section = _SUMMARY_SECTION_RE.search(body)
    if section is not None and len(body) - section.start() >= _MIN_SALVAGED_CHARS:
        return body[section.start():].strip()
    return _OPEN_THINK_RE.sub("", cleaned).replace("</think>", "").strip() or raw


def _trim_incomplete_tail(text: str) -> str:
    lines = text.rstrip().split("\n")
    if len(lines) > 1:
        return "\n".join(lines[:-1]).rstrip()
    return text.rstrip()


def format_messages_as_transcript(messages: list[dict[str, object]]) -> str:
    role_map = {"user": "用户", "assistant": "助手", "system": "系统"}
    lines: list[str] = []
    for item in messages:
        role = role_map.get(str(item.get("role") or ""), "用户")
        content = str(item.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


def _history_groups(messages: list[dict[str, object]]) -> list[list[dict[str, object]]]:
    """按 user 边界把消息切成完整轮次，预算裁剪时不拆开一轮。"""
    groups: list[list[dict[str, object]]] = []
    current: list[dict[str, object]] = []
    for item in messages:
        if str(item.get("role") or "") == "user" and current:
            groups.append(current)
            current = []
        current.append(item)
    if current:
        groups.append(current)
    return groups


def _select_recent_messages(
    messages: list[dict[str, object]], recent_budget_tokens: int, *, keep_latest: bool = True
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Select a contiguous suffix without splitting a conversation turn."""
    groups = _history_groups(messages)
    selected: list[dict[str, object]] = []
    total = 0
    for group in reversed(groups):
        group_tokens = sum(message_token_count(item) for item in group)
        if total + group_tokens > recent_budget_tokens and (selected or not keep_latest):
            break
        selected[0:0] = group
        total += group_tokens
    cutoff = len(messages) - len(selected)
    return messages[:cutoff], selected


def summary_snapshot(summary: str) -> str | None:
    """Render the historical summary as a labeled block in the user context."""
    cleaned = (summary or "").strip()
    if not cleaned:
        return None
    return f"{SUMMARY_SNAPSHOT_HEADER}\n{cleaned}"


def snapshot_hash(summary: str) -> str:
    """摘要快照的内容指纹：幂等写入与变更可观测。"""
    return hashlib.sha256((summary_snapshot(summary) or "").encode("utf-8")).hexdigest()


def current_summary_identity(settings: ServiceSettings) -> tuple[str, int]:
    """摘要所属的 LLM 身份：模型名 + 当时采用的上下文窗口。"""
    model = str(getattr(settings, "knowledge_llm_model", "") or "") or str(
        getattr(settings, "llm_model", "") or ""
    )
    return model.strip(), effective_context_window(settings)


def is_summary_stale(state: dict[str, object] | None, settings: ServiceSettings) -> bool:
    """模型或窗口变了，旧摘要的压缩前提不再成立。

    老数据没有身份字段时返回 False，避免一次性把所有历史摘要判废；
    新写入的摘要一定带身份，下次切换即能识别。
    """
    if state is None or not str(state.get("summary_text") or "").strip():
        return False
    model, window = current_summary_identity(settings)
    saved_model = str(state.get("summary_model") or "")
    saved_window = int(state.get("window_tokens") or 0)
    if saved_model and saved_model != model:
        return True
    if saved_window and saved_window != window:
        return True
    return False


def message_token_count(item: dict[str, object]) -> int:
    """Count history conservatively using visible text and recorded output usage."""
    measured = int(item.get("token_count") or 0)
    return max(measured, estimate_tokens(str(item.get("content") or "")))


def _active_summary(
    messages: list[dict[str, object]], state: dict[str, object] | None, settings: ServiceSettings
) -> tuple[str, int]:
    if state is None or is_summary_stale(state, settings):
        return "", 0
    summary = str(state.get("summary_text") or "").strip()
    floor = int(state.get("up_to_sequence") or 0)
    if not summary or not messages or floor > int(messages[-1]["sequence"]):
        return "", 0
    saved_at = str(state.get("updated_at") or "")
    if saved_at:
        for item in messages:
            if int(item["sequence"]) > floor:
                break
            updated_at = item.get("updated_at")
            if isinstance(updated_at, datetime) and updated_at.isoformat() > saved_at:
                return "", 0
    return summary, floor


def _completed_messages(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        item for item in messages
        if item.get("role") in {"user", "assistant"}
        and item.get("status") == "completed"
        and str(item.get("content") or "").strip()
    ]


def project_conversation_history(
    messages: list[dict[str, object]], state: dict[str, object] | None, settings: ServiceSettings
) -> tuple[list[dict[str, str]], str]:
    """Build the model's history view without mutating the stored conversation."""
    summary, floor = _active_summary(messages, state, settings)
    budget = history_budget(settings)
    summary_cost = estimate_tokens(summary_snapshot(summary) or "")
    if summary_cost >= budget:
        summary, floor, summary_cost = "", 0, 0
    unsummarized = [item for item in _completed_messages(messages) if int(item["sequence"]) > floor]
    _, recent = _select_recent_messages(unsummarized, budget - summary_cost, keep_latest=False)
    history = [{"role": str(item["role"]), "content": str(item["content"])} for item in recent]
    return history, summary


def _summary_system_prompt(settings: ServiceSettings) -> str:
    language = str(getattr(settings, "language", "zh") or "zh")
    return SUMMARY_SYSTEM_PROMPT_EN if language.startswith("en") else SUMMARY_SYSTEM_PROMPT_ZH


def run_context_compaction(
    repository: SqliteTaskRepository,
    conversation_id: str,
    settings: ServiceSettings,
    *,
    dry_run: bool | None = None,
) -> CompactionResult:
    """轮末统一入口。任何异常都吞掉，绝不影响已经生成的回答。"""
    if not bool(getattr(settings, "knowledge_context_compaction_enabled", True)):
        return CompactionResult(reason="disabled")

    should_dry_run = (
        bool(getattr(settings, "knowledge_context_compaction_dry_run", False))
        if dry_run is None
        else dry_run
    )
    try:
        state = repository.get_knowledge_context_state(conversation_id)
        all_stored = repository.list_knowledge_messages(conversation_id)
        stored_summary, floor = _active_summary(all_stored, state, settings)
        eligible = _completed_messages(all_stored)
        unsummarized = [item for item in eligible if int(item["sequence"]) > floor]

        budget = history_budget(settings)
        tokens_before = estimate_tokens(summary_snapshot(stored_summary) or "") + sum(
            message_token_count(item) for item in unsummarized
        )
        if tokens_before <= budget:
            return CompactionResult(
                reason="within_budget", budget=budget,
                tokens_before=tokens_before, tokens_after=tokens_before,
                summarized_through=floor, dry_run=should_dry_run,
            )

        older, _recent = _select_recent_messages(unsummarized, _recent_budget(settings))
        # Keep unfinished turns eligible for compaction when their answers arrive.
        for group in _history_groups(all_stored):
            if any(item.get("status") in {"streaming", "waiting_tasks"} for item in group):
                older = [item for item in older if int(item["sequence"]) < int(group[0]["sequence"])]
                break
        if not older:
            # 近期一轮就超限：不强行压缩，保留原文。
            return CompactionResult(
                reason="no_compressible_prefix", budget=budget,
                tokens_before=tokens_before, tokens_after=tokens_before,
                summarized_through=floor, dry_run=should_dry_run,
            )

        new_floor = int(older[-1]["sequence"])
        raw_prefix = [item for item in eligible if int(item["sequence"]) <= new_floor]
        source_text = f"会话历史：\n{format_messages_as_transcript(raw_prefix)}"
        source_budget = rebuild_source_budget(settings)
        source_tokens = estimate_tokens(source_text)
        rebuilt_from_raw = source_tokens <= source_budget
        if not rebuilt_from_raw and stored_summary:
            source_text = (
                f"已有摘要：\n{stored_summary}\n\n"
                f"需要折叠的较早轮次：\n{format_messages_as_transcript(older)}"
            )
            source_tokens = estimate_tokens(source_text)
        if source_tokens > source_budget:
            return CompactionResult(
                reason="source_budget_exceeded", budget=budget,
                tokens_before=tokens_before, tokens_after=tokens_before,
                summarized_through=floor, dry_run=should_dry_run,
            )

        new_summary = ""
        if knowledge_llm_available(settings):
            output_budget = summary_budget(settings)
            target_tokens = max(1, int(output_budget * 0.8))
            user_prompt = (
                f"{source_text}\n\n"
                f"请把上面的会话历史压缩成一份交接摘要，总长度不超过 {target_tokens} tokens。"
            )
            try:
                raw_summary, _usage = chat_knowledge_llm(
                    settings,
                    system_prompt=_summary_system_prompt(settings),
                    user_prompt=user_prompt,
                    max_tokens=output_budget,
                    temperature=0.2,
                )
                candidate = sanitize_summary(str(raw_summary or ""))
                if estimate_tokens(candidate) >= int(output_budget * TRUNCATION_GUARD_RATIO):
                    candidate = _trim_incomplete_tail(candidate)
                if candidate and estimate_tokens(candidate) <= output_budget:
                    new_summary = candidate
            except Exception as exc:
                logger.warning("context summary failed conversation=%s error=%s", conversation_id, exc)

        if not new_summary:
            # 摘要失败：不推进水位，原文全部保留，下一轮用完整材料重试。
            return CompactionResult(
                reason="summary_failed", budget=budget,
                tokens_before=tokens_before, tokens_after=tokens_before,
                summarized_through=floor, dry_run=should_dry_run,
            )

        retained = unsummarized[len(older):]
        tokens_after = estimate_tokens(summary_snapshot(new_summary) or "") + sum(
            message_token_count(item) for item in retained
        )
        if tokens_after >= tokens_before:
            return CompactionResult(
                reason="no_gain", budget=budget,
                tokens_before=tokens_before, tokens_after=tokens_after,
                summarized_through=floor, dry_run=should_dry_run,
            )
        if tokens_after > budget:
            # 提交硬校验：保留历史仍超预算则显式拒绝，不静默放行。
            raise HistoryBudgetExceeded(tokens_after, budget)

        result = CompactionResult(
            changed=True, reason="compressed", budget=budget,
            tokens_before=tokens_before, tokens_after=tokens_after,
            summarized_through=new_floor, dry_run=should_dry_run,
            rebuilt_from_raw=rebuilt_from_raw,
        )
        if should_dry_run:
            logger.info(
                "context compact dry-run conversation=%s saved=%s before=%s after=%s through=%s",
                conversation_id, tokens_before - tokens_after,
                tokens_before, tokens_after, new_floor,
            )
            return result

        summary_model, window = current_summary_identity(settings)
        source_updated_at = max(
            updated_at.isoformat()
            for item in all_stored
            if int(item["sequence"]) <= new_floor
            and isinstance(updated_at := item.get("updated_at"), datetime)
        )
        saved = repository.save_knowledge_context_state(
            conversation_id,
            summary_text=new_summary,
            up_to_sequence=new_floor,
            snapshot_hash=snapshot_hash(new_summary),
            summary_model=summary_model,
            window_tokens=window,
            expected_updated_at=str(state["updated_at"]) if state is not None else None,
            source_updated_at=source_updated_at,
        )
        if not saved:
            logger.info("context compact source or summary changed conversation=%s", conversation_id)
            return CompactionResult(
                reason="persist_failed", budget=budget,
                tokens_before=tokens_before, tokens_after=tokens_after,
                summarized_through=floor, dry_run=False,
            )
        logger.info(
            "context compact conversation=%s saved=%s before=%s after=%s through=%s",
            conversation_id, tokens_before - tokens_after,
            tokens_before, tokens_after, new_floor,
        )
        return result
    except HistoryBudgetExceeded as exc:
        logger.warning("context compaction budget exceeded conversation=%s error=%s", conversation_id, exc)
        return CompactionResult(reason="budget_exceeded")
    except Exception as exc:
        logger.warning("context compaction skipped conversation=%s error=%s", conversation_id, exc)
        return CompactionResult(reason="error")

import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";

import { api } from "../api";
import type { NoteSection } from "../noteSections";
import type { KnowledgeAskResponse } from "../types";
import { MarkdownContent } from "./MarkdownContent";

type NoteQuestionProps = {
  taskId: string;
  sections: NoteSection[];
  imageResolver: (src: string) => string;
  onSeek?: (seconds: number) => void;
  onOpenPart?: (page: number) => void;
  children: ReactNode;
};

export function NoteQuestion({ taskId, sections, imageResolver, onSeek, onOpenPart, children }: NoteQuestionProps) {
  const body = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const pending = useRef<AbortController | null>(null);
  const [selection, setSelection] = useState<{ text: string; heading: string } | null>(null);
  const [query, setQuery] = useState("");
  const [answer, setAnswer] = useState<KnowledgeAskResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => () => pending.current?.abort(), []);

  function readSelection() {
    const selected = window.getSelection();
    if (!selected?.rangeCount) return;
    const range = selected.getRangeAt(0);
    const text = selected.toString().trim().slice(0, 2000);
    if (!text || !body.current?.contains(range.commonAncestorContainer)) {
      setSelection(null);
      return;
    }
    let heading = "";
    for (const section of sections) {
      const node = document.getElementById(section.id);
      if (!node || !body.current.contains(node)) continue;
      if (!node.contains(range.startContainer) && !(node.compareDocumentPosition(range.startContainer) & Node.DOCUMENT_POSITION_FOLLOWING)) break;
      heading = section.title;
    }
    setSelection({ text, heading });
  }

  function openQuestion() {
    setAnswer(null);
    setQuery("");
    setError("");
    dialog.current?.showModal();
  }

  function cancelQuestion() {
    pending.current?.abort();
    pending.current = null;
    setLoading(false);
  }

  async function ask(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const question = query.trim();
    if (!question || !selection || pending.current) return;
    const controller = new AbortController();
    pending.current = controller;
    setLoading(true);
    setError("");
    try {
      const result = await api.askKnowledge({
        query: question,
        note_context: { task_id: taskId, selection: selection.text, section_title: selection.heading.slice(0, 240) },
        history: answer ? [{ role: "user", content: answer.query }, { role: "assistant", content: answer.answer }] : [],
      }, controller.signal);
      if (!controller.signal.aborted) {
        setAnswer(result);
        setQuery("");
      }
    } catch (failure) {
      if (!controller.signal.aborted) setError(failure instanceof Error ? failure.message : "暂时无法回答。");
    } finally {
      if (pending.current === controller) {
        pending.current = null;
        setLoading(false);
      }
    }
  }

  return (
    <>
      {selection ? (
        <div className="detail-note-question-action">
          <button type="button" onClick={openQuestion}>问这段</button>
        </div>
      ) : null}
      <div ref={body} onPointerUp={readSelection} onKeyUp={readSelection}>
        {children}
      </div>
      <dialog ref={dialog} className="detail-note-question" aria-label="追问笔记" onClose={cancelQuestion}>
        <div className="detail-note-question-header">
          <h4>追问笔记</h4>
          <button type="button" onClick={() => dialog.current?.close()}>关闭</button>
        </div>
        <blockquote>{selection?.text}</blockquote>
        {answer ? (
          <>
            <MarkdownContent content={answer.answer} />
            {answer.sources.map((source, index) => (
              <details key={`${source.timestamp}-${index}`}>
                <summary>
                  {index + 1}. {source.evidence_kind === "page_summary" ? "分 P 摘要" : source.frame_id ? "画面" : "原转写"}
                  {source.page_number ? ` · P${source.page_number}` : ""}{source.timestamp ? ` · ${source.timestamp}` : ""}
                </summary>
                {source.excerpt ? <p>{source.excerpt}</p> : null}
                {source.frame_id ? <img src={imageResolver(`visual://${source.frame_id}`)} alt="引用画面" loading="lazy" /> : null}
                {onOpenPart && source.page_number != null && source.evidence_kind === "page_summary" ? (
                  <button type="button" onClick={() => {
                    dialog.current?.close();
                    onOpenPart(source.page_number!);
                  }}>查看 P{source.page_number} 总结</button>
                ) : null}
                {onSeek && source.anchor_seconds != null ? (
                  <button type="button" onClick={() => {
                    dialog.current?.close();
                    onSeek(source.anchor_seconds!);
                  }}>看原片</button>
                ) : null}
              </details>
            ))}
          </>
        ) : null}
        {error ? <p role="alert">{error}</p> : null}
        <form onSubmit={(event) => void ask(event)}>
          <label>
            <span>{answer ? "继续追问" : "你的问题"}</span>
            <input autoFocus value={query} maxLength={1000} onChange={(event) => setQuery(event.target.value)} placeholder="为什么？能具体解释一下吗？" />
          </label>
          <button type="submit" disabled={loading || !query.trim()}>{loading ? "正在回答…" : "提问"}</button>
        </form>
      </dialog>
    </>
  );
}

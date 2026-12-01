import { useLayoutEffect, useRef, useState } from "react";

import { findUniqueNoteSection, readNotePosition, saveNotePosition, type NoteSection } from "../noteSections";
import { MarkdownContent } from "./MarkdownContent";
import { NoteQuestion } from "./NoteQuestion";

export type NoteJump = { id: string };

type KnowledgeNoteReaderProps = {
  content: string;
  taskId: string;
  onSeek?: (seconds: number) => void;
  onOpenPart?: (page: number) => void;
  imageResolver: (src: string) => string;
  sections: NoteSection[];
  positionKey: string;
  jump: NoteJump | null;
  onJumpConsumed: (jump: NoteJump) => void;
};

export function KnowledgeNoteReader({ content, taskId, onSeek, onOpenPart, imageResolver, sections, positionKey, jump, onJumpConsumed }: KnowledgeNoteReaderProps) {
  const reader = useRef<HTMLDivElement>(null);
  const previous = useRef<{ key: string; current: NoteSection | undefined; unique: boolean }>(null);
  const seenJump = useRef<NoteJump | null>(null);
  const [currentId, setCurrentId] = useState<string | null>(null);

  useLayoutEffect(() => {
    const root = reader.current;
    if (!root) return;
    const headings = new Map(
      Array.from(root.querySelectorAll<HTMLElement>(".detail-note-markdown [id]"), (heading) => [heading.id, heading]),
    );

    function updatePosition(section: NoteSection | undefined) {
      if (previous.current?.key === positionKey && previous.current.current === section) return;
      previous.current = { key: positionKey, current: section, unique: Boolean(section && findUniqueNoteSection(sections, section.title)) };
      setCurrentId(section?.id ?? null);
      if (section) saveNotePosition(positionKey, section.id);
    }

    const old = previous.current;
    const saved = readNotePosition(positionKey);
    const matching = old?.key !== positionKey && old?.current && old.unique
      ? findUniqueNoteSection(sections, old.current.title)
      : undefined;
    const incoming = jump && jump !== seenJump.current ? jump : null;
    const requested = incoming ? sections.find((section) => section.id === incoming.id) : undefined;
    const target = requested ?? matching ?? sections.find((section) => section.id === saved);
    if (incoming) {
      seenJump.current = incoming;
      onJumpConsumed(incoming);
    }

    if (incoming || old?.key !== positionKey) {
      if (target && headings.has(target.id)) {
        const heading = headings.get(target.id)!;
        heading.scrollIntoView({ block: "start" });
        if (requested) heading.focus({ preventScroll: true });
      } else {
        root.scrollIntoView({ block: "start" });
      }
    }
    updatePosition(target ?? sections[0]);

    let frame = 0;
    function recordVisibleSection() {
      frame = 0;
      let visible = sections[0];
      for (const section of sections) {
        const heading = headings.get(section.id);
        if (!heading) continue;
        if (heading.getBoundingClientRect().top > 144) break;
        visible = section;
      }
      updatePosition(visible);
    }
    function onScroll() {
      if (!frame) frame = window.requestAnimationFrame(recordVisibleSection);
    }
    window.addEventListener("scroll", onScroll, { capture: true, passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll, true);
      window.cancelAnimationFrame(frame);
    };
  }, [jump, onJumpConsumed, positionKey, sections]);

  function goToSection(section: NoteSection) {
    const heading = document.getElementById(section.id);
    if (!heading || !reader.current?.contains(heading)) return;
    heading.scrollIntoView({ block: "start" });
    heading.focus({ preventScroll: true });
    previous.current = { key: positionKey, current: section, unique: Boolean(findUniqueNoteSection(sections, section.title)) };
    saveNotePosition(positionKey, section.id);
    setCurrentId(section.id);
  }

  const subsections = sections.filter((section) => section.depth > 1);
  const outline = subsections.length ? subsections : sections;
  return (
    <div ref={reader} className="detail-note-reader">
      {outline.length > 1 ? (
        <nav className="detail-note-outline" aria-label="笔记目录">
          <ul>
            {outline.map((section) => (
              <li key={section.id}>
                <button type="button" aria-current={section.id === currentId ? "location" : undefined} onClick={() => goToSection(section)}>
                  {section.title}
                </button>
              </li>
            ))}
          </ul>
        </nav>
      ) : null}
      <NoteQuestion key={positionKey} taskId={taskId} sections={sections} imageResolver={imageResolver} onSeek={onSeek} onOpenPart={onOpenPart}>
        <MarkdownContent className="detail-note-markdown" content={content} imageResolver={imageResolver} sections={sections} />
      </NoteQuestion>
    </div>
  );
}

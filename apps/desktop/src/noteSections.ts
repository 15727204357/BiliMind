import { toString } from "mdast-util-to-string";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import remarkParse from "remark-parse";
import { unified } from "unified";
import type { Root } from "mdast";

export type NoteSection = {
  id: string;
  title: string;
  key: string;
  depth: number;
  offset: number;
};

const parser = unified().use(remarkParse).use(remarkGfm).use(remarkMath);

function titleKey(title: string) {
  return title.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "");
}

function matchKey(title: string) {
  const unnumbered = title.normalize("NFKC")
    .replace(/^\s*(?:\d+(?:\.\d+)*(?:\.\s+|[)、]\s*)|[一二三四五六七八九十]+、\s*|第[零一二三四五六七八九十\d]+[章节]\s*[:.、-]?\s*)/, "");
  return titleKey(unnumbered);
}

export function getNoteSections(markdown: string): NoteSection[] {
  const sections: NoteSection[] = [];
  const counts = new Map<string, number>();
  for (const node of parser.parse(markdown).children) {
    if (node.type !== "heading" || node.position?.start.offset == null) continue;
    const title = toString(node).trim();
    if (!title) continue;
    const anchorKey = titleKey(title);
    const occurrence = (counts.get(anchorKey) ?? 0) + 1;
    counts.set(anchorKey, occurrence);
    sections.push({
      id: `note-${anchorKey}-${occurrence}`,
      key: matchKey(title),
      title,
      depth: node.depth,
      offset: node.position.start.offset,
    });
  }
  return sections;
}

export function findUniqueNoteSection(sections: NoteSection[], title: string): NoteSection | undefined {
  const key = matchKey(title);
  const matches = key ? sections.filter((section) => section.key === key) : [];
  return matches.length === 1 ? matches[0] : undefined;
}

export function noteHeadingAnchors(sections: NoteSection[] = []) {
  const ids = new Map(sections.map((section) => [section.offset, section.id]));
  return (tree: Root) => {
    for (const node of tree.children) {
      if (node.type !== "heading" || node.position?.start.offset == null) continue;
      const id = ids.get(node.position.start.offset);
      if (!id) continue;
      node.data = { ...node.data, hProperties: { id, tabIndex: -1 } };
    }
  };
}

export function readNotePosition(key: string) {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function saveNotePosition(key: string, id: string) {
  try {
    if (readNotePosition(key) !== id) window.localStorage.setItem(key, id);
  } catch {
    // Reading still works when browser storage is unavailable.
  }
}

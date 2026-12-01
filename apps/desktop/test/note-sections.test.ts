import assert from "node:assert/strict";

import { findUniqueNoteSection, getNoteSections, noteHeadingAnchors } from "../src/noteSections.ts";
import remarkParse from "remark-parse";
import { unified } from "unified";

const markdown = [
  "# **原理**",
  "",
  "## 配置",
  "",
  "```markdown",
  "## 代码里的标题",
  "```",
  "",
  "配置",
  "----",
  "",
  "> ## 引用里的标题",
  "",
  "### API 变化",
].join("\n");
const sections = getNoteSections(markdown);
assert.deepEqual(sections.map(({ title }) => title), ["原理", "配置", "配置", "API 变化"]);
assert.equal(new Set(sections.map(({ id }) => id)).size, sections.length);
assert.equal(findUniqueNoteSection(sections, "配置"), undefined);
assert.equal(findUniqueNoteSection(sections, "ＡＰＩ　变化")?.id, sections[3]?.id);
assert.deepEqual(getNoteSections("普通文字"), []);

const renderTree = unified().use(remarkParse).parse(markdown);
noteHeadingAnchors(sections)(renderTree);
assert.deepEqual(
  renderTree.children.filter((node) => node.type === "heading").map((node) => node.data?.hProperties?.id),
  sections.map(({ id }) => id),
);

const numberedHeading = getNoteSections("## 1、参数与适用前提\n\n## 3.12 版本的变化");
assert.equal(findUniqueNoteSection(numberedHeading, "参数与适用前提")?.id, "note-1参数与适用前提-1");
assert.equal(findUniqueNoteSection(numberedHeading, "版本的变化"), undefined);

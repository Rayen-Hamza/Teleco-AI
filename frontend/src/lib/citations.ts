// Pure: split an answer into text and citation tokens. Mirrors backend generation/citations.py.

export interface CitationToken {
  label: string; // "24.501 §A.1"
  sectionId: string; // "24.501:A.1"
}

export type AnswerToken = string | CitationToken;

const SECTION = String.raw`(?:[A-Z]|\d+[A-Za-z]?)(?:\.\d+[A-Za-z]?)*(?!\w)`;
const NUMBERED = String.raw`\d+[A-Za-z]?(?:\.\d+[A-Za-z]?)*(?!\w)`;
const MARK = String.raw`(?:§|[Cc]lauses?|[Ss]ections?)`;
const CITATION = String.raw`\bTS\s*(\d{2}\.\d{3})\s*,?\s*${MARK}\s*(${SECTION}(?:\s*(?:,|and|&)\s*(?:${MARK}\s*${SECTION}|${NUMBERED}))*)`;
const BRACKET = /\[([^\]]*\bTS\s*\d{2}\.\d{3}[^\]]*)\]/g;

/** Normalised section ids cited in `text`, first-appearance order, deduplicated. */
export function parseCitations(text: string): string[] {
  const cited: string[] = [];
  for (const match of text.matchAll(new RegExp(CITATION, "g"))) {
    const sections = match[2].replace(new RegExp(MARK, "g"), " ");
    for (const section of sections.matchAll(new RegExp(String.raw`(?<![\w.])${SECTION}`, "g"))) {
      const id = `${match[1]}:${section[0]}`;
      if (!cited.includes(id)) cited.push(id);
    }
  }
  return cited;
}

/** "[TS 24.501 §A.1, §4.4.4.3]" becomes two chips; unbracketed mentions stay plain text. */
export function splitByCitations(text: string): AnswerToken[] {
  const tokens: AnswerToken[] = [];
  let last = 0;
  for (const match of text.matchAll(BRACKET)) {
    const ids = parseCitations(match[1]);
    if (ids.length === 0) continue;
    const start = match.index ?? 0;
    if (start > last) tokens.push(text.slice(last, start));
    for (const id of ids) tokens.push({ sectionId: id, label: labelOf(id) });
    last = start + match[0].length;
  }
  if (last < text.length) tokens.push(text.slice(last));
  return tokens;
}

export function labelOf(sectionId: string): string {
  const [spec, section] = sectionId.split(":");
  return `${spec} §${section}`;
}

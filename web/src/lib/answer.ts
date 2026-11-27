// Turns the model's answer into display segments: words, bold runs, numbered
// citations and links to other policy documents. Segments are revealed one at
// a time for the typing effect, so a citation never appears half-written.

export type Segment =
  | { kind: "text"; text: string; bold?: boolean }
  | { kind: "cite"; chunkId: string; index: number | null }
  | { kind: "doc"; docId: string; label: string }
  | { kind: "break" };

const TOKEN = /\[([A-Za-z0-9._\-]+__s[A-Za-z0-9.]+__p\d+)\]|\[([^\]]+)\]\(doc:([A-Za-z0-9._\-]+)\)|\*\*([^*]+)\*\*|\n+/g;

export function parseAnswer(text: string, pickedIds: string[]): Segment[] {
  const out: Segment[] = [];
  const pushWords = (s: string, bold = false) => {
    for (const w of s.split(/(\s+)/)) if (w) out.push({ kind: "text", text: w, bold });
  };

  let last = 0;
  for (const m of text.matchAll(TOKEN)) {
    const i = m.index ?? 0;
    if (i > last) pushWords(text.slice(last, i));
    if (m[1]) {
      const idx = pickedIds.indexOf(m[1]);
      out.push({ kind: "cite", chunkId: m[1], index: idx >= 0 ? idx + 1 : null });
    } else if (m[3]) {
      out.push({ kind: "doc", docId: m[3], label: m[2] });
    } else if (m[4]) {
      pushWords(m[4], true);
    } else {
      out.push({ kind: "break" });
    }
    last = i + m[0].length;
  }
  if (last < text.length) pushWords(text.slice(last));
  return out;
}

// Word-level difference between two short texts (excerpts of at most a few hundred characters).

export type Part = { kind: 'same' | 'add' | 'del'; text: string };

export function diffWords(before: string, after: string): Part[] {
  const a = before.split(/(\s+)/).filter(Boolean);
  const b = after.split(/(\s+)/).filter(Boolean);
  const n = a.length;
  const m = b.length;
  // Longest common subsequence table, filled from the end.
  const lcs: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      lcs[i][j] = a[i] === b[j] ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
    }
  }
  const out: Part[] = [];
  const push = (kind: Part['kind'], text: string) => {
    const last = out[out.length - 1];
    if (last && last.kind === kind) last.text += text;
    else out.push({ kind, text });
  };
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      push('same', a[i]);
      i++;
      j++;
    } else if (lcs[i + 1][j] >= lcs[i][j + 1]) push('del', a[i++]);
    else push('add', b[j++]);
  }
  while (i < n) push('del', a[i++]);
  while (j < m) push('add', b[j++]);
  return out;
}

/** Share of words that differ; above about half, a word-by-word diff is noise. */
export function changedShare(parts: Part[]): number {
  const words = (kind: Part['kind']) =>
    parts.filter((p) => p.kind === kind).reduce((n, p) => n + p.text.split(/\s+/).filter(Boolean).length, 0);
  const same = words('same');
  const changed = words('add') + words('del');
  return changed / Math.max(1, same * 2 + changed);
}

const SALIENT = /(\$|€|£|%|\d|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|\b(mon|tue|wed|thu|fri|sat|sun)[a-z]*\b|\b(am|pm|noon|cancel+ed|postponed|moved)\b)/i;

/** Numbers, money, dates, times and change verbs: what a reader looks for in a changed decision. */
export const isSalient = (text: string) => SALIENT.test(text);

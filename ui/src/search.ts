// Sidebar search over the conversation history: case- and diacritic-insensitive, so "secim"
// finds "Seçim", "isci" finds "İşçi" and "neticə" finds "netice".
import type { Conversation } from './conversations';

/**
 * Lower case without diacritics. Azerbaijani letters that Unicode does not decompose (ə, ı) and
 * the Turkic dotted capital İ are mapped by hand; the rest (ş ç ğ ö ü …) lose their marks in NFD.
 */
export function fold(text: string): string {
  return text
    .replace(/[İIı]/g, 'i')
    .replace(/[Əə]/g, 'e')
    .toLowerCase()
    .normalize('NFD')
    .replace(/\p{M}/gu, '');
}

const terms = (query: string) => fold(query).split(/\s+/).filter(Boolean);

export interface SearchHit {
  conversation: Conversation;
  /** The question that matched when the title alone did not; shown under the title. */
  question: string | null;
}

/** Every word of the query has to appear in the title or in one of the questions. */
export function searchConversations(list: Conversation[], query: string): SearchHit[] {
  const words = terms(query);
  if (!words.length) return list.map((conversation) => ({ conversation, question: null }));
  const hits: SearchHit[] = [];
  for (const c of list) {
    const title = fold(c.title);
    const questions = c.turns.map((x) => x.question);
    const haystack = [title, ...questions.map(fold)].join('\n');
    if (!words.every((w) => haystack.includes(w))) continue;
    const titleHit = words.every((w) => title.includes(w));
    const question = titleHit ? null : (questions.find((q) => words.some((w) => fold(q).includes(w))) ?? null);
    hits.push({ conversation: c, question: question && question !== c.title ? question : null });
  }
  return hits;
}

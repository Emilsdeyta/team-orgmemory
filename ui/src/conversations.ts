// Conversation history, kept in this browser only (localStorage), one list per persona so that an
// answer built for one persona is never shown to another.
import type { AnswerBody, Front } from './types';

export interface Turn {
  id: string;
  question: string; // as typed
  lens: string | null; // YYYY-MM-DD when the time lens was on
  front: Front | null;
  answer: AnswerBody | null;
  error: string | null;
  started: number; // Date.now()
  finished: number | null;
  status?: 'general' | null; // what the server is doing while the answer is pending
}

export interface Conversation {
  id: string;
  persona: string;
  title: string;
  updated: number;
  turns: Turn[];
}

const KEY = 'om.conversations.v1';
const MAX_CONVERSATIONS = 40;
const MAX_TURNS = 30;

export const newId = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36);

export function loadConversations(): Conversation[] {
  try {
    const raw = localStorage.getItem(KEY);
    const list = raw ? (JSON.parse(raw) as Conversation[]) : [];
    return Array.isArray(list) ? list.filter((c) => c && c.id && c.persona && Array.isArray(c.turns)) : [];
  } catch {
    return [];
  }
}

/** Only finished turns are kept; the newest conversations win when the list is full. */
export function saveConversations(all: Conversation[]) {
  const kept = all
    .map((c) => ({ ...c, turns: c.turns.filter((x) => x.finished !== null).slice(-MAX_TURNS) }))
    .filter((c) => c.turns.length)
    .sort((a, b) => b.updated - a.updated)
    .slice(0, MAX_CONVERSATIONS);
  try {
    localStorage.setItem(KEY, JSON.stringify(kept));
  } catch {
    /* storage full or private mode: history is a convenience, never an error */
  }
}

/** The question sent to the API: the time lens becomes an explicit "As of <date>," the planner reads. */
export function withLens(question: string, lens: string | null): string {
  if (!lens) return question;
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(lens);
  if (!m) return question;
  const months = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
  return `As of ${Number(m[3])} ${months[Number(m[2]) - 1]} ${m[1]}, ${question}`;
}
